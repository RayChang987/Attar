"""Differentiable static timing over sizing choices (in the manner of INSTA, Lu et al. 2025): every cell holds weights over
the masters it may take, and arrivals, slews, slacks and TNS are smooth functions of them, with gradients.

The model runs over the stages of a timing result (TimingResult.stages()) and is anchored to it:
  delay, slew of an arc    the Liberty tables at the arc's input slew and load, the worst over a master's arcs, mixed by the
                           weights of the arc's cell; the timer's delay plus the change from the timed point
  load of a driver         the timed load plus the weighted changes of its sinks' input capacitances
  arrival of an output     the maximum over its arcs, or for tau > 0 the soft one, tau log sum exp(x / tau); the timed arrival
                           plus the change. The slew is the largest over the arcs
  arrival, slew of a load  its driver's plus the timed difference
  slack of an endpoint     the timed slack plus the change of required - arrival, the setup time following the data slew
So it equals the timer at the timed masters, and elsewhere predicts the change. Left out: how the effective capacitance and
the wire delay change with the driver, the clock reconvergence credit, borrowing through latches, and hold.

The gradient is a hand-written backward pass over the stages. Every sum runs in a fixed order (kernels.Rows), so on a GPU,
too, the same call gives the same bits.

  m = DiffSTA(d); W = m.start.clone()                    # one-hot: the masters the design has
  arrival, slew, load = m.forward(W, tau=2.0)
  f, g = m.value_and_grad(W, lambda W, a, s, load: m.tns(a, s, 2.0), tau=2.0)"""
from types import SimpleNamespace

import numpy as np
import torch

from ...eval.timing.tables import _stack_tables, nldm
from ...io.distill import D_IN
from ...kernels import Rows
from .sizing import MasterTables

NEG = -1e30                          # no arrival


def seg_max(v, group, n):
    """The largest row of v per group, NEG in an empty one."""
    index = group.view(-1, *[1] * (v.dim() - 1)).expand_as(v)
    return torch.full((n,) + v.shape[1:], NEG, device=v.device).scatter_reduce_(0, index, v, 'amax')


def seg_ties(v, top, group):
    """Per row of v its share in the gradient of the group's maximum top: rows that reach it share evenly."""
    at = (v == top[group]).float()
    return at / torch.zeros_like(top).index_add_(0, group, at)[group].clamp(min=1.0)     # (whole numbers: exact in any order)


class _Tables:
    """NLDM tables (R, 4 slots) one after the other: the value and both derivatives of table row * 4 + slot, as nldm()."""

    def __init__(self, ix1, ix2, val, n):
        self.K = K = ix1.shape[-1]
        self.n = n.long().reshape(-1, 2)
        self.axes = [ix1.reshape(-1, K), ix2.reshape(-1, K)]
        j = torch.arange(1, max(K - 1, 1), device=n.device)
        self.inner = []                                                      # the breakpoints between two segments
        for i, a in enumerate(self.axes):
            a = a[:, 1:max(K - 1, 1)]
            self.inner.append(torch.where(j < self.n[:, i:i + 1] - 1, a, torch.full_like(a, np.inf)))
        self.val = val.reshape(-1)

    def __call__(self, t, x, y):
        at, frac, inv = [], [], []
        for i, v in enumerate((x, y)):
            i0 = (v[:, None] >= self.inner[i][t]).sum(1)
            i1 = torch.minimum(i0 + 1, (self.n[t, i] - 1).clamp(min=0))
            axis = self.axes[i].reshape(-1)
            a0 = axis[t * self.K + i0]
            step = axis[t * self.K + i1] - a0
            r = torch.where(step != 0, 1 / torch.where(step != 0, step, torch.ones_like(step)), torch.zeros_like(step))
            at.append((i0, i1)); frac.append((v - a0) * r); inv.append(r)
        (i0, i1), (j0, j1) = at
        base = t * self.K * self.K
        v00, v10, v01, v11 = (self.val[base + i * self.K + j] for i, j in ((i0, j0), (i1, j0), (i0, j1), (i1, j1)))
        fx, fy = frac
        lo, hi = v00 + (v10 - v00) * fx, v01 + (v11 - v01) * fx
        dx = ((v10 - v00) * (1 - fy) + (v11 - v01) * fy) * inv[0]
        return lo + (hi - lo) * fy, dx, (hi - lo) * inv[1]


class DiffSTA:
    """See the module doc. res: the timing result it is anchored to (default d.timing()); exclude, dont_use, frozen: as
    GreedySizer; clock: model the clock network too, with the capture clocks' arrivals, and let its cells be sized;
    tables, space: a MasterTables and a RowSpace of the design at hand; with a space, a cell takes only what fits.

      cells (V,)        the cells with a choice; of a cell's J candidates (MasterTables), 0 is the master it has
      allowed (V, J)    the candidates it may take: in its class, with every arc and pin, fitting
      start (V, J)      the weights of the timed design

    Weights are rows that sum to 1; forward() takes any."""

    def __init__(self, d, res=None, exclude=(), dont_use=False, frozen=None, clock=False, tables=None, space=None):
        d.require('sta')
        d.require('resize')
        self.d, self.res = d, res or d.timing()
        self.tables = lib = tables or MasterTables(d, exclude, dont_use)
        lib.refresh()
        self.clock, self.dev, self.J = clock, d.device, lib.J
        self.T = T = self.res.timer
        self.P, a = T.P, d.raw
        self.g = g = self.res.graph()
        self.p_cell = lib.tensor(a['p_cell'].astype(np.int64))
        self.master = lib.tensor(a['c_master'], torch.long)
        rows = lib.arc_rows(self.res)
        self._cells(rows, frozen, space)
        arr = self.res.arrivals(per_tag=True)
        flat = lambda t: t.reshape(self.P * 2, -1).float()  # noqa: E731
        self.A0, self.S0, self.C0 = flat(arr.max), flat(arr.slew_max)[:, 0], flat(arr.load)[:, 0]
        self.S0 = torch.where(torch.isfinite(self.S0), self.S0, torch.zeros_like(self.S0))
        tl = self.res.library()
        self.bank = _Tables(*[_stack_tables(x.to(y.dtype), y) for x, y in zip(lib.delay, (tl.ix1, tl.ix2, tl.val, tl.n))])
        skip = torch.zeros_like(g.clock_of, dtype=torch.bool) if clock else g.clock_of >= 0
        self.stages = [s for s in (self._stage(s, rows, ~skip[s.to_pin]) for s in self.res.stages().stages) if s]
        self._tape = None
        self._endpoints()

    # -- what may change ------------------------------------------------------------------------------------------------
    def _cells(self, rows, frozen, space):
        """The cells with a choice, their candidates and the input pins whose capacitance follows it."""
        lib, g, a, N, J = self.tables, self.g, self.d.raw, len(self.master), self.J
        ptr, cand, _ = rows
        known = torch.zeros(len(ptr) - 1, J, dtype=torch.bool, device=self.dev)        # (Liberty arc, candidate): has tables
        known[torch.repeat_interleave(torch.arange(len(ptr) - 1, device=self.dev), ptr[1:] - ptr[:-1]), cand] = True
        may = lib.valid[self.master.clamp(min=0)] & (self.master >= 0)[:, None]
        to, kind = torch.cat([g.c_to, g.l_to]), torch.cat([g.c_lib, g.l_lib]).long()
        gone = torch.zeros(N, J, dtype=torch.bool, device=self.dev)
        gone.index_put_((self.p_cell[to],), ~known[kind], accumulate=True)
        pins = torch.nonzero(lib.tensor((a['p_dir'] == D_IN) & (a['p_mpin'] >= 0))).flatten()
        pins = pins[may[self.p_cell[pins], 0]]
        dcap = lib.pin_caps(pins)
        gone.index_put_((self.p_cell[pins],), torch.isnan(dcap), accumulate=True)
        ok = may[:, 0] & ~gone[:, 0]
        if frozen is not None:
            ok &= ~lib.tensor(np.asarray(frozen, bool))
        if not self.clock:
            ok[self.p_cell[(g.clock_of >= 0) & lib.tensor(a['p_dir'] != D_IN)]] = False
        self.cells = torch.nonzero(ok).flatten()
        self.allowed = (may & ~gone)[self.cells]
        if space is not None:                                                                    # (as RowSpace.fits)
            c = self.cells.cpu().numpy()
            grow = lib.width[a['c_master'][c]] - space.width[c][:, None]
            self.allowed &= lib.tensor((grow <= 1e-6) | ((space.row_of[c] >= 0)[:, None] & (grow <= space.room[c][:, None] + 1e-6)))
        self.allowed[:, 0] = True
        self.start = torch.zeros(len(self.cells), J, device=self.dev)
        self.start[:, 0] = 1.0
        self.var = torch.full((N,), -1, dtype=torch.long, device=self.dev)
        self.var[self.cells] = torch.arange(len(self.cells), device=self.dev)
        driver = g.net_driver[self.d.p_net[pins]]
        keep = (self.var[self.p_cell[pins]] >= 0) & (driver >= 0)
        self.pins, self.dcap = pins[keep], torch.nan_to_num(dcap[keep])
        self.pin_var, self.pin_driver = Rows(self.var[self.p_cell[self.pins]]), Rows(driver[keep])

    def one_hot(self, choice):
        """The weights of one candidate per cell, choice (V,)."""
        return torch.zeros_like(self.start).scatter_(1, choice[:, None], 1.0)

    # -- the stages -----------------------------------------------------------------------------------------------------
    def _stage(self, s, rows, keep):
        """The index lists of a stage and its values at the timed point; None without an arc to model. An entry is an arc of
        the stage; an item one table of it, a pair the items of one entry, candidate and slot (delay, slew), whose worst counts."""
        dev, J = self.dev, self.J
        n = int(keep.sum())
        if not n:
            return None
        S = SimpleNamespace(n=n, launch=s.launch, to_pin=Rows(s.to_pin[keep]), to_row=(s.to_pin * 2 + s.to_rf)[keep])
        if s.launch:                                                         # an ideal clock's edge, in the tag of the launch
            S.a_in = torch.full((n, self.A0.shape[1]), NEG, device=dev).scatter_(1, s.tag[keep].long()[:, None],
                                                                                 s.time[keep].float()[:, None])
            S.s_in = s.in_slew[keep].float()
        else:
            S.from_row = Rows((s.from_pin * 2 + s.from_rf)[keep])
        lib, var = s.lib[keep].long(), self.var[self.p_cell[S.to_pin.index]]
        ptr, cand, row = rows
        sized = var >= 0
        count = torch.where(sized, ptr[lib + 1] - ptr[lib], torch.ones_like(lib))
        entry = torch.repeat_interleave(torch.arange(n, device=dev), count)
        at = ptr[lib][entry] + torch.arange(len(entry), device=dev) - (torch.cumsum(count, 0) - count)[entry]
        z = sized[entry]
        at = torch.where(z, at, torch.zeros_like(at))
        c = torch.where(z, cand[at], torch.zeros_like(at))
        weight = torch.where(z, var[entry] * J + c, torch.full_like(at, self.start.numel()))        # (a fixed cell: weight 1)
        table = torch.where(z, row[at], lib[entry] + len(self.tables.delay[0])) * 4 + s.to_rf[keep].long()[entry]
        table = torch.cat([table, table + 2])                                                       # delay, slew
        has = self.bank.n[table, 0] > 0
        key = (torch.cat([entry, entry + n]) * J + torch.cat([c, c]))[has]
        S.table, S.entry = table[has], Rows(torch.cat([entry, entry])[has])
        u, S.pair = torch.unique(key, return_inverse=True)
        S.weight = Rows(torch.zeros_like(u).scatter_(0, S.pair, torch.cat([weight, weight])[has]))
        S.of = Rows(torch.div(u, J, rounding_mode='floor'))
        S.out, S.group = torch.unique(S.to_row, return_inverse=True)
        S.sum = Rows(S.group)
        # the loads: each sink row with its driver row
        k = keep[s.load_entry]
        rf = s.to_rf[s.load_entry[k]]
        pairs = torch.unique(torch.stack([s.sink[k] * 2 + rf, s.to_pin[s.load_entry[k]] * 2 + rf]), dim=1)
        S.sink, S.driver = pairs[0], Rows(pairs[1])
        S.d_arrival = torch.nan_to_num(self.A0[S.sink] - self.A0[pairs[1]], nan=0.0, posinf=0.0, neginf=0.0)
        S.arrives = torch.isfinite(self.A0[S.sink])
        S.d_slew = self.S0[S.sink] - self.S0[pairs[1]]
        # the timed point
        a_in, s_in = self._inputs(S, self.A0, self.S0)
        S.search = (s.searched & ~s.latch)[keep][:, None] & (a_in > NEG / 2)
        S.delay0 = s.delay_max[keep].float()
        S.model0 = torch.zeros(2 * n, device=dev)
        S.model0 = self._arcs(S, s_in, self.C0[S.to_row], self._flat(self.start))[0]
        S.x0 = torch.where(S.search, a_in + S.delay0[:, None], torch.full_like(a_in, NEG))
        S.live = seg_max(S.x0, S.group, len(S.out)) > NEG / 2
        S.slew0 = seg_max(S.model0[n:], S.group, len(S.out))
        S.base = {}                                                          # tau -> the soft maximum at the timed point
        return S

    @staticmethod
    def _flat(W):
        return torch.cat([W.reshape(-1), W.new_ones(1)])

    @staticmethod
    def _inputs(S, A, slew):
        return (S.a_in, S.s_in) if S.launch else (A[S.from_row.index], slew[S.from_row.index])

    def _arcs(self, S, s_in, load, w):
        """Per entry its table delay at weights w less the timed point's, then its output slew (2n,); and what backward()
        needs: the pairs' worst values, the items' derivatives."""
        e = S.entry.index
        v, dx, dy = self.bank(S.table, s_in[e], load[e])
        worst = seg_max(v, S.pair, len(S.of.index))
        w = w[S.weight.index]
        m = S.of.add(torch.zeros(2 * S.n, device=self.dev), w * worst)
        m[:S.n] -= S.model0[:S.n]
        tie = seg_ties(v, worst, S.pair) * w[S.pair]
        return m, (worst, tie * dx, tie * dy)

    def _latest(self, S, x, tau):
        """(the maximum of the entries x per output row, each entry's share in its gradient)."""
        top = seg_max(x, S.group, len(S.out))
        if tau <= 0:
            return top, torch.where(x > NEG / 2, seg_ties(x, top, S.group), torch.zeros_like(x))
        z = torch.where(x > NEG / 2, torch.exp((x - top[S.group]) / tau), torch.zeros_like(x))
        s = S.sum.add(torch.zeros_like(top), z).clamp(min=1e-30)
        return top + tau * torch.log(s), z / s[S.group]

    # -- the passes -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, W, tau=0.0):
        """(arrival (2P, tags), slew (2P,), change of the load (P,)) at weights W (V, J): rows are pin * 2 + transition, ps
        and fF, as res.arrivals(per_tag=True). tau (ps): the temperature of the soft maximum, 0: the maximum itself."""
        A, slew, w = self.A0.clone(), self.S0.clone(), self._flat(W)
        load = self.pin_driver.add(torch.zeros(self.P, device=self.dev), (self.dcap * W[self.pin_var.index]).sum(1))
        tape = []
        for S in self.stages:
            a_in, s_in = self._inputs(S, A, slew)
            m, d_arcs = self._arcs(S, s_in, self.C0[S.to_row] + load[S.to_pin.index], w)
            x = torch.where(S.search, a_in + (S.delay0 + m[:S.n])[:, None], torch.full_like(a_in, NEG))
            top, share = self._latest(S, x, tau)
            if tau not in S.base:
                S.base[tau] = self._latest(S, S.x0, tau)[0]
            A[S.out] = torch.where(S.live, self.A0[S.out] + (top - S.base[tau]), self.A0[S.out])
            worst = seg_max(m[S.n:], S.group, len(S.out))
            slew[S.out] = self.S0[S.out] + (worst - S.slew0)
            tape.append((d_arcs, share * S.live[S.group], seg_ties(m[S.n:], worst, S.group)))
            A[S.sink] = torch.where(S.arrives, A[S.driver.index] + S.d_arrival, self.A0[S.sink])
            slew[S.sink] = slew[S.driver.index] + S.d_slew
        self._tape = tape
        return A, slew, load

    @torch.no_grad()
    def backward(self, g_arrival, g_slew, g_load):
        """The gradient (V, J) with respect to the weights of the last forward(), of a function whose gradients with respect
        to its three results are given."""
        gA, gS, gC = g_arrival.clone(), g_slew.clone(), g_load.clone()
        gw = torch.zeros(self.start.numel() + 1, device=self.dev)
        for S, (d_arcs, share, slew_share) in zip(reversed(self.stages), reversed(self._tape)):
            a, s = gA[S.sink] * S.arrives, gS[S.sink]
            gA.index_fill_(0, S.sink, 0.0); gS.index_fill_(0, S.sink, 0.0)    # (the stage wrote these rows anew)
            S.driver.add(gA, a); S.driver.add(gS, s)
            a, s = gA[S.out][S.group] * share, gS[S.out][S.group] * slew_share
            gA.index_fill_(0, S.out, 0.0); gS.index_fill_(0, S.out, 0.0)
            worst, dx, dy = d_arcs
            g = torch.cat([a.sum(1), s])[S.of.index]                          # per pair
            S.weight.add(gw, g * worst)
            g = g[S.pair]
            by_entry = lambda v: S.entry.add(torch.zeros(S.n, device=self.dev), v)  # noqa: E731
            S.to_pin.add(gC, by_entry(g * dy))
            if not S.launch:
                S.from_row.add(gA, a)
                S.from_row.add(gS, by_entry(g * dx))
        out = gw[:-1].view_as(self.start).clone()
        return self.pin_var.add(out, self.dcap * gC[self.pin_driver.index][:, None])

    def value_and_grad(self, W, f, tau=0.0):
        """(the value, its gradient (V, J)) at weights W of f(W, arrival, slew, load), a scalar function of the weights and
        forward()'s results that autograd can differentiate."""
        x = [v.detach().requires_grad_(True) for v in (W, *self.forward(W, tau))]
        with torch.enable_grad():
            v = f(*x)
            g = torch.autograd.grad(v, x, allow_unused=True)
        g = [torch.zeros_like(a) if b is None else b for a, b in zip(x, g)]
        return v.detach(), g[0] + self.backward(*g[1:])

    # -- the endpoints --------------------------------------------------------------------------------------------------
    def _endpoints(self):
        """The rows of the setup checks, as res.endpoint_required() has them; the register checks come first."""
        T, ep = self.T, self.res.endpoint_required()
        setup = self.res.setup.float()
        on = torch.isfinite(setup[ep.pin])
        K = len(T.k_lib)
        i = torch.nonzero(on[:2 * K]).flatten()                                  # register checks: k, rising data, then falling
        new = torch.cumsum(on, 0) - 1
        self.required = ep.required.float()[on]
        self.ep_row = Rows((ep.pin * 2 + ep.rf)[on])
        self.ep_pin, self.ep_of = torch.unique(ep.pin[on], return_inverse=True)
        self.slack0 = setup[self.ep_pin]
        self.capture = self.setup = None
        if len(i):
            k, rf = i % K, torch.div(i, K, rounding_mode='floor')
            prop = T.k_prop.expand(K)[k]
            if self.clock and bool(prop.any()):                             # the required time follows the capture clock
                self.capture = new[i[prop]], Rows(((T.k_fr[k] * 2 + T.k_crf[k]) * self.A0.shape[1] + T.k_ctag[k])[prop])
            t = torch.nonzero(T.t_n[T.k_lib[k], rf, 0] > 0).flatten()       # and the setup time the data slew
            at = T.k_lib[k[t]], rf[t]
            self.setup = new[i[t]], Rows(self.ep_row.index[new[i[t]]]), T._cap_slew(T.smin).expand(K)[k[t]].float()
            self.setup_table = [v[at] for v in (T.t_ix1, T.t_ix2, T.t_val, T.t_n)]
            self.setup0 = nldm(*self.setup_table, self.S0[self.setup[1].index], self.setup[2]).float()
        self.raw0 = self._raw_slack(self.A0, self.S0)

    def _raw_slack(self, A, slew):
        req = self.required
        if self.setup is not None:
            at, data, clock_slew = self.setup
            change = nldm(*self.setup_table, data.take(slew), clock_slew).float() - self.setup0
            req = req.index_add(0, at, -change[:, None].expand(-1, req.shape[1]))
        if self.capture is not None:
            at, clock = self.capture
            change = clock.take(A.reshape(-1)) - self.A0.reshape(-1)[clock.index]
            change = torch.where(torch.isfinite(change), change, torch.zeros_like(change))
            req = req.index_add(0, at, change[:, None].expand(-1, req.shape[1]))
        v = req - self.ep_row.take(A)
        v = torch.where(torch.isfinite(v), v, torch.full_like(v, 1e9)).amin(1)
        return torch.full((len(self.ep_pin),), 1e9, device=self.dev).scatter_reduce(0, self.ep_of, v, 'amin')

    def slack(self, arrival, slew):
        """The setup slack (ps) of the endpoints ep_pin (pin numbers) at forward()'s arrivals and slews."""
        return self.slack0 + (self._raw_slack(arrival, slew) - self.raw0)

    def tns(self, arrival, slew, tau=0.0):
        """TNS (ps, <= 0) at forward()'s arrivals and slews; tau > 0: each violation max(0, -s) as tau log(1 + exp(-s / tau))."""
        s = self.slack(arrival, slew)
        return s.clamp(max=0).sum() if tau <= 0 else -tau * torch.nn.functional.softplus(-s / tau).sum()
