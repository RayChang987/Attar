"""Lagrangian-relaxation gate sizing (after Chen, Chu and Wong 1999, Livramento et al. 2014 and Flach et al. 2014): every
cell rates all masters of its equivalence class at once by its local Lagrangian cost, many cells move together, and the
multipliers come from the timer again after every step. Cells stay where they are (as sizing.GreedySizer).

Multipliers (tns_multipliers). TNS is the sum of min(0, slack) over the endpoints, so the constraint "arrival <= required"
has a multiplier of 1 on a violating endpoint; here a sigmoid of the slack, so that endpoints about to violate count too.
By the optimality conditions a pin's multiplier is the sum of those of the arcs leaving it, and the arcs entering it
split it; the split is a softmax of how late each arc arrives. An arc's multiplier is then what a delay on it costs in TNS.

Cost of master m for a cell, all cells and masters in one batch of table lookups at the present slews and loads:
  its arcs         multiplier x change of the delay
  its output slew  change of the slew x what the slew costs its fanout (multiplier x d delay / d slew of the sinks' arcs)
  its input pins   change of the capacitance x what load costs the fanin driver (through its delay and its slew)
  power            the cell's internal power and leakage, the switching power of its fanin nets, and the fanout's internal
                   power through the slew, in ps of TNS by the weights of the objective
What makes something worse is charged with multipliers of a softer split and a wider margin, which side paths feel too.

  s = LRSizer(d); stats = s.run(); s.changes()       # as GreedySizer"""
import time
from typing import NamedTuple

import numpy as np
import torch

from ...io.distill import D_IN, D_OUT
from ...eval.timing.tables import nldm
from .sizing import Sizer, measure

CHUNK = 1 << 14                     # cells or arcs per batch of table lookups
WIDE = 64                           # pins of a net beyond which its cells do not count as neighbors


class Multipliers(NamedTuple):
    """The TNS cost of a delay (ps per ps): at each pin, on each cell arc (graph() c_*), on each launch arc (l_*)."""
    pin: torch.Tensor
    cell_arc: torch.Tensor
    launch_arc: torch.Tensor


def cell_arc_delays(res, graph):
    """The delay (ps, max analysis, the worst transition) of every cell arc of graph (res.graph()) in the last run."""
    out = torch.zeros(len(graph.c_from), device=graph.c_from.device)
    for s in res.stages().stages:
        if not s.launch:
            out.index_reduce_(0, s.arc, s.delay_max.float(), 'amax')
    return out


def tns_multipliers(res, tau=3.0, sigma=1.5, margin=3.0, split=True, graph=None, delay=None):
    """The Multipliers of a timing result (module doc). An endpoint has sigmoid((margin - slack) / sigma); tau (ps): the
    temperature of the softmax that splits a pin's multiplier over its fanin arcs. split=False: every arc keeps its
    softmax weight relative to the latest one, undivided: what a delay increase of about tau costs, which paths almost
    as late feel as much; no pin then costs more than every endpoint's multiplier once, since undivided shares would
    otherwise grow with the number of paths. graph, delay: res.graph() and cell_arc_delays(), when at hand."""
    g = graph or res.graph()
    delay = cell_arc_delays(res, g) if delay is None else delay
    dev, P = delay.device, len(g.level)
    arrival = res.arrivals().max.amax(1).float()
    lam = torch.zeros(P, device=dev)
    ep = torch.unique(res.endpoint_required().pin)
    s = res.pin_slack().float()[ep]
    lam[ep] = torch.sigmoid((margin - torch.where(torch.isfinite(s), s, torch.full_like(s, 1e9))) / sigma)
    total = float(lam.double().sum())
    # the share of each arc in the pin it enters
    frm, to = g.c_from, g.c_to
    late = arrival[frm] + delay - arrival[to]
    ok = g.c_searched & torch.isfinite(late)
    z = torch.where(ok, late / tau, torch.full_like(late, -1e4))
    top = torch.full((P,), -1e4, device=dev).index_reduce_(0, to, z, 'amax')
    share = torch.where(ok, torch.exp(z - top[to]), torch.zeros_like(z))
    if split:
        share = share / torch.zeros(P, device=dev).index_add_(0, to, share)[to].clamp(min=1e-30)
    # back through the levels, deepest first: over the net arcs into a level's pins, then the cell arcs into them
    keep = ~g.n_loop
    n_from, n_to = g.n_from[keep], g.n_to[keep]
    levels = int(g.level.max()) + 1

    def by_level(pins):
        order = torch.argsort(g.level[pins], stable=True)
        return torch.split(order, torch.bincount(g.level[pins].long(), minlength=levels).tolist())
    nets, cells = by_level(n_to), by_level(to)
    cell_arc = torch.zeros(len(frm), device=dev)
    for lv in range(levels - 1, -1, -1):
        e = nets[lv]
        if len(e):
            lam.index_add_(0, n_from[e], lam[n_to[e]])
        e = cells[lv]
        if len(e):
            cell_arc[e] = v = (lam[to[e]] if split else lam[to[e]].clamp(max=total)) * share[e]
            lam.index_add_(0, frm[e], v)
    if not split:
        lam = lam.clamp(max=total)
    return Multipliers(lam, cell_arc, lam[g.l_to])


class LRSizer(Sizer):
    """See the module doc. tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log: as
    GreedySizer. An iteration takes the moves with the best gains, no two of them on neighboring cells, applies them and
    measures: they stay when the objective rises and slew plus capacitance violations do not increase (first the moves next
    to a new violation are undone); then the batch grows by half, else it halves.

    Tuned defaults, kept for all designs, in ps: tau, sigma, margin as tns_multipliers(); tau_up and margin + margin_up:
    the same for what gets worse; a move may raise the cell's output slew by at most `trust` of it or trust_abs, beyond
    which the first-order costs do not hold. Chosen by the sum of improvement() on ASAP7 designs: tau_up 1.5, 3, 6 gave
    2.76, 2.84, 2.73 on orfs_asap7/aes and ICCAD 2025 aes, des, des3, fpu, mc_top and tv80s. Of the others, half and twice
    the default (margin 0 and 6, margin_up 0 and 10, trust 0.12 and 0.5) changed the sum of the first four, 1.37 at
    tau_up 6, by at most 0.04. trust_abs, iters and patience were not varied.

    It finds little once TNS is met; GreedySizer after it saves more power. docs/api.md compares the two and gives times.

    Needs timing, a cell library and a placement on rows (MissingFacts). Make a new sizer after a netlist edit.
    Deterministic on the CPU, bit for bit, unless time_limit ends the run; on a GPU the costs are float sums in no fixed
    order, so equal moves may change places."""

    def __init__(self, d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False,
                 frozen=None, tau=3.0, sigma=1.5, margin=3.0, tau_up=3.0, margin_up=5.0, trust=0.25, trust_abs=5.0,
                 log=None):
        super().__init__(d, tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log)
        self.split = dict(tau=tau, sigma=sigma, margin=margin)
        self.split_up = dict(tau=tau_up, sigma=sigma, margin=margin + margin_up, split=False)
        self.trust, self.trust_abs = trust, trust_abs
        self._arc_rows = {}                              # (master, from pin, to pin) -> [(candidate, library arc)]
        self.cands = []
        mp = d.raw['p_mpin']
        self.inputs = np.nonzero((self.p_dir == D_IN) & (mp >= 0))[0]
        self.outputs = np.nonzero((self.p_dir == D_OUT) & (mp >= 0))[0]

    # -- tables per master of the design: candidate 0 is the master itself -----------------------------------------------------
    def _T(self, v, dtype=None):
        return torch.as_tensor(np.asarray(v), dtype=dtype, device=self.d.device)

    def _flat(self, rows):
        """[(candidate, table row)] per group as tensors: (start of each group, candidates, table rows)."""
        return (self._T(np.cumsum([0] + [len(r) for r in rows])), self._T([j for r in rows for j, _ in r], torch.long),
                self._T([i for r in rows for _, i in r], torch.long))

    def _masters(self):
        """The candidates of every master the design has (again after a resize brought a new one)."""
        names, lib = self.d.names['masters'], self.lib
        if len(self.cands) == len(names):
            return
        self.cands = [lib.candidates(m) for m in names]
        self.J = max(len(c) for c in self.cands)
        self.width = np.full((len(names), self.J), np.inf)
        leak = np.zeros((len(names), self.J))
        for m, cand in enumerate(self.cands):
            for j, (_x, c, w) in enumerate(cand):
                self.width[m, j] = w
                leak[m, j] = float(lib.A['lc_leak'][c]) * 1e-9                                 # nW -> W
        self.leak = self._T(leak, torch.float32)
        self.valid = self._T(np.isfinite(self.width))
        self.power_rows = self._flat([[(j, i) for j, (_x, c, _w) in enumerate(cand) for i in lib.power_of.get(c, ())]
                                      for cand in self.cands])

    def _arcs(self, res):
        """Per Liberty arc of the timer: the same arc of every candidate of its master."""
        tl, lib, names = res.library(), self.lib, [p for ps in self.d.names['master_pins'] for p in ps]
        rows = []
        for key in zip(tl.master.tolist(), tl.from_pin.tolist(), tl.to_pin.tolist()):
            if key not in self._arc_rows:
                f, t = names[key[1]], names[key[2]]
                self._arc_rows[key] = [(j, i) for j, (_x, c, _w) in enumerate(self.cands[key[0]])
                                       for i in lib.arcs.get((c, f, t)) or lib.arcs_to.get((c, t), ())] if min(key) >= 0 else []
            rows.append(self._arc_rows[key])
        return self._flat(rows)

    def _lookup(self, rows, tables, group, x, y, slots, own=False, total=False):
        """The tables of each group's candidates at input slew x and load y (n,): (n, J), the worst over the rows and the
        slots, nan without a table; total: the sum over the rows of the mean of the slots. own: candidate 0 only, (n,)."""
        ptr, cand, row = rows
        ix1, ix2, val, size = tables
        J = 1 if own else self.J
        none = 0.0 if total else -1e30
        out = torch.full((len(group) * J,), none, device=x.device)
        for a in range(0, len(group), CHUNK):
            g = group[a:a + CHUNK]
            n = ptr[g + 1] - ptr[g]
            at = torch.repeat_interleave(torch.arange(len(g), device=x.device), n)
            e = (ptr[g] - torch.cumsum(n, 0) + n)[at] + torch.arange(len(at), device=x.device)
            if own:
                first = cand[e] == 0
                at, e = at[first], e[first]
            i, xs, ys = row[e], x[a:a + CHUNK][at], y[a:a + CHUNK][at]
            v = [torch.where(size[i, s, 0] > 0, nldm(ix1[i, s], ix2[i, s], val[i, s], size[i, s], xs, ys).float(),
                             torch.full_like(xs, none)) for s in slots]
            to = (a + at) * J + cand[e]
            if total:
                out.index_add_(0, to, (v[0] + v[1]) / 2)
            else:
                out.index_reduce_(0, to, torch.maximum(*v), 'amax')
        if not total:
            out = torch.where(out > -1e29, out, torch.full_like(out, float('nan')))
        return out if own else out.view(-1, J)

    # -- the local problem ------------------------------------------------------------------------------------------------
    def _rate(self, res, pw):
        """The gain (weighted ps of TNS; positive: better) of every candidate of every cell, (N, J); -inf where a cell may
        not take it."""
        self._masters()
        N, J, dev = self.N, self.J, self.d.device
        P = len(self.p_cell)
        g = res.graph()
        delay = cell_arc_delays(res, g)
        lam = tns_multipliers(res, graph=g, delay=delay, **self.split)
        up = tns_multipliers(res, graph=g, delay=delay, **self.split_up)
        zeros = lambda *n: torch.zeros(n, device=dev)  # noqa: E731
        arr = res.arrivals()
        slew = arr.slew_max.amax(1).float(); slew = torch.where(torch.isfinite(slew), slew, torch.zeros_like(slew))
        load = arr.load.amax(1).float()
        master = self._T(self.d.raw['c_master'], torch.long)
        sized = (master >= 0) & self.valid[master.clamp(min=0), 0]                # (cells with library data)
        pc = self._T(self.p_cell)

        def worse_better(change, worse, better):
            return torch.where(change > 0, change * worse, change * better)
        # the cells' own arcs: every candidate's delay and slew, and how the present master's follow slew and load
        frm, to = torch.cat([g.c_from, g.l_from]), torch.cat([g.c_to, g.l_to])
        kind = torch.cat([g.c_lib, g.l_lib]).long()
        la, lu = torch.cat([lam.cell_arc, lam.launch_arc]), torch.cat([up.cell_arc, up.launch_arc])
        rows = self._arcs(res)
        ok = sized[pc[to]] & (rows[0][kind + 1] > rows[0][kind])
        frm, to, kind, la, lu = frm[ok], to[ok], kind[ok], la[ok], lu[ok]
        cell, x, y = pc[to], slew[frm], load[to]
        look = lambda x, y, slots, own: self._lookup(rows, self.lib.delay, kind, x, y, slots, own)  # noqa: E731
        D, S = look(x, y, (0, 1), False), look(x, y, (2, 3), False)
        d_slew = torch.nan_to_num(look(x + 1.0, y, (0, 1), True) - D[:, 0]).clamp(min=0)          # per ps
        d_load = torch.nan_to_num(look(x, y + 1.0, (0, 1), True) - D[:, 0]).clamp(min=0)          # per fF
        s_load = torch.nan_to_num(look(x, y + 1.0, (2, 3), True) - S[:, 0]).clamp(min=0)
        dD, dS = D - D[:, :1], S - S[:, :1]
        far = torch.nan_to_num(dS > torch.clamp(self.trust * S[:, :1], min=self.trust_abs))
        bad = zeros(N, J).bool()
        bad.index_put_((cell,), torch.isnan(dD) | far, accumulate=True)
        cost = zeros(N, J).index_add_(0, cell, worse_better(torch.nan_to_num(dD), lu[:, None], la[:, None]))
        # what a ps of slew at a driver costs its sinks' arcs, and a candidate's change of the output slew
        slew_cost = [zeros(P).index_add_(0, g.n_from, zeros(P).index_add_(0, frm, m * d_slew)[g.n_to]) for m in (lu, la)]
        outs = torch.unique(to)
        worst = torch.full((P, J), -1e30, device=dev).index_reduce_(0, to, torch.nan_to_num(S, nan=-1e30), 'amax')[outs]
        dS = torch.where(worst > -1e29, worst - worst[:, :1], torch.zeros_like(worst))
        cost.index_add_(0, pc[outs], worse_better(dS, slew_cost[0][outs, None], slew_cost[1][outs, None]))
        # what a fF on a driver costs, and a candidate's change of the input capacitances
        s_load = zeros(P).index_reduce_(0, to, s_load, 'amax')
        load_cost = [zeros(P).index_add_(0, to, m * d_load) + c * s_load for m, c in zip((lu, la), slew_cost)]
        inp = self._T(self.inputs)[sized[pc[self._T(self.inputs)]]]
        ic = pc[inp]
        dcap = self._pin_caps(inp)
        bad.index_put_((ic,), torch.isnan(dcap), accumulate=True)
        dcap = torch.nan_to_num(dcap)
        drv = g.net_driver[self._T(self.p_net)[inp]]
        at_driver = lambda v: torch.where(drv >= 0, v[drv.clamp(min=0)], torch.zeros_like(slew[inp]))  # noqa: E731
        cost.index_add_(0, ic, worse_better(dcap, at_driver(load_cost[0])[:, None], at_driver(load_cost[1])[:, None]))
        # power (W): internal by the ratio of the table energies, leakage, the fanin nets' switching, the fanout's internal
        cells = torch.nonzero(sized).flatten()
        x = zeros(N).index_reduce_(0, ic, slew[inp], 'amax'); y = zeros(N).index_reduce_(0, pc[outs], load[outs], 'amax')
        energy = lambda x, own: self._lookup(self.power_rows, self.lib.energy, master[cells], x[cells], y[cells],  # noqa: E731
                                             (0, 1), own, total=True)
        E = energy(x, False)
        E0 = E[:, 0].clamp(min=1e-30)
        internal = torch.where(E[:, 0] > 0, pw.internal[cells].float(), torch.zeros_like(E0))
        power = zeros(N, J)
        power[cells] = internal[:, None] * (E / E0[:, None] - 1) + (self.leak[master[cells]] - self.leak[master[cells], :1])
        outp = self._T(self.outputs)
        driven = zeros(N).index_add_(0, pc[outp], load[outp])
        per_ff = torch.where(driven > 0, pw.switching[:N].float() / driven.clamp(min=1e-30), torch.zeros_like(driven))
        power.index_add_(0, ic, dcap * at_driver(per_ff[pc])[:, None])
        d_x = zeros(N)
        d_x[cells] = internal * (energy(x + 1.0, True) / E0 - 1)
        first = (slew[inp] >= x[ic] - 1e-6).float()                    # the cell's input pins with its worst slew share it
        n_first = zeros(N).index_add_(0, ic, first)
        pin = zeros(P); pin[inp] = d_x[ic] * first / n_first[ic].clamp(min=1)
        fanout = zeros(P).index_add_(0, g.n_from, pin[g.n_to])
        power.index_add_(0, pc[outs], dS * fanout[outs, None])
        tns0 = abs(self.base['tns']) or 1.0
        gain = -(self.tns_weight * cost + self.power_weight * tns0 / self.base['power'] * power)
        may = self.valid[master.clamp(min=0)] & sized[:, None] & ~bad & ~self._T(self.fixed)[:, None]
        may[:, 0] = False
        return torch.where(may, gain, torch.full_like(gain, -float('inf'))).cpu().numpy()

    def _pin_caps(self, pins):
        """The change of the capacitance (fF) of input pins with every candidate of their cells, (n, J); nan: no such pin."""
        a, lib = self.d.raw, self.lib
        k = a['p_mpin'][pins.cpu().numpy()].astype(np.int64)
        used, inv = np.unique(k, return_inverse=True)
        table = np.full((len(used), self.J), np.nan)
        for t, q in zip(table, used.tolist()):
            m = int(np.searchsorted(a['m_pin_ptr'], q, side='right')) - 1
            name = self.d.names['master_pins'][m][q - int(a['m_pin_ptr'][m])]
            for j, (_x, c, _w) in enumerate(self.cands[m]):
                if (c, name) in lib.pin:
                    t[j] = lib.cap[lib.pin[(c, name)]]
        table = self._T(table, torch.float32)[self._T(inv)]
        return table - table[:, :1]

    # -- the search -----------------------------------------------------------------------------------------------------
    def _neighbors(self, g):
        """CSR of each cell's neighbors: the cells on its nets' other end, over nets of at most WIDE pins."""
        frm, to, net = g.n_from.cpu().numpy(), g.n_to.cpu().numpy(), g.n_net.cpu().numpy()
        keep = np.bincount(net, minlength=len(self.n_ptr) - 1)[net] <= WIDE
        a, b = self.p_cell[frm[keep]], self.p_cell[to[keep]]
        u, v = np.concatenate([a, b]), np.concatenate([b, a])
        order = np.argsort(u, kind='stable')
        return np.searchsorted(u[order], np.arange(self.N + 1)), v[order]

    def _select(self, gain, n, eps):
        """The best moves, at most n, the largest gain first, none next to one taken: [(cell, master, width)]."""
        best = gain.max(1)
        cells = np.nonzero((best > eps) & ~self.tabu)[0]
        master = self.d.raw['c_master']
        blocked = np.zeros(self.N, bool)
        out = []
        for c in cells[np.argsort(-best[cells], kind='stable')].tolist():
            if len(out) >= n:
                break
            if blocked[c]:
                continue
            for j in np.argsort(-gain[c], kind='stable'):
                if gain[c, j] <= eps:
                    break
                w = self.width[master[c], j]
                if self.space.fits(c, w):
                    out.append((c, self.cands[master[c]][j][0], w))
                    blocked[self.near[self.near_ptr[c]:self.near_ptr[c + 1]]] = True
                    break
        return out

    def _violations(self, res):
        """Mask of the pins that violate a max slew or capacitance."""
        v = res.drv()
        return ((v.slew_slack < 0) | (v.cap_slack < 0)).cpu().numpy()

    def _undo_near(self, res, moves, old):
        """Undo the moves on the cells of the new violations' pins and of their nets; those cells are not moved again.
        -> the moves left and their old masters."""
        near = np.zeros(self.N, bool)
        for p in np.nonzero(self._violations(res) & ~self.violating)[0]:
            near[self.p_cell[p]] = True
            a, b = self.n_ptr[self.p_net[p]], self.n_ptr[self.p_net[p] + 1]
            if b - a <= WIDE:
                near[self.p_cell[a:b]] = True
        undo = [i for i, t in enumerate(moves) if near[t[0]]]
        if undo:
            cells = [moves[i][0] for i in undo]
            self.d.resize(cells, [old[i] for i in undo], check=False)
            self.tabu[cells] = True
        left = [i for i, t in enumerate(moves) if not near[t[0]]]
        return [moves[i] for i in left], [old[i] for i in left]

    def _measure(self):
        res, pw, m = measure(self.d)
        return res, pw, m, self.score(m, self.base)

    def run(self, iters=60, batch=None, time_limit=None, eps=1e-3, patience=6, base=None):
        """At most iters iterations; fewer when no move gains more than eps (weighted ps of TNS) or after `patience`
        refused batches of 8 moves or fewer. batch: the size of the first one (default cells / 20, at least 64).
        time_limit (s), base and the returned dict: as GreedySizer.run."""
        d = self.d
        self.t0 = t0 = time.time()
        res, pw, m = self._start(base)
        value = self.score(m, self.base)
        self.near_ptr, self.near = self._neighbors(res.graph())
        self.tabu = np.zeros(self.N, bool)
        n, idle, gain = batch or max(64, self.N // 20), 0, None
        for _ in range(iters):
            if idle >= patience or (time_limit and time.time() - t0 > time_limit):
                break
            if gain is None:                             # (a refused batch leaves the design, so the gains, as they were)
                self.violating = self._violations(res)
                gain = self._rate(res, pw)
            moves = self._select(gain, n, eps)
            if not moves:
                break
            old = d.resize([t[0] for t in moves], [t[1] for t in moves], check=False)
            res2, pw2, m2, value2 = self._measure()
            if m2['drv'] > m['drv'] and value2 > value + 1e-6:
                moves, old = self._undo_near(res2, moves, old)
                res2, pw2, m2, value2 = self._measure()
            good = value2 > value + 1e-6 and m2['drv'] <= m['drv']
            self._note('lr', len(moves), value2, m2, good)
            if good:
                for c, _master, w in moves:
                    self.space.resize(c, w)
                res, pw, m, value, gain = res2, pw2, m2, value2, None
                n, idle = min(int(n * 1.5) + 1, self.N), 0
            else:
                d.resize([t[0] for t in moves], old, check=False)
                if len(moves) <= 4:
                    self.tabu[[t[0] for t in moves]] = True
                n = max(4, len(moves) // 2)
                idle += len(moves) <= 8
        return self._result()
