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
from ...kernels import add_at
from .sizing import WIDE, Sizer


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
        share = share / add_at(torch.zeros(P, device=dev), to, share)[to].clamp(min=1e-30)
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
            add_at(lam, n_from[e], lam[n_to[e]])
        e = cells[lv]
        if len(e):
            cell_arc[e] = v = (lam[to[e]] if split else lam[to[e]].clamp(max=total)) * share[e]
            add_at(lam, frm[e], v)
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
    Deterministic, unless time_limit ends the run: two runs on the same machine give the same changes, bit for bit."""

    def __init__(self, d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False,
                 frozen=None, tau=3.0, sigma=1.5, margin=3.0, tau_up=3.0, margin_up=5.0, trust=0.25, trust_abs=5.0,
                 log=None):
        super().__init__(d, tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log)
        self.split = dict(tau=tau, sigma=sigma, margin=margin)
        self.split_up = dict(tau=tau_up, sigma=sigma, margin=margin + margin_up, split=False)
        self.trust, self.trust_abs = trust, trust_abs
        mp = d.raw['p_mpin']
        self.inputs = np.nonzero((self.p_dir == D_IN) & (mp >= 0))[0]
        self.outputs = np.nonzero((self.p_dir == D_OUT) & (mp >= 0))[0]

    # -- the local problem ------------------------------------------------------------------------------------------------
    def _rate(self, res, pw):
        """The gain (weighted ps of TNS; positive: better) of every candidate of every cell, (N, J); -inf where a cell may
        not take it."""
        lib = self.lib
        lib.refresh()
        N, J, dev = self.N, lib.J, self.d.device
        P = len(self.p_cell)
        g = res.graph()
        delay = cell_arc_delays(res, g)
        lam = tns_multipliers(res, graph=g, delay=delay, **self.split)
        up = tns_multipliers(res, graph=g, delay=delay, **self.split_up)
        zeros = lambda *n: torch.zeros(n, device=dev)  # noqa: E731
        arr = res.arrivals()
        slew = arr.slew_max.amax(1).float(); slew = torch.where(torch.isfinite(slew), slew, torch.zeros_like(slew))
        load = arr.load.amax(1).float()
        master = lib.tensor(self.d.raw['c_master'], torch.long)
        sized = (master >= 0) & lib.valid[master.clamp(min=0), 0]                # (cells with library data)
        pc = lib.tensor(self.p_cell)

        def worse_better(change, worse, better):
            return torch.where(change > 0, change * worse, change * better)
        # the cells' own arcs: every candidate's delay and slew, and how the present master's follow slew and load
        frm, to = torch.cat([g.c_from, g.l_from]), torch.cat([g.c_to, g.l_to])
        kind = torch.cat([g.c_lib, g.l_lib]).long()
        la, lu = torch.cat([lam.cell_arc, lam.launch_arc]), torch.cat([up.cell_arc, up.launch_arc])
        rows = lib.arc_rows(res)
        ok = sized[pc[to]] & (rows[0][kind + 1] > rows[0][kind])
        frm, to, kind, la, lu = frm[ok], to[ok], kind[ok], la[ok], lu[ok]
        cell, x, y = pc[to], slew[frm], load[to]
        look = lambda x, y, slots, own: lib.lookup(rows, lib.delay, kind, x, y, slots, own)  # noqa: E731
        D, S = look(x, y, (0, 1), False), look(x, y, (2, 3), False)
        d_slew = torch.nan_to_num(look(x + 1.0, y, (0, 1), True) - D[:, 0]).clamp(min=0)          # per ps
        d_load = torch.nan_to_num(look(x, y + 1.0, (0, 1), True) - D[:, 0]).clamp(min=0)          # per fF
        s_load = torch.nan_to_num(look(x, y + 1.0, (2, 3), True) - S[:, 0]).clamp(min=0)
        dD, dS = D - D[:, :1], S - S[:, :1]
        far = torch.nan_to_num(dS > torch.clamp(self.trust * S[:, :1], min=self.trust_abs))
        bad = zeros(N, J).bool()
        bad.index_put_((cell,), torch.isnan(dD) | far, accumulate=True)
        cost = add_at(zeros(N, J), cell, worse_better(torch.nan_to_num(dD), lu[:, None], la[:, None]))
        # what a ps of slew at a driver costs its sinks' arcs, and a candidate's change of the output slew
        slew_cost = [add_at(zeros(P), g.n_from, add_at(zeros(P), frm, m * d_slew)[g.n_to]) for m in (lu, la)]
        outs = torch.unique(to)
        worst = torch.full((P, J), -1e30, device=dev).index_reduce_(0, to, torch.nan_to_num(S, nan=-1e30), 'amax')[outs]
        dS = torch.where(worst > -1e29, worst - worst[:, :1], torch.zeros_like(worst))
        add_at(cost, pc[outs], worse_better(dS, slew_cost[0][outs, None], slew_cost[1][outs, None]))
        # what a fF on a driver costs, and a candidate's change of the input capacitances
        s_load = zeros(P).index_reduce_(0, to, s_load, 'amax')
        load_cost = [add_at(zeros(P), to, m * d_load) + c * s_load for m, c in zip((lu, la), slew_cost)]
        inp = lib.tensor(self.inputs)
        inp = inp[sized[pc[inp]]]
        ic = pc[inp]
        dcap = lib.pin_caps(inp)
        bad.index_put_((ic,), torch.isnan(dcap), accumulate=True)
        dcap = torch.nan_to_num(dcap)
        drv = g.net_driver[lib.tensor(self.p_net)[inp]]
        at_driver = lambda v: torch.where(drv >= 0, v[drv.clamp(min=0)], torch.zeros_like(slew[inp]))  # noqa: E731
        add_at(cost, ic, worse_better(dcap, at_driver(load_cost[0])[:, None], at_driver(load_cost[1])[:, None]))
        # power (W): internal by the ratio of the table energies, leakage, the fanin nets' switching, the fanout's internal
        cells = torch.nonzero(sized).flatten()
        x = zeros(N).index_reduce_(0, ic, slew[inp], 'amax'); y = zeros(N).index_reduce_(0, pc[outs], load[outs], 'amax')
        energy = lambda x, own: lib.energies(master[cells], x[cells], y[cells], own)  # noqa: E731
        E = energy(x, False)
        E0 = E[:, 0].clamp(min=1e-30)
        internal = torch.where(E[:, 0] > 0, pw.internal[cells].float(), torch.zeros_like(E0))
        power = zeros(N, J)
        power[cells] = internal[:, None] * (E / E0[:, None] - 1) + (lib.leak[master[cells]] - lib.leak[master[cells], :1])
        outp = lib.tensor(self.outputs)
        driven = add_at(zeros(N), pc[outp], load[outp])
        per_ff = torch.where(driven > 0, pw.switching[:N].float() / driven.clamp(min=1e-30), torch.zeros_like(driven))
        add_at(power, ic, dcap * at_driver(per_ff[pc])[:, None])
        d_x = zeros(N)
        d_x[cells] = internal * (energy(x + 1.0, True) / E0 - 1)
        first = (slew[inp] >= x[ic] - 1e-6).float()                    # the cell's input pins with its worst slew share it
        n_first = add_at(zeros(N), ic, first)
        pin = zeros(P); pin[inp] = d_x[ic] * first / n_first[ic].clamp(min=1)
        fanout = add_at(zeros(P), g.n_from, pin[g.n_to])
        add_at(power, pc[outs], dS * fanout[outs, None])
        tns0 = abs(self.base['tns']) or 1.0
        gain = -(self.tns_weight * cost + self.power_weight * tns0 / self.base['power'] * power)
        may = lib.valid[master.clamp(min=0)] & sized[:, None] & ~bad & ~lib.tensor(self.fixed)[:, None]
        may[:, 0] = False
        return torch.where(may, gain, torch.full_like(gain, -float('inf'))).cpu().numpy()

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
                w = self.lib.width[master[c], j]
                if self.space.fits(c, w):
                    out.append((c, self.lib.cands[master[c]][j][0], w))
                    blocked[self.near[self.near_ptr[c]:self.near_ptr[c + 1]]] = True
                    break
        return out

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
