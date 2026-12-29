"""Relocation of critical cells: a cell on a violating path moves to a free spot of the rows, near where its critical pins
pull it or near where it stands. No other cell moves, and none changes.

The cells are taken one by one, the least slack first. Every free spot around three points (the mean of its nets' other pins,
weighted by how negative the nets' slacks are; half the way there; its place) is timed. For the ranking the pessimism of
common clock paths stays in, since taking it out is a large part of a timing run; the best few spots are then measured in
full. A move stays only when the objective rises and slew plus capacitance violations do not increase.

  stats = relocate_critical(d)          # the moves are in d.pos and d.orient already"""
import time

import numpy as np

from .rowspace import RowSpace
from .sizing import add_power, improvement, measure

FLIP = {0: 5, 5: 0, 1: 4, 4: 1}         # N <-> FS, S <-> FN: the same cell in a row of the other orientation
WIDE = 64                               # pins of a net beyond which it does not pull


class _Cells:
    """The placement as the moves change it, and what is measured of it."""

    def __init__(self, d, origin, max_rows):
        self.d, self.space, self.max_rows = d, RowSpace(d), max_rows
        host = lambda t: t.detach().double().cpu().numpy()  # noqa: E731
        self.pos, self.width = host(d.pos), host(d.size)[:, 0]
        self.p_cell, self.p_net, self.n_ptr = (t.cpu().numpy() for t in (d.p_cell, d.p_net, d.n_ptr))
        self.by_cell = np.argsort(self.p_cell, kind='stable')
        self.c_ptr = np.searchsorted(self.p_cell[self.by_cell], np.arange(len(self.pos) + 1))
        self.row_orient, self.orient = d.row_orient.cpu().numpy(), d.orient.cpu().numpy().copy()
        self.unit = np.array([self.space.site_w, self.space.rh])
        self.origin = self.pos.copy() if origin is None else host(origin)
        movable = d.movable.cpu().numpy()
        self.count = max(1, int(movable.sum()))
        self.away = (np.abs(self.pos - self.origin) / self.unit).sum(1) * movable

    def place(self, c, x, y, orient):
        d = self.d
        self.pos[c] = x, y
        d.pos.data[c, 0], d.pos.data[c, 1] = x, y
        self.away[c] = (np.abs(self.pos[c] - self.origin[c]) / self.unit).sum()
        if orient != self.orient[c]:
            self.orient[c] = orient
            d.orient[c] = int(orient)
            d.update_orient()

    def rough(self, m):
        """The metrics m with the TNS (clock pessimism left in), wire length and displacement of the placement now."""
        res = self.d.timing(crpr=False)
        return dict(m, tns=res.tns, wns=res.wns, hpwl=float(self.d.hpwl(weighted=False)), displacement=self.displacement())

    def displacement(self):
        return float(self.away.sum()) / self.count

    def spots(self, c, slack):
        """The free spots to try for cell c, taken out of its row: [(x, y, orient, row)]. slack: per net."""
        pp = self.d.pin_pos().detach().double().cpu().numpy()
        at, pull, r0 = self.pos[c].copy(), [], int(self.space.row_of[c])
        for e in np.unique(self.p_net[self.by_cell[self.c_ptr[c]:self.c_ptr[c + 1]]]):
            q = np.arange(self.n_ptr[e], self.n_ptr[e + 1])
            other = q[self.p_cell[q] != c]
            if len(q) <= WIDE and len(other) and np.isfinite(slack[e]):
                pull.append((1.0 + max(0.0, -slack[e]), pp[other].mean(0)))
        if not pull:
            return []
        w = np.array([t[0] for t in pull])
        to = (w[:, None] * np.array([t[1] for t in pull])).sum(0) / w.sum() - self.d.size[c].double().cpu().numpy() / 2
        self.space.release(c)
        out = {}
        for x, y in (to, (to + at) / 2, at):
            for sx, sy, r in self.space.spots(x, y, self.width[c], self.max_rows, 1):
                o = int(self.orient[c])
                if self.row_orient[r] != self.row_orient[r0]:
                    o = FLIP.get(o, -1)
                if o >= 0 and (r != r0 or abs(sx - at[0]) > 1e-6):
                    out[(round(sx, 4), r)] = (sx, sy, o, r)
        self.space.occupy(r0, at[0], self.width[c], c)
        return list(out.values())


def relocate_critical(d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, displacement_weight=0.0,
                      origin=None, frozen=None, max_cells=200, rounds=2, max_rows=2, verify=2, base=None, time_limit=None,
                      log=None):
    """Move critical cells to better free spots (module doc), in place. Returns {'base', 'start', 'final': metrics (measure,
    and 'displacement'), 'gain', 'seconds', 'trials': spots timed, 'moved': [instance names]}.

    tns_weight, power_weight, hpwl_weight, objective, base: as GreedySizer and its run(). displacement_weight: what a
    displacement of 1 costs, the mean over the movable cells of |dx| in sites + |dy| in rows from `origin` (cells x 2, um;
    default: where they are now); 0, the default: moving is free. frozen: bool mask of cells that stay; so do fixed
    cells, macros, cells taller than a row and the cells of the clock network, registers included. Hold slack is not
    looked at.
    max_cells: the cells tried per round, new ones every round; rounds end early when none moves. max_rows: how far around
    the three points spots are looked for, one a row (two gave no more on iccad2025/aes and des3, in twice the time);
    verify: the spots measured in full, per cell. The others were not tuned.
    time_limit (s): no new cell after it.

    Deterministic on the CPU unless time_limit ends it. Time: about eight timings a cell, whatever is gained, so max_cells x
    rounds x 8 timings of the design, roughly."""
    d.require('sta')
    t0, log = time.time(), log or (lambda *a: None)
    score = objective or (lambda m, b: improvement(m, b, tns_weight, power_weight, hpwl_weight)
                          - displacement_weight * (m['displacement'] - b['displacement']))
    P = _Cells(d, origin, max_rows)
    res, _, cur = measure(d)
    cur['displacement'] = P.displacement()
    start, base = cur, dict({'displacement': 0.0}, **(base or cur))
    value, trials, moved, tried = score(cur, base), 0, {}, set()
    free = d.movable.cpu().numpy() & (P.space.row_of >= 0)
    free[P.p_cell[(res.graph().clock_of >= 0).cpu().numpy()]] = False
    if frozen is not None:
        free &= ~np.asarray(frozen, bool)
    late = lambda: time_limit and time.time() - t0 > time_limit  # noqa: E731
    for rnd in range(rounds):
        pin = d.timing().pin_slack().double().cpu().numpy()
        cell_slack, net_slack = np.full(len(P.pos), np.inf), np.full(len(P.n_ptr) - 1, np.inf)
        np.minimum.at(cell_slack, P.p_cell, pin)
        np.minimum.at(net_slack, P.p_net, pin)
        cells = np.nonzero(free & (cell_slack < 0))[0]
        cells = [c for c in cells[np.argsort(cell_slack[cells], kind='stable')].tolist() if c not in tried][:max_cells]
        kept, rough0 = 0, None
        for c in cells:
            if late():
                break
            tried.add(c)
            old = (*P.pos[c].tolist(), int(P.orient[c]), int(P.space.row_of[c]))
            spots = P.spots(c, net_slack)
            if spots and rough0 is None:
                rough0 = score(P.rough(cur), base)
            ranked = []
            for k, spot in enumerate(spots):
                P.place(c, *spot[:3])
                v = score(P.rough(cur), base)
                if v > rough0 + 1e-7:
                    ranked.append((-v, k))
            best, top = old, value + 1e-7
            for _, k in sorted(ranked)[:verify]:
                P.place(c, *spots[k][:3])
                res, _, m = measure(d, power=False)
                if m['drv'] <= cur['drv']:
                    add_power(res, m)
                    m['displacement'] = P.displacement()
                    v = score(m, base)
                    if v > top:
                        best, top, new = spots[k], v, m
            trials += len(spots)
            P.place(c, *best[:3])
            if best is not old:
                P.space.release(c)
                P.space.occupy(best[3], best[0], P.width[c], c)
                cur, value, rough0 = new, top, None
                moved[c] = True
                kept += 1
        log('relocation round %d: %d of %d cells moved  gain %+.4f  TNS %.1f  %.1f s' % (
            rnd, kept, len(cells), value, cur['tns'], time.time() - t0))
        if not kept:
            break
    names = d.names['cells']
    return {'base': base, 'start': start, 'final': cur, 'gain': value, 'seconds': time.time() - t0, 'trials': trials,
            'moved': [names[c] for c in sorted(moved)]}
