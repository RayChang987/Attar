"""Greedy gate sizing, batched, in the manner of OpenROAD's repair_timing: cells take other masters of their equivalence
class (drive strengths and threshold voltages; Design.resize) to cut setup TNS and total power. No cell moves, and a
cell grows only into free sites to its right (rowspace.RowSpace), so the rows stay free of overlaps.

Each pass rates every master of the candidate cells with the Liberty tables at the cell's present input slew and output
load, takes the best move of each cell, applies the n best together, and measures the design (d.timing(), d.drv(),
d.power()). A batch stays only when the measured objective rises and slew plus capacitance violations do not increase; a
refused batch is undone and its halves are tried. n follows what was accepted. A timing batch must raise TNS. Hold slack
is not looked at.

  timing passes  the cells on the worst paths of the violating endpoints: the change of the cell's own delay, of its fanin
                 driver's delay (from the input capacitance) and a share of its output slew's change
  power passes   the cells with slack to spare: internal power (Liberty tables), as long as the estimated delay
                 increase stays below 0.4 of the slack

  s = GreedySizer(d); stats = s.run(); s.changes()       # [(instance, new master)], already applied to d
"""
import time

import numpy as np
import torch

from ...eval.timing.ir import T_COMB, T_FALL_EDGE, T_RISE_EDGE
from ...eval.timing.tables import nldm
from ...io.distill import D_IN, D_OUT
from ...kernels import add_at
from .rowspace import RowSpace

DELAY_TYPES = (T_COMB, T_RISE_EDGE, T_FALL_EDGE)
CHUNK = 1 << 14                     # cells or arcs per batch of table lookups
WIDE = 64                           # pins of a net beyond which its cells do not count as neighbors


def sizing_library(d):
    """The library of the design's chain (d.library()) with Liberty data for most of its masters: the standard cells',
    also where a local library of macros comes first."""
    names = {d.names['masters'][m] for m in set(d.raw['c_master'].tolist()) if m >= 0}
    return max(d.library(), key=lambda L: sum(n in L.cid and L.a['lc_file'][L.cid[n]] >= 0 for n in names))


def measure(d, power=True):
    """(TimingResult, PowerResult or None, metrics) of the design as it stands. metrics: 'tns', 'wns' (setup, ps), 'drv'
    (max slew + max capacitance violations), 'hpwl' (unweighted, um) and, with power, 'power' and 'leakage' (W)."""
    res = d.timing()
    s, v = res.summary(), res.drv().summary()
    m = {'tns': float(s['tns']), 'wns': float(s['wns']), 'hpwl': float(d.hpwl(weighted=False)),
         'drv': int(v['max_slew_violations']) + int(v['max_capacitance_violations'])}
    return res, add_power(res, m) if power else None, m


def add_power(res, m):
    """The PowerResult of the timing just made, its totals added to the metrics m."""
    pw = res._power()
    s = pw.summary()
    m['power'], m['leakage'] = float(s['total']), float(s['leakage'])
    return pw


def improvement(m, base, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0):
    """The sizers' default objective: the weighted sum of the relative improvements of TNS, power and HPWL of metrics m
    (measure) over base; at the default weights 1 % of any of them counts the same. A base TNS of 0 counts as 1 ps, so
    a design that meets timing does not give it away for power."""
    return (tns_weight * (m['tns'] - base['tns']) / (abs(base['tns']) or 1.0)
            + power_weight * (base['power'] - m['power']) / base['power']
            + hpwl_weight * (base['hpwl'] - m['hpwl']) / base['hpwl'])


class LibraryTables:
    """What the sizers read of a cell library: the delay arcs, internal power tables and input capacitances of its cells
    by pin name, and the masters a cell may take. exclude: masters never chosen; dont_use: the library's dont_use cells
    may be."""

    def __init__(self, d, exclude=(), dont_use=False):
        self.L = L = sizing_library(d)
        self.A = A = L.a
        self.skip = set(exclude) | (set() if dont_use else set(L.meta.get('dont_use', [])))
        self.pin = {}                                    # (lib cell, pin name) -> lib pin
        for c, names in enumerate(L.pins):
            for j, pn in enumerate(names):
                self.pin[(c, pn)] = int(A['l_pin_ptr'][c]) + j
        name = {v: k[1] for k, v in self.pin.items()}
        self.arcs, self.arcs_to, self.power_of = {}, {}, {}       # (cell, from, to) / (cell, to) / cell -> table rows
        for i in np.nonzero(np.isin(A['la_type'], DELAY_TYPES))[0].tolist():
            c, f, t = int(A['la_cell'][i]), name.get(int(A['la_from'][i])), name.get(int(A['la_to'][i]))
            self.arcs.setdefault((c, f, t), []).append(i)
            self.arcs_to.setdefault((c, t), []).append(i)
        for i, c in enumerate(A['ip_cell'].tolist()):
            self.power_of.setdefault(int(c), []).append(i)
        self.cap = A['lp_cap'].astype(np.float64).mean(1)
        T = lambda k: torch.as_tensor(np.ascontiguousarray(A[k]), device=d.device)  # noqa: E731
        self.delay = (T('la_ix1'), T('la_ix2'), T('la_val'), T('la_n').long())
        self.energy = (T('ip_ix1'), T('ip_ix2'), T('ip_val'), T('ip_n').long())
        self._class = {}

    def candidates(self, master):
        """[(master, lib cell, width um)] a cell of this master may take, itself first: its equivalence class, in LEF and
        Liberty, of its height; [] for a master the library has no Liberty data for (macros, IO pins)."""
        if master not in self._class:
            L, A = self.L, self.A
            c0 = L.cid.get(master)
            out = []
            if c0 is not None and A['lc_file'][c0] >= 0:
                h = A['lc_size'][c0][1]
                out = [(x, L.cid[x], float(A['lc_size'][L.cid[x]][0])) for x in (L.class_of(master) or [master])
                       if x == master or (x not in self.skip and A['lc_lef'][L.cid[x]] and A['lc_size'][L.cid[x]][1] == h)]
                out.sort(key=lambda t: t[0] != master)
            self._class[master] = out
        return self._class[master]


class MasterTables(LibraryTables):
    """LibraryTables as tensors by master of the design, to rate every master a cell may take at once: candidate j of a
    cell is the j-th of candidates() of its present master, so 0 is the master it has. J: the most candidates of a master.
      cands[m]              candidates() of master m; width (M, J) um, inf where there is none (numpy)
      valid, leak (M, J)    is there a candidate; its leakage (W)"""

    def __init__(self, d, exclude=(), dont_use=False):
        super().__init__(d, exclude, dont_use)
        self.d, self.cands, self._arc_rows = d, [], {}        # _arc_rows: (master, from pin, to pin) -> [(candidate, arc)]

    def tensor(self, v, dtype=None):
        return torch.as_tensor(np.asarray(v), dtype=dtype, device=self.d.device)

    def _flat(self, rows):
        """[(candidate, table row)] per group as tensors: (start of each group, candidates, table rows)."""
        return (self.tensor(np.cumsum([0] + [len(r) for r in rows])), self.tensor([j for r in rows for j, _ in r], torch.long),
                self.tensor([i for r in rows for _, i in r], torch.long))

    def refresh(self):
        """The candidates of every master the design has (again after a resize brought a new one)."""
        names = self.d.names['masters']
        if len(self.cands) == len(names):
            return
        self.cands = [self.candidates(m) for m in names]
        self.J = max(len(c) for c in self.cands)
        self.width = np.full((len(names), self.J), np.inf)
        leak = np.zeros((len(names), self.J))
        for m, cand in enumerate(self.cands):
            for j, (_x, c, w) in enumerate(cand):
                self.width[m, j] = w
                leak[m, j] = float(self.A['lc_leak'][c]) * 1e-9                                 # nW -> W
        self.leak = self.tensor(leak, torch.float32)
        self.valid = self.tensor(np.isfinite(self.width))
        self.power_rows = self._flat([[(j, i) for j, (_x, c, _w) in enumerate(cand) for i in self.power_of.get(c, ())]
                                      for cand in self.cands])

    def arc_rows(self, res):
        """Per Liberty arc of the timer (res.library()): the same arc of every candidate of its master, as _flat."""
        tl, names = res.library(), [p for ps in self.d.names['master_pins'] for p in ps]
        rows = []
        for key in zip(tl.master.tolist(), tl.from_pin.tolist(), tl.to_pin.tolist()):
            if key not in self._arc_rows:
                f, t = names[key[1]], names[key[2]]
                self._arc_rows[key] = [(j, i) for j, (_x, c, _w) in enumerate(self.cands[key[0]])
                                       for i in self.arcs.get((c, f, t)) or self.arcs_to.get((c, t), ())] if min(key) >= 0 else []
            rows.append(self._arc_rows[key])
        return self._flat(rows)

    def lookup(self, rows, tables, group, x, y, slots, own=False, total=False):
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
                add_at(out, to, (v[0] + v[1]) / 2)
            else:
                out.index_reduce_(0, to, torch.maximum(*v), 'amax')
        if not total:
            out = torch.where(out > -1e29, out, torch.full_like(out, float('nan')))
        return out if own else out.view(-1, J)

    def energies(self, master, x, y, own=False):
        """lookup() of the internal energies of the candidates of masters (n,) at input slew x and load y: the sum over the
        cell's internal power tables; a ratio of two such sums scales a cell's measured internal power."""
        return self.lookup(self.power_rows, self.energy, master, x, y, (0, 1), own, total=True)

    def pin_caps(self, pins):
        """The change of the capacitance (fF) of input pins with every candidate of their cells, (n, J); nan: no such pin."""
        a = self.d.raw
        k = a['p_mpin'][pins.cpu().numpy()].astype(np.int64)
        used, inv = np.unique(k, return_inverse=True)
        table = np.full((len(used), self.J), np.nan)
        for t, q in zip(table, used.tolist()):
            m = int(np.searchsorted(a['m_pin_ptr'], q, side='right')) - 1
            name = self.d.names['master_pins'][m][q - int(a['m_pin_ptr'][m])]
            for j, (_x, c, _w) in enumerate(self.cands[m]):
                if (c, name) in self.pin:
                    t[j] = self.cap[self.pin[(c, name)]]
        table = self.tensor(table, torch.float32)[self.tensor(inv)]
        return table - table[:, :1]


class Sizer:
    """What the sizers share: the design's arrays, the library tables, the rows' free space, the objective, the record of
    a run. See GreedySizer for the arguments."""

    def __init__(self, d, tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log):
        d.require('sta')
        d.require('resize')
        self.d, self.tns_weight, self.power_weight = d, tns_weight, power_weight
        self.score = objective or (lambda m, base: improvement(m, base, tns_weight, power_weight, hpwl_weight))
        self.log = log or (lambda *a: None)
        self.space = RowSpace(d)
        self.lib = MasterTables(d, exclude, dont_use)
        a = d.raw
        self.N = len(a['c_master'])
        self.frozen = np.zeros(self.N, bool) if frozen is None else np.array(frozen, bool)
        self.p_cell = a['p_cell'].astype(np.int64)
        self.p_dir = a['p_dir']
        self.p_net = d.p_net.cpu().numpy()
        self.n_ptr = a['n_ptr'].astype(np.int64)
        self.start = a['c_master'].copy()

    def master(self, c):
        """Cell c's master name; None for an IO pin."""
        m = int(self.d.raw['c_master'][c])
        return self.d.names['masters'][m] if m >= 0 else None

    def changes(self):
        """[(instance name, master)] of the cells whose master differs from when the sizer was made."""
        cm = self.d.raw['c_master']
        return [(self.d.names['cells'][c], self.master(c)) for c in np.nonzero(cm != self.start)[0].tolist()]

    def _start(self, base):
        """Measure the design and begin a record; the cells that stay as they are: frozen ones, the clock network's."""
        self.t0, self.history = time.time(), []
        res, pw, m = measure(self.d)
        self.base = dict(base or m)
        self._fix_clock(res)
        return res, pw, m

    def _fix_clock(self, res):
        clock = (res.graph().clock_of.cpu().numpy() >= 0) & (self.p_dir == D_OUT)
        self.fixed = self.frozen.copy()
        self.fixed[self.p_cell[clock]] = True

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

    def _note(self, phase, n, value, m, good):
        """One trial of n moves into the record and the log; value: its objective (None: refused before)."""
        t = time.time() - self.t0
        self.history.append({'phase': phase, 'moves': n, 'gain': value, 'tns': m['tns'], 'power': m.get('power'),
                             'drv': m['drv'], 'accepted': good, 't': t})
        self.log('%-6s %5d moves  gain %s  TNS %.1f  WNS %.1f  DRV %d  %s  %.1f s' % (
            phase, n, '   -   ' if value is None else '%+.4f' % value, m['tns'], m['wns'], m['drv'],
            'kept' if good else 'undone', t))

    def _result(self):
        m = measure(self.d)[2]
        return {'base': self.base, 'final': m, 'gain': self.score(m, self.base), 'seconds': time.time() - self.t0,
                'history': self.history, 'changes': len(self.changes())}


class GreedySizer(Sizer):
    """See the module doc. tns_weight, power_weight, hpwl_weight: the weights of improvement(). objective: a function
    (metrics, base metrics) -> float to judge batches by instead (higher is better; metrics as measure() gives them);
    the weights then still say what the moves are picked for. exclude: masters never chosen; dont_use: allow the
    library's dont_use cells; frozen: bool mask of cells never resized. Cells of the clock network are not resized;
    a cell with a fixed location is, to masters no wider than its own (frozen keeps it as it is).

    Tuned defaults, kept for all designs. slew_weight: the share of a cell's output slew change charged as delay.
    drv_weight: the factor on the fanin driver's delay change, fitted to the measured TNS change of single moves on ICCAD
    2025 aes, tv80s and mc_top (ASAP7). Checked by the sum of improvement() over those three, des and des3 after 15 passes
    a phase: slew_weight 0, 0.15, 0.3, 0.6 gave 0.44, 0.52, 0.56, 0.56; drv_weight 1, 2.7, 5 gave 0.57, 0.56, 0.35.
    max_paths: how many violating endpoints' worst paths make the TNS weights.

    Needs timing, a cell library and a placement on rows (MissingFacts). Make a new sizer after a netlist edit.
    Deterministic: two runs on the same design and machine give the same changes, bit for bit, unless time_limit ends one.
    Every trial times the whole design: see docs/api.md for measured times."""

    def __init__(self, d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False,
                 frozen=None, slew_weight=0.3, drv_weight=2.7, max_paths=200000, log=None):
        super().__init__(d, tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log)
        self.slew_weight, self.drv_weight, self.max_paths = slew_weight, drv_weight, max_paths
        self.by_cell = np.argsort(self.p_cell, kind='stable')
        self.c_ptr = np.searchsorted(self.p_cell[self.by_cell], np.arange(self.N + 1))
        self.net_driver = np.full(len(self.n_ptr) - 1, -1, np.int64)
        outp = np.nonzero(self.p_dir == D_OUT)[0]
        self.net_driver[self.p_net[outp]] = outp

    # -- the design ---------------------------------------------------------------------------------------------------
    def _pins(self, c, direction):
        ps = self.by_cell[self.c_ptr[c]:self.c_ptr[c + 1]]
        return ps[(self.p_dir[ps] == direction) & (self.d.raw['p_mpin'][ps] >= 0)]

    def _pin_name(self, p):
        a = self.d.raw
        m = int(a['c_master'][self.p_cell[p]])
        return self.d.names['master_pins'][m][int(a['p_mpin'][p]) - int(a['m_pin_ptr'][m])]

    # -- table lookups --------------------------------------------------------------------------------------------------
    def _arc_eval(self, keys, x, y):
        """The worst delay and output slew of each (lib cell, from pin, to pin) at input slew x and load y (from None, or
        a pair without an arc: every delay arc into the pin), as arrays; nan where the cell has none."""
        rows = [self.lib.arcs.get(k) or self.lib.arcs_to.get((k[0], k[2]), ()) for k in keys]
        i, g, xs, ys = self._flat(rows, x, y)
        ix1, ix2, val, n = self.lib.delay
        out = []
        for slots in ((0, 1), (2, 3)):                               # delay, output slew; rise and fall
            v = [nldm(ix1[i, s], ix2[i, s], val[i, s], n[i, s], xs, ys) for s in slots]
            w = torch.full((len(keys),), -1e30, device=self.d.device).index_reduce_(0, g, torch.maximum(*v), 'amax')
            out.append(torch.where(w > -1e30, w, torch.full_like(w, float('nan'))).double().cpu().numpy())
        return out

    def _energy(self, cids, x, y):
        """The internal energy of lib cells at input slew x and load y: the sum over the cell's internal power tables of
        the mean of rise and fall; a ratio of two such sums scales the cell's measured internal power."""
        i, g, xs, ys = self._flat([self.lib.power_of.get(c, ()) for c in cids], x, y)
        ix1, ix2, val, n = self.lib.energy
        v = sum(nldm(ix1[i, s], ix2[i, s], val[i, s], n[i, s], xs, ys) for s in (0, 1))
        return add_at(torch.zeros(len(cids), device=self.d.device), g, v.float() / 2).double().cpu().numpy()

    def _flat(self, rows, x, y):
        """(table row, group, x, y) tensors of the groups' table rows, one after the other."""
        n = [len(r) for r in rows]
        T = lambda v, t: torch.as_tensor(np.asarray(v), dtype=t, device=self.d.device)  # noqa: E731
        return (T([i for r in rows for i in r], torch.long), T(np.repeat(np.arange(len(rows)), n), torch.long),
                T(np.repeat(np.asarray(x, np.float64), n), torch.float32),
                T(np.repeat(np.asarray(y, np.float64), n), torch.float32))

    # -- moves --------------------------------------------------------------------------------------------------------
    def _state(self):
        """Per pin of the design as it stands: its slack, slew and load, and its TNS weight w: how many violating
        endpoints' worst paths pass through it, so how much a delay there costs."""
        if self.stale:                                   # (the last run was of a batch that was undone)
            self.res, self.stale = self.d.timing(), False
        host = lambda t: t.double().cpu().numpy()  # noqa: E731
        arr = self.res.arrivals()
        self.slack, self.slew, self.load = host(self.res.pin_slack()), host(arr.slew_max.amax(1)), host(arr.load.amax(1))
        cp = self.res.critical_paths(max_paths=self.max_paths)
        self.w = host(cp.pin_count()) if len(cp) else np.zeros(len(self.p_cell))

    def _timing_moves(self, n):
        out = np.nonzero((self.p_dir == D_OUT) & (self.w > 0))[0]
        wc = np.zeros(self.N)
        np.maximum.at(wc, self.p_cell[out], self.w[out])
        return self._best(wc > 0, wc, max(8 * n, 2000), n)

    def _power_moves(self, n, margin):
        slack = np.full(self.N, np.inf)
        np.minimum.at(slack, self.p_cell, self.slack)
        ok = (slack > margin) & np.isfinite(slack) & (self.internal > 0)
        return self._best(ok, self.internal, max(4 * n, 1000), n, slack)

    def _best(self, ok, key, first, n, slack=None):
        """The n best moves among the `first` cells of the mask with the largest key; when none of those has a move, they
        are left out from now on and the next ones are rated."""
        while True:
            c = np.nonzero(ok & ~self.fixed & ~self.tabu)[0]
            c = c[np.argsort(-key[c], kind='stable')][:first].tolist()
            moves = self._rate(c, n, slack)
            if moves or not c:
                return moves
            self.tabu[c] = True

    def _driver_r(self, drivers):
        """d delay / d load (ps per fF) of driver pins (-1: none) at their present load; 0 for input ports."""
        keys, x, y = [], [], []
        for p in drivers:
            c = self.p_cell[p] if p >= 0 else -1
            cid = self.lib.L.cid.get(self.master(c), -1) if p >= 0 else -1
            s = self.slew[self._pins(c, D_IN)] if cid >= 0 else np.zeros(0)
            keys.append((cid, None, self._pin_name(p) if cid >= 0 else ''))
            x.append(max(s[np.isfinite(s)], default=0.0)); y.append(self.load[p] if p >= 0 else 0.0)
        d0, d1 = self._arc_eval(keys, x, y)[0], self._arc_eval(keys, x, np.asarray(y) + 1.0)[0]
        return np.maximum(np.nan_to_num(d1 - d0), 0.0)

    def _rate(self, cells, n, slack=None):
        """The best move of each cell, the n best of those: [(cell, master, estimated gain, width)]. The gain is that of
        improvement(): TNS through the path weights of the cell's output and of its fanin driver, power through the
        internal energy. slack (power passes): per cell, a move may use 0.4 of it."""
        keys, xs, ys, info = [], [], [], []
        for c in cells:
            outs, ins = self._pins(c, D_OUT), self._pins(c, D_IN)
            cand = self.lib.candidates(self.master(c))
            if not len(outs) or not len(ins) or len(cand) < 2:
                continue
            o, i = outs[np.argmin(self.slack[outs])], ins[np.argmin(self.slack[ins])]
            to, frm = self._pin_name(o), self._pin_name(i)
            x = self.slew[i] if np.isfinite(self.slew[i]) else 0.0
            keys += [(cid, frm, to) for _, cid, _ in cand]
            xs += [x] * len(cand); ys += [self.load[o]] * len(cand)
            info.append((c, o, self.net_driver[self.p_net[i]], frm, cand))
        if not info:
            return []
        delay, slew_out = self._arc_eval(keys, xs, ys)
        energy = self._energy([k[0] for k in keys], xs, ys)
        r = self._driver_r([t[2] for t in info])
        tns0, p0 = abs(self.base['tns']) or 1.0, self.base['power']
        moves, k = [], 0
        for g, (c, o, drv, frm, cand) in enumerate(info):
            j = slice(k, k + len(cand)); k += len(cand)
            dj, sj, e = delay[j], slew_out[j], energy[j]                    # (the present master first)
            if not np.isfinite(dj[0]):
                continue
            cap = np.array([self.lib.cap[self.lib.pin[(cid, frm)]] if (cid, frm) in self.lib.pin else np.nan
                            for _, cid, _ in cand])
            own = (dj - dj[0]) + self.slew_weight * (sj - sj[0])
            fanin = self.drv_weight * r[g] * (cap - cap[0])
            power = self.internal[c] * (e - e[0]) / e[0] if e[0] > 0 else np.zeros(len(cand))
            gain = -self.tns_weight * (own * self.w[o] + fanin * (self.w[drv] if drv >= 0 else 0.0)) / tns0 \
                - self.power_weight * power / p0
            if slack is not None:
                gain[~(own + fanin < 0.4 * slack[c])] = -np.inf
            gain[~np.isfinite(gain)] = -np.inf
            gain[0] = -np.inf
            for b in np.argsort(-gain, kind='stable'):
                if gain[b] <= 1e-7:
                    break
                if self.space.fits(c, cand[b][2]):
                    moves.append((c, cand[b][0], float(gain[b]), cand[b][2]))
                    break
        moves.sort(key=lambda t: -t[2])
        return moves[:n]

    # -- the search -----------------------------------------------------------------------------------------------------
    def _keep(self, res, pw, m):
        """Take the measurement of the design as the one the next batches must beat."""
        self.res, self.stale, self.cur, self.value = res, False, m, self.score(m, self.base)
        self.internal = pw.internal.double().cpu().numpy()[:self.N]

    def _try(self, moves, phase):
        """Apply moves and measure; keep them when the objective rises and no DRV is added, else undo. -> kept?"""
        d = self.d
        cells = [t[0] for t in moves]
        old = d.resize(cells, [t[1] for t in moves], check=False)
        res, pw, m = measure(d, power=False)
        value, good = None, False
        if m['drv'] <= self.cur['drv'] and (phase != 'timing' or m['tns'] > self.cur['tns'] + 1e-3):
            pw = add_power(res, m)                       # (its cost is spent only on a batch that may stay)
            value = self.score(m, self.base)
            good = value > self.value + self.min_gain
        self._note(phase, len(moves), value, m, good)
        if good:
            for c, _m, _g, w in moves:
                self.space.resize(c, w)
            self._keep(res, pw, m)
        else:
            d.resize(cells, old, check=False)
        self.stale = not good
        return good

    def _bisect(self, moves, phase):
        """Try moves; when refused, the better half, then the other, while the trials last. -> how many were kept."""
        if self.trials <= 0:
            return 0
        self.trials -= 1
        if self._try(moves, phase):
            return len(moves)
        if len(moves) == 1:
            self.tabu[moves[0][0]] = True
            return 0
        h = (len(moves) + 1) // 2
        return self._bisect(moves[:h], phase) + self._bisect(moves[h:], phase)

    def run(self, iters=200, batch=None, time_limit=None, slack_margin=None, min_gain=1e-6,
            phases=('timing', 'power', 'timing'), base=None):
        """The phases in order, each until it stops paying (6 passes in a row without a kept move) or iters passes.
        batch: the first number of moves tried together (default cells / 500, at least 8); slack_margin (ps): power
        passes take cells with more slack than this (default 5 % of the WNS, at least 5 ps: a few ps
        is one gate's worth in ASAP7, a guess that was not tuned);
        time_limit (s): no new pass after it. base: the metrics (measure) improvements are relative to, e.g. those of
        the design before an earlier step; default: at the start.
        Returns {'base', 'final': metrics, 'gain': the objective, 'seconds', 'history': one entry per trial, 'changes':
        how many cells have another master than when the sizer was made}."""
        self.min_gain = min_gain
        self._keep(*self._start(base))
        self._state()
        for phase in phases:
            n, idle = batch or max(8, self.N // 500), 0
            self.tabu = np.zeros(self.N, bool)
            for _ in range(iters):
                if time_limit and time.time() - self.t0 > time_limit:
                    break
                if phase == 'timing':
                    moves = self._timing_moves(n) if self.cur['tns'] < 0 else []
                else:
                    margin = max(5.0, 0.05 * abs(self.cur['wns'])) if slack_margin is None else slack_margin
                    moves = self._power_moves(n, margin)
                if not moves:
                    break
                self.trials = 2 * int(np.log2(len(moves)) + 1) + 1
                kept = self._bisect(moves, phase)
                if kept:
                    self._state()
                n = 2 * n if kept == len(moves) else max(4, 2 * kept)
                idle = idle + 1 if kept == 0 else 0
                if idle >= 6:
                    break
        return self._result()
