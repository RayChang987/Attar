"""Useful clock skew on a placed design with a built clock tree (propagated clocks): registers whose data arrives late get
their clock later, by delay buffers in front of their clock pins.

1. schedule_skew   how much later (ps) each register's clock should come, found on the timer with the clock arrivals held
                   as pin latencies: a register moves up for every violating endpoint at its data pins and down for every
                   violating endpoint whose worst path it launches; the step halves when TNS does not rise.
2. useful_skew     registers of one clock net with similar shifts, close to each other, share a buffer on free sites. Each
                   buffer is tried with every master, measured by the timer on the real clock tree, and stays only when the
                   objective rises, slew plus capacitance violations do not increase, and hold stays within hold_loss.

Hold. A later capture clock costs hold slack, picosecond for picosecond. The rule: neither the total negative hold slack nor
the worst hold slack may ever be more than hold_loss ps worse than when the call began. 0, the default: hold gets no worse;
None: hold is not looked at.

  made, stats = useful_skew(d)          # [Buffer], in the design already"""
import time

import numpy as np

from .buffering import Buffer, Plan, _kmeans, insert
from .rowspace import RowSpace
from .sizing import add_power, improvement, measure

TRIES = 3                               # masters whose power is computed, per buffer: the best by timing
EPS = 1e-3                              # ps: hold and TNS sums are single precision


class _Hold:
    """The hold rule (module doc) against the result it was made with."""

    def __init__(self, res, loss):
        self.loss, self.ths, self.whs = loss, res.ths, res.whs

    def ok(self, res):
        return self.loss is None or (res.ths >= self.ths - self.loss - EPS and res.whs >= self.whs - self.loss - EPS)


def _registers(d, res):
    """Clock pins of registers and macros on propagated clocks that a buffer can delay, and the register of each pin:
    (pins (n,), capture (P,), launch (P,)): the register that checks a data pin, the one a pin launches from; -1: none.
    Clock gates are left out, since the clock goes on behind them, and so are pins whose latency the constraints set."""
    T = res.timer
    host = lambda t: t.cpu().numpy()  # noqa: E731
    clk, prop = np.asarray(T.clk_of), np.asarray(T.prop_clk, bool)
    c_fr, c_to = host(T.c_fr), host(T.c_to)
    ok = clk >= 0
    ok[ok] = prop[clk[ok]]
    ok[c_fr[clk[c_to] >= 0]] = False
    ok[[int(e['pin']) for e in d.timing_settings().get('pin_latency') or []]] = False
    k_fr, k_to, l_fr, l_to = host(T.k_fr), host(T.k_to), host(T.l_fr), host(T.l_to)
    pins = np.unique(k_fr)
    pins = pins[ok[pins]]
    of = np.full(T.P, -1, np.int64)
    of[pins] = np.arange(len(pins))
    capture, launch = np.full(T.P, -1, np.int64), of.copy()
    capture[k_to] = of[k_fr]
    launch[l_to] = of[l_fr]
    return pins, capture, launch


def _launching(paths, launch):
    """The register that launches each path: that of the path's first pin that has one; -1 for a path from a port."""
    reg = launch[(paths.rows // 2).cpu().numpy()]
    of = np.repeat(np.arange(len(paths)), np.diff(paths.ptr.cpu().numpy()))
    out = np.full(len(paths), -1, np.int64)
    at = np.nonzero(reg >= 0)[0]
    u, first = np.unique(of[at], return_index=True)
    out[u] = reg[at[first]]
    return out


def schedule_skew(d, bound=100.0, step=5.0, iters=150, min_step=0.5, hold_loss=0.0, log=None):
    """How much later each register's clock should arrive (module doc): (clock pins (n,), shift (n,) in ps, 0 .. bound,
    stats). The design does not change. stats: 'registers', 'tns' with every clock arrival held where it is, 'tns_shifted'
    with the shifts, 'runs' of the timer. hold_loss: the module's rule, against the hold slacks at no shift; unless it is
    None, a register also moves by no more than the hold slack at its data pins, however large hold_loss is: room of
    hold_loss there gave more on des at 300 and 1000 ps and less at 100. Clocks held by pin latencies have no pessimism
    removal, so these slacks are lower than d.timing()'s.
    bound, step, iters and min_step (ps) were not tuned.
    Time: a timing of the design a run, 2 x iters runs at most: 1.6 s for 11 on ICCAD 2025 des (2.5k cells), 9 s for 32 on
    aes (4.8k), 22 s for 22 on fpu (22k), on a CPU with 2 threads."""
    d.require('sta')
    res = d.timing()
    T = res.timer
    pins, capture, launch = _registers(d, res)
    n = len(pins)
    stats = {'registers': n, 'tns': res.tns, 'tns_shifted': res.tns, 'runs': 1}
    if not n or res.tns >= 0:
        return pins, np.zeros(n), stats
    wf, src = T.wf.cpu().numpy(), [float(c.get('source_latency', 0.0)) for c in T.clocks]
    held = []                                            # (register, its arrivals now as pin latencies)
    for mm, t in (('max', T.amax.amax(2)), ('min', T.amin.amin(2))):
        arr = t[pins].double().cpu().numpy()
        for i, rf in zip(*np.nonzero(np.isfinite(arr))):
            p = int(pins[i]); c = int(T.clk_of[p])
            late = float(arr[i, rf]) - float(wf[c, rf ^ int(T.par[p])]) - src[c]
            held.append((i, {'pin': p, 'clock': T.clock_names[c], 'value': late, 'rf': [int(rf)], 'mm': [mm]}))
    before = getattr(d, '_timing_over', None)
    given = d.timing_settings().get('pin_latency') or []

    def timed(shift):
        d.set_timing(pin_latency=given + [dict(e, value=e['value'] + float(shift[i])) for i, e in held])
        stats['runs'] += 1
        return d.timing()

    try:
        shift = best = np.zeros(n)
        res = timed(best)
        top = stats['tns'] = res.tns
        hold = _Hold(res, hold_loss)
        floor = res.hold.clamp(max=0.0)
        for it in range(iters):
            bad = np.nonzero((res.setup < 0).cpu().numpy())[0]
            pull = np.zeros(n)
            r = capture[bad]
            np.add.at(pull, r[r >= 0], 1.0)
            r = _launching(res.critical_paths(bad.tolist(), violating=False), launch)
            np.add.at(pull, r[r >= 0], -1.0)
            move = step * np.sign(pull)
            if hold_loss is not None:                    # up by the hold slack at the data pins at most
                spare = (res.hold - floor).cpu().numpy()
                at = np.nonzero((capture >= 0) & np.isfinite(spare))[0]
                room = np.full(n, np.inf)
                np.minimum.at(room, capture[at], spare[at])
                move = np.minimum(move, np.maximum(room, 0.0))
            new = np.clip(shift + move, 0.0, bound)
            if np.array_equal(new, shift):
                break
            res, shift = timed(new), new
            if res.tns > top and hold.ok(res):
                top, best = res.tns, new
            else:
                step *= 0.5
                if step < min_step:
                    break
                shift = best
                res = timed(best)
            if log:
                log('skew targets %d: TNS %.1f (best %.1f)  THS %.1f  step %.2f' % (it, res.tns, top, res.ths, step))
    finally:
        d._timing_over = before
        d._netlist_changed('the timing settings changed')
    stats['tns_shifted'] = top
    return pins, best, stats


def _groups(d, pins, shift, min_shift, bin_width, group):
    """[Plan]: the registers to delay by at least min_shift, by clock net, shift (bins of bin_width) and place, about
    `group` each; the largest shift first."""
    sel = np.nonzero(shift >= min_shift)[0]
    net = d.p_net.cpu().numpy()[pins]
    xy = d.pin_pos().detach().double().cpu().numpy()[pins]
    keys = np.stack([net[sel], np.round(shift[sel] / bin_width).astype(np.int64)], 1)
    out = []
    _, inv, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    for m in np.split(sel[np.argsort(inv.ravel(), kind='stable')], np.cumsum(count)[:-1]) if len(sel) else ():
        lab = _kmeans(xy[m], int(np.ceil(len(m) / group)))
        for j in np.unique(lab):
            g = m[lab == j]
            out.append((-shift[g].mean(), Plan(d.pin_names(pins[g].tolist()), tuple(xy[g].mean(0).tolist()))))
    return [p for _, p in sorted(out, key=lambda t: t[0])]


def _widths(d, masters):
    e = d.edit()
    return {m: float(e._master_size(m)[0]) for m in masters}


class _Trials:
    """Delay buffers one at a time: every master tried, the best one kept or the buffer taken out again."""

    def __init__(self, d, masters, score, base, hold_loss):
        self.d, self.score = d, score
        self.res, _, self.cur = measure(d)
        self.base = base or self.cur
        self.value, self.hold = score(self.cur, self.base), _Hold(self.res, hold_loss)
        self.space, self.width = RowSpace(d), _widths(d, masters)
        self.masters = sorted(masters, key=lambda m: -self.width[m])    # (the widest first: its spot fits them all)

    def left(self):
        """How much of hold_loss the buffers so far have not used."""
        h = self.hold
        return h.loss and max(0.0, h.loss + min(0.0, self.res.ths - h.ths, self.res.whs - h.whs))

    def _as(self, cell, master):
        self.d.resize([cell], master, check=False)
        return measure(self.d, power=False)

    def add(self, plan):
        """One buffer for the plan: a Buffer, or None when no master helps."""
        d, cur = self.d, self.cur
        net = int(d.p_net[d.pin_index(plan.loads[:1])[0]])
        _, made = insert(d, [plan._replace(master=self.masters[0])], space=self.space, clock=True)
        if not made:
            return None
        cell, new, _ = made[0]
        # timed with every master; the power, which costs more, of the best few at the power before the buffer
        rated = []
        for k, master in enumerate(self.masters):
            res, _, m = self._as(cell, master)
            if m['drv'] <= cur['drv'] and self.hold.ok(res):
                rated.append((-self.score(dict(m, power=cur['power'], leakage=cur['leakage']), self.base), k, master))
        best, value = None, self.value + 1e-6
        for _, _, master in sorted(rated)[:TRIES]:
            res, _, m = self._as(cell, master)
            add_power(res, m)
            v = self.score(m, self.base)
            if v > value:
                best, value = master, v
        if best is None:
            with d.edit() as e:
                e.move(plan.loads, net)
                e.remove_cell(cell)
            self.space.release(cell)
            return None
        self.res, _, self.cur = self._as(cell, best)
        add_power(self.res, self.cur)
        self.value = value
        self.space.resize(cell, self.width[best])
        return Buffer(d.names['cells'][cell], d.names['nets'][new], best, plan.loads)


def useful_skew(d, masters=None, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, hold_loss=0.0,
                bound=100.0, min_shift=3.0, bin_width=6.0, group=8, rounds=2, base=None, time_limit=None, log=None):
    """Delay buffers on the clock pins of late registers (module doc), as long as each one pays: ([Buffer], stats); the
    buffers are in the design. No other cell moves, and no buffer that is there changes. This is the only engine here that
    edits clock nets, and it needs a clock tree that is timed as built: with an ideal clock it finds no register and
    inserts nothing.

    masters: the delay buffers to try (default: the library's buffers up to twice as wide as its narrowest).
    tns_weight, power_weight, hpwl_weight, objective, base: as GreedySizer and its run(); hold_loss (ps): the module's rule;
    hold slack is what this method spends, so look at 'ths' and 'whs' of the stats before allowing more than 0. bound (ps):
    the largest shift; min_shift (ps): smaller ones get no buffer; bin_width (ps) and group: registers of one net whose
    shifts fall into the same bin share a buffer, about `group` each. rounds: targets again after the buffers, until a round
    keeps none. time_limit (s): no new buffer after it.

    stats: 'base' and 'final' metrics (measure), 'gain', 'seconds', 'ths' and 'whs' (before, after), 'rounds': per round
    the stats of schedule_skew, the buffers 'tried' and 'kept'.

    bound, min_shift, bin_width, group and rounds were set by hand for ICCAD 2025 designs (ASAP7, picosecond delays of 10
    to 30 per buffer) and not varied. Make new sizers after it (the netlist changes). Deterministic on the CPU unless
    time_limit ends it. Time: per buffer one timing for each master and 3 or 4 more (40 with the 36 default masters of ICCAD 2025
    des), 3 or 4 of them with power; before that, up to 2 x 150 timings a round for the shifts."""
    d.require('netlist_edit')
    t0, log = time.time(), log or (lambda *a: None)
    score = objective or (lambda m, b: improvement(m, b, tns_weight, power_weight, hpwl_weight))
    if masters is None:
        width = _widths(d, d.buffers())
        masters = [m for m, w in width.items() if w <= 2 * min(width.values())]
    t = _Trials(d, masters, score, base, hold_loss)
    out, stats = [], []
    late = lambda: time_limit and time.time() - t0 > time_limit  # noqa: E731
    for rnd in range(rounds):
        if late():
            break
        pins, shift, st = schedule_skew(d, bound, hold_loss=t.left(), log=log)
        plans = _groups(d, pins, shift, min_shift, bin_width, group)
        made = []
        for k, plan in enumerate(plans):
            if late():
                break
            b = t.add(plan)
            if b:
                made.append(b)
            log('skew round %d, buffer %d of %d: %s  gain %+.4f  TNS %.1f  THS %.1f  %.1f s' % (
                rnd, k + 1, len(plans), b.master if b else 'none', t.value, t.cur['tns'], t.res.ths, time.time() - t0))
        out += made
        stats.append(dict(st, tried=len(plans), kept=len(made)))
        if not made:
            break
    return out, {'base': t.base, 'final': t.cur, 'gain': t.value, 'seconds': time.time() - t0, 'rounds': stats,
                 'ths': (t.hold.ths, t.res.ths), 'whs': (t.hold.whs, t.res.whs)}
