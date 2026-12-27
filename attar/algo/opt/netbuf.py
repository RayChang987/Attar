"""Per-net isolation: buffering.isolate_noncritical with a setting chosen for each net by its own measured effect, instead of
one for the design. Each setting is applied to every net it has a plan for, on a design of its own, timed once and its
power computed once; every net is then rated by itself:

  timing  the change of the stage delays from the driver's inputs through the net and the sinks' cells (buffer, load and
          slew effects), weighted by what a delay there costs in TNS (lr_sizing.tns_multipliers of the design before)
  power   the change of the power of the driver, the sinks' cells and the new buffers

The nets whose best setting promises a gain are then inserted together and measured: the best 10 %, 25 %, 50 % or all of
them (`shares`). The rating is first order and each net's own, so the answer is what measured best of these and of every
setting on all its nets; none, when none beats the design as it was."""
import numpy as np

from ...io.distill import D_IN
from .buffering import insert, isolation_plans
from .lr_sizing import cell_arc_delays, tns_multipliers
from .sizing import improvement, measure


class _Stages:
    """The stages behind given driver pins of a timed design, to be measured again after an edit of it."""

    def __init__(self, d, res, drivers):
        a = d.raw
        host = lambda t: t.cpu().numpy()  # noqa: E731
        p_cell, p_net, on_cell = a['p_cell'].astype(np.int64), host(d.p_net), a['c_master'] >= 0
        self.U = len(drivers)
        unit = np.full(len(a['n_ptr']) - 1, -1, np.int64)
        unit[p_net[drivers]] = np.arange(self.U)
        g = res.graph()
        lam = tns_multipliers(res, graph=g)
        frm, to, lam_c = host(g.c_from), host(g.c_to), host(lam.cell_arc).astype(np.float64)
        is_driver = np.zeros(len(p_cell), bool); is_driver[drivers] = True
        # slots: the arcs of the sinks' cells, and the sinks that are endpoints (their multiplier less the arcs' share)
        arc = np.nonzero((unit[p_net[frm]] >= 0) & ~is_driver[frm])[0]
        ends = host(res.endpoints)
        ends = ends[(unit[p_net[ends]] >= 0) & ~is_driver[ends]]
        rest = host(lam.pin).astype(np.float64) - np.bincount(frm, lam_c, len(p_cell))
        self.arc_from, self.arc_to, self.ends = frm[arc], to[arc], ends
        self.unit = np.concatenate([unit[p_net[frm[arc]]], unit[p_net[ends]]])
        self.weight = np.maximum(np.concatenate([lam_c[arc], rest[ends]]), 0.0)
        # where a stage starts: the driver cell's inputs (an IO pin: itself)
        ins = np.nonzero(a['p_dir'] == D_IN)[0]
        ins = ins[np.argsort(p_cell[ins], kind='stable')]
        ptr = np.searchsorted(p_cell[ins], np.arange(len(on_cell) + 1))
        starts = [ins[ptr[c]:ptr[c + 1]] if on_cell[c] else [p] for p, c in zip(drivers, p_cell[drivers])]
        self.start = np.concatenate(starts).astype(np.int64)
        self.start_unit = np.repeat(np.arange(self.U), [len(v) for v in starts])
        # the instances whose power the net's load and slews change
        pins = np.nonzero(unit[p_net] >= 0)[0]
        pins = pins[on_cell[p_cell[pins]]]
        self.power_unit, self.power_cell = np.unique(np.stack([unit[p_net[pins]], p_cell[pins]]), axis=1)

    def measure(self, res, pw, pin_map=None):
        """(delay of every slot (ps), power of every unit's instances (W)); pin_map: Edit.pin_map of the edit since."""
        now = (lambda p: p) if pin_map is None else (lambda p: pin_map[p])
        g = res.graph()
        host = lambda t: t.double().cpu().numpy()  # noqa: E731
        arrival, P = host(res.arrivals().max.amax(1)), len(g.level)
        arcs, inv = np.unique(g.c_from.cpu().numpy() * P + g.c_to.cpu().numpy(), return_inverse=True)
        delay = np.full(len(arcs) + 1, -np.inf)
        np.maximum.at(delay, inv, host(cell_arc_delays(res, g)))
        key = now(self.arc_from) * P + now(self.arc_to)
        at = np.searchsorted(arcs, key)
        assert np.array_equal(arcs[at], key)                       # (an edit that adds buffers keeps the cells' arcs)
        start = np.full(self.U, -np.inf)
        a = arrival[now(self.start)]
        np.maximum.at(start, self.start_unit, np.where(np.isfinite(a), a, -np.inf))
        end = np.concatenate([arrival[now(self.arc_from)] + delay[at], arrival[now(self.ends)]])
        power = np.bincount(self.power_unit, host(pw.total_per_instance)[self.power_cell], self.U)
        return end - np.where(np.isfinite(start), start, 0.0)[self.unit], power


def choose_isolation(build, settings, shares=(0.1, 0.25, 0.5, 1.0), tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0,
                     objective=None, log=None):
    """Choose per net how to isolate its sinks with slack to spare (module doc). build: a function without arguments that
    gives the design to work on, a new object every time (attar.load and the steps so far); it is called
    1 + len(settings) + len(shares) times at most and none of these is changed for the caller. settings: [dict(master=,
    margin=, group=, min_fanout=)], the arguments of isolate_noncritical (master is needed). The weights and objective:
    as GreedySizer; the nets are rated by the weights, the shares measured by the objective.
    Returns (plans, stats): plans for insert_plans(d, plans), with clock=True there too when a setting has it; [] when no
    trial gains or each adds a max slew or capacitance violation; stats: 'base' and 'final' metrics, 'gain', 'nets' (with
    a promising setting) and 'trials', [(nets, gain, metrics)] of the settings, then of the shares.

    Deterministic, bit for bit, on the CPU. Time: loading, timing and power of a design per setting and share;
    20 s for six settings on iccad2025/fpu (22k cells, CPU, 2 threads), where it gains 0.50; on five smaller ICCAD 2025
    designs it gains 0.03 at most (docs/api.md). The default shares were not tuned. Net by net beat the best single setting
    on aes and pci_bridge32, by 0.013 at most, and lost on fpu (0.18 against 0.43); hence both are measured. Clock nets
    are left alone unless a setting has clock=True (isolation_plans)."""
    log = log or (lambda *a: None)
    score = objective or (lambda m, base: improvement(m, base, tns_weight, power_weight, hpwl_weight))
    d = build()
    d.require('netlist_edit')
    res, pw, base = measure(d)
    plans = []
    for s in settings:
        s = dict(s)
        master = s.pop('master')
        plans.append({drv: [p._replace(master=master) for p in ps] for drv, ps in isolation_plans(d, res, **s).items()})
    units = sorted(set().union(*plans))
    stats = {'base': base, 'final': base, 'gain': score(base, base), 'nets': 0, 'trials': []}
    if not units:
        return [], stats
    answer = []

    def judge(what, nets, take, m):
        nonlocal answer
        value = score(m, base)
        stats['trials'].append((nets, value, m))
        log('%s: %d nets, %d buffers  gain %+.4f  TNS %.1f  DRV %d' % (what, nets, len(take), value, m['tns'], m['drv']))
        if m['drv'] <= base['drv'] and value > stats['gain'] + 1e-6:
            answer, stats['gain'], stats['final'] = take, value, m

    stages = _Stages(d, res, d.pin_index(units).cpu().numpy())
    delay0, power0 = stages.measure(res, pw)
    gain, best = np.zeros(len(units)), np.full(len(units), -1)
    for k, by_net in enumerate(plans):
        if not by_net:                                                  # (no net for this setting: the design as it is)
            judge('setting %d' % k, 0, [], base)
            continue
        d = build()
        owner = {id(p): u for u, drv in enumerate(units) for p in by_net.get(drv, ())}
        take = [p for ps in by_net.values() for p in ps]
        edit, made = insert(d, take, clock=True)                        # (a plan is on a clock net only when asked for)
        res, pw, m = measure(d)
        judge('setting %d' % k, len(by_net), take, m)
        delay, power = stages.measure(res, pw, edit.pin_map)
        total = pw.total_per_instance.double().cpu().numpy()
        for cell, _net, plan in made:
            power[owner[id(plan)]] += total[cell]
        change = stages.weight * (delay - delay0)
        tns = np.bincount(stages.unit, np.where(np.isfinite(change), change, 0.0), len(units))
        g = -tns_weight * tns / (abs(base['tns']) or 1.0) - power_weight * (power - power0) / base['power']
        g[[drv not in by_net for drv in units]] = -np.inf
        better = g > gain
        gain[better], best[better] = g[better], k
    order = np.argsort(-gain, kind='stable')
    order = order[best[order] >= 0]
    stats['nets'] = len(order)
    for n in sorted({int(round(f * len(order))) for f in shares} - {0}):
        take = [p for u in sorted(order[:n]) for p in plans[best[u]][units[u]]]
        d = build()
        insert(d, take, clock=True)
        judge('best nets', n, take, measure(d)[2])
    return answer, stats
