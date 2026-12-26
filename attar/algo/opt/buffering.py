"""Buffers on a placed netlist, on free sites (rowspace.RowSpace): no other cell moves. A plan says which loads of a net go
behind one new buffer, and where; insert_plans() puts plans into the netlist.

  buffer_heavy_nets     nets with a large load: all their sinks, in clusters, each behind a buffer
  isolate_noncritical   nets with a critical driver: only their sinks with slack to spare, so that the critical ones see
                        less load

Clock nets are left alone (algo.cts builds clock trees) unless clock=True says otherwise, and so are nets with
several drivers. An output port stays on
its net. A buffer costs power and delay, and nothing here is undone: measure() before and after."""
from typing import NamedTuple

import numpy as np

from ...io.distill import D_IN, D_OUT, N_CLOCK
from ...netlist import _single_input, mark_clock_nets
from .rowspace import RowSpace


class Plan(NamedTuple):
    """One buffer to insert: the cell pins it takes over (names; all on one net), the point it is centered on (um) and
    its master (None: the one insert_plans is given)."""
    loads: list
    xy: tuple
    master: str = None


class Buffer(NamedTuple):
    """One inserted buffer: names of the cell, of its new net, its master and the load pins it took over."""
    cell: str
    net: str
    master: str
    loads: list


class _Nets:
    """What the plans read of a timed design: per driver pin its net's sinks, load and slack."""

    def __init__(self, d, res, clock=False):
        self.d = d
        a = d.raw
        self.n_ptr = d.n_ptr.cpu().numpy(); self.p_net = d.p_net.cpu().numpy(); self.p_dir = a['p_dir']
        self.on_cell = a['c_master'][a['p_cell']] >= 0                         # (False: an IO pin)
        self.xy = d.pin_pos().detach().double().cpu().numpy()
        self.slack = res.pin_slack().cpu().numpy()
        self.load = res.arrivals().load.amax(1).cpu().numpy()
        out = self.p_dir == D_OUT
        if not clock:
            out = out & ~((res.graph().clock_of.cpu().numpy() >= 0) | ((a['n_flags'][self.p_net] & N_CLOCK) != 0))
        self.drives = out & (np.bincount(self.p_net[out], minlength=len(self.n_ptr) - 1)[self.p_net] == 1)

    def sinks(self, p):
        """The input pins of cells on driver pin p's net."""
        q = np.arange(self.n_ptr[self.p_net[p]], self.n_ptr[self.p_net[p] + 1])
        return q[(self.p_dir[q] == D_IN) & self.on_cell[q]]

    def plans(self, sinks, group, seed=0, at_least=1):
        """These sinks in clusters of about `group`, one Plan each (none for fewer than at_least sinks)."""
        k = int(np.ceil(len(sinks) / group))
        lab = _kmeans(self.xy[sinks], k, seed)
        names = self.d.pin_names(sinks.tolist())
        out = []
        for j in range(k):
            m = np.nonzero(lab == j)[0]
            if len(m) >= at_least:
                out.append(Plan([names[i] for i in m], tuple(self.xy[sinks[m]].mean(0).tolist())))
        return out


def _kmeans(xy, k, seed=0, iters=25):
    """The cluster (0 .. k - 1) of each point: k-means from k random points."""
    if k == 1:
        return np.zeros(len(xy), np.int64)
    chunk = 4_000_000 // k + 1                            # (points at a time: memory stays bounded)
    ctr = xy[np.random.default_rng(seed).choice(len(xy), k, replace=False)].copy()
    for _ in range(iters):
        lab = np.concatenate([((xy[i:i + chunk, None] - ctr[None]) ** 2).sum(-1).argmin(1)
                              for i in range(0, len(xy), chunk)])
        for j in range(k):
            m = lab == j
            if m.any():
                ctr[j] = xy[m].mean(0)
    return lab


def insert(d, plans, master=None, space=None, clock=False):
    """insert_plans, for the engines: (the applied Edit, [(cell, net, plan)] by index). space: the design's RowSpace,
    which follows; clock: clock nets are allowed, and the net behind a buffer on one marked USE CLOCK is marked too."""
    d.require('netlist_edit')
    if not plans:
        return None, []
    space = space or RowSpace(d)
    made, on, kinds, taken = [], [], {}, set()
    with d.edit() as e:
        for plan in plans:
            m = plan.master or master
            if m not in kinds:
                pins = _single_input(d, m)
                if pins is None or pins[2]:
                    raise ValueError("%s is not a buffer of the design's library" % m)
                kinds[m] = pins[:2] + tuple(float(v) for v in e._master_size(m))
                if abs(kinds[m][3] - space.rh) > 1e-4:
                    raise ValueError('%s is not one row high' % m)
            a, z, w, h = kinds[m]
            loads = [e.pin(p) for p in plan.loads]
            nets = {e._pin_net(p) for p in loads}
            if (len(nets) != 1 or (not clock and nets & e.clock_nets()) or not taken.isdisjoint(loads)
                    or any(e._pin_dir(p) == D_OUT for p in loads)):
                raise ValueError('not the loads of one signal net, or taken by another plan: %s' % plan.loads[:5])
            taken.update(loads)
            spot = space.find(plan.xy[0] - w / 2, plan.xy[1] - h / 2, w)
            if spot is None:
                continue
            x, y, r = spot
            c = e.add_cell(m, (x, y), orient=int(d.row_orient[r]), name=e._unique('attar_buf', e._names))
            space.occupy(r, x, w, c)
            net = e.add_net()
            source = nets.pop()
            e.connect(c, a, source)
            e.connect(c, z, net)
            e.move(loads, net)
            made.append((c, net, plan))
            on.append(source)
    if clock:
        mark_clock_nets(d, [n for (_, n, _), k in zip(made, on) if d.raw['n_flags'][k] & N_CLOCK])
    return e, made


def insert_plans(d, plans, master=None, clock=False):
    """Insert one buffer per Plan, in order, on the free spot nearest to its point, in one netlist edit; a plan with no
    room near it is left out. master: for the plans that name none (d.buffers() lists the library's). ValueError, and no
    edit, when the buffer is not one row high, or a plan's loads are not input pins on one net, or that is a clock net
    (clock=True allows those); no two plans may share a load. Returns [Buffer].
    Time: a RowSpace, then a search of the rows near each point: 0.07 s for 48 buffers on ICCAD 2025 fpu (22k cells), 0.2 s
    for 15 on ariane (106k), on a CPU with 2 threads."""
    return _buffers(d, insert(d, plans, master, clock=clock)[1], master)


def _buffers(d, made, master):
    return [Buffer(d.names['cells'][c], d.names['nets'][n], p.master or master, p.loads) for c, n, p in made]


def buffer_heavy_nets(d, master, min_load, group=40, rounds=3, max_slack=None, max_nets=None, clock=False):
    """Split the nets whose driver sees more than min_load (fF, wire included) and that have more than `group` sinks, heaviest
    first: all their sinks go behind buffers, one per cluster of about `group` (k-means on the positions), each at its
    cluster's centroid. With fewer sinks there is one cluster, the same load behind one buffer: left as it is. A round times
    the design and starts again on what is still heavy, so a very large net becomes a tree. max_slack (ps): only nets
    whose driver has less slack, or drives more than its max capacitance. max_nets: at most that many a round. clock:
    clock nets too. That is a repair of a clock net that nobody has built a tree for (every register on one driver), not a
    balanced tree: measure hold as well. Returns [Buffer].

    group: of 10, 20, 40 and 80 on nine small ICCAD 2025 designs (ASAP7) with their buffers removed, 20 and 40 gave the best
    mean improvement() (0.32, at a min_load of 15 and 30 fF). A netlist that is buffered already gains little or nothing.
    Deterministic. Clustering grows with the square of one net's sinks, the rest in proportion to the pins."""
    d.require('netlist_edit')
    out = []
    for rnd in range(rounds):
        res = d.timing()
        N = _Nets(d, res, clock)
        heavy = N.drives & (N.load > min_load)
        if max_slack is not None:
            heavy &= (N.slack < max_slack) | (res.drv().cap_slack.cpu().numpy() < 0)
        drv = np.nonzero(heavy)[0]
        drv = drv[np.argsort(-N.load[drv], kind='stable')][:max_nets]
        plans = []
        for p in drv:
            sinks = N.sinks(p)
            if len(sinks) > group:                                       # (one cluster: the same load behind a buffer)
                plans += N.plans(sinks, group, seed=rnd)
        new = _buffers(d, insert(d, plans, master, clock=clock)[1], master)
        if not new:
            break
        out += new
    return out


def isolation_plans(d, res, margin=150.0, group=40, min_fanout=16, clock=False):
    """{driver pin name: [Plan]}, the most critical driver first: on each net of at least min_fanout sinks whose driver
    has negative setup slack in res (d.timing()), the sinks with more than `margin` ps of slack above the driver's, in
    clusters of about `group` and at least two. The other sinks stay on the driver; a net where none would stays as it is.

    margin and min_fanout gave the best mean improvement() of margins 20 to 300 ps and fanouts 4 to 32 on nine small
    ICCAD 2025 designs (ASAP7): fpu +0.43, the other eight 0 to -0.02, so measure. At 20 ps and 4 sinks all nine lost: a
    buffer costs its sinks 25 ps or so. In another technology start from a few buffer delays.
    clock: clock nets too. There it is useful skew in one step: the registers that launch paths with slack to spare get their
    clock later, by whatever the buffer takes. It spends hold slack, which is not looked at."""
    N = _Nets(d, res, clock)
    drv = np.nonzero(N.drives & (N.slack < 0))[0]
    out = {}
    for p in drv[np.argsort(N.slack[drv], kind='stable')]:
        sinks = N.sinks(p)
        easy = sinks[N.slack[sinks] > N.slack[p] + margin]
        if len(sinks) < min_fanout or len(easy) < 2 or len(easy) == len(sinks):
            continue
        plans = N.plans(easy, group, at_least=2)
        if plans:
            out[d.pin_names([int(p)])[0]] = plans
    return out


def isolate_noncritical(d, master, margin=150.0, group=40, min_fanout=16, max_nets=None, clock=False):
    """Put the isolation_plans of the design as it stands into the netlist, those of the max_nets most critical drivers
    (default: all), as the simplest form of OpenROAD's rebuffering. Returns [Buffer]."""
    d.require('netlist_edit')
    plans = list(isolation_plans(d, d.timing(), margin, group, min_fanout, clock).values())[:max_nets]
    return insert_plans(d, [p for ps in plans for p in ps], master, clock)
