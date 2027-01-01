# API

```python
import attar
from attar import algo
```

One line per call; the docstrings have the details (`help(d.timing)`).

## Loading

| call | returns |
| --- | --- |
| `attar.zoo(suite=None, remote=False, root=None)` | names `<mode>/<suite>/<design>` in the local zoo, or on the Hugging Face Hub; `suite` is a prefix such as `'after_fp/ns3k'` |
| `attar.load(name, device='cpu', download=True, root=None)` | a `Design`, from a zoo name or a design folder's path; a zoo name missing locally is downloaded first |
| `attar.fetch(*names, root=None, repo='RayChang987/attar-zoo', revision=None, force=False)` | download designs or suites, with their shared libraries; `force=True` downloads again (after a zoo update) |
| `attar.distill(def_path, lef_paths, out_dir, lib_paths=(), ...)` | distill a LEF/DEF design; returns the manifest. Timing: `attar.eval.timing.ir.attach` (Liberty, SDC); routing: `attar.eval.rules.routing.attach` (LEF shapes) |

The zoo is `zoo/` in a source checkout, else `~/.cache/attar/zoo`; `root=` picks another folder. Attar reads no
environment variables.

## Design

| method | what it does |
| --- | --- |
| `status(show=True)`, `summary()` | facts, solution state, capabilities, what is left before export; a short summary |
| `capabilities()`, `missing(cap)`, `require(cap)`, `has(fact)` | facts and what follows from them |
| `place(target_density=None, macro_halo=0, **kw)` | global placement + legalization (default density: the source's own, else 0.9) |
| `floorplan(utilization=None, aspect_ratio=1.0, packing=False, **kw)`, `floorplan_legal(pos=None)` | `before_fp`: die, IO pins, macros; `(legal, problems)` of a floorplan |
| `plot(path=None, dpi=150, nets=None, tiles=None, bins=None, **kw)` | the floorplan and cells; `tiles=` draws a map instead: `'gr_overflow'`, `'pin_access'` (dpl's PDN rule), `'unreachable_pins'` (`Evaluator.pin_access`), `'density'` |
| `export(out_def)` | write a DEF: the source frame verbatim, cells and signal nets from the IR; a net an edit moved a port to is written with the port's name |
| `hpwl(pos=None, per_net=False, exclude_clock=False, weighted=True)`, `wa_wirelength(pos=None, gamma=1.0)` | exact HPWL (net weights `d.n_weight`); differentiable weighted-average wirelength |
| `pin_pos(pos=None)`, `utilization()` | (P, 2) pin locations; per-die standard-cell utilization |
| `snapshot(name)`, `restore(name)`, `load_reference()`, `unplace()`, `reset_orient(cells=None)` | solution state; the source's reference placement; orientations back to the distilled ones |
| `read_placement(def_path, fixed=False)`, `set_positions(names, xy, orient=None)` | positions by instance name, from another tool's DEF or given |
| `pin_names(pins=None)`, `pin_index(names)`, `cell_index(names)` | names as OpenSTA prints them, and back to indices |
| `timing(pos=None, crpr=True, routes=None)`, `timing_report(pos=None, endpoints=10, path=True)` | static timing as OpenSTA, placement parasitics or (`routes=`) global-routing parasitics; a re-time redoes only the nets that changed, and on the GPU only the timing cone they reach (bit for bit a full run). Returns a `TimingResult` (below) |
| `gr_overflow(pos=None, adjustment=None, maps=False)` | global-routing overflow: RUDY demand against OpenROAD's gcell capacities |
| `global_route(pos=None, verbose=True, previous=None, engine=None, timing=False, **kw)` | `(routes, stats)`: OpenROAD's gcell grid, pins and Steiner trees; `previous=routes` reroutes only the nets that moved; `engine='cugr'`: the routing engine `attar.algo.global_route`; `timing=True`: timing-driven, on the cugr engine (it implies `engine='cugr'`) ([Global routing](#global-routing)); `engine='instantgr'`: InstantGR 2.0's flow ([instantgr](instantgr.md)) |
| `add_master_shapes(lef_paths)` | the pin and OBS shapes of the cell LEFs, for masters that `resize()` or an edit added and the source did not use: `d.add_master_shapes(['cells_R.lef', 'cells_L.lef'])` before `global_route()`. Without them such pins are routed from their centers (a warning says so) and the routes can differ from those of the written design |
| `drv(pos=None)` | max slew, capacitance and fanout per pin, as OpenSTA `report_check_types` |
| `power(pos=None)` | internal, switching and leakage power per instance, as OpenROAD `report_power` |
| `timing_settings()`, `set_timing(**settings)`, `reset_timing()`, `ideal_clocks(clocks=None)` | edit the timing constraints in memory (the files stay), e.g. `s = d.timing_settings(); s['clocks']['clk']['period'] = 300; d.set_timing(clocks=s['clocks'])` |
| `propagate_clocks(clocks=None)` | time clocks through their trees (`set_propagated_clock`), with CRPR |
| `equivalents(cell, dont_use=False)`, `resize(cells, masters, check=True)`, `library()` | gate sizing within a master's equivalence class (unordered list of master names); the timer's cell library |
| `edit()` | a `with` block of netlist edits: `insert_buffer`, `clone`, `add_cell`, `add_net`, `connect`, `move`, `remove_cell`; lookups at that point of the edit: `cell(name)`, `net(name)`, `pin(name)`, `pin_net(pin)`, `pin_dir(pin)`, `master_size(master)`; no cell or net index moves; the timer follows the edit in place and the next `timing()` re-times the edited nets' cone (bit for bit a new timer; edits on clock networks, constant nets, nets an input port drives, latches, pin clock latencies, combinational loops or global-routing parasitics rebuild it: `d._timer_edit` says why) |
| `debuffer(buffers=True, inverters=True)` | remove buffers and double inversions, as OpenROAD `remove_buffers`; returns counts |
| `buffers()`, `inverters()` | the library's buffer and inverter cells, smallest first |
| `macro_grid(mac)`, `tracks()` | positions that put macro pins on tracks; `{(axis, layer): (start, step)}` |
| `set_io`, `fix_macros`, `release_macros`, `set_floorplan` | for engines: write an answer as a fact |

Attribute `pin_latency_dropped` (int, 0 on a new design): how many pin clock latencies (timing.json `pin_latency`)
netlist edits have dropped because their pins were removed (`remove_cell`); the other pins' latencies follow the
edit's renumbering. It counts the latencies the timer reads (`set_timing`'s `pin_latency` when given, else
timing.json's). An edit that drops any warns (`UserWarning`: `netlist edit: N pin clock latencies dropped`) once
its timers are released, at the caller's line; latencies dropped only from timing.json's copy that `set_timing`
overrides get a warning of their own (`... dropped from the timing.json copy, which set_timing overrides`) and are
not counted.

### TimingResult

Attributes: `wns`, `tns`, `whs`, `ths` (worst and total negative slack, setup and hold, ps; `wns` and `whs` are 0
when nothing violates), `worst_slack` (the signed worst setup slack), `violations`, `hold_violations`, `endpoints`
(pin indices). `summary()` returns a dict: `wns`, `tns`, `worst_slack`, `setup_violations`, `endpoints` (their number),
`whs`, `ths`, `hold_violations`, `exact`.

`summary()`, `report(endpoints=10, path=True, file=None)`, `path(endpoint=None)`, `endpoint_slacks()`,
`pin_names(pins)`; `pin_slack()`, `net_slack()` (every pin's and net's setup
slack; with propagated clocks without the per-path clock reconvergence credit, so a pin's can be below OpenSTA's by up to
that credit; none for a latch's enable pin); `pin_hold_slack()` (every pin's hold slack, with the same credit left out); `critical_paths(endpoints=None, violating=True, max_paths=None)` (the worst path into many endpoints at
once); `clock_arrivals()`; `limitations` (known gaps that affect this timing; `summary()['exact']` is False when
there is one).

The timer's data, read only (copies with `version` = `attar.eval.timing.sta.TIMING_DATA_VERSION`), for research code:

| call | what |
| --- | --- |
| `graph()` | levels; net, cell, launch and check arcs with their Liberty arcs; launch tags; loop-breaking and latch arcs; clock networks |
| `library()` | NLDM tables per Liberty arc, pin capacitances, `lookup(arc, slot, x, y)` |
| `arrivals(per_tag=False)` | latest and earliest arrival and slew per pin and transition (per launch tag if asked), driver loads |
| `endpoint_required()` | per setup check: required time and arrival per launch tag, slack before CRPR |
| `stages()` | the level schedule of the last run with the gate and wire delays the timer computed; the arrivals follow from them |
| `parasitics()`, `trees(nets=None)` | wire capacitance, pi model and Elmore delays per net; the placement parasitics' Steiner trees |

### DrvResult, PowerResult

`d.drv()`: `summary()` (per rule: violations, worst slack and pins checked), `violators(kind='slew' | 'capacitance' | 'fanout')`
(`[(pin, value, limit, slack)]`, worst first), `report(file=None, max_count=5)`.
`d.power()`: `summary()` (internal, switching, leakage, total in W, and the total per `report_power` group), `instances()` (`{instance: (internal,
switching, leakage, total)}`), `report(file=None)` (as `report_power`).

## Global routing

`d.global_route(**kw)` = `attar.eval.route.global_route(d, pos=None, adjustment=None, layers=None, iterations=30,
batches=8, margin=10, via=2.0, pres=0.5, pres_grow=1.2, pres_max=100, hist=1.0, la_batches=64, la_step=0.5,
la_iterations=10, la_chunk=10, device=None, verbose=True, previous=None, max_changed=0.3)`. `adjustment` and
`layers` default to the design's (ORFS: its fastroute.tcl); `iterations` .. `hist` drive the negotiated rip-up;
`la_*` the layer assignment (chunks of at most `la_chunk` gcells); `previous=` reroutes only the nets with a pin in
another gcell or layer (a full route when more than `max_changed` of the nets changed). It is the evaluation
router: aligned with OpenROAD's grt so that its overflow, wirelength and slacks score a placement as OpenROAD's would.
`engine='cugr'` runs the global routing engine `attar.algo.global_route` instead (below), to change the routes
rather than score them; `previous=` is the evaluation router's only (a ValueError with `engine='cugr'`).
`engine='instantgr'` runs `attar.algo.instantgr.global_route`, InstantGR 2.0's flow ([instantgr](instantgr.md)); no
`previous=` either, and no `timing=` (a ValueError with either).
`timing=True` runs the timing-driven cugr engine (`attar.algo.tdgr.route`, below); it implies `engine='cugr'`, and
`engine='pattern'` with it is a ValueError.

Returns `(routes, stats)`. stats: `wirelength_um` (as grt reports it), `vias`, `branches`, `nets_routed`,
`overflow_initial`, `overflow_2d`, `overflow_3d`, `iterations`, `la_rounds`, `trees_flute` (nets whose tree
OpenROAD would rebuild with FLUTE), `engine`, `incremental`, `nets_rerouted`, `tile`, `grid`, and `seconds`,
`seconds_capacity`, `seconds_tree`, `seconds_2d`, `seconds_layers`.

`GlobalRoutes` (`attar.eval.route`): `seg` (S, 6: x0, y0, l0, x1, y1, l1, dbu and routing level), `seg_net`, per pin
`pin_pt`, `pin_grid`, `pin_layer`; `routed()`, `wirelength(tile, per_net=False)`, `vias()`. Time them with
`d.timing(routes=routes)`. OpenROAD's own routes: `route.read_segments(d, path)` (its `write_global_route_segments`)
with `route.read_shapes` + `route.pins_from_shapes` or `route.read_pin_locations` for its pins.

## Evaluator

`attar.Evaluator(design, fast=False, compile=False)`. Every metric takes optional positions `pos` (`displacement` and
`hpwl_batch` require them).

| method | returns |
| --- | --- |
| `hpwl(pos)`, `hpwl_batch(P)`, `hpwl_per_net(pos)` | exact HPWL; of a batch (B, N, 2); per net |
| `star_wirelength(pos)`, `steiner_wirelength(pos)` | star model; rectilinear Steiner estimate |
| `rudy(pos)`, `density_overflow(pos)` | congestion and density |
| `legality(pos, per_cell=False, ignore=None)` | counts (wrong_rail, off_row, outside_rows, off_site, overlapping, pdn_blocked), `legal_checked` (the rules Attar checks hold), `unchecked` (the design's rules it does not check) and `legal` (True / False / None: unknown) |
| `pin_access(pos=None, per_pin=False, per_cell=False)` | signal pins the router cannot reach past the PDN (facts `pdn`, `tracks`); any PDK ([validation](validation/pin_access.md)) |
| `displacement(pos, ref=None, cells=None)` | per-cell move from `ref`, as OpenROAD dpl reports it |
| `evaluate(pos, metrics=(...))` | a report dict |
| `status(show=False)`, `available()`, `missing(metric)` | which metrics the design's facts allow |

## attar.algo

| function | key arguments |
| --- | --- |
| `global_place(d, target_density=0.9, stop_overflow=0.07, max_iters=2000, bins=None, seed=0, verbose=True, log_every=50, snapshot='naive_gp', graphs=True, movable=None, macro_halo=0, routability=False, route_args=None, extra=None, callback=None, callback_every=1, precond='net_weight', deterministic=False)` | `extra(pos) -> (value, grad)` adds an objective term; `callback(it, pos[, info])` may change `d.n_weight` (used from the next evaluation) or stop; `deterministic=True` repeats on the GPU (slower) |
| `legalize(d, cells=None, incremental=None, method=None, pin_access=True, ...)` | Abacus by default (`'columns'` without g++); incremental when `cells` is given or most cells are legal; `pin_access=False` keeps only OpenROAD dpl's PDN rule |
| `detailed_place(d, ops=('gs', 'vs', 'ro', 'flip'), passes=10, tol=0.01, window=3, seed=1, pin_access=True)` | OpenROAD dpo's global swap, vertical swap, reordering and flipping, batched; stays legal and keeps pins reachable |
| `place(d, target_density=None, gp_args=None, lg_args=None, macro_halo=0)` | `global_place` + `legalize` |
| `cts(d, leaf_size=20, fanout=8, target_slew=None, buffers=None, balance_rounds=None, tol=2.0, min_sinks=2, max_diameter=50.0)` | buffered clock trees on the ideal clock nets, balanced on the propagated-clock timer |
| `global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, **params)` | cugr, the global routing engine: `(routes, stats)` (below) |
| `tdgr.route(d, pos=None, verbose=False, max_rip=None, **params)` | timing-driven cugr (`d.global_route(timing=True)`): `(routes, stats)` (below) |
| `floorplan(d, utilization=None, aspect_ratio=1.0, io_pitch=None, halo=None, packing=False, packing_args=None)` | `make_die` + `place_io` + `place_macros` |
| `make_die(d, utilization, aspect_ratio=1.0)` | die and rows |
| `place_io(d, pitch=None, margin=None, mode='auto')` | IO pins on the boundary (`'nets'` or `'order'`) |
| `place_macros(d, halo=None, target_density=0.9, legalizer='auto', packing=False, packing_args=None, **gp_args)` | GP, then macros legalized by LP on their track grid; `packing=True`: B*-tree packing for block-level designs |

`global_route` (`d.global_route(engine='cugr')`): cugr, a CUGR / CUGR 2.0-style 3D global routing engine on the
evaluation router's gcell grid, capacities, pins and Steiner trees: per net batch a layer DP over L / Z paths of each
tree edge (wires and vias priced per layer), negotiated rip-up and reroute, then maze routing (new trees) for the nets
still over capacity; it returns the state of the lowest overflow seen, as `(routes, stats)` in `d.global_route()`'s
format (`d.timing(routes=routes)` times them). Much lower overflow and fewer vias than the evaluation router; not
timing-driven (its detours can lengthen a critical net; `timing=True` below is). Its params: `batches=256,
iterations=30, rrr_batches=32, margin=10, zk=21, wl=1.0, via_cost=1.5, short_cost=5.0, slope=1.0, via_area=0.1,
hist=0.3, pres=1.0, pres_grow=1.15, pres_max=1000, maze_rounds=16, maze_iterations=10, maze_margin=10, maze_grow=4,
maze_margin_max=160, maze_states=1 << 23, maze_workers=16, maze_batches=64, stall=5, maze_from_best=True, maze_patience=3, maze_stall=4,
maze_slack=2.0, maze_time=None, first_zk=0, alpha=None, chunk=1 << 24, rrr_batching='hash', seed=0, timing=None, keep_state=False, warm=None,
reselect=0, reselect_kw=None, hotspot=False, hotspot_params=None` (in the order of the signature; see its docstring;
`maze_slack` stops the maze once a round brings no new lowest overflow and the time since the last lowest exceeds
`maze_slack` times the time to reach it, `maze_time` caps the maze in seconds, `maze_margin_max` caps its window's margin in gcells; None: no cap; `reselect=8` adds up to 8 rounds of
net-level concurrent rerouting after the maze where overflow remains, `attar.algo.cugr_reselect`: never more
overflow than without it, nor more wirelength or vias unless `reselect_kw={'tol': None}` drops that guard; at most `reselect_kw={'max_nets': 50000}` nets per round, those with the most overflow). On a GPU its DP, costs, commits and maze
run as Triton kernels; without Triton, or on the CPU, the same algorithm runs in torch (the maze in CPU processes). No
incremental mode. stats add `nets_ripped`, `nets_mazed`, `maze_best`, `maze_seconds`, `restores`, `tree_nodes`, `seconds_rrr`,
`seconds_maze`, `seconds_maze_layers`, `seconds_routes`; with `reselect`, `reselect` (per round) and `seconds_reselect`.

`tdgr.route` (`d.global_route(timing=True)`): timing-driven global routing on the cugr engine. Plain cugr runs first
(its state kept) and its routes are timed (`d.timing`); each sink pin gets a criticality weight from its slack. cugr
then routes again from that state: the nets with a sink of weight `warm_w` or more are ripped up, and each of their
wires and vias also costs `lam` x its first-order change of the sinks' weighted Elmore delay (per-layer r and c, via
resistance, the driver's Liberty resistance); their trees are picked among Prim-Dijkstra candidates by that delay
plus length. Its params: `lam=10, k=10, b=0.5, tns=0.5, decay=0.8, alpha_crit=(0, 0.45, 0.6, 0.8, 1), alpha_w=0.5,
alpha_pick=True, alpha_sink=(1.0,), warm_w=0.5, via_cost=2.5, congested=1e-4, guard=True, guard_skip=1e-4,
max_rip=None`, plus cugr's. `congested`: where the plain run's overflow is above that share of its vias, plain cugr
also routes at its own via cost (1.5) and the plain run of the lower overflow is returned (never above
`engine='cugr'`'s; its WNS can differ from cugr's when the 2.5 run wins); `guard`: the timed run's overflow is kept
at most the plain run's; `max_rip`: at most that share of the nets ripped up (fewer vias where many nets are
critical, e.g. 0.25). stats add `timing_guard`, `timing_congested`, `timing_gate` and `timing_critical_nets` when
those acted. Needs the design's timing (Liberty, SDC, RC): checked before any routing (`MissingFacts`). Designs
without per-layer RC (e.g. ICCAD 2015 superblue): routed parasitics have no wire RC, as in OpenROAD, so wires carry
no timing cost there; nets made critical by cell delay are still ripped up and routed again from the plain run's
state, with their alpha-picked trees and the via terms where the design gives cut resistances, so the routes can
differ from plain cugr at `via_cost=2.5` (the overflow guard holds as everywhere). A WNS between about -0.7 ps and 0
counts as met (the weights' normaliser is at least 1 ps: no pin reaches `warm_w=0.5`): the plain run is returned,
`stats['timing_critical_nets'] = 0`.

`hotspot=True` (`hotspot_params={...}`; not `pos`, `adjustment`, `layers` or `capacity`, which are the routing's own:
ValueError before routing, for every engine): when overflow remains, `attar.algo.hotspot.repair` runs on cugr's routes (also
callable on its own, `repair(d, routes, pos=None, adjustment=None, layers=None)`, on any router's routes): the overflowing gcell
edges grouped into disjoint regions; per region its nets on full edges re-solved inside it (pins and border crossings
fixed, layers kept) by an integer program over candidate trees (negotiated rerouting and column generation): least
overflow first, then vias and wire; rounds while the overflow goes down, the regions growing. Never more overflow,
and a region keeps its routes unless it gets better in that order (exact overflow, then via_weight x vias + wire of
its changed nets; at a tie it keeps them);
routes without overflow are returned as they are (bit for bit). numpy / scipy >= 1.10 only (`scipy.optimize.milp`), regions
in worker processes (`workers`, default `max(1, torch.get_num_threads())`, each using about one core; they are spawned, so a
script that runs it keeps its top-level code under `if __name__ == '__main__':`). Its params: `rounds=12, margin=3, max_side=24,
max_nets=400, grow=1.6, grow_steps=2, min_gain=0.01, time_budget=None, cand_rounds=12, min_rounds=3, cg_rounds='auto',
slack=1, via_weight=2, time_limit=20.0, hist=1.0, pres=1.0, pres_grow=1.5, workers=None, seed=0, wl_cap='auto',
cap_nets=10000, cap_gain=0.02, work_limit=50, work_budget='auto', region_time=None, cg_pieces=4000, cg_tol=0.02`.
**Deterministic by default**:
`work_limit=50` stops each integer program after 50 branch-and-bound nodes, the LPs run to their end, column
generation runs only on small repairs (`cg_rounds='auto'` with `work_limit`: 10 rounds when the first round with
regions re-solves fewer than `cg_pieces=4000` pieces (an int >= 0), counted before solving it and only up to
`cg_pieces`, else none, since on many pieces it takes most of the time), each region's stopping early once a round's
new columns lower its LP objective by less than `cg_tol=0.02` (>= 0) of it; the objective is the program's whole
weighted one, overflow at weight 1000 plus vias and wire, not the overflow alone. `cg_rounds` is 10 without
`work_limit`; an int >= 0 sets the rounds; `cg_rounds=0` gives 1.1.5-1.1.7's routes, `cg_tol=0` runs the column
generation to its end. How the two defaults were chosen: both are budgets, like `work_limit`, set on validation
designs. `cg_tol=0.02` is the only one of 0, 0.001, 0.005 and 0.02 that kept nangate45 bp_be_top / bp_multi_top /
swerv_wrapper within 1.2x of the wall-clock mode's time. `cg_pieces=4000` lies in the gap between 2781 and 6802
first-round pieces of the 28 designs in the 1.1.8 table of docs/validation/global_routing.md: any value from 2782 to
6802 gives the same routes on all of them. A knob that would be ignored raises ValueError: `cg_tol` with `work_limit=None` or
`cg_rounds=0`, `cg_pieces` unless `cg_rounds='auto'` with `work_limit`; so do invalid values. `stats['cg_rounds']`
and `stats['pieces_first']` say what was chosen: pieces_first is the count (at least `cg_pieces` when it reached
it), None unless `cg_rounds='auto'` with `work_limit` counted it; without overflow `cg_rounds` is 0; under the timing
guard it is decided once, on the first try. No
decision reads the clock, so the same input gives the same routes under any load (within one CPU
architecture; x86 and aarch64 can differ). `work_limit=None` is the opt-in wall-clock mode: `time_limit` seconds per
program, `time_budget` ends the rounds (with `work_limit` set, `time_budget` raises ValueError), `region_time=T` (default None) gives each region T seconds in all, its
negotiation at most 0.4 T (checked between nets: it overruns by one Steiner tree at most), the column generation (its
LPs and pricing, half at most) and the two programs share the rest (a bound up to HiGHS's 0.5 s floor per program;
with `work_limit` set, `region_time` raises ValueError); a loaded machine can then give other routes, and no setting gives 1.1.4's routes bit for bit
(`region_time=None` is only the closest: the faster negotiation changes the programs' time). `work_budget='auto'`: 300000 with `work_limit` (no new round once the rounds
so far re-solved that many pieces; one budget for all the timing guard's tries), None (no limit) in the wall-clock
mode; a number or None sets it in either mode (another string raises ValueError). Default (`work_budget` 300000) vs the wall-clock mode `work_limit=None, region_time=20` (`work_budget` None), GB10,
cugr's seed-0 routes, overflow / seconds (measured on 1.1.5): pci_bridge32_b 116 / 3.8 (116 / 5.7), des_perf_a 7637 / 68 (7483 / 181),
matrix_mult_b 4917 / 316 (5128 / 263), edit_dist_a 67687 / 404 (65766 / 476); the default's overflow on 1.1.9:
116, 7638, 4911, 67640 ([validation](validation/global_routing.md), 1.1.9 table). `wl_cap='auto'` with `work_limit` set: when the first round re-solves 10,000 (region,
net) pairs or more, the rounds from the first on let no re-solved piece get longer, until one of them lowers the
overflow by less than `cap_gain=0.02` of it; then uncapped rounds; else no cap. `wl_cap='auto'` with
`work_limit=None`: when 20 rounds at the first round's pace would exceed `time_budget` (from the first round when
it re-solves 10,000 pairs or more), rounds that let no
re-solved piece get longer (much faster on large designs) until they slow down, then uncapped ones; without a
`time_budget`, no cap. `wl_cap` a number: that cap throughout; `None`: no cap (`wl_cap`: 'auto' or a number,
`cg_rounds`: 'auto' or an int >= 0; another string raises ValueError). Timing (`timing='auto'`, the default): on a design with static timing the routes are timed first and
the nets with a critical sink (`freeze_w=0.5`, tdgr's pin weights) keep their routes; if the repaired routes' WNS / TNS
are still worse (beyond `timing_tol=1` ps, TNS + 1%), it repairs again with more nets frozen (`timing_steps=(0.05,
0.005)`), else keeps the routes; without static timing it repairs timing-blind, while `timing=True` raises
`MissingFacts`; `timing=None`: timing-blind. `global_route(timing=True, hotspot=True)` repairs after the
timing-driven routing. stats then hold the repaired routes' overflow, vias and
wirelength, and `stats['hotspot']` its own (`overflow_3d_before`, `nets_changed`, `seconds`: with the timing guard
all its tries and timing runs; `rounds`: per round its regions, nets changed, overflow, pieces, LP bound, slowest
region's seconds and `cg_rounds_max`, the most column generation rounds a region ran). `hotspot_params` are the
repair's parameters (`verbose` too, else the router's); given without `hotspot=True`, or setting `pos`,
`adjustment`, `layers` or `capacity` (the routing's), they raise ValueError. The default
engine takes it too: `d.global_route(hotspot=True)` repairs the pattern router's routes the same way (same
`hotspot_params`; the router's own stats such as `incremental`, `nets_rerouted`, `overflow_initial`, `la_rounds`
describe the routing before the repair); the repaired routes carry no incremental state (`previous=` with them routes in full).

Each engine checks its facts first and writes its answer back into the design (`global_route`: returns its routes).

## attar.algo.opt

Timing optimization of a placed design with a cell library: `from attar.algo.opt import GreedySizer, ...`. Only
`relocate_critical` and `place_cells` move cells; what they move, what grows or is inserted takes free sites, so rows stay free of
overlaps. The engines are judged by the timer, the design rules and the power model of `attar.eval`; hold slack is
looked at by `useful_skew` and `schedule_skew` only.

| function | what |
| --- | --- |
| `GreedySizer(d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False, frozen=None, slew_weight=0.3, drv_weight=2.7, max_paths=200000, log=None)` | gate sizing by batches of moves within the equivalence classes; a batch stays only when the objective rises and slew plus capacitance violations do not increase. `objective(metrics, base)` replaces the weighted sum; `exclude`: masters never chosen; `frozen`: bool mask of cells |
| `.run(iters=200, batch=None, time_limit=None, slack_margin=None, min_gain=1e-6, phases=('timing', 'power', 'timing'), base=None)` | returns `{'base', 'final', 'gain', 'seconds', 'history', 'changes'}`; `base`: the metrics improvements are relative to (default: at the start) |
| `.changes()` | `[(instance, new master)]`; the design has them already |
| `LRSizer(d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False, frozen=None, tau=3.0, sigma=1.5, margin=3.0, tau_up=3.0, margin_up=5.0, trust=0.25, trust_abs=5.0, log=None)` | gate sizing by Lagrangian relaxation: every cell rates all masters of its class at once by what they cost in TNS and power, and many cells change together; kept, `.changes()` and arguments as `GreedySizer`. `.run(iters=60, batch=None, time_limit=None, eps=1e-3, patience=6, base=None)` |
| `DiffSizer(d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False, frozen=None, clock=False, steps=100, lr=0.3, t0=1.0, t1=0.05, keep=0.9, prox=2.0, tau=2.0, tau_tns=2.0, limit_weight=1.0, internal=0.5, log=None)` | differentiable gate sizing: every cell holds a softmax over its masters, and Adam lowers a smooth model of TNS, power and the limits for all cells together; kept, `.changes()` and arguments as `GreedySizer`. `clock=True` sizes clock buffers too, for setup only. `.run(rounds=8, time_limit=None, min_gain=1e-5, base=None)` |
| `DiffSTA(d, res=None, exclude=(), dont_use=False, frozen=None, clock=False, tables=None, space=None)` | the smooth timing model below it, for objectives of your own: `.start` (cells, candidates) one-hot weights of the present masters, `.allowed`; `.forward(W, tau=0)` -> arrival, slew, change of load; `.slack(arrival, slew)`, `.tns(arrival, slew, tau=0)`; `.value_and_grad(W, f, tau=0)` with `f(W, arrival, slew, load)` in torch; `.one_hot(choice)`. It equals the timer at the present masters and predicts the change elsewhere |
| `repair_drv(d, start=None, known=None, exclude=(), dont_use=False, frozen=None, trials=60, log=None)` | max slew and capacitance violations repaired by gate sizes: a cell goes back to its master in `start` (a copy of `d.raw['c_master']`) or the driver takes a wider one; a batch stays only when the violations get fewer, or as many with less excess. Does not look at slack or power. Returns `{'before', 'after', 'restored', 'upsized', 'trials'}` |
| `tns_multipliers(res, tau=3.0, sigma=1.5, margin=3.0, split=True, graph=None, delay=None)` | what a ps of delay costs in TNS, from a timing result: `Multipliers(pin, cell_arc, launch_arc)`, by pin and by arc of `res.graph()` |
| `measure(d, power=True)` | `(TimingResult, PowerResult, metrics)`, the second `None` with `power=False`; metrics: `tns`, `wns` (ps), `drv` (max slew + capacitance violations: the engines let no step raise this sum, but one kind can be traded for the other), `hpwl` (um), `power`, `leakage` (W) |
| `improvement(m, base, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0)` | the default objective: the weighted sum of the relative improvements |
| `buffer_heavy_nets(d, master, min_load, group=40, rounds=3, max_slack=None, max_nets=None, clock=False)` | nets with a load over `min_load` fF: their sinks in clusters of about `group`, each behind a buffer `master`; again on what is still heavy |
| `isolate_noncritical(d, master, margin=150.0, group=40, min_fanout=16, max_nets=None, clock=False)` | on nets with a critical driver, the sinks with more than `margin` ps of slack above the driver's go behind buffers |
| `isolation_plans(d, res, margin=150.0, group=40, min_fanout=16, clock=False)`, `insert_plans(d, plans, master=None, clock=False)` | the plans of the latter, `{driver pin: [Plan(loads, xy, master)]}`; any plans put into the netlist, one buffer each; `master`: for plans that name none |
| `choose_isolation(build, settings, shares=(0.1, 0.25, 0.5, 1.0), tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, log=None)` | tries settings of `isolate_noncritical` on designs from `build()`, each on all its nets and then net by net, and returns `(plans, stats)` of what measured best; `[]` when nothing helps. Insert them with `insert_plans(d, plans)`, and with `clock=True` there too when a setting has it |
| `useful_skew(d, masters=None, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, hold_loss=0.0, bound=100.0, min_shift=3.0, bin_width=6.0, group=8, rounds=2, base=None, time_limit=None, log=None)` | delay buffers on the clock pins of late registers, on a clock tree timed as built; `([Buffer], stats)`. Each stays only when it is measured to pay; hold gets at most `hold_loss` ps worse (`None`: hold is not looked at) |
| `schedule_skew(d, bound=100.0, step=5.0, iters=150, min_step=0.5, hold_loss=0.0, log=None)` | how much later each register's clock should come: `(clock pins, shifts in ps, stats)`; the design does not change |
| `relocate_critical(d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, displacement_weight=0.0, origin=None, frozen=None, max_cells=200, rounds=2, max_rows=2, verify=2, base=None, time_limit=None, log=None)` | critical cells one by one to the free spot that is measured best; clock network, registers, fixed cells and macros stay |
| `attar.netlist.buffer_pins(d, master)` | `(input pin, output pin, inverting)` of a buffer or an inverter, `None` for any other master |
| `attar.netlist.mark_clock_nets(d, nets)` | mark nets USE CLOCK, as `useful_skew` and `algo.cts` do with theirs: edits leave them alone, `d.export` writes it; the next `timing()` builds the timer again |
| `RowSpace(d, skip=())` | the rows' free space: `room`, `fits(c, w)`, `resize(c, w)`, `find(x, y, w, max_rows=40)`, `spots(x, y, w, max_rows=2, per_row=2)`, `occupy(r, x, w, cell=-1)`, `release(cell)`; `c`: a cell, `w`: a width, `r`: a row |
| `place_cells(d, cells, targets=None, max_rows=40)` | cells one row high onto the nearest free sites; no other cell moves |

```python
import attar
from attar.algo.opt import GreedySizer, isolate_noncritical, measure

d = attar.load('after_fp/iccad2025/des')
s = GreedySizer(d)
stats = s.run()
print(stats['gain'], stats['base'], stats['final'], len(s.changes()))
d.export('sized.def')

d = attar.load('after_fp/iccad2025/fpu')
before = measure(d)[2]
isolate_noncritical(d, 'BUFx4_ASAP7_75t_SL')              # d.buffers() lists the library's buffers
print(before, measure(d)[2])                              # TNS -5875 -> -3234 ps, power +0.2 %, 48 buffers
```

The buffer functions return `[Buffer(cell, net, master, loads)]`. They insert what they are asked for and undo nothing:
measure before and after. They leave clock nets alone (`algo.cts`), as `d.edit().insert_buffer` does, and the sizer the
cells of the clock network; only `useful_skew` puts buffers there.

**Defaults.** The weights are neutral: 1 % of TNS, power or HPWL counts the same. The others were chosen
on ICCAD 2025 designs (ASAP7) by the best sum or mean of `improvement()`, and are used for every design:

| default | designs | compared |
| --- | --- | --- |
| `slew_weight=0.3`, `drv_weight=2.7` | aes, des, des3, mc_top, tv80s | 0, 0.15, 0.6; 1 (as good), 5 (worse). 2.7 is a fit to single moves on aes, mc_top and tv80s |
| `margin=150`, `min_fanout=16` | those, ac97_top, aes_cipher_top, fpu, pci_bridge32 | 20 to 300 ps; 4 to 32 sinks. fpu gains 0.43, the others 0 to -0.02 |
| `group=40` | the same nine with their buffers removed | 10, 20 (as good), 80 |
| `tau_up=3` | aes, des, des3, fpu, mc_top, tv80s, orfs_asap7/aes | 1.5, 6 |
| `tau=3`, `sigma=1.5`, `margin=3`, `margin_up=5`, `trust=0.25` | aes, des, des3, orfs_asap7/aes | half and twice, margins 0 and twice: all within 3 % of the sum |
| `lr=0.3` | the eight of the table below | 0.2 (2 % less), 0.4 (as good), and with 150 or 200 `steps` at 0.2 or 0.3 (less than 1 % more, for up to twice the time) |
| `keep=0.9` | the same eight | at `lr=0.2`: 0.35 (6 % less), 0.5, 0.7, 0.85, 0.95 (1 to 3 % less) |

Six designs that had no part in the choice (ac97_top, aes_cipher_top, pci_bridge32, asap7 picorv32 and riscv32i, nangate45
picorv32) agree on `lr` (0.3: 3 % more than 0.2) but not on `keep`: there 0.35 to 0.9 are within 1 %.

`slack_margin`, `trust_abs`, the `iters` and `patience` of `LRSizer.run` and the other arguments of `DiffSizer` were not tuned
(for `prox` 0.5 and for `tau`, `tau_tns` 0.5 ps the sum moved by less than 1 %). `min_load` and `master` have no default, since they depend on the library.

`bound`, `min_shift`, `bin_width`, `group` and `rounds` of `useful_skew`, `max_cells`, `rounds`, `max_rows` and `verify` of
`relocate_critical` and the `shares` of `choose_isolation` were set by hand and not tuned.

**Cost.** `GreedySizer` times the whole design for every batch it tries, and computes its power for every batch that may
stay, so the time is the number of trials (200 to 1,100) times a time that grows with the cells. On a CPU with 2 threads:
30 s for iccad2025/des (2.5k cells, gain 0.07), 5 min for iccad2025/aes (4.8k, 0.21), 12 min for orfs_asap7/aes (12.8k,
1.23, of which 1.17 after 4 min), and about 6 s a trial for iccad2025/ariane (106k). It is not for millions of cells;
`time_limit` ends it early with the best design so far. The buffer functions time the design once a round:
`isolate_noncritical` takes 2.7 s on ariane and 0.6 s on iccad2025/fpu (22k), `buffer_heavy_nets` 14 s for 2402 buffers on
ariane (`min_load=30`). Clustering also grows with the square of the sinks of one net.

`buffer_heavy_nets(clock=True)` splits clock nets too. It is for a clock net that has no tree at all, as in
iccad2025/netcard_fast, where one driver has 84,025 registers and nearly every pin breaks its max slew. There 858 buffers
(`BUFx4_ASAP7_75t_SL`, `min_load=150`, `group=100`) take TNS from -345.6 us to 0, total power from 1.67 to 0.067 W, and max slew
violations from 84,028 to 191, in 50 s on a CPU with 2 threads. Total negative hold slack goes from -1,513 us to -0.79 us and the worst from -36.5 to -0.44 ns:
better, but 13,746 of 84,733 endpoints still fail hold. It balances nothing, so measure hold on your design; `algo.cts` builds a
tree.

`isolate_noncritical(clock=True)`, or `clock=True` in a setting of `choose_isolation`, does the same for isolation. On a clock net
it is useful skew in one step: registers that launch paths with slack to spare get their clock later. It spends hold slack
without looking at it, where `useful_skew` has a limit. Its time grows with the square of the clock net's sinks: on `netcard_fast`
(84,025 sinks on one net) 72 s on a CPU with 2 threads, against 14 s without clock nets, and `choose_isolation` pays that for each such setting. Below, the `buffers` stage of
[examples/iccad2025](../examples/iccad2025/) on the designs as given (settings by trial, then sizing, at most 15 min), with and
without clock nets; total negative hold slack in ns:

| design | gain, data nets only | hold | gain, clock nets too | hold |
| --- | --- | --- | --- | --- |
| des | 0.073 | -1.7 -> -2.6 | 0.727 | -1.7 -> -6.9 |
| des3 | 0.120 | 0.0 -> 0.0 | 0.138 | 0.0 -> -2.1 |
| aes | 0.917 | -6.6 -> -2.2 | 1.111 | -6.6 -> -8.7 |
| mc_top | 0.668 | -32.6 -> -10.0 | 1.020 | -32.6 -> -36.5 |
| ac97_top | 1.202 | -138.6 -> -11.9 | 1.398 | -138.6 -> -35.7 |
| pci_bridge32 | 1.696 | -911.3 -> -32.4 | 1.713 | -911.3 -> -60.0 |
| aes_cipher_top | 0.828 | -19.2 -> -8.6 | 0.854 | -19.2 -> -14.6 |
| fpu | 0.751 | 0.0 -> 0.0 | 0.835 | 0.0 -> 0.0 |
| tv80s | 0.237 | -0.3 -> -0.5 | 0.237 | -0.3 -> -0.5 |

`DiffSizer` takes 100 steps a round, up to 8 rounds, and at most 8 timings after each. A step is one pass forward and one back
over the timing stages: its time grows with cells x candidates, and on a GPU with the number of stages too. On a DGX Spark
(GB10): 0.04 s for iccad2025/aes, 0.17 s for iccad2025/fpu (22k cells, 352 stages), 1.3 s for iccad2025/ariane (106k). GPU
memory: 3.8 GB on fpu and 14.5 GB on ariane, so about 100k cells is the limit of a 16 GB GPU with a library of 84
candidates per cell (ASAP7); `exclude` lowers it. The whole run on ariane
takes 8.7 min there and gains 1.00.

**Which sizer.** `DiffSizer`, then `GreedySizer` with a `time_limit` for the last percents. Gain (`improvement()`, higher is
better) and time, default arguments, all on one DGX Spark (GB10); CPU: 2 threads on its fast cores:

| design | cells | `LRSizer`, CPU | `GreedySizer`, CPU | `DiffSizer`, CPU | `DiffSizer`, GPU | `LRSizer`, then `GreedySizer` for at most 120 s, CPU | `DiffSizer`, then `GreedySizer` for at most 120 s, CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iccad2025/des3 | 2.5k | 0.107, 15 s | 0.131, 53 s | 0.234, 231 s | 0.232, 26 s | 0.120, 73 s | 0.238, 331 s |
| iccad2025/des | 2.5k | 0.053, 4 s | 0.073, 30 s | 0.185, 59 s | 0.178, 10 s | 0.073, 37 s | 0.199, 109 s |
| iccad2025/tv80s | 3.8k | 0.173, 69 s | 0.156, 364 s | 0.292, 123 s | 0.297, 34 s | 0.215, 199 s | 0.298, 241 s |
| iccad2025/aes | 4.8k | 0.299, 20 s | 0.209, 297 s | 0.486, 156 s | 0.489, 33 s | 0.363, 146 s | 0.504, 284 s |
| iccad2025/mc_top | 5.7k | 0.430, 21 s | 0.067, 211 s | 0.604, 189 s | 0.608, 41 s | 0.454, 144 s | 0.605, 297 s |
| orfs_asap7/aes | 12.8k | 0.998, 8 s | 1.231, 728 s | 1.250, 685 s | 1.249, 68 s | 1.148, 137 s | 1.257, 797 s |
| orfs_nangate45/ibex | 14.8k | 0, 3 s | 0.010, 46 s | 0.009, 80 s | 0.008, 12 s | 0.010, 51 s | 0.011, 118 s |
| iccad2025/fpu | 22k | 0.776, 167 s | 0.741, 642 s | 1.069, 250 s | 1.076, 52 s | 0.833, 305 s | 1.092, 382 s |

`DiffSizer` gains the most on all of them but ibex, which meets timing and has little power to save; there `GreedySizer` is
slightly ahead. The defaults of `DiffSizer` were chosen on these eight designs. `LRSizer` before or after it adds nothing
(0.01 in the sum of the gains). Without a GPU and in a hurry, `LRSizer` is 1.5 to 90 times faster than `DiffSizer`; it gives up
when TNS is met, with no power saved. On iccad2025/ariane (106k) it gains 0.86 in 7.1 min, 16 s a trial: each trial times the
design and computes its power, and after an accepted one every cell is rated, so its time too grows with cells x trials (5 to
60). `GreedySizer` is slower on a GPU than on the CPU.

No sizer looks at hold slack: `DiffSizer` took the total
negative hold slack of iccad2025/aes from -6.6 to -12.6 ns. Look at `ths` before and after.

```python
first = DiffSizer(d).run()
stats = GreedySizer(d).run(base=first['base'], time_limit=120)   # gain over the design as it was before both
```

**Skew, relocation, isolation.** Gain (`improvement()`, relative to the design as given) and time of each engine alone,
and what it adds after `DiffSizer` and 120 s of `GreedySizer`. CPU, 2 threads on the fast cores of a DGX Spark (GB10);
default arguments, `choose_isolation` with six settings (`BUFx2`, `BUFx4`; `margin` 30, 80, 150; `min_fanout=4`). Beside
each gain of `useful_skew`: the total negative hold slack before and after, in ns.

| design | `useful_skew` alone | hold, ns | after sizing | hold, ns | `hold_loss=None` alone | hold, ns | after sizing | hold, ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| iccad2025/des3 | 0.018, 167 s | 0.0 -> 0.0 | 0.002, 158 s | 0.0 -> 0.0 | 0.250, 210 s | 0.0 -> -6.4 | 0.215, 259 s | 0.0 -> -6.7 |
| iccad2025/des | 0.286, 32 s | -1.7 -> -1.7 | 0.097, 19 s | -2.7 -> -2.7 | 0.972, 19 s | -1.7 -> -4.2 | 0.545, 87 s | -2.7 -> -4.0 |
| iccad2025/tv80s | 0.166, 680 s | -0.3 -> -0.3 | 0.066, 582 s | -0.5 -> -0.5 | 0.396, 950 s | -0.3 -> -17.8 | 0.161, 876 s | -0.5 -> -9.6 |
| iccad2025/aes | 0.748, 315 s | -6.6 -> -6.2 | 0.244, 241 s | -11.7 -> -9.8 | 0.947, 415 s | -6.6 -> -8.5 | 0.545, 624 s | -11.7 -> -7.7 |
| iccad2025/mc_top | 0.510, 592 s | -32.6 -> -30.5 | 0.261, 577 s | -40.1 -> -40.1 | 0.963, 1974 s | -32.6 -> -52.7 | 0.503, 1846 s | -40.1 -> -45.9 |
| iccad2025/fpu | 0.389, 768 s | 0.0 -> 0.0 | 0.000, 1 s | 0.0 -> 0.0 | 0.959, 464 s | 0.0 -> -3.7 | 0.000, 1 s | 0.0 -> 0.0 |

`useful_skew` spends hold slack: with `hold_loss=None` it gains the most, and the total negative hold slack grows by up
to 20 ns (iccad2025/mc_top). With the default 0 neither the total nor the worst got worse on any of them, and the gain
is what is left. No run raised the number of max slew and capacitance violations together (one kind can be traded for the
other), and none added an illegal cell. The order matters: on
iccad2025/des skew alone (0.97 with `hold_loss=None`) gains more than sizing and then skew (0.74); on fpu sizing first
leaves it nothing. It does nothing where the clocks are ideal.

| design | `choose_isolation` alone | after sizing | `relocate_critical` alone | after sizing |
| --- | ---: | ---: | ---: | ---: |
| iccad2025/des3 | 0.015, 7 s | 0.002, 8 s | 0.011, 174 s | 0.013, 213 s |
| iccad2025/des | 0.000, 3 s | 0.000, 4 s | 0.032, 103 s | 0.027, 118 s |
| iccad2025/tv80s | 0.026, 9 s | 0.000, 10 s | 0.011, 214 s | 0.010, 249 s |
| iccad2025/aes | 0.014, 6 s | 0.000, 8 s | 0.054, 354 s | 0.060, 364 s |
| iccad2025/mc_top | 0.013, 7 s | 0.006, 9 s | 0.005, 255 s | 0.004, 255 s |
| iccad2025/fpu | 0.498, 20 s | 0.000, 2 s | 0.194, 1437 s | 0.000, 1 s |
| orfs_asap7/aes | 0.907, 12 s | 0.000, 2 s | 0.900, 175 s | 0.000, 0 s |

`relocate_critical` gains little for its time: 0.005 to 0.06 in 2 to 6 minutes on the small designs, and 0.19 in 24 min
on fpu, where sizing gains 1.07 in 4 min and leaves it nothing. Run it last, when time is left. `choose_isolation` is
worth its seconds on fpu; elsewhere on ICCAD 2025 it gains 0.026 at most, and after sizing 0.006 at most. orfs_asap7/aes
starts with a TNS of -9 ps, so 0.9 is 8 ps there.

**Determinism.** Two runs on one machine give the same netlist and positions, bit for bit, on the CPU and on a GPU (not
with `time_limit`): the sizers' and `DiffSTA`'s float sums run in a fixed order (`attar.kernels.Rows`). The CPU and the GPU,
or two kinds of GPU, may round differently and end at different designs. `useful_skew`, `relocate_critical` and
`choose_isolation` repeat on the CPU; on a GPU that is not tested. `DiffSTA` with an `f` of your own repeats as far
as `f` does: `index_add_` in it does not on a GPU.

## Errors

| error | when |
| --- | --- |
| `attar.facts.MissingFacts` | an engine or metric lacks facts; the message lists them and how to get them |
| `attar.gpu.GPUOutOfMemory` | CUDA ran out of memory in `d.place`, `d.timing`, `d.global_route`, `d.drv`, `d.power`, `algo.global_place`, `algo.legalize` or `algo.detailed_place`; the message says where, how much was free, and the ways out (a `torch.cuda.OutOfMemoryError`) |
| `KeyError`, `FileNotFoundError` | an unknown fact, capability, metric, snapshot or design; the message lists the closest names |

## Upgrading from 1.1

1.2 moved the modules; `Design` and its methods, `attar.load`, `attar.Evaluator` and the zoo stay where they were. The old
paths give the same modules with a `DeprecationWarning`, and are removed in 1.3.

| 1.1 | 1.2 |
| --- | --- |
| `attar.naive` | `attar.algo` |
| `attar.timing` | `attar.eval.timing` |
| `attar.route` | `attar.eval.route` |
| `attar.rules` | `attar.eval.rules` |
| `attar.evaluator` | `attar.eval.evaluator` (`attar.Evaluator` still works) |
| `attar.metrics` | `attar.eval.metrics` |

Submodules move with their package: `attar.timing.sta` is `attar.eval.timing.sta`. To find what is left in your code, turn
the warnings into errors: `python -W error::DeprecationWarning your_script.py` (other packages' deprecations stop it too).

Two things to check besides the imports:

- `algo.global_route` raises `MissingFacts` on a design without the routing facts, or without a placement when `pos` is
  not given.
- Messages name the new paths. Recorded names did not change: provenance (`naive:...`), the `naive_gp` snapshot and
  `GlobalRoutes.source`.

## Where the code is

| module | what |
| --- | --- |
| `attar/design.py`, `status.py`, `facts.py` | `Design`, `load`, `zoo`; status; facts and capabilities |
| `attar/orient.py`, `cbuild.py` | cell orientations and OpenROAD's transforms; the C++ helpers' build on first use |
| `attar/netlist.py` | netlist edits and `debuffer` |
| `attar/eval/evaluator.py`, `eval/metrics.py`, `kernels.py` | metrics and shared tensor kernels |
| `attar/hub.py`, `paths.py`, `gpu.py`, `viz.py` | the zoo and downloads; GPU out-of-memory messages; `plot` |
| `attar/io/` | LEF, DEF, Bookshelf, floorplan formats, Liberty, SDC readers; `distill.py`, `export.py` |
| `attar/eval/timing/` | `sta.py` (the `Timer`: lifecycle and runs) with its parts `graph.py`, `wires.py`, `prepare.py`, `propagate.py`, `tables.py`, `clocks.py`, `result.py` (`TimingResult`); `incremental.py`, `cpu_inc.py` (cone re-timing), `inplace.py` (netlist edits), `crpr.py`, `drv.py`, `power.py`, `dmp*.py` (delay calculation), `steiner*.py`, `grpar.py` (parasitics), `sizing.py`, `ir.py`, `library.py` (the timing fact); `csrc/` C++ |
| `attar/eval/route/` | `router.py` (`global_route`), `groutes.py` (`GlobalRoutes`, OpenROAD's pin model, readers) |
| `attar/eval/rules/` | routing capacity, rail parity, PDN blockages, pin access |
| `attar/algo/` | engines: floorplan, GP, LG (Abacus in `csrc/`), DP, CTS, global routing (`cugr.py`; `cugr_triton.py`, `cugr_maze.py`: its GPU kernels; `cugr_reselect.py`: its reselect stage; `tdgr.py`: timing-driven; `hotspot.py`: the hotspot repair after routing; `instantgr/`: [instantgr](instantgr.md)) |
| `attar/algo/opt/` | timing optimization: `rowspace.py` (free sites), `sizing.py` (`GreedySizer`, the measurements, the library's tables by master), `lr_sizing.py` (`LRSizer`), `diff_sta.py` (`DiffSTA`), `diff_sizing.py` (`DiffSizer`), `repair.py` (`repair_drv`), `buffering.py`, `netbuf.py` (`choose_isolation`), `skew.py`, `relocate.py` |
| `attar/naive/`, `timing/`, `route/`, `rules/`, `evaluator.py`, `metrics.py` | the 1.1 import paths (`_alias.py`): deprecated, removed in 1.3 |
