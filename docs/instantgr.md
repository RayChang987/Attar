# instantgr: InstantGR 2.0's flow

`instantgr` is a 3D global routing engine after InstantGR 2.0 (L. Xiao, S. Lin, J. Liu, Q. Duan, T.-Y. Ho,
E. F. Y. Young, "InstantGR: Scalable GPU Parallelization for 3-D Global Routing", IEEE TCAD 45(1), 2026; the 1.0
version: S. Lin, L. Xiao, J. Liu, E. F. Y. Young, ICCAD 2024). It has CUGR 2.0's first two stages: pattern routing,
then one rip-up and DAG routing pass with trunk detours. Each runs once on conflict-free batches of nets, as in
InstantGR. The 2.0 additions are in as well: large nets split into subnets, batches made from the segments of the
nets' routing graphs, and layer changes along the DAG's edges (flexible layer transition). `instantgr` runs on
Attar's gcell grid, capacities, pins and Steiner trees (those of the evaluation router, aligned with OpenROAD's grt)
and returns `(routes, stats)` in `d.global_route()`'s format.

The public InstantGR code (github.com/cuhk-eda/InstantGR) is the 1.0 version. The 2.0 parts here follow the TCAD
paper.

```python
import attar

d = attar.load('after_fp/ispd2018/test1')
routes, stats = d.global_route(engine='instantgr')           # or attar.algo.instantgr.global_route(d)
print(stats['overflow_3d'], stats['wirelength_um'], stats['vias'])
d.timing(routes=routes)                                       # global-routing parasitics
```

## Flow

0. **Subnets.** A net with more than `split` pins (12, as InstantGR 2.0) is cut into subnets of about that many
   pins. Its tree (grt's) is cut bottom up: at a pin gcell, other than the root, whose part below holds `split` pins
   or more, a piece starts. The pin then belongs to both pieces: it is the root of the lower one and a leaf of the
   upper one. Each piece is then routed as a net of its own: its own batch, its own rip-up. The pieces meet at the
   shared pin's layers, as InstantGR's subnets meet at a shared pin.
1. **Pattern routing.** Every tree edge is routed as an L-shape (or a straight wire). CUGR's layer DP over the tree
   picks the layers of the edge's legs and the via stacks at its nodes. The nets are split into conflict-free batches
   (below), ranked by half perimeter, largest first. The batches are routed in reverse order (InstantGR's), each
   against the demand of the batches routed before it, all the nets of a batch at once.
2. **DAG routing (once).** The nets with a wire over an overflowing gcell edge are ripped up together and routed again
   on their routing DAGs. A DAG holds the net's tree plus, for each congested region, copies of the region's nodes on
   shifted lines (trunk detours). The regions are InstantGR's: a straight tree edge over the congestion view, or an
   L-shaped edge with a congested leg. A shift is kept when the stems grow by at most `ratio` times the trunk's length
   (InstantGR's 0.15), with about `tracks` shifts per region (InstantGR's 9). The batches come from the segments of the
   DAGs, detour copies included (InstantGR 2.0: the augmented DAG's segments). The layer DP over the DAG picks per net
   its new tree and layers, with flexible layer transitions (below).

The routes are the state at the end: one pass of each stage, no "best state" kept.

**Batches (InstantGR 2.0).** A net's routing graph is a set of segments: per tree or DAG edge, the horizontal sides
of its box (rows y0 and y1 over x0..x1) where it spans columns, and its vertical sides (columns x0 and x1 over y0..y1)
where it spans rows. These are the gcells the edge's two L-shapes can use. Two nets conflict when a horizontal segment
of one and a horizontal segment of the other share a gcell, or likewise for two vertical segments. A horizontal and a
vertical segment never conflict: they are on different layers. Each net goes into the first batch where it has no
conflict, in rank order (first fit). The batches are built one at a time by InstantGR 2.0's commit-check rounds:
- the nets left commit their gcells, and each gcell goes to the lowest-ranked net that wants it;
- a net holding all of its gcells joins the batch;
- a net that shares a gcell with one that joined is out of this batch;
- rounds repeat until no net is left for the batch.

The overlap check is exact (InstantGR 2.0's point exhaustion, with every point checked, not only the representative
end points).

**Flexible layer transition (InstantGR 2.0).** A DAG link is an L-shape: two legs and a bend. Each leg may change its
layer once, at one of its candidate points:
- the candidate points of a leg of `k` gcells lie every `d = max(k // 20, 1)` gcells, strictly inside the leg;
- the cost from layer `ls` at the leg's start to `la` at its end is that of the best point `p`: the wire up to `p` on
  `ls`, the via stack `ls..la` at `p`, and the wire from `p` on `la`.

The DP takes, per near layer, the least over the far layers (`a1 = min_i cost(A, i) + edgeCost(A -> B, i -> 1)` in
the paper). On a GPU these costs are computed inside the edge's kernel program (InstantGR 2.0's edge precompute,
fused). After each batch's traceback, the change points of the picked pairs are found again from the same costs. A
change becomes a tree node at its point, a Steiner node with a via stack from `ls` to `la`, so the routes, the demand
and the vias are those of plain links from there on.

## Differences from the original InstantGR

| | InstantGR 2.0 | instantgr |
| --- | --- | --- |
| Stages | pattern routing, one rip-up and DAG routing pass | the same |
| Cost model | the ISPD 2024 contest's score (wirelength, vias, exponential overflow cost) | CUGR 2.0's logistic cost by default (`cost='cugr'`, less overflow); the paper's as `cost='ispd24'`, its weights scaled to the design's pitch and gcell |
| Grid, pins, trees | the contest's gcell graph; FLUTE trees | Attar's gcell grid, capacities and pins (OpenROAD's model); grt's Prim-Dijkstra trees |
| Subnets | nets of more than 12 pins split into small subnets | trees cut at pin gcells into pieces of about 12 pins |
| Segments | wires, and the wire demand of vias (the ISPD 2024 via model) | wires only: vias add no demand in Attar's model |
| Overlap check | representative point exhaustion (end points only, about 2% overlap) | exact |
| Rip-up | (1.0 code) nets crossing more than 12 overflowing edges | nets crossing any overflowing edge |
| DAG stage | a DAG per batch | on CUDA, one DAG for all the ripped nets (it depends only on their trees and the congestion view), its DP run batch by batch |
| Implementation | CUDA C++ | PyTorch, with Triton kernels for the costs and the layer DPs |

## Cost model

All costs are in units of one gcell of wire (`wl=1.0`).

**Default, `cost='cugr'`.** The logistic cost of CUGR 2.0 (shared with `attar.algo.cugr`), with no negotiation or
history term:

- a gcell edge on layer `l` with capacity `c` and demand `d`: `wl + short_l * logistic(c - d)`, the logistic with
  slope `slope` (1.0) and taken as 1 when `c < 1`;
- a via between layers `l` and `l + 1` at a gcell: `via_cost + via_area * (the mean congestion term of the gcell's edges
  on layer l + the same on layer l + 1)`.

With `via_cost=None` and `short_cost=None` (the defaults), the weights are CUGR 2.0's (wire 0.5 per M2 pitch of
length, via 4, short 500 per M2 pitch squared of area), normalized to one gcell of wire:

- `via_cost = 8 * p2 / tile`, where `p2` is the pitch of the lowest routing layer and `tile` the gcell size;
- `short_l = 500 * pitch_l / p2` for layer `l` (CUGR 2.0: `1000 * width_l / p2`; here half the layer's pitch stands
  for its width).

Numbers can be given instead (`via_cost=1.5, short_cost=5.0`, or `'default'` for those two values).

**`cost='ispd24'`.** InstantGR 2.0's cost (`attar.algo.instantgr.cost`, after InstantGR's
`update_cost_ispd24`). InstantGR 2.0 defines no routing cost of its own: it minimizes the ISPD 2024 contest's score
(the paper's equations 1 and 2),

    score = 0.5 / (M2 pitch) * wirelength + 4 * vias + sum over gcell edges of OFWeight_l * exp(s (d - c)),

with `s = 0.5` when the capacity `c > 0` and `s = 1.5` when `c = 0`. As costs:

- a gcell edge on layer `l` with capacity `c` and demand `d`: `wl` plus the overflow cost one more wire adds,
  `short_l * (f(c, d + 1) - f(c, d))`, where `f = exp(0.5 (d - c))`, or `exp(1.5 d)` when `c` is about 0;
- a via from layer `l` to `l + 1` at a gcell: `via_cost` plus the overflow cost half a wire adds on each of layer
  `l`'s two edges at the gcell (a whole wire on the one edge at the die's border).

With `via_cost=None` and `short_cost=None` (the defaults), the weights are the score's, divided by the score of one
gcell of wire, `0.5 * tile / p2` (`p2`, `tile` as above):

- `via_cost = 4 / (0.5 * tile / p2) = 8 * p2 / tile`;
- `short_l = 5 / (0.5 * tile / p2) = 10 * p2 / tile` (the ISPD 2024 benchmarks' unit overflow weight, 5, on every
  layer).

On the ISPD 2024 benchmarks (gcells of 10 pitches) these are 0.8 and 1.0. `'default'` gives those two values on any
design. `slope` and `via_area` are unused.

**Which to use.** The short weight sets the trade-off between vias and overflow. The ISPD 2024 score prices one
more wire on a full edge at `5 (e^0.5 - 1)`, about 3.2, less than one gcell of wire (`0.5 * tile / p2`, 5 to 7.5 on
gcells of 10 to 15 pitches): with `cost='ispd24'` the router overflows an edge rather than detour by a gcell, and the
exponential stays near 0 until an edge is full, so the pattern stage does not spread wires ahead of congestion. CUGR
2.0's short weight is tens to hundreds of times larger, and its logistic rises before an edge is full. The two costs
compared here are both instantgr's (the same engine, `cost='ispd24'` against `cost='cugr'`), not the `cugr` engine;
for the engines, see [instantgr on the zoo](validation/global_routing.md#instantgr-on-the-zoo). On the 93 designs of the results,
instantgr with `cost='ispd24'` left 2,926,904 overflow in all (3 designs at 0) against 978,022 (38 at 0) with
`cost='cugr'`, with 75.4 million vias against 90.1 million and 0.6% less wire. On nine of them:

| design | instantgr overflow 3D: `cost='ispd24'` / `cost='cugr'` | instantgr vias: `cost='ispd24'` / `cost='cugr'` |
| --- | --- | --- |
| ispd2015 mgc_des_perf_a | 32,303 / 27,272 | 424,062 / 450,825 |
| ispd2015 mgc_fft_b | 29,624 / 24,933 | 134,419 / 149,529 |
| ispd2018 test10 | 49,189 / 9 | 1,461,031 / 1,779,089 |
| ispd2019 test4 | 225,792 / 154,523 | 223,707 / 391,371 |
| iccad2025 ariane | 28,221 / 2,997 | 769,512 / 1,016,478 |
| ispd2024 nvdla | 11,288 / 9,707 | 1,002,433 / 1,054,708 |
| ispd2024 bsg_chip | 11,394 / 3,303 | 4,246,879 / 4,396,807 |
| orfs_asap7 aes | 1,332 / 0 | 66,118 / 82,645 |
| orfs_nangate45 jpeg | 5,611 / 134 | 229,119 / 294,443 |

Hence the default is `cost='cugr'`; `cost='ispd24'` is the paper's trade-off, for its fewer vias and less wire.

Neither cost adds demand for vias: a via's cost reads the congestion of the edges beside it (`cost='cugr'`: their
logistic term, weighted by `via_area`; `cost='ispd24'`: the overflow cost of half a wire on each), but only wires use
capacity, as in Attar's model and in the overflow reported.

Against the paper's results with this cost: [instantgr on the zoo](validation/global_routing.md#instantgr-on-the-zoo).

## Parameters

`global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, **params)`. `pos`, `adjustment`
and `layers` are as the evaluation router's (default: the design's placement and its layer adjustments); `device`
defaults to the design's.

| parameter | default | meaning |
| --- | --- | --- |
| `cost` | `'cugr'` | `'cugr'`: CUGR 2.0's logistic cost; `'ispd24'`: InstantGR 2.0's cost (the ISPD 2024 score) |
| `wl` | `1.0` | cost of one gcell of wire |
| `via_cost` | `None` | per via; `None`: the cost's own (`8 * p2 / tile` for both), `'default'`: 0.8 (`ispd24`) or 1.5 (`cugr`) |
| `short_cost` | `None` | per layer short weight (a number or one per layer); `None`: `10 * p2 / tile` (`ispd24`) or `500 * pitch_l / p2` (`cugr`); `'default'`: 1.0 (`ispd24`) or 5.0 (`cugr`) |
| `slope` | `1.0` | the logistic's slope (`cugr` only) |
| `via_area` | `0.1` | weight of the congestion term in a via's cost (`cugr` only) |
| `alpha` | `None` | the trees' Prim-Dijkstra trade-off (default: grt's) |
| `split` | `12` | pins per subnet (nets of more pins are cut); `0` or `None`: no subnets |
| `dag` | `True` | run the DAG stage |
| `detour` | `True` | trunk detours in the DAG stage (`False`: the ripped nets are routed again on their own trees) |
| `ratio` | `0.15` | a shift's stems grow by at most `ratio` times the trunk's length |
| `tracks` | `9` | about this many shifts per region |
| `flt` | `True` | flexible layer transitions in the DAG stage |
| `max_batches` | `1 << 20` | conflict-free batches per stage at most (the last takes the rest) |
| `chunk` | `1 << 24` | work per launch in the torch DAG DP (memory) |
| `hotspot`, `hotspot_params` | `False`, `None` | when overflow remains, the hotspot repair afterwards (`attar.algo.hotspot`, as with `cugr` and `pattern`: never more overflow); its parameters |

## Stats

As `d.global_route()`'s (`wirelength_um`, `vias`, `nets_routed`, `overflow_2d`, `overflow_3d`, `tile`, `grid`,
`seconds`, `seconds_capacity`, `seconds_tree`, ...), with:

- `overflow_initial`: the 3D overflow after the pattern routing; `overflow_dag`: after the DAG routing (the end;
  with `hotspot=True`, `overflow_3d`, `overflow_2d`, `vias` and `wirelength_um` are after the repair, and `hotspot`
  holds its own stats);
- `seconds_2d`: the pattern routing; `seconds_rrr`: the DAG routing;
- `subnets`: the routed pieces of nets; `batches_pattern`, `batches_dag`; `nets_ripped` (`[subnets]`);
- `dag_regions`, `dag_shifts`, `dag_nets_shifted`; `flt_changes` (legs that change their layer); `tree_nodes`;
  `cost`; `engine` (`'instantgr'`).

## Results

With default arguments on 93 zoo designs (NVIDIA RTX PRO 6000 Blackwell; the same placements for the three engines):
overflow 0 on 38 designs (`cugr` 78, `pattern` 6) and 978,022 overflow 3D in all (`cugr` 122,433, `pattern` 609,214),
in 288.0 s in all (`cugr` 711.5 s, `pattern` 183.6 s; geometric means of the time ratio 0.55 against `cugr` and 1.18
against `pattern`). The time grows about as nets^1.1: ispd2024 bsg_chip (768,239 nets) takes 6.15 s on the GPU and
268.9 s on a 16-thread CPU. With `cost='ispd24'` the wirelength is within 2% of the paper's on four ISPD 2024 designs.
The measurements, per suite and per design, the times on the CPU and the comparison with the paper are in the
validation pages: [instantgr on the zoo](validation/global_routing.md#instantgr-on-the-zoo).

**When to use it.** `cugr` routes best and `pattern` (the default, OpenROAD's model) fastest. instantgr sits
between them: in about half `cugr`'s time it leaves no overflow on 38 designs to `pattern`'s 6, and less overflow
than `pattern` on most designs that are not heavily congested. It suits fast routing on 3D layers when `cugr` is
too slow and `pattern`'s overflow too high, and InstantGR 2.0's flow itself (its batches, subnets and flexible layer
transitions) for study or as a base for other GPU routers. For the least overflow, use `cugr`.

## Implementation

The engine is the package `attar.algo.instantgr` (`attar/algo/instantgr/`); its `__init__.py` exports `global_route`.

| module | what |
| --- | --- |
| `attar/algo/instantgr/flow.py` | `global_route`, the flow: subnets, batches, the two stages, the tree and solution buffers, the routes and stats |
| `attar/algo/instantgr/dag.py` | the routing DAG with trunk detours, and its layer DP in torch (the reference, and the CPU path) |
| `attar/algo/instantgr/kernels.py` | the DAG's layer DP as Triton kernels: one launch per DAG height, one per height for the traceback |
| `attar/algo/instantgr/flt.py` | flexible layer transitions: a leg's costs between layers, the change points, a change as a tree node |
| `attar/algo/instantgr/cost.py` | the ISPD 2024 cost (`cost='ispd24'`) |

The trees, the pattern stage's layer DP and the cost prefix sums are `attar.algo.cugr`'s (`cugr.py`,
`cugr_triton.py`). On a GPU with Triton, the costs and the DPs run as Triton kernels; elsewhere in torch. The two paths
run the same algorithm, but their floating point arithmetic differs, so near ties can go either way and the routes
can differ a little: on ispd2018 test1, 22,892 vias with Triton and 22,900 in torch (on the CPU and on CUDA alike),
from the pattern stage, which has no overflow there. Tests: `tests/test_instantgr_dag.py`:
- the DAG DP against a brute force over the trees its DAG holds;
- the flexible layer transitions against a brute force over every way to lay a link;
- the Triton DP against torch's;
- the batches against first fit;
- the subnets;
- the ISPD 2024 cost;
- full routes, also a congested one.
