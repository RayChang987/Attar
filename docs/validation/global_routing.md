# Global routing: parasitics and router against OpenROAD

Truth: OpenROAD (ORFS image `openroad/orfs:26Q4-368-g9ca2a9e76`) on the same netlist and placement: the zoo design
`after_fp/orfs_<platform>` at ORFS's `3_3_place_gp`. OpenROAD routes with the flow's settings (routing layers from
the manifest, the platform's `fastroute.tcl`, `global_route -congestion_iterations 30 -allow_congestion`) but without
`pin_access`, so pins connect from their shapes, as in the IR (`tools/gr_truth.py`, cached in `orfs_runs/gr_par/`).

## 1. Parasitics from global routes (`Timer(parasitics='global_routing')`, `d.timing(routes=...)`)

`attar.timing.grpar` ports OpenROAD's `estimate_parasitics -global_routing` (`est::MakeWireParasitics`) and OpenSTA's
reduction (`reduceToPiElmore`). Input: OpenROAD's routes (`write_global_route_segments`) and grt's pin model
(`attar.route.pins_from_shapes`, checked against `write_pin_locations`). Truth: OpenSTA after `estimate_parasitics
-global_routing` on the same routes, and its SPEF (`tools/validate_gr_parasitics.py`).

| design | pins | pin gcell = grt | loop nets | wire C (per net / total) | wire R (per net / total) | setup Pearson | setup MAE ps | max ps | WNS ours / OpenSTA ps | TNS err | hold MAE ps | re-time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| asap7 aes | 42,885 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -9.38 / -9.38 | 0.00% | 0.00 | 26 ms |
| asap7 gcd | 1,218 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -34.89 / -34.89 | 0.00% | 0.00 | 10 ms |
| asap7 jpeg | 184,248 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -95.50 / -95.50 | 0.00% | 0.00 | 79 ms |
| asap7 ethmac | 193,857 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -84.87 / -84.87 | 0.00% | 0.00 | 67 ms |
| asap7 cva6 | 420,842 | 100% | 2 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.005 | 18.69 | -62.81 / -62.81 | 0.00% | 0.00 | 202 ms |
| asap7 swerv | 365,817 | 100% | 2 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -110.48 / -110.48 | 0.00% | 0.00 | 216 ms |
| asap7 dynamic_node | 49,055 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -35.19 / -35.19 | 0.00% | 0.00 | 45 ms |
| asap7 riscv32i-mock-sram | 35,930 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -64.49 / -64.49 | 0.00% | 0.00 | 56 ms |
| asap7 picorv32 | 64,774 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -136.16 / -136.16 | 0.00% | 0.00 | 53 ms |
| nangate45 gcd | 1,947 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -153.90 / -153.90 | 0.00% | 0.00 | 17 ms |
| nangate45 ibex | 55,364 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | 29.56 / 29.55 | – | 0.00 | 39 ms |
| nangate45 jpeg | 193,096 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -82.88 / -82.88 | 0.00% | 0.00 | 59 ms |
| nangate45 tinyRocket | 101,959 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -117.33 / -117.33 | 0.00% | 0.00 | 46 ms |
| nangate45 picorv32 | 60,295 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -311.20 / -311.20 | 0.00% | 0.00 | 31 ms |

Re-time: one `Timer.run()` on a shared RTX 3080 Ti (Attar 1.0.6; `--device cuda`, the script defaults to the CPU).
The cva6 residual comes from its two nets whose route forms a resistor loop: OpenSTA reduces a loop over a
depth-first tree, Attar over a breadth-first one. Nangate45 cut resistances are the LEF's (`RESISTANCE`, zoo
`routing.cut_res`); the table uses the zoo alone (no `via_res=`, no `adjustment=`).

## 2. The global router (`d.global_route()`, `attar.route.global_route`)

Gcell grid and edge capacities are OpenROAD's (exact per layer; Nangate45 with its fastroute.tcl per-layer
adjustments). So are the pins and the trees: each pin's on-grid position and connection layer from its shapes
(grt's pin model without access points), and per net the tree grt builds (Prim-Dijkstra, alpha 0.3, from the driver,
over the pins in grt's order). Both are checked equal to OpenROAD's on the 14 designs below: every pin against
`write_pin_locations` (1.73M pins), every tree against `stt::report_pd_tree` on grt's input (367,197 nets;
`orfs_runs/tree_check/tree_check.py`). The rest is not a FastRoute port: Z / L pattern routes with negotiated rip-up
and reroute, then chunked layer assignment (runs of up to 10 gcells) and via stacks.

`tools/validate_router.py` compares Attar's routes with OpenROAD's on the same placement. WL is as grt reports it
(each segment + one gcell). Per-net figures cover nets OpenROAD routes beyond two gcells. Overflow: Attar's 3D total;
OpenROAD's from its final congestion report. Timing: Attar's timer on Attar's routes vs OpenSTA on OpenROAD's
routes. Times: Attar on an RTX 3080 Ti after a warm-up run; OpenROAD's `global_route` with 4 threads.

| design | WL | WL OpenROAD | WL err | per-net Pearson | per-net median / p90 err | overflow (Attar / OpenROAD) | vias / OpenROAD's | time / OpenROAD's | WNS on Attar routes / OpenSTA | slack Pearson | slack MAE ps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| asap7 aes | 66,061 | 66,329 | -0.40% | 0.999 | 0.0% / 9.1% | 9 / 0 | 72,566 / 66,998 | 0.59 s / 1.01 s | -8.6 / -9.4 | 0.9998 | 1.06 |
| asap7 gcd | 1,093 | 1,096 | -0.27% | 1.000 | 0.0% / 0.0% | 0 / 0 | 1,614 / 1,608 | 0.16 s / 0.05 s | -34.9 / -34.9 | 1.0000 | 0.06 |
| asap7 jpeg | 200,942 | 200,857 | +0.04% | 1.000 | 0.0% / 3.3% | 15 / 0 | 234,594 / 226,541 | 0.78 s / 5.32 s | -97.3 / -95.5 | 0.9996 | 3.11 |
| asap7 ethmac | 240,825 | 241,005 | -0.07% | 1.000 | 0.0% / 4.0% | 36 / 0 | 264,564 / 253,609 | 0.85 s / 13.41 s | -83.3 / -84.9 | 1.0000 | 0.55 |
| asap7 cva6 | 695,084 | 699,395 | -0.62% | 1.000 | 0.0% / 6.5% | 424 / 0 | 648,793 / 595,922 | 1.67 s / 18.56 s | -64.2 / -62.8 | 0.9999 | 1.75 |
| asap7 swerv | 822,125 | 817,743 | +0.54% | 1.000 | 0.0% / 5.6% | 357 / 0 | 630,829 / 571,891 | 1.47 s / 31.91 s | -110.2 / -110.5 | 0.9998 | 3.12 |
| asap7 dynamic_node | 66,306 | 66,088 | +0.33% | 1.000 | 0.0% / 5.7% | 7 / 0 | 69,251 / 64,835 | 0.56 s / 1.28 s | -34.8 / -35.2 | 0.9982 | 2.21 |
| asap7 riscv32i-mock-sram | 64,005 | 64,584 | -0.90% | 0.999 | 0.0% / 6.8% | 11 / 0 | 59,041 / 54,074 | 0.87 s / 1.15 s | -74.1 / -64.5 | 0.9998 | 4.57 |
| asap7 picorv32 | 91,265 | 91,390 | -0.14% | 1.000 | 0.0% / 7.1% | 4 / 0 | 93,435 / 89,952 | 0.53 s / 1.93 s | -136.1 / -136.2 | 1.0000 | 0.54 |
| nangate45 gcd | 5,580 | 5,580 | +0.00% | 0.999 | 0.0% / 0.0% | 0 / 0 | 2,416 / 2,419 | 0.19 s / 0.14 s | -154.3 / -153.9 | 1.0000 | 0.21 |
| nangate45 ibex | 332,954 | 334,786 | -0.55% | 1.000 | 0.0% / 6.3% | 44 / 0 | 86,914 / 80,346 | 0.88 s / 1.92 s | 29.8 / 29.6 | 1.0000 | 2.87 |
| nangate45 jpeg | 740,487 | 745,733 | -0.70% | 1.000 | 0.0% / 3.0% | 92 / 0 | 248,554 / 236,900 | 0.95 s / 6.33 s | -84.4 / -82.9 | 0.9998 | 3.40 |
| nangate45 tinyRocket | 640,688 | 645,601 | -0.76% | 1.000 | 0.0% / 6.7% | 143 / 0 | 156,526 / 142,837 | 1.04 s / 4.95 s | -118.6 / -117.3 | 0.9986 | 11.48 |
| nangate45 picorv32 | 322,440 | 323,942 | -0.46% | 1.000 | 0.0% / 5.6% | 40 / 0 | 88,632 / 83,961 | 0.84 s / 1.84 s | -309.8 / -311.2 | 0.9999 | 2.26 |

Wirelength is within 0.9% of OpenROAD's on every design (it was 0.6-2.3% below with the pins' centers and alpha 0
trees). Per-net Pearson is 0.999-1.000; half the nets are exact. Attar is 7-22x faster on jpeg, ethmac, cva6 and
swerv, and slower on gcd. Limits: Attar leaves overflow where OpenROAD has none (no maze stage; a chunk keeps one
layer) and uses up to 10% more vias. Slacks differ by a few ps per endpoint: WNS within 2 ps on 13 of 14; asap7
riscv32i-mock-sram 9.6 ps apart; nangate45 tinyRocket's endpoint MAE is 11.5 ps, as its paths take other layers.

## 3. Ranking placements as OpenROAD's router does

`tools/rank_router.py`: 7 placements of the same netlist per design: ORFS's global placement, the same with 10% of
the cells moved, and Attar's `place()` at target density 0.60 / 0.75 (two seeds) / 0.90 / 0.95. OpenROAD and Attar
route each. 7 designs (asap7 aes, jpeg, dynamic_node, picorv32, riscv32i-mock-sram; nangate45 ibex, picorv32), 147
pairs. A pair agrees when a predictor orders the two placements as OpenROAD's wirelength does. Pairs are binned by
how far apart OpenROAD puts them. Attar 1.0.11 (OpenROAD's pins and trees); the placements and OpenROAD's routes are
those of the 1.0.10 measurement, routed again by Attar (`rank_router.py --reroute`).

| OpenROAD GR wirelength difference | pairs | HPWL agrees | Attar's router agrees |
|---|---|---|---|
| under 1% | 22 | 72.7% | **95.5%** (1.0.10: 90.9%) |
| 1-2% | 19 | 73.7% | **100%** |
| 2-5% | 49 | 87.8% | **100%** |
| 5% and more | 57 | 100% | **100%** |

Attar's wirelength is within -2.4% / +0.5% of OpenROAD's on the 49 placements (1.0.10: 0.5-3.6% below): within
1.3% on six designs; on riscv32i-mock-sram, the one with macros, 0.9-2.4% below. The one pair Attar orders the other
way is under 1% apart.
