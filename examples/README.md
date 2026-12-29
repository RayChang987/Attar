# Examples

Run from the repository root (`python3 examples/<script>.py [design]`); designs download from the zoo on first use.
Every script runs on the CPU too (slower), and picks the GPU when there is one.

| script | what it shows | default design |
| --- | --- | --- |
| [quickstart_placement.py](quickstart_placement.py) | placement mode: load a placement problem, `d.place()`, evaluate (HPWL, Steiner wirelength, legality), time it, estimate routing overflow, export a DEF | `after_fp/orfs_asap7/aes` |
| [quickstart_floorplan.py](quickstart_floorplan.py) | floorplan mode: only the netlist is given; make the die, IO pins and macros (`d.floorplan()`), plot, export | `before_fp/gsrc_hard/n100` |
| [floorplan_flow.py](floorplan_flow.py) | an ORFS floorplan with IO pins and macros unplaced, to a legal placement with the `attar.algo` engines; each step's answer is the fact the next one needs | `before_fp/orfs_asap7/tinyRocket` |
| [timing_driven.py](timing_driven.py) | timing-driven placement in a few lines: place, time, weight the worst nets by slack as OpenROAD's `gpl` does, place again | `after_fp/orfs_asap7/cva6` |

## A contest flow ([iccad2025/](iccad2025/))

The ICCAD 2025 CAD contest's problem C, a timing and power ECO of a placed design, with the engines of `attar.algo.opt`:

```bash
python3 examples/iccad2025/flow.py des out/des --budget 600      # <design>.sol.changelist and .sol.def in out/des
python3 examples/iccad2025/score.py des out/des                  # score any solution from its two files
```

| file | what it does |
| --- | --- |
| [score.py](iccad2025/score.py) | reads and writes a changelist and its DEF, replays them on a fresh load, reports S30 and its parts, and legality and hold slack beside it. The contest's weights and normalisation are not public: S30 compares solutions, it is not the official score |
| [stage.py](iccad2025/stage.py) | one engine from one solution to the next: buffers, DiffSizer, GreedySizer, useful skew, relocation |
| [flow.py](iccad2025/flow.py) | the stages in one wall-clock budget. A step is kept when the score read from its files rises and no more cells break a placement rule than in the design as given. Hold is reported; `--hold-loss 0` protects it |

The contest does not score hold slack, and the flow spends it: in 7000 s the total negative hold slack of `tv80s` went from -0.3 to
-27.0 ns, that of `mc_top` from -32.6 to -48.3 ns, that of `des3` from 0 to -8.2 ns. With `--hold-loss 0` it gets no worse, and much
of the gain is gone: S30 of `des` was 386 with a budget of 2500 s on slow CPU cores, against 1231 in 7000 s without.
Results by design are in [colab/data/iccad2025_results.csv](colab/data/iccad2025_results.csv).

Max slew and max capacitance violations are counted as one sum: no engine step may raise it, but it may trade one kind for the
other (`fpu` had 86 slew and no capacitance violations as given, and one of capacitance in most solutions). The results table has
both counts before and after.

As a pattern for a flow of your own: every step is a process that reads a solution and writes one, so a step can fail, run out of
time or be refused without harm to the best solution so far.

## Notebooks ([colab/](colab/))

Each pins an Attar release and opens in Colab from the [README](../README.md#quick-start).

| notebook | what it reproduces on Attar |
| --- | --- |
| [timing_driven_colab.ipynb](colab/timing_driven_colab.ipynb) | the timing-driven placement demo of the README, on cva6 |
| [latte_on_attar.ipynb](colab/latte_on_attar.ipynb) | LATTE (DAC 2026), timing-driven detailed placement from Attar's own placement, judged after Attar's global routing, on an ICCAD 2025 design |
| [p11_attar_superblue18.ipynb](colab/p11_attar_superblue18.ipynb) | pin-pair weighting (DATE 2025) and hybrid net-pin weighting (DAC 2026) for timing-driven global placement, both papers' claims checked in one run on superblue18 |
| [sroa_on_attar.ipynb](colab/sroa_on_attar.ipynb) | SROA (ICCAD 2025), GPU detailed placement for quality, on ispd19_test1 from Attar's own placement |
| [iccad2025_eco_on_attar.ipynb](colab/iccad2025_eco_on_attar.ipynb) | the contest flow above on one small design: each engine alone, then all of them together, the changelist scored again from its files |

More recipes (your own objective in global placement, incremental timing in a loop, netlist edits, routing then
timing) are in [docs/overview.md](../docs/overview.md#what-you-can-build-on-it) and [docs/api.md](../docs/api.md).
