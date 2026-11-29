# Examples

Run from the repository root (`python3 examples/<script>.py [design]`); designs download from the zoo on first use.
Every script runs on the CPU too (slower), and picks the GPU when there is one.

| script | what it shows | default design |
| --- | --- | --- |
| [quickstart_placement.py](quickstart_placement.py) | placement mode: load a placement problem, `d.place()`, evaluate (HPWL, Steiner wirelength, legality), time it, estimate routing overflow, export a DEF | `after_fp/orfs_asap7/aes` |
| [quickstart_floorplan.py](quickstart_floorplan.py) | floorplan mode: only the netlist is given; make the die, IO pins and macros (`d.floorplan()`), plot, export | `before_fp/gsrc_hard/n100` |
| [floorplan_flow.py](floorplan_flow.py) | an ORFS floorplan with IO pins and macros unplaced, to a legal placement with the `attar.naive` engines; each step's answer is the fact the next one needs | `before_fp/orfs_asap7/tinyRocket` |
| [timing_driven.py](timing_driven.py) | timing-driven placement in a few lines: place, time, weight the worst nets by slack as OpenROAD's `gpl` does, place again | `after_fp/orfs_asap7/cva6` |

## Notebooks ([colab/](colab/))

Each pins an Attar release and opens in Colab from the [README](../README.md#quick-start).

| notebook | what it reproduces on Attar |
| --- | --- |
| [timing_driven_colab.ipynb](colab/timing_driven_colab.ipynb) | the timing-driven placement demo of the README, on cva6 |
| [latte_on_attar.ipynb](colab/latte_on_attar.ipynb) | LATTE (DAC 2026), timing-driven detailed placement, judged after Attar's global routing, on an ICCAD 2025 design |
| [p11_attar_superblue18.ipynb](colab/p11_attar_superblue18.ipynb) | hybrid net-pin weighting for timing-driven global placement (DAC 2026), on superblue18 |
| [date25_attar_superblue18.ipynb](colab/date25_attar_superblue18.ipynb) | pin-pair weighting for timing-driven global placement (DATE 2025), on superblue18 |
| [sroa_on_attar.ipynb](colab/sroa_on_attar.ipynb) | SROA (ICCAD 2025), GPU detailed placement for quality, on ispd19_test1 |

More recipes (your own objective in global placement, incremental timing in a loop, netlist edits, routing then
timing) are in [docs/overview.md](../docs/overview.md#what-you-can-build-on-it) and [docs/api.md](../docs/api.md).
