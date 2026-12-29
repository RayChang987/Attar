"""Timing optimization of a placed design with a cell library: the engines that size and buffer it, and the measurements
they judge themselves by. Nothing here is imported with attar.algo.

  RowSpace, place_cells       the rows' free space: how far a cell can grow, the nearest free spot (rowspace.py)
  GreedySizer                 batched greedy gate sizing, judged by d.timing(), d.drv() and d.power() (sizing.py)
  LRSizer, tns_multipliers    Lagrangian-relaxation sizing: many cells at once by the TNS cost of every delay (lr_sizing.py)
  DiffSizer                   sizing by the gradient of TNS and power, all cells together (diff_sizing.py)
  DiffSTA                     differentiable setup timing over sizing choices (diff_sta.py)
  repair_drv                  max slew and capacitance violations, by gate sizes (repair.py)
  measure, improvement        the metrics of a design and the default objective over them (sizing.py)
  buffer_heavy_nets,          buffers on heavily loaded nets, and between a net's critical driver and its sinks with
  isolate_noncritical         slack to spare, on free sites (buffering.py)
  isolation_plans,            the plans of the latter; any plans put into the netlist (buffering.py)
  insert_plans
  choose_isolation            the setting of isolate_noncritical chosen net by net, by its measured effect (netbuf.py)
  useful_skew, schedule_skew  delay buffers before clock pins, so that late registers get their clock later (skew.py)
  relocate_critical           critical cells to better free spots (relocate.py)
"""
from .buffering import Buffer, Plan, buffer_heavy_nets, insert_plans, isolate_noncritical, isolation_plans
from .diff_sizing import DiffSizer
from .diff_sta import DiffSTA
from .lr_sizing import LRSizer, tns_multipliers
from .netbuf import choose_isolation
from .relocate import relocate_critical
from .repair import repair_drv
from .rowspace import RowSpace, place_cells
from .sizing import GreedySizer, improvement, measure
from .skew import schedule_skew, useful_skew

__all__ = ['Buffer', 'DiffSTA', 'DiffSizer', 'GreedySizer', 'LRSizer', 'Plan', 'RowSpace', 'buffer_heavy_nets',
           'choose_isolation', 'improvement', 'insert_plans', 'isolate_noncritical', 'isolation_plans', 'measure',
           'place_cells', 'relocate_critical', 'repair_drv', 'schedule_skew', 'tns_multipliers', 'useful_skew']
