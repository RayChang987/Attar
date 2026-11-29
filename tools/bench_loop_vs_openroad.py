#!/usr/bin/env python3
"""Seconds per round of a placement loop, Attar against OpenROAD kept warm in one session (as
docs/validation/speed_vs_openroad.md). Each round 1% of the movable cells move by up to 1 um in x and y
(unlegalized), from ORFS's 3_3_place_gp placement (the zoo design's reference placement); then
  gr     route again incrementally, global-routing parasitics, WNS and TNS
         OpenROAD: global_route -start_incremental, the moves, global_route -end_incremental,
                   estimate_parasitics -global_routing, sta::worst_slack -max, sta::total_negative_slack -max
         Attar:    d.global_route(previous=routes), d.timing(routes=routes).summary()
  power  placement parasitics, then total power
         OpenROAD: the moves, estimate_parasitics -placement, sta::design_power (report_power_metric's call)
         Attar:    d.power(); its .summary()
Both route with the flow's settings (gr_truth.py: layers, adjustments, fastroute.tcl, -allow_congestion). The moves
are generated once by Attar and replayed in OpenROAD with odb setLocation; handing them over is not timed (for gr,
global_route -start_incremental is issued before them, untimed). One warm-up round on each side, then the median of
the timed rounds. Results: orfs_runs/bench_loop/<mode>.json.
usage: bench_loop_vs_openroad.py gr|power asap7/jpeg ... [--rounds 3] [--threads 8] [--device cuda]"""
import argparse
import json
import os
import re
import statistics
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tools'))
from orfs_roundtrip import PLATFORMS, RUNS, base_dir, flow_dir, orfs, split, w  # noqa: E402
from gr_truth import CLK_LAYER  # noqa: E402

OUT = os.path.join(RUNS, 'bench_loop')


def moves(d, rounds, frac, seed):
    """Per round: the moved cells (indices) and their new lower-left corners in dbu (cumulative, from the start)."""
    g = np.random.default_rng(seed)
    pos = d.pos.detach().cpu().numpy().astype(np.float64).copy()
    mv = np.flatnonzero(d.movable.cpu().numpy())
    core = d.core_box[0].tolist()
    size = d.size.cpu().numpy()
    out = []
    for _ in range(rounds):
        k = g.choice(mv, max(1, int(frac * len(mv))), replace=False)
        p = pos[k] + g.uniform(-1, 1, (len(k), 2))
        p[:, 0] = np.clip(p[:, 0], core[0], core[2] - size[k, 0]); p[:, 1] = np.clip(p[:, 1], core[1], core[3] - size[k, 1])
        q = np.rint(p * d.dbu).astype(np.int64)
        pos[k] = q / d.dbu
        out.append((k, q))
    return out


def openroad_run(key, d, mv, mode, threads):
    from validate_sta import lib_paths, platform_file, sdc_path
    plat, design = split(key)
    os.makedirs(OUT, exist_ok=True)
    names = d.names['cells']
    libs = lib_paths(d, plat, design)
    r = d.manifest['routing']
    odb = os.path.join(flow_dir(base_dir(key)), '3_3_place_gp.odb')
    L = ['read_liberty %s' % w(l) for l in libs] + [
        'read_db %s' % w(odb), 'read_sdc %s' % w(sdc_path(design, plat)), 'source %s' % w(platform_file(plat, 'setRC.tcl')),
        'set block [ord::get_db_block]']
    if mode == 'gr':
        L += ['set ::env(MIN_ROUTING_LAYER) %s' % r['layers'][0], 'set ::env(MAX_ROUTING_LAYER) %s' % r['layers'][1],
              'set ::env(MIN_CLK_ROUTING_LAYER) %s' % CLK_LAYER[plat],
              'set ::env(ROUTING_LAYER_ADJUSTMENT) %g' % r['adjustment'],
              'source %s%s/fastroute.tcl' % (PLATFORMS, plat),
              'global_route -congestion_iterations 30 -allow_congestion',
              'estimate_parasitics -global_routing',
              'puts "START [sta::worst_slack -max] [sta::total_negative_slack -max]"']
    else:
        L += ['array set keys {}', 'set sc [sta::parse_scene keys]',     # the default scene, as report_power_metric
              'estimate_parasitics -placement', 'puts "START [sta::design_power $sc]"']
    for i, (k, q) in enumerate(mv):
        if mode == 'gr':
            L.append('global_route -start_incremental -allow_congestion')
        L += ['set i [$block findInst {%s}]; $i setLocation %d %d' % (names[c], x, y) for c, (x, y) in zip(k, q)]
        L.append('set t0 [clock microseconds]')
        if mode == 'gr':
            L += ['global_route -end_incremental -allow_congestion', 'estimate_parasitics -global_routing',
                  'set v "[sta::worst_slack -max] [sta::total_negative_slack -max]"']
        else:
            L += ['estimate_parasitics -placement', 'set v [sta::design_power $sc]']
        L.append('puts "ROUND %d [expr {([clock microseconds] - $t0) / 1e6}] $v"' % i)
    path = os.path.join(RUNS, 'tmp_bench_%s_%s.tcl' % (mode, key.replace('/', '_')))
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\nexit\n')
    try:
        log = orfs('/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -no_splash -threads %d %s'
                   % (threads, w(path)))
    finally:
        os.remove(path)
    open(os.path.join(OUT, '%s_%s_openroad.log' % (mode, key.replace('/', '_'))), 'w').write(log)
    rounds = [(float(s), v) for _, s, v in re.findall(r'^ROUND (\d+) (\S+) (.*)$', log, re.M)]
    if len(rounds) != len(mv):
        raise RuntimeError(log[-3000:])
    return rounds


def attar_run(d, mv, mode):
    import torch
    sync = (lambda: torch.cuda.synchronize()) if d.device.type == 'cuda' else (lambda: None)
    routes = None
    if mode == 'gr':
        routes, _ = d.global_route(verbose=False)
        d.timing(routes=routes).summary()
    else:
        d.power().summary()
    out = []
    for k, q in mv:
        p = d.pos.clone()
        p[torch.as_tensor(k, device=d.device)] = torch.as_tensor(q / d.dbu, device=d.device, dtype=p.dtype)
        d.pos = p
        sync(); t = time.perf_counter()
        if mode == 'gr':
            routes, _ = d.global_route(previous=routes, verbose=False)
            s = d.timing(routes=routes).summary()
            v = '%g %g' % (s['wns'], s['tns'])
        else:
            s = d.power().summary()
            v = str(s.get('total'))
        sync(); out.append((time.perf_counter() - t, v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('gr', 'power'))
    ap.add_argument('designs', nargs='+')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--frac', type=float, default=0.01)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    import attar
    path = os.path.join(OUT, a.mode + '.json')
    res = json.load(open(path)) if os.path.exists(path) else {}
    for key in a.designs:
        plat, design = split(key)
        d = attar.load(os.path.join(attar.paths.zoo_dir(), 'after_fp', 'orfs_' + plat, design), a.device)
        d.load_reference()
        mv = moves(d, a.rounds + 1, a.frac, a.seed)
        o = openroad_run(key, d, mv, a.mode, a.threads)
        t = attar_run(d, mv, a.mode)
        row = {'cells': int(d.movable.sum()), 'moved': int(len(mv[0][0])),
               'openroad_s': statistics.median(x[0] for x in o[1:]), 'attar_s': statistics.median(x[0] for x in t[1:]),
               'openroad_rounds': o, 'attar_rounds': t, 'threads': a.threads, 'device': str(d.device)}
        row['speedup'] = row['openroad_s'] / row['attar_s']
        res[key] = row
        print('%-16s %s: OpenROAD %.3f s, Attar %.3f s, %.1fx | last OpenROAD %s | Attar %s'
              % (key, a.mode, row['openroad_s'], row['attar_s'], row['speedup'], o[-1][1], t[-1][1]), flush=True)
        os.makedirs(OUT, exist_ok=True)
        json.dump(res, open(path, 'w'), indent=1)
        del d


if __name__ == '__main__':
    main()
