#!/usr/bin/env python3
"""One step of the ICCAD 2025 problem C flow (flow.py runs them in order): read a solution, change it with one or two
engines of attar.algo.opt, write it, and score what was written on a fresh load (score.py) into <out>/<design>.json.

  buffers   buffers on heavy nets and between critical drivers and their sinks with slack to spare, the settings chosen by
            measured effect, then LRSizer and GreedySizer; --rounds times
  diff      DiffSizer (clock buffers too); --fresh: from the masters of the design as given where they still have room, the buffers kept
  skew      useful_skew; --group: how many registers share a delay buffer
  greedy    GreedySizer; --own-base: gains relative to the solution it starts from, which weighs what is left of TNS more
  relocate  relocate_critical, with the contest's price of displacement

The engines maximize P of score.py (and relocate P - D / 20). None looks at hold slack, which the contest does not score,
unless --hold-loss is given: then the sizers and useful_skew leave neither the total nor the worst negative hold slack more
than that many ps worse than in the design as given or in the solution they start from, whichever is worse. Buffers and
relocation are not held to it here; flow.py refuses a step whose result breaks it.

usage: stage.py <design> <stage> <out dir> [--source dir] [--time-limit s] [--args '{"tau": 1.0}'] ..."""
import argparse
import json
import os
import shutil
import tempfile
import time

import torch
from score import evaluate, files, load, masters, metrics, read_solution, write_solution

from attar.algo.opt import (DiffSizer, GreedySizer, LRSizer, RowSpace, buffer_heavy_nets, choose_isolation, improvement,
                            insert_plans, measure, relocate_critical, useful_skew)

# The settings the buffers stage tries. The masters are ASAP7's; the values were set by hand for these designs. Clock nets are
# included: one of the designs has every register on one clock net without a buffer.
HEAVY = [dict(master='BUFx%d_ASAP7_75t_SL' % x, min_load=150.0, group=g, clock=True) for g in (100, 50, 25) for x in (4, 8)]
ISOLATE = ([dict(master='BUFx%d_ASAP7_75t_SL' % x, margin=m, min_fanout=4) for m in (10., 20., 30., 50., 80., 150.) for x in (2, 4)]
           + [dict(master='BUFx2_ASAP7_75t_SL', margin=m, group=12, min_fanout=4) for m in (20., 50.)])


class Solution:
    """A design with a solution applied, and what is needed to write it and to judge a change of it."""

    def __init__(self, design, source, device, base=None):
        self.design, self.d = design, load(design, device)
        self.base = base or metrics(self.d)
        self.start, self.original, self.inserts = self.d.pos.detach().clone(), masters(self.d), []
        if source:
            self.inserts, _ = read_solution(self.d, *files(source, design))

    def add(self, buffers):
        self.inserts += [('insert_buffer', b.loads, b.master, [b.cell], [b.net]) for b in buffers]

    def write(self, directory):
        write_solution(self.d, self.inserts, self.original, directory, self.design)

    def original_sizes(self):
        """Every cell back to its master of the design as given, but for those that have no room for it any more (a buffer or a
        moved cell took the sites it gave up): the number of those."""
        space, e, now = RowSpace(self.d), self.d.edit(), masters(self.d)
        change = [(float(e._master_size(m)[0]), c, m) for c, m in enumerate(self.original) if now[c] != m]
        change.sort(key=lambda x: x[0] - space.width[x[1]])             # (the ones that shrink make room)
        back = []
        for w, c, m in change:
            if space.fits(c, w):
                space.resize(c, w)
                back.append((c, m))
        if back:
            self.d.resize([c for c, _ in back], [m for _, m in back], check=False)
        return len(change) - len(back)


def judge(s, hold_loss):
    """The objective of the sizers: P against the design as given or, given another base, against that; minus infinity where
    hold gets worse than hold_loss allows."""
    if hold_loss is None:
        return improvement
    first = s.d.timing()
    floor = [min(a, b) - hold_loss - 1e-3 for a, b in ((first.ths, s.base['ths']), (first.whs, s.base['whs']))]

    def objective(m, base):
        res = s.d.timing()
        return improvement(m, base) if res.ths >= floor[0] and res.whs >= floor[1] else -float('inf')
    return objective


def buffers(design, source, device, work, a, log):
    """Settings by trial, each on a fresh load of the solution so far; as many as half the time limit allows."""
    t0, s = time.time(), Solution(design, source, device)
    base = s.base
    s.write(work)
    P = lambda m, _=None: improvement(m, base)  # noqa: E731
    build = lambda: Solution(design, work, device, base)  # noqa: E731
    for rnd in range(a.rounds):
        t = time.time()
        s = build()
        here = measure(s.d)[2]
        each = 1.5 * (time.time() - t)
        left = a.time_limit * (rnd + 1) / a.rounds - (time.time() - t0)
        n = max(1, int(left / 2 / each))
        log('round %d: %d cells, a trial takes about %.1f s, room for %d' % (rnd, len(s.d.pos), each, n))
        if rnd == 0:
            best, made = P(here), None
            for cfg in HEAVY[:n // 3]:
                s = build()
                new = buffer_heavy_nets(s.d, **cfg)
                m = measure(s.d)[2] if new else here
                log('  heavy nets %s: %d buffers  P %+.4f' % (cfg, len(new), P(m)))
                if new and m['drv'] <= here['drv'] and P(m) > best + 1e-4:
                    best, made = P(m), (s, new)
            if made:
                made[0].add(made[1])
                made[0].write(work)
            del made
        shares = (0.1, 0.25, 0.5, 1.0)
        k = max(1, n - n // 3 - len(shares))
        settings = [dict(c, clock=a.clock) for c in ISOLATE[::-1][:k][::-1]]
        plans, st = choose_isolation(lambda: build().d, settings, shares=shares, objective=P,
                                     log=lambda x: log('  ' + x))
        s = build()
        if plans:
            s.add(insert_plans(s.d, plans, clock=a.clock))
        elif rnd:
            break                                                       # (nothing new to size around)
        objective = judge(s, a.hold_loss)
        for sizer in (LRSizer, GreedySizer):
            left = max(10.0, a.time_limit * (rnd + 1) / a.rounds - (time.time() - t0))
            st = sizer(s.d, objective=objective).run(base=base, time_limit=left / 2 if sizer is LRSizer else left)
            log('  %s: P %+.4f in %.0f s' % (sizer.__name__, st['gain'], st['seconds']))
        s.write(work)
    return s


def diff(s, a, log):
    if a.fresh:
        log('sizes as given, but for %d cells without room' % s.original_sizes())
    args = dict({'clock': True}, **json.loads(a.args))
    st = DiffSizer(s.d, objective=judge(s, a.hold_loss), log=log, **args).run(base=s.base, time_limit=a.time_limit)
    log('DiffSizer: P %+.4f in %.0f s' % (st['gain'], st['seconds']))


def greedy(s, a, log):
    st = GreedySizer(s.d, objective=judge(s, a.hold_loss)).run(base=None if a.own_base else s.base, time_limit=a.time_limit)
    log('GreedySizer: %+.4f in %.0f s' % (st['gain'], st['seconds']))


def skew(s, a, log):
    made, st = useful_skew(s.d, base=s.base, hold_loss=a.hold_loss, group=a.group, time_limit=a.time_limit, log=log)
    s.add(made)


def relocate(s, a, log):
    origin = torch.cat([s.start, s.d.pos[len(s.start):]])               # (inserted cells do not count as displaced)
    relocate_critical(s.d, base=s.base, origin=origin, displacement_weight=0.05, time_limit=a.time_limit, log=log)


STAGES = {'buffers': buffers, 'diff': diff, 'skew': skew, 'greedy': greedy, 'relocate': relocate}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('design')
    ap.add_argument('stage', choices=STAGES)
    ap.add_argument('out')
    ap.add_argument('--source', help='the directory of the solution to start from (default: the design as given)')
    ap.add_argument('--time-limit', type=float, default=1800.0, help='seconds, for the engines; loading and scoring come on top')
    ap.add_argument('--rounds', type=int, default=2, help='of buffers')
    ap.add_argument('--clock', action='store_true', help='buffers: isolate on the nets of the clock tree too (its heavy nets are buffered in any case)')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--own-base', action='store_true')
    ap.add_argument('--group', type=int, default=8, help='of skew: registers behind one delay buffer, about')
    ap.add_argument('--args', default='{}', help='JSON: more arguments of DiffSizer')
    ap.add_argument('--hold-loss', type=float, help='ps (default: hold is not looked at)')
    ap.add_argument('--device')
    a = ap.parse_args()
    t0 = time.time()
    log = lambda x: print('%7.1f  %s' % (time.time() - t0, x), flush=True)  # noqa: E731
    if a.stage == 'buffers':
        work = tempfile.mkdtemp()
        try:
            s = buffers(a.design, a.source, a.device, work, a, log)
        finally:
            shutil.rmtree(work)
    else:
        s = Solution(a.design, a.source, a.device)
        log('loaded, %d inserted cells' % len(s.inserts))
        STAGES[a.stage](s, a, log)
    s.write(a.out)
    del s
    r = evaluate(a.design, *files(a.out, a.design), a.device)
    r['seconds'] = time.time() - t0
    json.dump(r, open(os.path.join(a.out, a.design + '.json'), 'w'), indent=1)
    log('S30 %.1f  TNS %.1f  hold TNS %.1f  more illegal %s' % (r['S30'], r['solution']['tns'], r['solution']['ths'], r['more_illegal']))


if __name__ == '__main__':
    main()
