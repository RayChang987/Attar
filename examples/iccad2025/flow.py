#!/usr/bin/env python3
"""ICCAD 2025 CAD contest problem C with Attar: buffering, differentiable and greedy gate sizing, useful skew and cell
relocation, in one wall-clock budget.

Every step (stage.py) is a process of its own. It starts from the best solution of its chain, writes a changelist and a DEF,
and these are scored on a fresh load of the design. A step is kept when S30 (score.py) rises by more than --margin and no
placement rule is broken by more cells than in the design as given; with --hold-loss, also only when hold stays within it.

  two chains    one closes timing by buffers first, on clock nets too, one by sizing first: neither is better on all designs
                (HEADS); both go on with TAIL, then with LOOP until a pass gains less than --pass-gain
  then more     with other arguments of DiffSizer each time (variants), until the budget is spent: in turn the TAIL again from
                the head that led further, and the LOOP from the best solution of all

--jobs chains run at a time; the steps that use the GPU take turns. The best result, <out>/<design>.sol.changelist and
.sol.def, is scored once more from the files at the end. <out>/<design>.flow.json has every step with its score, seconds and
why it was refused.

usage: flow.py <design> <out dir> [--budget 7000] [--jobs 2] [--plan skew,diff] [--hold-loss 0]"""
import argparse
import contextlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import torch
from score import DESIGNS, evaluate, files, load, report

STAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stage.py')
# name: (stage, its arguments, share of the time left that its engines may take)
STEPS = {'buffers': ('buffers', ['--clock'], 0.25),
         'diff': ('diff', [], 0.25), 'diff-fresh': ('diff', ['--fresh'], 0.25),
         'skew': ('skew', [], 0.25), 'skew-coarse': ('skew', ['--group', '64'], 0.25),
         'greedy': ('greedy', [], 0.25), 'greedy-own': ('greedy', ['--own-base'], 0.25),
         'relocate': ('relocate', [], 0.25)}
# The first skew step delays registers in large groups: most of the gain for a third of the trials. Later ones are finer.
HEADS = {'buffers-first': ['buffers', 'skew-coarse'], 'size-first': ['diff', 'skew-coarse', 'buffers']}
TAIL = ['diff', 'greedy', 'diff-fresh', 'greedy', 'skew', 'greedy', 'greedy-own', 'relocate']
LOOP = ['diff', 'greedy', 'skew', 'greedy-own', 'relocate']


def variants(seed=1):
    """Arguments of DiffSizer, without end. A run repeats itself, so a new try needs other arguments; none of these is
    better on average. The first ones change one thing, the rest are drawn at random, the same in every run with one seed;
    a seed other than 1 also shuffles the first ones."""
    first = [{'tau': 1.0}, {'steps': 150}, {'tns_weight': 2.0}, {'lr': 0.2}, {'keep': 0.5}, {'prox': 0.5}, {'tau': 3.0}]
    rng = random.Random(seed)
    if seed != 1:
        rng.shuffle(first)
    yield from first
    while True:
        yield {'tau': rng.choice((0.5, 1.0, 2.0, 3.0, 4.0)), 'tns_weight': rng.choice((0.5, 1.0, 1.5, 2.0, 3.0)),
               'lr': rng.choice((0.2, 0.3, 0.4)), 'keep': rng.choice((0.35, 0.5, 0.7, 0.9)), 'prox': rng.choice((0.5, 1.0, 2.0, 4.0))}


def run(cmd, log, limit):
    """The command in a process group of its own, ended after `limit` seconds: its return code, or 'time'."""
    with open(log, 'w') as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            return 'time'
        finally:
            if p.poll() is None:                                        # (p is not waited for yet: its group exists)
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


class Flow:
    def __init__(self, a):
        self.a, self.t0, self.count = a, time.time(), 0
        self.cells = len(load(a.design, 'cpu').names['cells'])
        self.log = {'design': a.design, 'arguments': vars(a), 'steps': []}
        self.lock, self.gpu = threading.Lock(), threading.Lock()
        self.best, self.done = (0.0, None), {}        # done: (step, source, arguments): a Future of the best after it

    def left(self):
        return self.a.budget - self.a.reserve - (time.time() - self.t0)

    def device(self, stage):
        """A trial of the other engines is no faster on a GPU than on a CPU while the design is small."""
        a = self.a
        if a.device is None:
            return 'cuda' if torch.cuda.is_available() and (stage == 'diff' or self.cells >= a.cpu_below) else 'cpu'
        return a.device

    def refuse(self, r, best):
        """Why a scored step is not kept, or None."""
        if r['more_illegal']:
            return 'illegal: %s' % r['more_illegal']
        if self.a.hold_loss is not None:
            for k in ('ths', 'whs'):
                if r['solution'][k] < r['base'][k] - self.a.hold_loss - 0.01:
                    return 'hold: %s %.1f -> %.1f' % (k, r['base'][k], r['solution'][k])
        return None if r['S30'] > best + self.a.margin else 'no gain'

    def step(self, name, best, tag, args):
        """One step from best = (S30, directory of the solution or None): the best after it, or None when time is up."""
        stage = STEPS[name][0]
        args = args if stage == 'diff' else None
        key = (name, best[1], json.dumps(args))
        with self.lock:
            first = key not in self.done
            job = self.done.setdefault(key, Future())
        if not first:                                                   # (it would do the same again; another chain may be at it)
            return job.result()
        try:
            job.set_result(self.run_step(name, best, tag, args))
        except BaseException as e:
            job.set_exception(e)
            raise
        return job.result()

    def run_step(self, name, best, tag, args):
        """step's work: the process, and what it wrote."""
        a, (stage, extra, share) = self.a, STEPS[name]
        device = self.device(stage)
        with self.gpu if device == 'cuda' else contextlib.nullcontext():
            left = self.left()
            if left < a.min_step:
                return None
            with self.lock:
                out = os.path.join(a.out, '%02d_%s%s' % (self.count, name, tag))
                self.count += 1
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, STAGE, a.design, stage, out, '--time-limit', '%.0f' % (
                a.greedy_limit if stage == 'greedy' and a.greedy_limit < share * left else share * left), '--device', device] + extra
            cmd += ['--source', best[1]] if best[1] else []
            cmd += ['--args', json.dumps(args)] if args else []
            cmd += ['--hold-loss', str(a.hold_loss)] if a.hold_loss is not None else []
            t = time.time()
            code = run(cmd, os.path.join(out, 'log'), left)
        r, why = None, 'failed: %s' % code
        if code == 0:
            with open(os.path.join(out, a.design + '.json')) as f:
                r = json.load(f)
            why = self.refuse(r, best[0])
        now = time.time()
        if why is None:
            best = (r['S30'], out)
        with self.lock:
            self.best = max(self.best, best, key=lambda b: b[0])
            self.log['steps'].append({'step': name + tag, 'S30': r and r['S30'], 'hold_tns': r and r['solution']['ths'],
                                      'kept': why is None, 'why': why, 'seconds': now - t, 'end': now - self.t0})
            print('%7.0f s  %-22s S30 %8s  %-22s best here %.1f, of all %.1f' % (
                now - self.t0, name + tag, '%.1f' % r['S30'] if r else '-', why or 'kept', best[0], self.best[0]), flush=True)
            self.save()
        return best

    def steps(self, names, best, tag='', args=None):
        for name in names:
            after = self.step(name, best, tag, args)
            if after is None:
                break
            best = after
        return best

    def tail(self, names, best, tag='', args=None):
        """The steps, then passes of LOOP while they gain."""
        best = self.steps(names, best, tag, args)
        for _ in range(self.a.loops):
            before = best[0]
            best = self.steps(LOOP, best, tag, args)
            if best[0] < before + self.a.pass_gain:
                break
        return best

    def chains(self):
        """The work of one thread: a head with its tail while there is one, then variants."""
        while self.left() > self.a.min_step:
            with self.lock:
                if self.heads:
                    head = self.heads.pop(0)
                elif self.runs < self.a.restarts and self.led and self.left() > self.a.restart_min:
                    head = None
                    self.runs += 1
                    k, args = self.runs, next(self.variants)
                else:
                    return
            if head:
                self.anchor[head] = self.steps(HEADS[head], (0.0, None), '-' + head)
                best = self.tail(TAIL, self.anchor[head], '-' + head)
                with self.lock:
                    self.led[head] = best
            elif k % 2:
                with self.lock:
                    head = max(self.led, key=lambda h: self.led[h][0])
                best = self.tail(TAIL, self.anchor[head], '-v%d' % k, args)
                with self.lock:
                    self.led[head] = max(self.led[head], best, key=lambda b: b[0])
            else:
                self.tail(LOOP, self.best, '-v%d' % k, args)

    def save(self):
        with open(os.path.join(self.a.out, self.a.design + '.flow.json'), 'w') as f:
            json.dump(self.log, f, indent=1)

    def run(self):
        a = self.a
        os.makedirs(a.out, exist_ok=True)
        if a.plan:
            self.tail(a.plan.split(','), (0.0, None))
        else:
            self.heads, self.variants, self.runs = list(HEADS), variants(a.seed), 0
            self.anchor, self.led = {}, {}                              # the heads' results; the best that each led to
            with ThreadPoolExecutor(a.jobs) as pool:
                for job in [pool.submit(self.chains) for _ in range(a.jobs)]:
                    job.result()
        s30, best = self.best
        if best is None:
            print('no step gained: the best is the design as given')
            return None
        for f in files(best, a.design):
            shutil.copy(f, a.out)
        r = evaluate(a.design, *files(a.out, a.design), a.device)       # (from the files that are handed in)
        self.log.update(final=r, best=best, seconds=time.time() - self.t0)
        self.save()
        report(r)
        print('%s: %.0f s' % (best, self.log['seconds']))
        if r['more_illegal'] or abs(r['S30'] - s30) > 0.05:
            sys.exit('the final files do not give what the step reported: S30 %.2f' % s30)
        return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('design', choices=DESIGNS)
    ap.add_argument('out')
    ap.add_argument('--budget', type=float, default=7000.0, help='seconds, everything included')
    ap.add_argument('--jobs', type=int, default=2, help='chains at a time; each needs memory for a design of its own')
    ap.add_argument('--plan', help='these steps and passes of the loop instead of the two chains; comma separated, of '
                    + ', '.join(STEPS))
    ap.add_argument('--loops', type=int, default=6, help='most passes of the loop after a chain')
    ap.add_argument('--restarts', type=int, default=1000, help='most variants')
    ap.add_argument('--seed', type=int, default=1, help='of the variants and their order')
    ap.add_argument('--greedy-limit', type=float, default=300.0, help='most seconds of a greedy step')
    ap.add_argument('--margin', type=float, default=0.05, help='smallest gain of S30 that keeps a step')
    ap.add_argument('--pass-gain', type=float, default=1.0, help='smallest gain of S30 of a pass that starts another')
    ap.add_argument('--hold-loss', type=float, help='most ps that total and worst negative hold slack may get worse '
                    '(default: hold is reported only, as in the contest)')
    ap.add_argument('--reserve', type=float, default=60.0, help='seconds kept for the last scoring')
    ap.add_argument('--min-step', type=float, default=60.0, help='no step starts with less time left')
    ap.add_argument('--restart-min', type=float, default=600.0, help='no variant starts with less time left')
    ap.add_argument('--device', help='for every step (default: the GPU if there is one, see --cpu-below)')
    ap.add_argument('--cpu-below', type=int, default=20000, help='designs with fewer cells: all steps but diff on the CPU')
    Flow(ap.parse_args()).run()


if __name__ == '__main__':
    main()
