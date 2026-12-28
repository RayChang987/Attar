"""The ICCAD 2025 problem C example (examples/iccad2025): the changelist, the score, one step, the driver."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch
from common import attar, need

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples', 'iccad2025')
sys.path.insert(0, HERE)
import score as S  # noqa: E402

from attar.algo.opt import Plan, RowSpace, insert_plans  # noqa: E402

DES = 'after_fp/iccad2025/des'
BUF, INV = 'BUFx2_ASAP7_75t_SL', 'INVx1_ASAP7_75t_SL'


def placed(sol_def):
    """{cell: (master, x, y, orientation)} of a DEF's COMPONENTS, read without Attar."""
    out, on, text = {}, False, ''
    with open(sol_def) as f:
        for line in f:
            if line.startswith('COMPONENTS'):
                on = True
            elif line.startswith('END COMPONENTS'):
                return out
            elif on:
                text += line
                if ';' in line:
                    t = text.replace('(', ' ').replace(')', ' ').split()
                    k = next(i for i, w in enumerate(t) if w in ('PLACED', 'FIXED'))
                    out[t[1]] = (t[2], int(t[k + 1]), int(t[k + 2]))
                    text = ''


class ChangelistTest(unittest.TestCase):
    def test_parse(self):
        got = S.parse_changelist("""# a comment
            size_cell u1 INVx1   # another
            insert_buffer {u1/A u2/B} BUFx2 b1 n1
            insert_buffer u1/A BUFx2 b2 n2
            insert_buffer -inverter_pairs {u3/A} INVx1 {i1 i2} {m1 m2}
            size_cell u1
            insert_buffer {u1/A BUFx2 b3 n3""")
        self.assertEqual(got[:4], [('size_cell', 'u1', 'INVx1'), ('insert_buffer', ['u1/A', 'u2/B'], 'BUFx2', ['b1'], ['n1']),
                                   ('insert_buffer', ['u1/A'], 'BUFx2', ['b2'], ['n2']),
                                   ('inverter_pair', ['u3/A'], 'INVx1', ['i1', 'i2'], ['m1', 'm2'])])
        self.assertEqual([c[0] for c in got[4:]], ['bad', 'bad'])

    def test_apply_write_and_read_again(self):
        """Legal commands act, illegal ones are skipped, and what is written gives the same design when it is read."""
        d = need(DES)
        start, first = d.pos.clone(), S.masters(d)
        n = d.names
        net = next(k for k in range(len(d.n_ptr) - 1) if 4 <= int(d.n_ptr[k + 1] - d.n_ptr[k]) <= 8
                   and k not in d.edit().clock_nets())
        e = d.edit()
        loads = [n['pins'][p] if 'pins' in n else d.pin_names([p])[0] for p in e._net_pins(net) if e._pin_dir(p) != 1]
        loads = [p for p in loads if '/' in p][:2]
        wide = lambda m: float(e._master_size(m)[0])  # noqa: E731
        fits = lambda c: [m for m in d.equivalents(c) if m != first[c] and wide(m) <= wide(first[c])][:2]  # noqa: E731
        c = next(c for c in range(len(first)) if len(fits(c)) == 2)
        a, b = fits(c)
        name = n['cells'][c]
        cmds = S.parse_changelist('\n'.join([
            'size_cell %s %s' % (name, a), 'insert_buffer {%s} %s new1 net1' % (' '.join(loads), BUF),
            'insert_buffer {new1/A} %s new2 net2' % BUF, 'size_cell %s %s' % (name, b),
            'insert_buffer -inverter_pairs {%s} %s {new3 new4} {net3 net4}' % (loads[0], INV),
            'size_cell new1 BUFx4_ASAP7_75t_SL', 'size_cell nobody %s' % a, 'size_cell %s %s' % (name, 'DLLx1_ASAP7_75t_R'),
            'insert_buffer {%s} %s new5 net5' % (loads[0], INV), 'insert_buffer {nobody/A} %s new6 net6' % BUF]))
        st = S.apply_changelist(d, cmds)
        self.assertEqual((st['inserted'], st['resized'], len(st['skipped'])), (4, 2, 5))
        self.assertEqual(S.masters(d)[c], b)                                                    # the later command wins
        self.assertEqual(d.names['cells'][len(first):], ['new1', 'new2', 'new3', 'new4'])
        from attar.algo.opt import place_cells
        place_cells(d, d.cell_index(['new1', 'new2', 'new3', 'new4']).tolist())
        m = S.metrics(d, start)
        with tempfile.TemporaryDirectory() as t:
            S.write_solution(d, [cmds[k] for k in (1, 2, 4)], first, t, 'des')
            r = S.evaluate('des', *S.files(t, 'des'), str(d.device))
            self.assertEqual(r['applied']['skipped'], 0)
            self.assertEqual({k: r['solution'][k] for k in ('tns', 'hpwl', 'illegal', 'D')}, {k: m[k] for k in ('tns', 'hpwl', 'illegal', 'D')})
            self.assertAlmostEqual(r['solution']['power'] / m['power'], 1.0, 6)
            self.assertEqual(r['more_illegal'], {})
            log, sol_def = S.files(t, 'des')                                # with a command that is skipped: not written again
            with open(log, 'a') as f:
                f.write('insert_buffer {nobody/A} %s new6 net6\n' % BUF)
            again = need(DES)
            inserts, st = S.read_solution(again, log, sol_def)
            self.assertEqual(([x[3] for x in inserts], len(st['skipped'])), ([['new1'], ['new2'], ['new3', 'new4']], 1))
            S.write_solution(again, inserts, first, t, 'des')
            self.assertEqual(S.evaluate('des', log, sol_def, str(again.device))['applied']['skipped'], 0)
            cell = int(again.cell_index(['new4'])[0])                       # one inverter of the pair with a master of its own
            again.resize([cell], [next(m for m in again.equivalents(cell) if m != INV)], check=False)
            with self.assertRaisesRegex(ValueError, 'new3 and new4'):
                S.write_solution(again, inserts, first, t, 'des')

    def test_score(self):
        base = {'tns': -100.0, 'power': 2.0, 'hpwl': 10.0, 'D': 0.0}
        s = S.score({'tns': -50.0, 'power': 1.5, 'hpwl': 11.0, 'D': 0.2}, base)
        self.assertAlmostEqual(s['S30'], 1000 * (0.5 + 0.25 - 0.1) - 50 * 0.2)

    def test_a_port_is_no_cell(self):
        """names['cells'] has the ports too, without a master: a size_cell that names one is skipped, not resized."""
        d = need(DES)
        port = next(c for c, m in enumerate(d.raw['c_master']) if m < 0)
        cmd = ('size_cell', d.names['cells'][port], d.names['masters'][-1])
        st = S.apply_changelist(d, [cmd])
        self.assertEqual((st['resized'], st['skipped']), (0, [('not a cell of the original netlist', cmd)]))

    def test_two_chains_share_a_step(self):
        """Two threads that come to the same step: it runs once and both get its result."""
        import threading
        import time

        import flow as F
        f, runs = F.Flow.__new__(F.Flow), []
        f.lock, f.done = threading.Lock(), {}

        def run_step(name, best, tag, args):
            runs.append(name)
            time.sleep(0.2)
            return best[0] + 1.0, 'out'
        f.run_step = run_step
        got = []
        two = [threading.Thread(target=lambda: got.append(f.step('greedy', (1.0, None), '', None))) for _ in range(2)]
        for t in two:
            t.start()
        for t in two:
            t.join()
        self.assertEqual((runs, got), (['greedy'], [(2.0, 'out')] * 2))

    def test_a_marked_clock_net(self):
        """A buffer on a net marked USE CLOCK: read from the files, the design times as the one that was edited."""
        from attar.algo.opt import buffer_heavy_nets
        from attar.io.distill import N_CLOCK
        from attar.netlist import mark_clock_nets
        need(DES)

        def load():
            d = need(DES)
            mark_clock_nets(d, [int(k) for k in d.edit().clock_nets()])
            return d
        d, d2 = load(), load()
        first = S.masters(d)
        made = buffer_heavy_nets(d, BUF, min_load=5.0, group=8, clock=True)
        inserts = [('insert_buffer', b.loads, b.master, [b.cell], [b.net]) for b in made]
        with tempfile.TemporaryDirectory() as out:
            S.write_solution(d, inserts, first, out, 'des')
            S.read_solution(d2, *S.files(out, 'des'))
        marked = [int(((x.raw['n_flags'] & N_CLOCK) != 0).sum()) for x in (d, d2)]
        self.assertGreater(marked[0], 1)
        self.assertEqual(marked[0], marked[1])
        a, b = S.metrics(d), S.metrics(d2)
        self.assertEqual({k: a[k] for k in ('tns', 'ths', 'hpwl')}, {k: b[k] for k in ('tns', 'ths', 'hpwl')})

    def test_displacement_and_an_overlap(self):
        """One cell moved onto its neighbour: D by hand, and the solution counts as illegal."""
        d = need(DES)
        start = d.pos.clone()
        base = S.metrics(d)
        cell, on = [int(c) for c in torch.nonzero(d.movable).flatten()[:2]]
        d.pos[cell] = d.pos[on]
        m = S.metrics(d, start)
        dx, dy = (start[on] - start[cell]).abs().double().tolist()
        want = (dx / float(d.row_site_w.min()) + dy / float(d.row_h.min())) / int(d.movable.sum())
        self.assertAlmostEqual(m['D'], want, 6)
        self.assertGreaterEqual(S.more_illegal(m, base)['overlapping'][1], 2)


class StageTest(unittest.TestCase):
    def test_original_sizes_leave_no_overlap(self):
        """A cell shrinks and a buffer takes the sites it gave up: it keeps its size, another cell gets its own back."""
        import stage
        need(DES)
        s = stage.Solution('des', None, 'cpu')
        d, first = s.d, s.original
        space, e = RowSpace(d), d.edit()
        width = lambda m: float(e._master_size(m)[0])  # noqa: E731
        buf = min(d.buffers(), key=width)
        found = []                                                      # cells that touch their right neighbour and can shrink
        for c in torch.nonzero(d.movable).flatten().tolist():
            if space.row_of[c] >= 0 and space.room[c] < 1e-3:
                small = min(d.equivalents(c), key=width)
                if space.width[c] - width(small) >= width(buf) - 1e-6:
                    found.append((c, small))
            if len(found) == 2:
                break
        (a, _), (b, _) = found
        d.resize([c for c, _ in found], [m for _, m in found])
        gap = float(d.pos[a, 0]) + float(d.size[a, 0])
        net = max(range(len(d.n_ptr) - 1), key=lambda k: int(d.n_ptr[k + 1] - d.n_ptr[k]) if k not in e.clock_nets() else 0)
        load = next(p for p in range(int(d.n_ptr[net]), int(d.n_ptr[net + 1])) if d.raw['p_dir'][p] == 0)
        xy = (gap + width(buf) / 2, float(d.pos[a, 1]) + float(d.size[a, 1]) / 2)
        made = insert_plans(d, [Plan(d.pin_names([load]), xy)], buf)
        self.assertAlmostEqual(float(d.pos[-1, 0]), gap, 3)             # (it is in the gap)
        s.add(made)
        self.assertEqual(s.original_sizes(), 1)
        self.assertNotEqual(S.masters(d)[a], first[a])
        self.assertEqual(S.masters(d)[b], first[b])
        self.assertEqual(S.illegal(d)['overlapping'], 0)


class FlowTest(unittest.TestCase):
    def flow(self, out, *args):
        need(DES)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
                   PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(attar.__file__))))
        r = subprocess.run([sys.executable, os.path.join(HERE, 'flow.py'), 'des', out, '--device', 'cpu', '--loops', '0',
                            '--restarts', '0', '--reserve', '10', '--min-step', '15'] + list(args),
                           capture_output=True, text=True, timeout=600, env=env)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        with open(os.path.join(out, 'des.flow.json')) as f:
            return json.load(f)

    def test_short_run(self):
        """Skew and greedy sizing in a short budget: a legal solution that gains, read from its files, without an overlap in
        the written DEF."""
        with tempfile.TemporaryDirectory() as out:
            log = self.flow(out, '--plan', 'skew,greedy', '--budget', '500', '--greedy-limit', '20')
            r = log['final']
            self.assertGreater(r['S30'], 200)
            self.assertEqual((r['more_illegal'], r['applied']['skipped']), ({}, 0))
            self.assertTrue(log['steps'][0]['kept'])
            cells = placed(os.path.join(out, 'des.sol.def'))
            d = need(DES)
            self.assertEqual(len(cells), sum(m is not None for m in S.masters(d)) + r['applied']['inserted'])   # (no ports)
            width, rows, e = {}, {}, d.edit()
            for master, x, y in cells.values():
                if master not in width:
                    width[master] = round(float(e._master_size(master)[0]) * d.dbu)
                rows.setdefault(y, []).append((x, x + width[master]))
            for row in rows.values():
                row.sort()
                self.assertTrue(all(a[1] <= b[0] for a, b in zip(row, row[1:])))

    def test_hold_is_protected(self):
        with tempfile.TemporaryDirectory() as out:
            r = self.flow(out, '--plan', 'skew', '--budget', '500', '--hold-loss', '0')['final']
            self.assertGreater(r['S30'], 50)
            for k in ('ths', 'whs'):
                self.assertGreaterEqual(r['solution'][k], r['base'][k] - 0.01)

    def test_an_illegal_step_is_refused(self):
        import argparse
        import flow
        need(DES)
        f = flow.Flow(argparse.Namespace(design='des', out='', hold_loss=None, margin=0.05))
        r = {'S30': 500.0, 'more_illegal': {'overlapping': (0, 2)}, 'base': {}, 'solution': {}}
        self.assertIn('illegal', f.refuse(r, 0.0))
        self.assertIsNone(f.refuse(dict(r, more_illegal={}), 0.0))
        self.assertEqual(f.refuse(dict(r, more_illegal={}), 499.97), 'no gain')


if __name__ == '__main__':
    unittest.main()
