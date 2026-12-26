"""attar.algo.opt: the rows' free space, buffers on free sites, sizing; on the CI designs. Results are measured again
on a design loaded anew, so by a new timer and power model."""
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np
import torch

from common import BOOKSHELF, DEV, MACRO_DESIGNS, SMALL, attar, broken, need
from attar import algo, netlist
from attar.algo.opt import (GreedySizer, LRSizer, Plan, RowSpace, buffer_heavy_nets, choose_isolation, improvement,
                            insert_plans, isolate_noncritical, isolation_plans, measure, place_cells, tns_multipliers)
from attar.facts import MissingFacts

DES = 'after_fp/iccad2025/des'                                # placed, legal
BUF = 'BUFx2_ASAP7_75t_SL'


def legal(name):
    d = need(name).restore('reference')
    algo.legalize(d, verbose=False)
    return d


def same(a, b):
    return {k: a[k] for k in a if a[k] != b[k]} == {}


class RowSpaceTest(unittest.TestCase):
    def test_not_imported_with_algo(self):
        code = 'import sys, attar.algo; assert not [m for m in sys.modules if m.startswith("attar.algo.opt")]'
        subprocess.run([sys.executable, '-c', code], check=True, cwd=attar.paths.REPO)

    def test_room_and_find_against_a_scan(self):
        d = legal(SMALL)
        sp = RowSpace(d)
        u = lambda t: torch.round(t.double() * d.dbu).long().cpu().numpy()  # noqa: E731  (database units)
        pos, size, rows = u(d.pos), u(d.size), u(d.row_box)
        site = int(round(sp.site_w * d.dbu))
        cells = np.nonzero(sp.row_of >= 0)[0]
        solid = np.nonzero(((d.flags & 8) == 0).cpu().numpy())[0]                       # (TERMINAL)
        def free(r, x, w):
            """Is [x, x + w) of row r inside it and clear of every cell?"""
            y0, y1 = rows[r, 1], rows[r, 3]
            on = solid[(pos[solid, 1] < y1) & (pos[solid, 1] + size[solid, 1] > y0)]
            return rows[r, 0] <= x and x + w <= rows[r, 2] and not ((pos[on, 0] < x + w) & (pos[on, 0] + size[on, 0] > x)).any()
        for c in cells[::7]:
            x1, r = pos[c, 0] + size[c, 0], sp.row_of[c]
            room = int(round(sp.room[c] * d.dbu))
            self.assertTrue(room == 0 or free(r, x1, room))
            self.assertFalse(free(r, x1, room + 1))
            self.assertTrue(sp.fits(c, (size[c, 0] + room) / d.dbu))                      # exactly the room, not a unit more
            self.assertFalse(sp.fits(c, (size[c, 0] + room + 1) / d.dbu))
        rng = np.random.default_rng(0)
        for _ in range(12):
            x, y = (float(v) for v in d.pos[rng.choice(cells)])
            w = int(rng.integers(1, 9)) * site
            best = min(abs(s / d.dbu - x) + abs(rows[r, 1] / d.dbu - y) for r in range(len(rows))
                       for s in range(rows[r, 0], rows[r, 2] - w + 1, site) if free(r, s, w))
            fx, fy, r = sp.find(x, y, w / d.dbu, max_rows=len(rows))
            self.assertAlmostEqual(abs(fx - x) + abs(fy - y), best, places=4)
            self.assertTrue(free(r, int(round(fx * d.dbu)), w))
            sp.occupy(r, fx, w / d.dbu)
            self.assertNotEqual(sp.find(x, y, w / d.dbu)[:2], (fx, fy))
            sp = RowSpace(d)

    def test_place_cells_moves_nothing_else(self):
        d = legal(MACRO_DESIGNS[0])                                                    # rows cut by macros
        self.assertEqual(broken(d), {})
        cells = np.random.default_rng(1).choice(np.nonzero(RowSpace(d).row_of >= 0)[0], 200, replace=False)
        before = d.pos.clone()
        to = before[torch.as_tensor(cells[::-1].copy(), device=DEV)].cpu().numpy()        # each to another one's place
        out = place_cells(d, cells, to)
        self.assertEqual([c for c, _, _ in out], cells.tolist())
        self.assertEqual(broken(d), {})
        rest = torch.ones(len(before), dtype=torch.bool, device=DEV); rest[torch.as_tensor(cells, device=DEV)] = False
        self.assertTrue(torch.equal(before[rest], d.pos[rest]))
        self.assertGreater(int((before != d.pos).any(1).sum()), 100)

    def test_no_room_changes_nothing(self):
        d = legal(SMALL)
        before = d.pos.clone()
        c = int(np.nonzero(RowSpace(d).row_of >= 0)[0][0])
        d.size[c, 0] = 1e4
        with self.assertRaises(RuntimeError):
            place_cells(d, [c])
        self.assertTrue(torch.equal(before, d.pos))

    def test_missing_facts(self):
        d = need(BOOKSHELF)
        for engine in (GreedySizer, LRSizer, lambda d: buffer_heavy_nets(d, BUF, 10.0), lambda d: insert_plans(d, [], BUF)):
            with self.assertRaises(MissingFacts):
                engine(d)
        with self.assertRaises(MissingFacts):
            RowSpace(need('before_fp/orfs_asap7/aes'))                                 # no placement yet


class BufferingTest(unittest.TestCase):
    def check(self, d, made, n0, before):
        """The buffers are in, legal, in a consistent netlist; each one's loads were on the net it is on."""
        self.assertGreater(len(made), 0)
        self.assertEqual(len(d.pos), n0 + len(made))
        self.assertEqual(netlist.check(d), [])
        self.assertEqual(broken(d), {})
        self.assertEqual(attar.Evaluator(d).legality()['cells'], before['cells'] + len(made))
        nets, p_net = d.names['nets'], d.p_net.cpu().numpy()
        for b in made:
            on = {nets[p_net[p]] for p in d.pin_index(b.loads).tolist()}
            self.assertTrue(b.net in on or any(b.net == nets[p_net[int(d.pin_index([x.cell + '/A'])[0])]] for x in made))
        # the timer that followed the edit agrees with a new one
        m = measure(d)[2]
        d._release_timers('test')
        self.assertTrue(same(m, measure(d)[2]))

    def test_heavy_nets(self):
        d = need(DES)
        before, n0 = attar.Evaluator(d).legality(), len(d.pos)
        clock = [int(k) for k in d.edit().clock_nets()]
        pins = {k: int(d.n_ptr[k + 1] - d.n_ptr[k]) for k in clock}
        made = buffer_heavy_nets(d, BUF, min_load=20.0, group=8)
        self.check(d, made, n0, before)
        self.assertEqual(pins, {k: int(d.n_ptr[k + 1] - d.n_ptr[k]) for k in clock})
        d2 = need(DES)
        self.assertEqual(made, buffer_heavy_nets(d2, BUF, min_load=20.0, group=8))
        self.assertTrue(torch.equal(d.pos, d2.pos))

    def test_heavy_clock_nets(self):
        """clock=True: the clock nets are split too; every register stays on the clock."""
        d = need(DES)
        before, n0 = attar.Evaluator(d).legality(), len(d.pos)
        clock = [int(k) for k in d.edit().clock_nets()]
        largest = max(clock, key=lambda k: int(d.n_ptr[k + 1] - d.n_ptr[k]))
        pins = int(d.n_ptr[largest + 1] - d.n_ptr[largest])
        timed = {k for k, (setup, _) in d.timing().endpoint_slacks().items() if np.isfinite(setup)}
        made = buffer_heavy_nets(d, BUF, min_load=5.0, group=8, clock=True)
        self.check(d, made, n0, before)
        self.assertLess(int(d.n_ptr[largest + 1] - d.n_ptr[largest]), pins)
        self.assertEqual({k for k, (setup, _) in d.timing().endpoint_slacks().items() if np.isfinite(setup)}, timed)

    def test_isolation(self):
        d = need(DES)
        before, n0 = attar.Evaluator(d).legality(), len(d.pos)
        res = d.timing()
        slack = res.pin_slack()
        clock = res.graph().clock_of >= 0
        plans = isolation_plans(d, res, margin=30.0, min_fanout=4)
        for drv, ps in plans.items():
            p = int(d.pin_index([drv])[0])
            self.assertLess(float(slack[p]), 0)
            self.assertFalse(bool(clock[p]))
            q = d.pin_index([x for pl in ps for x in pl.loads])
            self.assertTrue(bool((d.p_net[q] == d.p_net[p]).all()))
            self.assertTrue(bool((slack[q] > slack[p] + 30.0).all()))
        made = isolate_noncritical(d, BUF, margin=30.0, min_fanout=4, max_nets=5)
        self.assertEqual([b.loads for b in made], [pl.loads for ps in list(plans.values())[:5] for pl in ps])
        self.check(d, made, n0, before)

    def test_isolation_of_clock_nets(self):
        """clock=True: buffers on the clock nets, and only then; every register is still timed."""
        d = need(DES)
        before, n0 = attar.Evaluator(d).legality(), len(d.pos)
        clock = {d.names['nets'][k] for k in d.edit().clock_nets()}
        nets, p_net = list(d.names['nets']), d.p_net.cpu().numpy()
        setting = dict(margin=20.0, group=12, min_fanout=4)
        on = lambda c: {nets[p_net[int(d.pin_index([p])[0])]] for p in isolation_plans(d, d.timing(), clock=c, **setting)}  # noqa: E731
        self.assertFalse(on(False) & clock)
        self.assertTrue(on(True) & clock)
        timed = {k for k, (setup, _) in d.timing().endpoint_slacks().items() if np.isfinite(setup)}
        plans, stats = choose_isolation(lambda: need(DES), [dict(master=BUF, clock=True, **setting)])
        self.assertGreater(stats['gain'], 0)
        with self.assertRaises(ValueError):
            insert_plans(d, plans)
        self.check(d, insert_plans(d, plans, clock=True), n0, before)
        self.assertEqual({k for k, (setup, _) in d.timing().endpoint_slacks().items() if np.isfinite(setup)}, timed)

    def test_heavy_nets_by_slack(self):
        d = need(DES)
        res = d.timing()
        over = {b.net for b in buffer_heavy_nets(need(DES), BUF, min_load=20.0, group=8, rounds=1)}
        less = buffer_heavy_nets(d, BUF, min_load=20.0, group=8, rounds=1, max_slack=0.0)
        self.assertTrue(0 < len(less) < len(over))
        slack = need(DES).timing().pin_slack()
        self.assertLess(float(res.summary()['wns']), 0.0)
        d0 = need(DES)
        for b in less:                                                                 # (their driver was violating)
            net = d0.p_net[d0.pin_index(b.loads[:1])[0]]
            self.assertLess(float(slack[(d0.p_net == net) & (d0.pin_dir == 1)].min()), 0.0)

    def test_plans_that_are_refused(self):
        d = need(DES)
        nets, on_cell = d.p_net.cpu().numpy(), ((d.flags[d.p_cell] & 8) == 0).cpu().numpy()      # (not TERMINAL)
        sinks = np.nonzero((d.pin_dir == 0).cpu().numpy() & on_cell)[0]
        outs = np.nonzero((d.pin_dir == 1).cpu().numpy() & on_cell)[0]
        driver = {nets[p]: p for p in outs}
        clock = set(d.edit().clock_nets())
        a, b = [p for p in sinks if nets[p] not in clock and nets[p] in driver][::1000][:2]
        c = next(p for p in sinks if nets[p] in clock)
        out = driver[nets[a]]
        name = lambda *p: d.pin_names([int(x) for x in p])  # noqa: E731
        plan = lambda *p: Plan(name(*p), (1.0, 1.0))  # noqa: E731
        for plans in ([plan(a, b)], [plan(c)], [plan(a, out)], [plan(a), plan(a, b)], [plan(a), plan(a)]):
            with self.assertRaises(ValueError):
                insert_plans(d, plans, BUF)
        for m in ('INVx1_ASAP7_75t_SL', 'no_such_cell'):
            with self.assertRaises(ValueError):
                insert_plans(d, [plan(a)], m)
        tall = d.edit()._master_size(BUF) * torch.tensor([1.0, 2.0], device=d.device)
        with mock.patch.object(netlist.Edit, '_master_size', return_value=tall), self.assertRaisesRegex(ValueError, 'one row'):
            insert_plans(d, [plan(a)], BUF)                      # two rows high: it would lie on the cells of the next row
        self.assertEqual(len(d.pos), len(need(DES).pos))


class ChooseIsolationTest(unittest.TestCase):
    SETTINGS = [dict(master=BUF, margin=30.0, min_fanout=4), dict(master=BUF, margin=80.0, group=20, min_fanout=4)]

    def test_plans_are_what_was_measured(self):
        """The plans of the best share give its metrics again, legally; plans of two settings go into one edit."""
        plans, st = choose_isolation(lambda: need(DES), self.SETTINGS, objective=lambda m, base: m['hpwl'] - base['hpwl'])
        self.assertGreater(len(plans), 0)                        # (an objective that any buffer raises)
        self.assertEqual(st['gain'], max(g for _, g, _ in st['trials']))
        d = need(DES)
        n0 = len(d.pos)
        made = insert_plans(d, plans)
        self.assertEqual([b.master for b in made], [p.master for p in plans][:len(made)])
        self.assertEqual(len(d.pos), n0 + len(made))
        self.assertTrue(same(measure(d)[2], st['final']))
        self.assertEqual(netlist.check(d), [])
        self.assertEqual(broken(d), {})
        again, st2 = choose_isolation(lambda: need(DES), self.SETTINGS, objective=lambda m, base: m['hpwl'] - base['hpwl'])
        if DEV == 'cpu':
            self.assertEqual((plans, st), (again, st2))

    def test_nothing_when_nothing_helps(self):
        plans, st = choose_isolation(lambda: need(DES), self.SETTINGS[:1], shares=(1.0, ), objective=lambda m, base: 0.0)
        self.assertEqual((plans, st['gain'], st['final']), ([], 0.0, st['base']))
        self.assertEqual(choose_isolation(lambda: need(DES), [dict(master=BUF, margin=1e6)])[0], [])

    def test_a_setting_without_nets_or_room(self):
        """A setting that finds no net leaves the others as they are; so does one whose buffers find no free spot."""
        score = lambda m, base: m['hpwl'] - base['hpwl']  # noqa: E731
        none = dict(master=BUF, margin=1e6)
        plans, st = choose_isolation(lambda: need(DES), [self.SETTINGS[0]], objective=score)
        more, st2 = choose_isolation(lambda: need(DES), [none, self.SETTINGS[0]], objective=score)
        self.assertEqual(st2['trials'][0], (0, 0.0, st2['base']))
        if DEV == 'cpu':
            self.assertEqual((plans, st['trials']), (more, st2['trials'][1:]))
        with mock.patch.object(RowSpace, 'find', return_value=None):
            plans, st = choose_isolation(lambda: need(DES), self.SETTINGS, objective=score)
        self.assertEqual((plans, st['gain']), ([], 0.0))

    def test_a_plan_needs_a_master(self):
        d = need(DES)
        drv = isolation_plans(d, d.timing(), margin=30.0, min_fanout=4)
        with self.assertRaises(ValueError):
            insert_plans(d, next(iter(drv.values())))


class LRSizerTest(unittest.TestCase):
    def test_a_batch_undone_as_a_whole(self):
        """Every move of a batch lies next to a new violation: all are undone, the design is as before, the run goes on."""
        d = need(DES)
        self.assertEqual(d.resize([], []), [])
        s = LRSizer(d)
        measured, calls = s._measure, []

        def undo_all(res, moves, old):
            cells = [t[0] for t in moves]
            d.resize(cells, old, check=False)
            s.tabu[cells] = True
            return [], []

        def violating():                                 # (the first batch seems to add violations)
            res, pw, m, value = measured()
            calls.append(value)
            return res, pw, dict(m, drv=10**6) if len(calls) == 1 else m, 1.0 if len(calls) == 1 else value
        s._undo_near, s._measure = undo_all, violating
        st = s.run(iters=1)
        self.assertEqual([(h['moves'], h['accepted']) for h in st['history']], [(0, False)])
        self.assertEqual((s.changes(), st['gain']), ([], 0.0))

    def test_multipliers(self):
        """Flow is conserved at every pin, and a multiplier is what a delay costs: the paths' share of the violations."""
        res = need(DES).timing()
        g, lam = res.graph(), tns_multipliers(res)
        P = len(lam.pin)
        add = lambda i, v: torch.zeros(P, device=DEV).index_add_(0, i, v)  # noqa: E731
        ends = torch.zeros(P, device=DEV)
        e = torch.unique(res.endpoint_required().pin)
        slack = res.pin_slack()[e].float()
        ends[e] = torch.sigmoid((3.0 - slack.nan_to_num(posinf=1e9)) / 1.5)
        net = ~g.n_loop
        out = add(g.c_from, lam.cell_arc) + add(g.n_from[net], lam.pin[g.n_to[net]]) + ends
        self.assertTrue(torch.allclose(out, lam.pin, rtol=1e-4, atol=1e-4))
        driven = torch.zeros(P, dtype=torch.bool, device=DEV); driven[g.c_to[g.c_searched]] = True
        arriving = driven & torch.isfinite(res.arrivals().max.amax(1))
        self.assertTrue(torch.allclose(add(g.c_to, lam.cell_arc)[arriving], lam.pin[arriving], rtol=1e-4, atol=1e-4))
        self.assertGreater(float(lam.pin.max()), 1.0)
        # undivided: at least the split ones, and no pin above every endpoint once, however many paths meet in it
        whole = tns_multipliers(res, split=False)
        self.assertTrue(bool((whole.pin >= lam.pin * (1 - 1e-3) - 1e-4).all()))
        self.assertLessEqual(float(whole.pin.max()), float(ends.sum()) * (1 + 1e-4))

    def test_gain_is_real_and_repeats(self):
        d = need(DES)
        before = d.pos.clone()
        s = LRSizer(d)
        st = s.run(iters=8)
        ch = s.changes()
        self.assertGreater(st['gain'], 0.03)
        self.assertLessEqual(st['final']['drv'], st['base']['drv'])
        self.assertTrue(torch.equal(before, d.pos))
        self.assertEqual(broken(d), {})
        d2 = need(DES)
        d2.resize([c for c, _ in ch], [m for _, m in ch])                               # (check: in their classes)
        self.assertTrue(same(measure(d2)[2], st['final']))
        s2 = LRSizer(need(DES))
        s2.run(iters=8)
        self.assertEqual(ch, s2.changes())

    def test_frozen_and_excluded(self):
        d = need(DES)
        frozen = np.arange(len(d.pos)) % 2 == 0
        banned = {m for lib in d.library() for m in lib.cid if m.endswith('_SL')}
        s = LRSizer(d, frozen=frozen, exclude=banned)
        s.run(iters=3)
        ch = s.changes()
        self.assertGreater(len(ch), 0)
        clock = d.timing().graph().clock_of >= 0
        for c, m in ch:
            i = int(d.cell_index([c])[0])
            self.assertFalse(frozen[i])
            self.assertNotIn(m, banned)
            self.assertFalse(bool((clock & (d.p_cell == i) & (d.pin_dir == 1)).any()))


class GreedySizerTest(unittest.TestCase):
    RUN = dict(iters=3, phases=('timing', 'power'))

    def test_gain_is_real_and_repeats(self):
        d = need(DES)
        before = d.pos.clone()
        s = GreedySizer(d)
        st = s.run(**self.RUN)
        ch = s.changes()
        self.assertGreater(st['gain'], 0.01)
        self.assertEqual(st['changes'], len(ch))
        self.assertLessEqual(st['final']['drv'], st['base']['drv'])
        self.assertTrue(torch.equal(before, d.pos))
        self.assertEqual(broken(d), {})
        d2 = need(DES)
        m0 = measure(d2)[2]
        d2.resize([c for c, _ in ch], [m for _, m in ch])                               # (check: in their classes)
        m = measure(d2)[2]
        self.assertTrue(same(m0, st['base']))
        self.assertTrue(same(m, st['final']))
        self.assertEqual(improvement(m, m0), st['gain'])
        s2 = GreedySizer(need(DES))
        s2.run(**self.RUN)
        self.assertEqual(ch, s2.changes())

    def test_frozen_and_excluded(self):
        d = need(DES)
        N = len(d.pos)
        frozen = np.arange(N) % 2 == 0
        banned = {m for lib in d.library() for m in lib.cid if m.endswith('_SL')}
        s = GreedySizer(d, frozen=frozen, exclude=banned)
        s.run(**self.RUN)
        ch = s.changes()
        self.assertGreater(len(ch), 0)
        for c, m in ch:
            self.assertFalse(frozen[int(d.cell_index([c])[0])])
            self.assertNotIn(m, banned)

    def test_objective(self):
        d = need(DES)
        s = GreedySizer(d, objective=lambda m, base: base['leakage'] - m['leakage'])
        st = s.run(iters=2, phases=('power', ))
        self.assertGreaterEqual(st['gain'], 0.0)
        self.assertEqual(st['gain'], st['base']['leakage'] - st['final']['leakage'])

    def test_improvement(self):
        base = {'tns': -100.0, 'power': 2.0, 'hpwl': 10.0}
        self.assertAlmostEqual(improvement({'tns': -50.0, 'power': 1.0, 'hpwl': 11.0}, base), 0.5 + 0.5 - 0.1)
        self.assertAlmostEqual(improvement({'tns': -50.0, 'power': 1.0, 'hpwl': 11.0}, base, 1.0, 0.0, 0.0), 0.5)
        met = dict(base, tns=0.0)
        self.assertLess(improvement(dict(met, tns=-5.0, power=1.0), met), 0.0)          # timing that is met is not traded


if __name__ == '__main__':
    unittest.main()
