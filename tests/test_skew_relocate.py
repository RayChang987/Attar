"""attar.algo.opt's engines that delay clocks and move cells: useful_skew and relocate_critical, on the CI designs. Results
are built again, by hand, in a design loaded anew, so they are measured by a new timer and power model."""
import tempfile
import unittest

import numpy as np
import torch

from common import BOOKSHELF, DEV, SMALL, attar, need
from attar import algo, netlist
from attar.algo.opt import Plan, RowSpace, insert_plans, measure, relocate_critical, schedule_skew, useful_skew
from attar.facts import MissingFacts
from attar.io.deffile import read_def
from attar.io.distill import REMOVED

DES, DES3 = 'after_fp/iccad2025/des', 'after_fp/iccad2025/des3'      # placed, with clock trees
MASTERS = ['BUFx2_ASAP7_75t_SL', 'HB1xp67_ASAP7_75t_SL', 'HB4xp67_ASAP7_75t_SL']      # three widths


def overlaps(d):
    return attar.Evaluator(d).legality()['overlapping']


def rebuilt(name, src, made):
    """The design loaded anew with src's delay buffers put in by hand, one edit each."""
    d = need(name)
    for b in made:
        c = int(src.cell_index([b.cell])[0])
        with d.edit() as e:
            loads = [e.pin(p) for p in b.loads]
            i = e.add_cell(b.master, src.pos[c].double().tolist(), orient=int(src.orient[c]), name=b.cell)
            n = e.add_net(b.net)
            e.connect(i, 'A', e._pin_net(loads[0]))
            e.connect(i, 'Y', n)
            e.move(loads, n)
    return d


class SkewTest(unittest.TestCase):
    def check(self, d, made, stats):
        """Real, legal, and only on register clock pins of the design as it was."""
        first = need(DES)
        res = first.timing()
        clock = res.graph().clock_of
        for b in made:
            q = first.pin_index(b.loads)
            self.assertTrue(bool((clock[q] >= 0).all()))
            self.assertEqual(len(set(first.p_net[q].tolist())), 1)
        self.assertTrue(torch.equal(first.pos, d.pos[:len(first.pos)]))
        self.assertEqual(netlist.check(d), [])
        self.assertEqual(overlaps(d), overlaps(first))
        self.assertEqual(attar.Evaluator(d).legality()['cells'], attar.Evaluator(first).legality()['cells'] + len(made))
        d2 = rebuilt(DES, d, made)
        res2, _, m = measure(d2)
        for k, v in m.items():
            self.assertAlmostEqual(v, stats['final'][k], delta=2e-5 * max(1.0, abs(v)))
        self.assertLessEqual(m['drv'], stats['base']['drv'])
        return res, res2

    def test_hold_gets_no_worse(self):
        d = need(DES)
        made, st = useful_skew(d, MASTERS)
        self.assertGreater(len(made), 0)
        self.assertGreater(st['gain'], 0.02)
        before, after = self.check(d, made, st)
        self.assertGreater(after.tns, before.tns)
        self.assertGreaterEqual(after.ths, before.ths - 0.05)
        self.assertGreaterEqual(after.whs, before.whs - 0.05)
        if DEV == 'cpu':
            d2 = need(DES)
            self.assertEqual(made, useful_skew(d2, MASTERS)[0])
            self.assertTrue(torch.equal(d.pos, d2.pos))

    def test_hold_loss(self):
        """What the rule holds back: hold falls by what is allowed at most, and much further when it is not looked at."""
        d = need(DES)
        made, st = useful_skew(d, MASTERS, hold_loss=100.0, rounds=1)
        before, after = self.check(d, made, st)
        self.assertGreaterEqual(after.ths, before.ths - 100.05)
        self.assertGreaterEqual(after.whs, before.whs - 100.05)
        d = need(DES)
        made, st = useful_skew(d, MASTERS, hold_loss=None, rounds=1)
        before, free = self.check(d, made, st)
        self.assertLess(free.ths, before.ths - 200.0)
        self.assertGreater(free.tns, after.tns)

    def test_targets(self):
        d = need(DES)
        m = measure(d)[2]
        pins, shift, st = schedule_skew(d, bound=20.0, hold_loss=None)
        self.assertEqual(len(pins), st['registers'])
        self.assertTrue((shift >= 0).all() and (shift <= 20.0).all() and (shift > 0).any())
        self.assertGreater(st['tns_shifted'], st['tns'])
        self.assertEqual(m, measure(d)[2])                                # the design's constraints are back
        self.assertEqual(d.timing_settings(), need(DES).timing_settings())

    def test_refused_buffers_leave_no_trace(self):
        d = need(DES)
        m = measure(d)[2]
        made, st = useful_skew(d, MASTERS[:1], objective=lambda m, base: 0.0, hold_loss=None, rounds=1)
        self.assertGreater(st['rounds'][0]['tried'], 0)
        self.assertEqual((made, st['final']), ([], m))
        self.assertEqual(measure(d)[2], m)
        self.assertEqual(netlist.check(d), [])
        self.assertEqual(attar.Evaluator(d).legality()['cells'], attar.Evaluator(need(DES)).legality()['cells'])

    def test_nets_of_a_marked_tree_are_marked(self):
        # algo.cts marks its nets USE CLOCK: the delayed ones too, for the timer, d.export and later edits
        d = need(SMALL).restore('reference')
        algo.legalize(d, verbose=False)
        algo.cts(d, verbose=False)
        algo.legalize(d, verbose=False)
        clocks = d.timing_settings()['clocks']
        for c in clocks.values():
            c['period'] *= 0.7
        d.set_timing(clocks=clocks)
        with tempfile.TemporaryDirectory() as t:                             # refused buffers: the same nets are written
            nets = []
            for k in range(2):
                d.export(t + '/%d.def' % k)
                nets.append({n: (sorted(p), a) for n, p, a in read_def(t + '/%d.def' % k)['nets']})
                if not k:
                    made, st = useful_skew(d, hold_loss=None, rounds=1, objective=lambda m, base: 0.0)
        self.assertGreater(st['rounds'][0]['tried'], 0)
        self.assertEqual((made, nets[0]), ([], nets[1]))
        made, st = useful_skew(d, hold_loss=None, rounds=1, objective=lambda m, base: (m['tns'] - base['tns']) / 100)
        self.assertGreater(len(made), 0)
        nets = [d.names['nets'].index(b.net) for b in made]
        self.assertTrue(set(nets) <= d.edit().clock_nets())
        with self.assertRaises(ValueError):
            insert_plans(d, [Plan(made[0].loads, (1.0, 1.0))], made[0].master)
        with tempfile.TemporaryDirectory() as t:
            d.export(t + '/skew.def')
            attrs = {n: a for n, _, a in read_def(t + '/skew.def')['nets']}
        for b in made:
            self.assertEqual(attrs[b.net], 'CLOCK')
        self.assertEqual(measure(d)[2], st['final'])
        d._netlist_changed('test')                                           # a timer built anew
        self.assertAlmostEqual(measure(d)[2]['tns'], st['final']['tns'], delta=1e-3 * abs(st['final']['tns']))
        d.debuffer()
        self.assertEqual(len(d.cell_index([b.cell for b in made])), len(made))
        self.assertFalse(bool((d.raw['c_flags'][d.cell_index([b.cell for b in made]).cpu().numpy()] & REMOVED).any()))

    def test_ideal_clock(self):
        d = need(DES)
        d.ideal_clocks()
        self.assertEqual(useful_skew(d, MASTERS)[0], [])


class RelocationTest(unittest.TestCase):
    RUN = dict(max_cells=25, rounds=1)

    def test_gain_is_real_and_legal(self):
        d = need(DES3)
        first = need(DES3)
        st = relocate_critical(d, **self.RUN)
        self.assertGreater(len(st['moved']), 0)
        self.assertGreater(st['gain'], 0.0)
        # what moved is what it says, in rows, on sites, without overlaps; no cell of the clock network, no fixed one
        moved = ((d.pos != first.pos).any(1) | (d.orient != first.orient)).nonzero().flatten()
        self.assertEqual(sorted(st['moved']), sorted(d.names['cells'][c] for c in moved.tolist()))
        self.assertTrue(bool(d.movable[moved].all()))
        clock = torch.zeros(len(d.pos), dtype=torch.bool, device=DEV)
        clock[d.p_cell[first.timing().graph().clock_of >= 0]] = True
        self.assertFalse(bool(clock[moved].any()))
        old, new = (attar.Evaluator(x).legality() for x in (first, d))
        self.assertEqual({k: v for k, v in old.items() if isinstance(v, int)}, {k: v for k, v in new.items() if isinstance(v, int)})
        # the same positions in a design loaded anew
        first.pos.data.copy_(d.pos); first.orient.copy_(d.orient); first.update_orient()
        m = measure(first)[2]
        self.assertEqual(m, {k: st['final'][k] for k in m})
        self.assertGreater(m['tns'], st['base']['tns'])
        self.assertLessEqual(m['drv'], st['base']['drv'])
        if DEV == 'cpu':
            d2 = need(DES3)
            self.assertEqual(st['moved'], relocate_critical(d2, **self.RUN)['moved'])
            self.assertTrue(torch.equal(d.pos, d2.pos))

    def test_frozen_and_refused(self):
        d = need(DES3)
        pos = d.pos.clone()
        self.assertEqual(relocate_critical(d, frozen=np.ones(len(pos), bool), **self.RUN)['trials'], 0)
        st = relocate_critical(d, displacement_weight=1e6, max_cells=3, rounds=1)
        self.assertGreater(st['trials'], 0)
        self.assertEqual((st['moved'], st['gain']), ([], 0.0))
        self.assertTrue(torch.equal(pos, d.pos))
        self.assertEqual(st['final']['tns'], measure(d)[2]['tns'])

    def test_rows_follow_a_move(self):
        """RowSpace after release and occupy is the RowSpace of the design with the cell at its new place."""
        d = need(DES)
        sp = RowSpace(d)
        rng = np.random.default_rng(3)
        for c in rng.choice(np.nonzero(sp.row_of >= 0)[0], 40, replace=False).tolist():
            w = sp.width[c]
            sp.release(c)
            x, y, r = sp.spots(*(float(v) for v in d.pos[int(rng.integers(len(d.pos)))]), w)[0]
            sp.occupy(r, x, w, c)
            d.pos.data[c, 0], d.pos.data[c, 1] = x, y
        new = RowSpace(d)
        np.testing.assert_array_equal(sp.row_of, new.row_of)
        np.testing.assert_allclose(sp.room, new.room, atol=1e-6)
        self.assertEqual(overlaps(d), 0)

    def test_missing_facts(self):
        for engine in (relocate_critical, useful_skew):
            with self.assertRaises(MissingFacts):
                engine(need(BOOKSHELF))


if __name__ == '__main__':
    unittest.main()
