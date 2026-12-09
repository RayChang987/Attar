"""Timer.resized after a resize that drops one master's last user while another master comes into use with as many
Liberty arcs: the timer's arrays hold the used masters' arcs only, so their count stays and the Liberty arc ids shift.
Before 1.1.7 the timer was updated in place with the old ids (wrong tables, silently). Since 1.1.7 the arrays hold
every master of the design's master list (ir._used_masters), which only grows: the ids never shift, a resize that frees a master updates the timer in place, and
the timing equals a timer built fresh on the resized design (on the same design, and on the design loaded again)."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))


class ResizeArcIdsTest(unittest.TestCase):

    def test_master_swap_with_equal_arc_count(self):
        from common import SMALL, need
        from attar.timing import ir as timing_mod
        d = need(SMALL)
        d.timing()
        names = d.names['masters']
        old = timing_mod.arrays(d)[0]['a_master'].astype(np.int64)
        tried = 0
        for c in torch.nonzero(d.movable).flatten().tolist():   # a master with one user, swapped to an unused one
            cm = np.asarray(d.raw['c_master']).astype(np.int64)
            m = int(cm[c])
            if (cm == m).sum() != 1:
                continue
            used = {names[int(k)] for k in set(cm.tolist()) if k >= 0}
            for n in d.equivalents(c):
                if n in used:
                    continue
                cm2 = cm.copy()
                if n in names:
                    cm2[c] = names.index(n)
                    new = timing_mod.arrays(d, c_master=cm2)[0]['a_master'].astype(np.int64)
                    if len(new) != len(old):
                        continue
                tried += 1
                if tried > 40:
                    self.skipTest('no such swap found')
                T = d._timer
                d.resize([c], [n])
                lo, hi = sorted((m, int(d.raw['c_master'][c])))
                if ((old > lo) & (old < hi)).any():     # used masters in between: the ids would shift (before 1.1.7)
                    break
                d.resize([c], [names[m]])                                       # not this one: back
                if d._timer is not T or d._timer is None:
                    d._release_timers('test', main=True)
                d.timing()
            else:
                continue
            break
        else:
            self.skipTest('no such swap in this design')
        r = d.timing()
        inc = (r.wns, r.tns, r.timer.amax.clone())
        d._release_timers('test', main=True)
        f = d.timing()
        self.assertEqual(inc[1], f.tns)
        self.assertEqual(inc[0], f.wns)
        self.assertTrue(torch.equal(inc[2], f.timer.amax))

    def _exact(self, d, cells, masters):
        """d's timing (incremental) equals a fresh timer on d and on the design loaded again and resized alike."""
        from common import SMALL, need
        r = d.timing()
        inc = (r.wns, r.tns, r.timer.amax.clone())
        d._release_timers('test', main=True)
        f = d.timing()
        d2 = need(SMALL)
        d2.resize(cells, masters)
        g = d2.timing()
        for o in (f, g):
            self.assertEqual(inc[0], o.wns)
            self.assertEqual(inc[1], o.tns)
            self.assertTrue(torch.equal(inc[2], o.timer.amax))

    def _sole_users(self, d):
        """(cell, its master, a used equivalent): cells alone on their master with an equivalent other cells use."""
        names = d.names['masters']
        cm = np.asarray(d.raw['c_master']).astype(np.int64)
        used = {names[int(k)] for k in set(cm.tolist()) if k >= 0}
        out = []
        for c in torch.nonzero(d.movable).flatten().tolist():
            m = int(cm[c])
            if (cm == m).sum() != 1:
                continue
            for n in d.equivalents(c):
                if n in used and n != names[m]:
                    out.append((c, names[m], n))
                    break
        return out

    def test_freeing_a_master_updates_in_place(self):
        from common import SMALL, need
        d = need(SMALL)
        d.timing()
        sole = self._sole_users(d)
        if not sole:
            self.skipTest('no cell alone on its master with a used equivalent')
        c, _, n = sole[0]
        T = d._timer
        n_lib = T.n_lib
        d.resize([c], [n])                      # c's master has no user left: the timer stays, the arc ids too
        self.assertIs(d._timer, T)
        self.assertEqual(T.n_lib, n_lib)
        cm = np.asarray(d.raw['c_master']).astype(np.int64)
        self._exact(d, [c], [n])
        self.assertTrue(np.isin(np.arange(len(d.names['masters'])), cm).sum() < len(d.names['masters']))   # freed

    def test_arc_ids_follow_the_design_only(self):
        """Arc ids depend on the design's state, not on its history: timed and then resized (freeing masters, in
        place), the arrays and the timer's Liberty arc ids equal those of the design loaded again, resized alike and
        timed only then."""
        from common import SMALL, need
        from attar.timing import ir as timing_mod
        d = need(SMALL)
        d.timing()
        sole = self._sole_users(d)[:3]
        if not sole:
            self.skipTest('no cell alone on its master with a used equivalent')
        T = d._timer
        cells, to = [c for c, _, _ in sole], [n for _, _, n in sole]
        d.resize(cells, to)
        self.assertIs(d._timer, T)
        d2 = need(SMALL)
        d2.resize(cells, to)
        r2 = d2.timing()
        self.assertTrue(np.array_equal(timing_mod.arrays(d)[0]['a_master'], timing_mod.arrays(d2)[0]['a_master']))
        arcs = lambda T: sorted(zip(*[np.asarray(x).tolist() for x in T._arcs_all[:3]]))   # noqa: E731 (lib id, from, to)
        self.assertEqual(arcs(d.timing().timer), arcs(r2.timer))

    def test_resizes_back_and_forth_stay_exact(self):
        from common import SMALL, need
        d = need(SMALL)
        d.timing()
        sole = self._sole_users(d)[:4]
        if not sole:
            self.skipTest('no cell alone on its master with a used equivalent')
        T = d._timer
        cur = {}
        for step in range(3):                   # away, back, away: no master new to the design, no rebuild
            for c, m, n in sole:
                cur[c] = n if step % 2 == 0 else m
                d.resize([c], [cur[c]])
                self.assertIs(d._timer, T)
                d.timing()
        cells = sorted(cur)
        self._exact(d, cells, [cur[c] for c in cells])


if __name__ == '__main__':
    unittest.main()
