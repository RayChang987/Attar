"""Timing-driven global routing (d.global_route(timing=True): attar.naive.tdgr on the cugr engine's timing= term)."""
import unittest

import numpy as np

from common import need

from attar import route
from attar.naive import tdgr

from test_cugr import components

AES = 'after_fp/orfs_asap7/aes'


class TdgrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = need(AES)
        cls.d.load_reference()
        cls.rt, cls.st = route.global_route(cls.d, engine='cugr', verbose=False)
        cls.tm = cls.d.timing(routes=cls.rt)

    def test_inputs(self):
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30)
        P = len(self.d.raw['p_cell'])
        self.assertEqual(len(tin['w']), P)
        self.assertTrue(((tin['w'] >= 0) & (tin['w'] <= 1)).all())
        self.assertGreater((tin['w'] > 0.5).sum(), 0)              # the worst paths' pins weigh about 1
        rd = tin['rdrv']
        self.assertTrue((rd >= 0).all() and np.median(rd[rd > 0]) > 0.1)   # kohm
        self.assertTrue((tin['r'][1:9] > 0).all())                  # M2..M9

    def test_zero_weights_same_routes(self):
        """Weights 0: the timing term is 0, the routes are cugr's."""
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30, w=np.zeros(len(self.d.raw['p_cell'])))
        rt, _ = route.global_route(self.d, engine='cugr', verbose=False, timing=tin)
        self.assertTrue(np.array_equal(rt.seg, self.rt.seg))

    def test_timing_driven(self):
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30, alpha=0.6, first=0.5, decay=0.8)
        rt, st = route.global_route(self.d, engine='cugr', verbose=False, timing=tin)
        self.assertEqual(st['overflow_3d'], 0)
        rt._n_ptr = self.d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())
        tm = self.d.timing(routes=rt)
        self.assertGreater(tm.tns, self.tm.tns)                      # better TNS than cugr's

    def test_timing_true(self):
        """global_route(timing=True): from cugr's final state, only the critical nets ripped up; routed, connected,
        no overflow, better TNS than cugr's; it implies engine='cugr' (engine='pattern' with it is an error)."""
        rt, st = route.global_route(self.d, timing=True, verbose=False)       # (no engine=: cugr)
        self.assertEqual(st['engine'], 'cugr')
        self.assertEqual(st['overflow_3d'], 0)
        rt._n_ptr = self.d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())
        self.assertGreater(self.d.timing(routes=rt).tns, self.tm.tns)
        rt2, _ = self.d.global_route(engine='cugr', timing=True, verbose=False)
        self.assertTrue(np.array_equal(rt.seg, rt2.seg))
        with self.assertRaises(ValueError):
            route.global_route(self.d, engine='pattern', timing=True)

    def test_warm_nothing_to_rip(self):
        """A warm run with no net at warm_w (nothing ripped up): the earlier run's routes; timing=True with no
        critical net returns the plain run."""
        from attar.naive.cugr import global_route as cugr
        rp, sp = cugr(self.d, verbose=False, keep_state=True)
        tin = tdgr.timing_inputs(self.d, self.tm, alpha=(0.0, 1.0), alpha_pick=True, alpha_sink=(1.0,))
        tin['warm_w'] = 2.0
        rt, st = cugr(self.d, verbose=False, timing=tin, warm=sp.pop('state'))
        key = lambda r: np.unique(np.c_[r.seg_net, r.seg], axis=0)
        self.assertTrue(np.array_equal(key(rt), key(rp)))
        _, st = tdgr.route(self.d, warm_w=2.0)
        self.assertEqual(st.get('timing_critical_nets'), 0)

    def test_gate(self):
        """A congested plain run (the gate forced here): plain cugr also at its own via cost, the lower overflow
        returned (cugr's own on a tie, so engine='cugr''s routes)."""
        from attar.naive import cugr
        rt, st = tdgr.route(self.d, congested=-1.0)
        self.assertEqual(st['timing_gate']['used'], 'default')                   # a tie (no overflow): cugr's own
        self.assertTrue(np.array_equal(rt.seg, self.rt.seg))
        self.assertIn('timing_congested', st)
        real = cugr.global_route

        def fake(d, *a, **kw):                  # cugr's own via cost made to overflow more
            r, s = real(d, *a, **kw)
            if 'via_cost' not in kw:
                s['overflow_3d'] += 1.0
            return r, s
        cugr.global_route = fake
        try:
            rt2, st2 = tdgr.route(self.d, congested=-1.0)
        finally:
            cugr.global_route = real
        self.assertEqual(st2['timing_gate']['used'], 'via_cost')
        self.assertEqual(st2['timing_gate']['overflow_3d_default'], st['overflow_3d'] + 1.0)
        self.assertLessEqual(st2['overflow_3d'], st2['timing_gate']['overflow_3d_default'])

    def test_triton_dp_timing(self):
        """On a GPU: the Triton DP (double precision) with the timing terms routes as the torch DP."""
        from attar.naive import cugr
        if self.d.device.type != 'cuda' or not cugr._HAS_TRITON:
            self.skipTest('no GPU or no Triton')
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30, decay=0.8)
        old = cugr._TRITON_DP, cugr._DP_FP32
        try:
            out = []
            for tri in (False, True):
                cugr._TRITON_DP, cugr._DP_FP32 = tri, False
                rt, _ = route.global_route(self.d, engine='cugr', verbose=False, timing=tin, maze_rounds=0)
                out.append(np.unique(np.c_[rt.seg_net, rt.seg], axis=0))
        finally:
            cugr._TRITON_DP, cugr._DP_FP32 = old
        self.assertTrue(np.array_equal(out[0], out[1]))


if __name__ == '__main__':
    unittest.main()
