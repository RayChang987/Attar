"""d.master_shapes: a master that an edit added routes with its own pin and OBS shapes, as in the written and reloaded design."""
import os
import tempfile
import unittest
import warnings

import numpy as np

from common import MEDIUM, need, source_lefs
from attar.io import st
from attar.eval.route import router
from attar.eval.rules import routing as R


class AddedMasters(unittest.TestCase):
    def test_same_inputs_as_with_the_fact(self):
        d = need(MEDIUM).restore('reference')
        t, _ = st.load(os.path.join(d.path, 'routing.safetensors'))
        if 'rm_pin' not in t:
            self.skipTest('routing fact without pin shapes')
        cm = np.asarray(d.raw['c_master'])
        n = d.names
        drop = [m for m in np.argsort(-np.bincount(cm[cm >= 0], minlength=len(n['masters'])))[:40].tolist() if (t['rm_master'] == m).any()]
        pin = {int(d.raw['m_pin_ptr'][m]) + k: p for m, ps in enumerate(n['master_pins']) for k, p in enumerate(ps)}
        sh = {n['masters'][m]: [(n['layers'][t['rm_layer'][i]], [v / d.dbu for v in t['rm_rect'][i].tolist()], pin.get(int(t['rm_pin'][i])))
                                for i in np.nonzero(t['rm_master'] == m)[0]] for m in drop}
        keep = ~np.isin(t['rm_master'], drop)
        cut = {k: v[keep] if k.startswith('rm_') else v for k, v in t.items()}
        load, short = st.load, [False]

        def fake(path, *a, **k):
            r = load(path, *a, **k)
            return (dict(cut), r[1]) if short[0] and path.endswith('routing.safetensors') else r
        st.load = fake
        self.addCleanup(setattr, st, 'load', load)

        def inputs():
            _g, h, v, pt, gp, lay, *_r = router._setup(d, None, None, None)
            return h, v, pt, gp, lay
        same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(a, b))  # noqa: E731
        ref = inputs()
        short[0] = True
        with self.assertWarnsRegex(UserWarning, 'add_master_shapes'):
            other = inputs()
        self.assertFalse(same(ref, other))                         # (their pins' centers: other gcells)
        with tempfile.TemporaryDirectory() as tmp:                 # (the same shapes, as a LEF file)
            lef = os.path.join(tmp, 'cells.lef')
            with open(lef, 'w') as f:
                for m in drop:
                    nm = n['masters'][m]
                    f.write('MACRO %s\n  CLASS CORE ;\n  SIZE %.6f BY %.6f ;\n' % ((nm,) + tuple(v / d.dbu for v in d.raw['m_size'][m])))
                    rect = lambda lay, r: '      LAYER %s ;\n        RECT %.6f %.6f %.6f %.6f ;\n' % ((lay,) + tuple(r))  # noqa: E731
                    for p in dict.fromkeys(p for _l, _r, p in sh[nm] if p is not None):
                        f.write('  PIN %s\n    PORT\n%s    END\n  END %s\n' % (p, ''.join(rect(lay, r) for lay, r, q in sh[nm] if q == p), p))
                    obs = [(lay, r) for lay, r, p in sh[nm] if p is None]
                    if obs:
                        f.write('  OBS\n%s  END\n' % ''.join(rect(*x) for x in obs))
                    f.write('END %s\n' % nm)
            self.assertIs(d.add_master_shapes(lef), d)
        d._shapeless_told = False
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            self.assertTrue(same(ref, inputs()))
        self.assertIs(R.with_added_masters(d, t), t)               # (nothing added: the fact as it is)
        m = next(m for m in drop if any(p is None for _l, _r, p in sh[n['masters'][m]]))
        own, n['master_pins'][m] = n['master_pins'][m], []         # a master without pins blocks its tracks too
        self.addCleanup(n['master_pins'].__setitem__, m, own)
        got = R.with_added_masters(d, cut)
        self.assertEqual(int(got['rm_obs'][got['rm_master'] == m].sum()), int(t['rm_obs'][t['rm_master'] == m].sum()))

    def test_shapes_read_from_the_libraries_are_those_of_the_fact(self):
        d = need(MEDIUM)
        t, _ = st.load(os.path.join(d.path, 'routing.safetensors'))
        if 'rm_pin' not in t:
            self.skipTest('routing fact without pin shapes')
        d.add_master_shapes(source_lefs(d))                        # (skips where the source files are not here)
        none = {k: v[:0] if k.startswith('rm_') else v for k, v in t.items()}
        got = R.with_added_masters(d, none)
        for k in ('rm_master', 'rm_layer', 'rm_rect', 'rm_obs', 'rm_pin'):
            self.assertEqual(got[k].dtype, t[k].dtype, k)
            self.assertTrue(np.array_equal(got[k], t[k]), k)


if __name__ == '__main__':
    unittest.main()
