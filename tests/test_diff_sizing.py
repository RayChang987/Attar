"""attar.algo.opt.DiffSTA against the timer and against finite differences, kernels.Rows against plain sums; on the CI designs."""
import unittest

import numpy as np
import torch

from common import DEV, SMALL, need
from attar import algo, kernels
from attar.algo.opt import DiffSTA, RowSpace
from attar.eval.timing.tables import nldm

DES = 'after_fp/iccad2025/des'                                # placed, legal; the clock drives the registers directly


def soft(m, seed=0):
    """Random weights over the allowed candidates, the present master ahead."""
    g = torch.Generator().manual_seed(seed)
    z = m.start * 3 + torch.randn(m.start.shape, generator=g).to(DEV)
    return torch.softmax(z.masked_fill(~m.allowed, -1e9), 1)


def with_tree():
    """A small design, legal, with buffers in its clock tree and their mask of cells."""
    d = need(SMALL).restore('reference')
    algo.legalize(d, verbose=False)
    algo.cts(d, verbose=False)
    algo.legalize(d, verbose=False)
    on = torch.zeros(len(d.pos), dtype=torch.bool, device=DEV)
    on[d.p_cell[(d.timing().graph().clock_of >= 0) & (d.pin_dir == 1)]] = True
    return d, on


def resize_to(d, m, choice):
    """Give the design the masters of choice; the cells resized."""
    v = torch.nonzero(choice).flatten()
    cells, js = m.cells[v].tolist(), choice[v].tolist()
    d.resize(cells, [m.tables.cands[d.raw['c_master'][c]][j][0] for c, j in zip(cells, js)])
    return cells


class RowsTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.i = torch.randint(0, 50, (20000,), generator=g).to(DEV)
        self.v = (torch.randn(20000, 3, generator=g) * 10.0 ** torch.randint(-6, 4, (20000, 1), generator=g)).to(DEV)

    def test_sum(self):
        exact = torch.ones(60, 3, dtype=torch.float64, device=DEV).index_add_(0, self.i, self.v.double())
        rows = kernels.Rows(self.i)
        out = [f(torch.ones(60, 3, device=DEV)) for f in 3 * [lambda t: rows.add(t, self.v)] + [lambda t: kernels.add_at(t, self.i, self.v)]]
        for o in out:
            self.assertTrue(torch.equal(o, out[0]))
        self.assertLess(float((out[0] - exact).abs().max() / exact.abs().max()), 1e-6)
        none = kernels.Rows(self.i[:0])
        self.assertTrue(torch.equal(none.add(torch.ones(4, device=DEV), self.v[:0, 0]), torch.ones(4, device=DEV)))

    def test_gradient(self):
        g = []
        for take in (lambda x: x[self.i], kernels.Rows(self.i).take):
            x = torch.linspace(-1, 1, 180, device=DEV, dtype=torch.float64).view(60, 3).requires_grad_(True)
            (take(x) ** 2 * self.v).sum().backward()
            g.append(x.grad)
        self.assertTrue(torch.allclose(g[0], g[1], rtol=1e-12))


class DiffSTATest(unittest.TestCase):
    def test_tables(self):
        """The values are nldm()'s, the derivatives those of its bilinear pieces."""
        from attar.algo.opt.diff_sta import _Tables
        lib = need(DES).timing().library()
        g = torch.Generator().manual_seed(0)
        n = 4000
        a, s = torch.randint(0, len(lib.ix1), (n,), generator=g).to(DEV), torch.randint(0, 4, (n,), generator=g).to(DEV)
        ok = lib.n[a, s, 0] > 0
        a, s = a[ok], s[ok]
        tab = [t.double() if t.is_floating_point() else t for t in (lib.ix1, lib.ix2, lib.val, lib.n)]
        x, y = ((-0.1 + 1.3 * torch.rand(len(a), generator=g).to(DEV)) * t[a, s].amax(1) for t in tab[:2])          # (outside, too)
        ref = lambda x, y: nldm(*(t[a, s] for t in tab), x, y)  # noqa: E731
        v, dx, dy = _Tables(*tab)(a * 4 + s, x, y)
        self.assertTrue(torch.allclose(v, ref(x, y), rtol=1e-10, atol=1e-10))
        h = 1e-6
        for got, lo, hi in ((dx, ref(x - h, y), ref(x + h, y)), (dy, ref(x, y - h), ref(x, y + h))):
            off = (got - (hi - lo) / (2 * h)).abs() > 1e-5 * got.abs().clamp(min=1.0)
            self.assertLess(float(off.float().mean()), 1e-2)                             # (a few lie on a breakpoint)

    def check_timed(self, m):
        res = m.res
        for tau in (0.0, 2.0):
            A, slew, load = m.forward(m.start, tau)
            fin = torch.isfinite(m.A0)
            self.assertTrue(torch.equal(fin, torch.isfinite(A)))
            self.assertLess(float((A - m.A0)[fin].abs().max()), 1e-2)
            self.assertLess(float((slew - m.S0).abs().max()), 1e-3)
            self.assertEqual(float(load.abs().max()), 0.0)
        ends = res.endpoints
        self.assertEqual(ends.tolist(), m.ep_pin.tolist())
        self.assertTrue(torch.allclose(m.slack(A, slew), res.setup[ends].float(), atol=1e-2))
        self.assertAlmostEqual(float(m.tns(A, slew)), res.tns, delta=0.05)

    def check_gradient(self, m, tau=2.0):
        """Along random directions, for functions of each result of forward()."""
        W, g = soft(m), torch.Generator().manual_seed(1)
        fin = torch.isfinite(m.A0)
        funs = {'tns': lambda W, a, s, load: m.tns(a, s, 2.0),
                'arrival': lambda W, a, s, load: torch.where(fin, a - m.A0, torch.zeros_like(a)).pow(2).sum() * 1e-3,
                'slew': lambda W, a, s, load: (s - m.S0).pow(2).sum(),
                'load': lambda W, a, s, load: load.pow(2).sum() + W.pow(3).sum()}
        for name, f in funs.items():
            _, grad = m.value_and_grad(W, f, tau)
            for _ in range(2):
                D = torch.randn(W.shape, generator=g).to(DEV) * m.allowed * (W > 1e-3)
                D = D + 0.3 * grad / grad.abs().max() * m.allowed                         # (not nearly at right angles to it)
                h = 3e-4
                up, down = (float(m.value_and_grad(W + e * D, f, tau)[0]) for e in (h, -h))
                slope = float((grad * D).sum())
                self.assertGreater(abs(slope), 0.0)
                self.assertAlmostEqual((up - down) / (2 * h) / slope, 1.0, delta=0.02, msg=name)

    def test_the_timed_point_and_gradients(self):
        m = DiffSTA(need(DES))
        self.assertGreater(len(m.cells), 2000)
        self.check_timed(m)
        self.check_gradient(m)
        self.check_gradient(m, tau=0.0)

    def test_after_a_resize(self):
        """The predicted change against the timer's, two in a hundred cells resized at random: loads, TNS, endpoint slacks."""
        d = need(DES)
        m = DiffSTA(d)
        rng, may = np.random.default_rng(0), m.allowed.cpu().numpy()
        choice = np.zeros(len(may), np.int64)
        for v in rng.choice(len(may), len(may) // 50, replace=False):
            choice[v] = rng.choice(np.nonzero(may[v])[0])
        choice = torch.as_tensor(choice, device=DEV)
        A, slew, load = m.forward(m.one_hot(choice))
        tns, slack, before = float(m.tns(A, slew)), m.slack(A, slew), m.res
        pins = torch.nonzero(load).flatten()
        self.assertGreater(len(resize_to(d, m, choice)), 30)
        res = d.timing()
        off = res.arrivals().load.amax(1)[pins].float() - (m.C0.view(-1, 2)[pins].amax(1) + load[pins])
        self.assertLess(float(off.abs().mean()), 0.03 * float(load[pins].abs().mean()))        # (the wire to a moved pin)
        self.assertGreater(abs(res.tns - before.tns), 100.0)
        self.assertLess(abs(tns - res.tns), 0.1 * abs(res.tns - before.tns))
        true, first = res.setup[m.ep_pin].float(), before.setup[m.ep_pin].float()
        self.assertLess(float((slack - true).abs().mean()), 0.15 * float((true - first).abs().mean()))

    def test_clock_tree(self):
        """clock=True: the clock buffers alone resized; launch and capture clocks move the slacks as the timer says."""
        d, on = with_tree()
        self.assertFalse(bool(on[DiffSTA(d).cells].any()))
        m = DiffSTA(d, clock=True)
        buffers = on[m.cells]
        self.assertGreater(int(buffers.sum()), 1)
        self.assertIsNotNone(m.capture)
        self.check_timed(m)
        self.check_gradient(m)
        last = m.allowed.long().cumsum(1).argmax(1)                                       # each one's last candidate
        choice = torch.where(buffers, last, torch.zeros_like(last))
        A, slew, _ = m.forward(m.one_hot(choice))
        slack, first = m.slack(A, slew), m.res.setup[m.ep_pin].float()
        self.assertEqual(len(resize_to(d, m, choice)), int((choice > 0).sum()))
        true = d.timing().setup[m.ep_pin].float()
        self.assertGreater(float((true - first).abs().mean()), 1.0)
        self.assertLess(float((slack - true).abs().mean()), 0.25 * float((true - first).abs().mean()))

    def test_what_may_change(self):
        d = need(DES)
        frozen = np.arange(len(d.pos)) % 2 == 0
        banned = {x for lib in d.library() for x in lib.cid if x.endswith('_SL')}
        space = RowSpace(d)
        m = DiffSTA(d, frozen=frozen, exclude=banned, space=space)
        cells, may = m.cells.cpu().numpy(), m.allowed.cpu().numpy()
        self.assertGreater(len(cells), 0)
        self.assertFalse(frozen[cells].any())
        self.assertTrue(may[:, 0].all())
        clock = (m.g.clock_of >= 0) & (d.pin_dir == 1)
        self.assertFalse(np.isin(cells, d.p_cell[clock].cpu().numpy()).any())
        tight = 0
        for v in range(0, len(cells), 5):
            cand = m.tables.cands[d.raw['c_master'][cells[v]]]
            self.assertEqual(may[v].tolist(), [j < len(cand) and (j == 0 or space.fits(cells[v], cand[j][2])) for j in range(m.J)])
            self.assertFalse({c[0] for c in cand[1:]} & banned)
            tight += int(may[v].sum()) < len(cand)
        self.assertGreater(tight, 0)

    def test_repeats(self):
        d = need(DES)
        m = DiffSTA(d)
        W = soft(m)
        f = lambda W, a, s, load: m.tns(a, s, 2.0) + load.pow(2).sum()  # noqa: E731
        a, b = m.value_and_grad(W, f, 2.0), DiffSTA(d).value_and_grad(W, f, 2.0)
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


if __name__ == '__main__':
    unittest.main()
