"""Differentiable gate sizing (in the manner of DualSize, Selberg 2026): all cells choose their masters together, by the
gradient of the whole design's TNS and power. Cells stay where they are (as sizing.GreedySizer).

A round is anchored to a timing of the design. Every cell holds logits over the masters it may take, their softmax the
weights of DiffSTA, and Adam lowers

  - tns_weight x relative TNS gain (DiffSTA, soft maxima)
  + power_weight x relative power change: internal power by the ratio of the table energies and the input slew, leakage, the
    switching power of the changed input capacitances
  + what the pins exceed their max slew and capacitance limits by, squared (the timed value is the limit where it is over)
  + prox x mean(1 - |w|^2), growing from 0 in the second half: pulls every cell to one master

while the softmax sharpens. Six times on the way each cell's best master makes a snapshot; the best one by the model at hard
maxima is applied and measured. It stays when the objective rises and slew plus capacitance violations do not increase; else the
moves next to new violations are undone, then the half with the smaller gains, up to 8 trials. The next round starts from there.

  s = DiffSizer(d); stats = s.run(); s.changes()       # as GreedySizer"""
import time

import numpy as np
import torch

from ...kernels import Rows, add_at
from .diff_sta import DiffSTA
from .sizing import Sizer

TRIALS = 8                          # measurements of one round's moves


class DiffSizer(Sizer):
    """See the module doc. tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log: as GreedySizer.
    The gradient follows tns_weight and power_weight; objective and the HPWL only judge what it finds.
    clock: size the cells of the clock network too, by what they do to setup slacks (with propagated clocks; hold is not
    looked at).

    Defaults, the same for all designs: steps of Adam per round with step size lr; the softmax temperature falls from t0 to
    t1; keep: the weight of the present master at the start (the rest is shared evenly: where it is large, the mean candidate
    is a larger cell than the one in place, and the search ends elsewhere); prox: the final weight of that term; tau, tau_tns (ps):
    temperatures of the soft maximum of arrivals and of the soft TNS; limit_weight: the weight of the slew and capacitance
    limits; internal: how much of the table energies' relative change the internal power is taken to follow, fitted again
    after every round to what was measured.

    Needs timing, a cell library and a placement on rows (MissingFacts). Make a new sizer after a netlist edit.
    Deterministic, unless time_limit ends the run: two runs on the same machine give the same changes, bit for bit, on a GPU
    too."""

    def __init__(self, d, tns_weight=1.0, power_weight=1.0, hpwl_weight=1.0, objective=None, exclude=(), dont_use=False,
                 frozen=None, clock=False, steps=100, lr=0.3, t0=1.0, t1=0.05, keep=0.9, prox=2.0, tau=2.0, tau_tns=2.0,
                 limit_weight=1.0, internal=0.5, log=None):
        super().__init__(d, tns_weight, power_weight, hpwl_weight, objective, exclude, dont_use, frozen, log)
        self.clock, self.steps, self.lr, self.t0_t1, self.keep, self.prox = clock, steps, lr, (t0, t1), keep, prox
        self.tau, self.tau_tns, self.limit_weight, self.internal = tau, tau_tns, limit_weight, internal

    # -- the model of one round -------------------------------------------------------------------------------------------
    def _model(self, res, pw):
        """DiffSTA at res, and the power and the limits around it."""
        self.m = None                                    # (the last round's goes first)
        m = self.m = DiffSTA(self.d, res, frozen=self.frozen if self.clock else self.fixed, clock=self.clock,
                             tables=self.lib, space=self.space)
        lib, dev, P = self.lib, m.dev, m.P
        load = m.C0.view(P, 2).amax(1)
        master, pc = m.master[m.cells], m.p_cell
        self.in_row, self.in_cell = Rows(torch.cat([m.pins * 2, m.pins * 2 + 1])), m.pin_var.index.repeat(2)
        self.x0 = self._in_slew(m.S0)
        y = torch.zeros(self.N, device=dev).index_reduce_(0, pc, load, 'amax')[m.cells]
        E, E1 = lib.energies(master, self.x0, y), lib.energies(master, self.x0 + 1.0, y)
        E0, internal = E[:, :1].clamp(min=1e-30), pw.internal.float()[m.cells][:, None]
        internal = torch.where(E[:, :1] > 0, internal, torch.zeros_like(internal))
        self.d_internal = internal * (E / E0 - 1)                          # W, at the timed input slew
        self.per_slew = internal * (E1 - E) / E0                           # W per ps of it
        leak = lib.leak[master]
        out = torch.nonzero(m.g.net_driver[self.d.p_net] == torch.arange(P, device=dev)).flatten()
        driven = add_at(torch.zeros(self.N, device=dev), pc[out], load[out])
        per_ff = torch.where(driven > 0, pw.switching.float()[:self.N] / driven.clamp(min=1e-30), torch.zeros_like(driven))
        switching = m.pin_var.add(torch.zeros_like(m.start), m.dcap * per_ff[pc[m.pin_driver.index]][:, None])
        self.d_static = (leak - leak[:, :1]) + switching
        v = res.drv()
        ok = torch.nonzero(torch.isfinite(v.slew_limit) & (v.slew_limit > 0)).flatten()
        self.slew_row = Rows(torch.cat([ok * 2, ok * 2 + 1]))
        self.slew_limit = torch.maximum(v.slew_limit.float()[ok].repeat(2), m.S0[self.slew_row.index])
        ok = torch.nonzero(torch.isfinite(v.cap_limit) & (v.cap_limit > 0)).flatten()
        self.cap_pin, self.load0 = Rows(ok), load[ok]
        self.cap_limit = torch.maximum(v.cap_limit.float()[ok], load[ok])

    def _in_slew(self, slew):
        """The worst input slew (ps) of every sized cell."""
        return torch.zeros(len(self.m.cells), device=slew.device).scatter_reduce(0, self.in_cell, self.in_row.take(slew), 'amax')

    def _d_internal(self, W, slew):
        """The change of the internal power (W) as the tables have it."""
        return (W * (self.d_internal + self.per_slew * (self._in_slew(slew) - self.x0)[:, None])).sum()

    def _gain(self, W, arrival, slew, tau, tns0):
        """The objective of the model: what weights W gain in TNS and power."""
        power = self.internal * self._d_internal(W, slew) + (W * self.d_static).sum()
        return self.tns_weight * (self.m.tns(arrival, slew, tau) - tns0) / (abs(self.base['tns']) or 1.0) \
            - self.power_weight * power / self.base['power']

    def _loss(self, W, arrival, slew, load, tns0, prox):
        over = torch.relu(self.slew_row.take(slew) / self.slew_limit - 1).pow(2).sum() \
            + torch.relu((self.load0 + self.cap_pin.take(load)) / self.cap_limit - 1).pow(2).sum()
        return self.limit_weight * over - self._gain(W, arrival, slew, self.tau_tns, tns0) + prox * (1 - W.pow(2).sum(1)).mean()

    def _hard_gain(self, choice):
        """_gain of one master per cell at hard maxima."""
        W = self.m.one_hot(choice)
        arrival, slew, _ = self.m.forward(W)
        return float(self._gain(W, arrival, slew, 0.0, self.m.slack0.clamp(max=0).sum()))

    def _optimize(self):
        """The best snapshot (V,): each cell's candidate; None when the model expects no gain from any."""
        m = self.m
        with torch.no_grad():
            arrival, slew, _ = m.forward(m.start, self.tau)
            tns0 = m.tns(arrival, slew, self.tau_tns)

        def step(x):                                     # the weights and prox in one tensor: value, gradient
            return m.value_and_grad(x[:-1].view_as(m.start), lambda *a: self._loss(*a, tns0, x[-1]), self.tau)
        if m.start.is_cuda:                              # (thousands of small kernels, captured once a round)
            from ..gp import _graph
            step = _graph(step, torch.cat([m.start.reshape(-1), m.start.new_zeros(1)]))
        others = (m.allowed.sum(1, keepdim=True) - 1).clamp(min=1)
        lead = torch.log(self.keep / (1 - self.keep) * others)
        logits = (m.start * lead).masked_fill(~m.allowed, -1e9).requires_grad_(True)
        adam = torch.optim.Adam([logits], lr=self.lr)
        (t0, t1), n = self.t0_t1, self.steps
        best, choice = 0.0, None
        for i in range(n):
            W = torch.softmax(logits / (t0 * (t1 / t0) ** (i / max(1, n - 1))), 1)
            prox = self.prox * max(0.0, 2.0 * i / n - 1)
            _, g = step(torch.cat([W.detach().reshape(-1), W.new_tensor([prox])]))
            adam.zero_grad()
            W.backward(g)
            logits.grad.masked_fill_(~m.allowed, 0.0)
            adam.step()
            if (i + 1) % max(1, n // 6) == 0 or i == n - 1:
                c = logits.detach().masked_fill(~m.allowed, -np.inf).argmax(1)
                v = self._hard_gain(c)
                if v > best:
                    best, choice = v, c
        self.expected = best
        return choice

    def _moves(self, choice):
        """The snapshot's moves [(cell, master, width, row and column of its weight)], the largest gains first: what the loss
        rises by, to first order, when that one alone is put back."""
        m, lib = self.m, self.lib
        _, g = m.value_and_grad(m.one_hot(choice), lambda *a: self._loss(*a, 0.0, 0.0))
        gain = (g[:, 0] - g.gather(1, choice[:, None])[:, 0]).cpu().numpy()
        c, choice = m.cells.cpu().numpy(), choice.cpu().numpy()
        v = np.nonzero(choice)[0]
        v = v[np.argsort(-gain[v], kind='stable')]
        master = self.d.raw['c_master'][c]
        cand = [(i, int(choice[i]), lib.cands[master[i]][choice[i]]) for i in v.tolist()]
        return [(int(c[i]), name, w, i, j) for i, j, (name, _cid, w) in cand]

    # -- the search -----------------------------------------------------------------------------------------------------
    def _accept(self, res, moves, m, value, min_gain):
        """Apply the moves, or as many of them as the measurement lets stay. -> (moves, res, pw, m, value) or None."""
        d, trial = self.d, 0
        while moves and trial < TRIALS:
            trial += 1
            old = d.resize([t[0] for t in moves], [t[1] for t in moves], check=False)
            res2, pw2, m2, value2 = self._measure()
            if m2['drv'] > m['drv'] and trial < TRIALS:
                n = len(moves)
                moves, old = self._undo_near(res2, moves, old)
                if len(moves) < n:
                    trial += 1
                    self._note('diff', n, value2, m2, False)
                    res2, pw2, m2, value2 = self._measure()
            good = value2 > value + min_gain and m2['drv'] <= m['drv']
            self._note('diff', len(moves), value2, m2, good)
            if good:
                return moves, res2, pw2, m2, value2
            d.resize([t[0] for t in moves], old, check=False)
            moves = moves[:len(moves) // 2]
        return None

    def _fit_internal(self, moves, before, after):
        """Fit self.internal to the internal power measured before and after the moves."""
        m = self.m
        choice = torch.zeros(len(m.cells), dtype=torch.long, device=m.dev)
        choice[[t[3] for t in moves]] = torch.as_tensor([t[4] for t in moves], device=m.dev)
        W = m.one_hot(choice)
        expected = self.internal * float(self._d_internal(W, m.forward(W)[1]))
        real = after - before
        if abs(expected) > 1e-3 * abs(before) and real * expected > 0:
            self.internal *= min(3.0, max(1 / 3, real / expected)) ** 0.7

    def run(self, rounds=8, time_limit=None, min_gain=1e-5, base=None):
        """At most rounds rounds; fewer when the model finds nothing better or none of its moves stays (a trial must raise
        the objective by more than min_gain). time_limit (s): no new round after it; base and the returned dict: as
        GreedySizer.run."""
        t0 = time.time()
        res, pw, m = self._start(base)
        value = self.score(m, self.base)
        for _ in range(rounds):
            if time_limit and time.time() - t0 > time_limit:
                break
            self._model(res, pw)
            choice = self._optimize()
            if choice is None:
                break
            self.violating, self.tabu = self._violations(res), np.zeros(self.N, bool)
            kept = self._accept(res, self._moves(choice), m, value, min_gain)
            if kept is None:
                break
            before = float(pw.summary()['internal'])
            moves, res, pw, m, value = kept
            self._fit_internal(moves, before, float(pw.summary()['internal']))
            for c, _master, w, _i, _j in moves:
                self.space.resize(c, w)
        self.m = None
        return self._result()
