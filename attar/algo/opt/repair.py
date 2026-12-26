"""Repair of max slew and max capacitance violations by gate sizes: repair_drv(). No cell moves."""
import numpy as np
import torch

from ...io.distill import D_OUT
from .sizing import WIDE, Sizer


def repair_drv(d, start=None, known=None, exclude=(), dont_use=False, frozen=None, trials=60, log=None):
    """Resize cells until no pin violates its max slew or capacitance, in batches that stay only when the timer finds fewer
    violations, or as many that exceed their limits by less in sum. Slack and power are not looked at: measure() after it.

    The worst pins first, one resize each: with start, a cell that was resized since goes back to its master there (the net's
    driver or the pin's own cell, and when the pin comes up again any cell of the net); else the net's driver takes the next
    wider master of its class that fits. A refused batch is undone and its halves are tried.
    start: the masters before an earlier step, a copy of d.raw['c_master'] (one that exclude or dont_use rules out is not
    restored); known: bool mask of pins whose violations are
    left alone, say those of the input design; exclude, dont_use, frozen, log: as GreedySizer (cells of the clock network are
    not resized); trials: at most so many timings, a cap that was
    not tuned (des and fpu below ended after 2 and 8).
    Returns {'before', 'after': (violating pins, their excess over the limits in sum, relative), 'restored', 'upsized': how
    many cells, 'trials'}. What is left needs buffers (buffer_heavy_nets) or other rows. Deterministic.
    Time: a timing of the design a trial, and the search of a wider master for each violating net. With max_transition at
    60 ps, on a CPU with 2 threads: 0.3 s on ICCAD 2025 des (2.5k cells), 7 s on fpu (22k), 5 s a trial on ariane (106k)."""
    s = Sizer(d, 1.0, 1.0, 1.0, None, exclude, dont_use, frozen, log)
    known = torch.zeros(len(s.p_cell), dtype=torch.bool) if known is None else torch.as_tensor(np.asarray(known, bool))
    refused, seen = set(), set()
    res = d.timing()
    s._fix_clock(res)
    out = np.nonzero(s.p_dir == D_OUT)[0]
    driver = np.full(len(s.n_ptr) - 1, -1, np.int64)
    driver[s.p_net[out]] = s.p_cell[out]

    def violations(res):
        """(the violating pins, worst first; how many, their excess)."""
        v = res.drv()
        over = torch.maximum(*(torch.where(slack < 0, -slack / limit.abs().clamp(min=1e-9), torch.zeros_like(slack)).double()
                               for slack, limit in ((v.slew_slack, v.slew_limit), (v.cap_slack, v.cap_limit)))).cpu()
        over[known] = 0.0
        pins = torch.nonzero(over).flatten()
        return pins[torch.argsort(-over[pins], stable=True)].tolist(), (len(pins), float(over.sum()))

    def fits(c, m, w):
        return not s.fixed[c] and (c, m) not in refused and s.space.fits(c, w)

    def move(p):
        """The resize for violating pin p: (cell, master, width, is it a restore) or None."""
        net, own = s.p_net[p], int(s.p_cell[p])
        cells = [int(driver[net]), own]
        if start is not None:
            if p in seen and s.n_ptr[net + 1] - s.n_ptr[net] <= WIDE:
                cells += s.p_cell[s.n_ptr[net]:s.n_ptr[net + 1]].tolist()
            seen.add(p)
            for c in cells:
                if c >= 0 and d.raw['c_master'][c] != start[c]:
                    m = d.names['masters'][start[c]]
                    w = next((w for x, _cid, w in s.lib.candidates(s.master(c)) if x == m), None)
                    if w is not None and fits(c, m, w):
                        return c, m, w, True
        c = cells[0]
        wider = sorted((w, m) for m, _cid, w in s.lib.candidates(s.master(c)) if w > s.space.width[c] + 1e-6) if c >= 0 else []
        return next(((c, m, w, False) for w, m in wider if fits(c, m, w)), None)

    pins, state = violations(res)
    before, done, todo, n = state, (set(), set()), [], 0
    while n < trials:
        if not todo:
            batch = {}
            for p in pins:
                t = move(p)
                if t and t[0] not in batch:
                    batch[t[0]] = t
            todo = [list(batch.values())] if batch else []
        if not todo:
            break
        moves, n = todo.pop(), n + 1
        old = d.resize([t[0] for t in moves], [t[1] for t in moves], check=False)
        new_pins, new = violations(d.timing())
        good = new < state
        s.log('repair %5d moves  %d violations, excess %.4f  %s' % (len(moves), *new, 'kept' if good else 'undone'))
        if good:
            pins, state, todo = new_pins, new, []
            for c, _m, w, back in moves:
                s.space.resize(c, w)
                done[not back].add(c)
        else:
            d.resize([t[0] for t in moves], old, check=False)
            if len(moves) == 1:
                refused.add(moves[0][:2])
            else:
                h = (len(moves) + 1) // 2
                todo += [moves[h:], moves[:h]]
    return {'before': before, 'after': state, 'restored': len(done[0]), 'upsized': len(done[1]), 'trials': n}
