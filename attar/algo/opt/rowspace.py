"""Free space of a placement's rows, for edits that must keep it legal without moving any other cell: how far each
standard cell can grow in place, and the nearest free spot on the site grid for a new cell."""
import bisect

import numpy as np

from ...io.distill import ASIDE, TERMINAL


def on_dbu(v, dbu):
    """v (um) in double precision, on the database grid where it is a single-precision copy of a grid value (within its
    rounding, at most a quarter of a unit); other values unchanged. Without it a gap of exactly a cell's width looks up
    to 1e-5 um too narrow or too wide."""
    v = np.asarray(v, np.float64)
    g = np.round(v * dbu) / dbu
    return np.where(np.abs(g - v) <= np.minimum(0.25 / dbu, 5e-7 * np.maximum(np.abs(v), 1.0)), g, v)


class RowSpace:
    """The rows of a design as sorted occupied intervals: every placed cell but IO pins and cells set aside, taller cells
    and macros on every row they cross.

      room      (N,) um: the free space right of each standard cell in its row (0 for the other cells)
      row_of    (N,) the row of each standard cell, -1 for the other cells
      width     (N,) um, as resize() keeps it

    skip: cells left out (the ones about to be placed). The rows used are those of the smallest height and site width.
    As algo.legalize, it knows rows, sites and overlaps; the rules legality() lists as unchecked (fence regions,
    placement blockages) and the power grid's metal over a cell's pins are not looked at. One die only (ValueError).
    Time, on the CPU: in proportion to the cells, plus the rows for each fixed or taller cell; 0.01 s on ICCAD 2025 des (2.5k
    cells), 0.08 s on ariane (106k), 0.8 s on ICCAD 2015 superblue18 (772k cells, 27k of them fixed, 1788 rows)."""

    def __init__(self, d, skip=()):
        d.require('legalize')
        if d.num_dies > 1:
            raise ValueError('RowSpace works on one die; this design has %d' % d.num_dies)
        host = lambda t: on_dbu(t.detach().double().cpu().numpy(), d.dbu)  # noqa: E731
        self.dbu = d.dbu
        pos, size, self.rb = host(d.pos), host(d.size), host(d.row_box)
        rb, h, site = self.rb, host(d.row_h), host(d.row_site_w)
        self.site_w = float(site.min()); self.rh = rh = float(h.min())
        N = self.N = len(pos)
        self.room = np.zeros(N)
        self.row_of = np.full(N, -1, np.int64)
        self.width = size[:, 0].copy()
        flags = d.flags.cpu().numpy()
        here = ((flags & (TERMINAL | ASIDE)) == 0) & d.placed.cpu().numpy() & (size[:, 1] > 0)
        here[np.asarray(list(skip), np.int64)] = False
        std = here & d.movable.cpu().numpy() & (np.abs(size[:, 1] - rh) < 1e-6)
        ry = rb[:, 1]
        # rows at one y can be several segments (split by macros): levels of unique y, segments sorted by x
        base = np.nonzero((np.abs(h - rh) < 1e-6) & (np.abs(site - self.site_w) < 1e-6))[0]
        self.levels = np.unique(np.round(ry[base], 4))
        at = np.searchsorted(self.levels, np.round(ry[base], 4))
        self.level_rows = [sorted(base[at == k].tolist(), key=lambda r: rb[r, 0]) for k in range(len(self.levels))]
        self.ivs = {}                                # row -> sorted [x0, x1, cell (-1: an obstacle, not a cell of the row)]
        self._place_std(np.nonzero(std)[0], pos, size)
        for c in np.nonzero(here & ~std)[0]:
            y0, y1 = pos[c, 1], pos[c, 1] + size[c, 1]
            for r in np.nonzero((ry < y1 - 1e-6) & (ry + rh > y0 + 1e-6))[0]:
                self.ivs.setdefault(int(r), []).append([pos[c, 0], pos[c, 0] + size[c, 0], -1])
        for v in self.ivs.values():
            v.sort()
        self._gap_cache = {}
        for r in self.ivs:
            self._room(r)

    def _place_std(self, cells, pos, size):
        """The standard cells to their row segment, level by level: the first segment, in x order, that holds the cell's
        x; on the other segments of the level that it overlaps, the cell is an obstacle."""
        rb, ys = self.rb, self.levels
        y = np.round(pos[cells, 1], 4)
        k = np.minimum(np.searchsorted(ys, y), len(ys) - 1)
        cells, k = cells[ys[k] == y], k[ys[k] == y]
        order = np.argsort(k, kind='stable')
        cells, k = cells[order], k[order]
        bounds = np.searchsorted(k, np.arange(len(ys) + 1))
        for lv in np.unique(k):
            cc = cells[bounds[lv]:bounds[lv + 1]]
            xa = pos[cc, 0]; xb = xa + size[cc, 0]
            rr = np.full(len(cc), -1, np.int64)
            segs = self.level_rows[lv]
            for r in segs:
                rr[(rr < 0) & (rb[r, 0] - 1e-6 <= xa) & (xa < rb[r, 2] - 1e-6)] = r
            self.row_of[cc] = rr
            for r in segs:
                own = rr == r
                over = ~own & (rb[r, 0] < xb - 1e-6) & (rb[r, 2] > xa + 1e-6)
                iv = [list(t) for t in zip(xa[own].tolist(), xb[own].tolist(), cc[own].tolist())]
                iv += [[a, b, -1] for a, b in zip(xa[over].tolist(), xb[over].tolist())]
                if iv:
                    self.ivs.setdefault(r, []).extend(iv)

    def _w(self, w):
        return float(on_dbu(float(w), self.dbu))

    def _room(self, r):
        lst = self.ivs[r]
        x1 = self.rb[r, 2]
        for k, (_a, b, c) in enumerate(lst):
            if c >= 0:
                nxt = min(lst[k + 1][0], x1) if k + 1 < len(lst) else x1
                self.room[c] = max(0.0, nxt - b)

    def fits(self, c, w):
        """Can cell c take width w (um) where it stands, its lower-left corner fixed? Only a standard cell can grow."""
        grow = w - self.width[c]
        return grow <= 1e-6 or (self.row_of[c] >= 0 and grow <= self.room[c] + 1e-6)

    def resize(self, c, w):
        """Record cell c's new width (um; its lower-left corner stays)."""
        self.width[c] = w = self._w(w)
        r = int(self.row_of[c])
        if r < 0:
            return
        for iv in self.ivs[r]:
            if iv[2] == c:
                iv[1] = iv[0] + w
                break
        self._gap_cache.pop(r, None)
        self._room(r)

    def find(self, x, y, w, max_rows=40):
        """The free spot on the site grid nearest (|dx| + |dy|) to lower-left (x, y) for a cell one row high and w wide
        (um): (x, y, row), or None when the max_rows rows on either side have none."""
        w = self._w(w)
        best, cost_best = None, np.inf
        k = int(np.clip(np.searchsorted(self.levels, y), 0, len(self.levels) - 1))
        for dk in range(max_rows + 1):
            if (dk - 1) * self.rh > cost_best:
                break
            for kk in sorted({k - dk, k + dk}):
                if not 0 <= kk < len(self.levels):
                    continue
                for r in self.level_rows[kk]:
                    x0, x1 = self.rb[r, 0], self.rb[r, 2]
                    g0, g1 = self._gaps(r)
                    g0, g1 = np.maximum(g0, x0), np.minimum(g1, x1)            # (obstacles may lie past the segment)
                    # the first and the last site of each gap where the cell fits
                    s0 = x0 + np.ceil((g0 - x0) / self.site_w - 1e-6) * self.site_w
                    s1 = x0 + np.floor((g1 - w - x0) / self.site_w + 1e-6) * self.site_w
                    ok = (g1 - g0 >= w - 1e-9) & (s1 >= s0 - 1e-9)
                    if not ok.any():
                        continue
                    s0, s1 = s0[ok], s1[ok]
                    xs = x0 + np.round((np.minimum(np.maximum(x, s0), s1) - x0) / self.site_w) * self.site_w
                    xs = np.minimum(np.maximum(xs, s0), s1)
                    cost = np.abs(xs - x) + abs(self.rb[r, 1] - y)
                    i = int(np.argmin(cost))
                    if cost[i] < cost_best:
                        cost_best, best = float(cost[i]), (float(xs[i]), float(self.rb[r, 1]), r)
        return best

    def _gaps(self, r):
        """Row r's free stretches (starts, ends), cached until the row changes."""
        g = self._gap_cache.get(r)
        if g is None:
            hi, g = self.rb[r, 0], []
            for a, b, _ in self.ivs.get(r, []):
                if a > hi:
                    g.append((hi, a))
                hi = max(hi, b)
            if self.rb[r, 2] > hi:
                g.append((hi, self.rb[r, 2]))
            g = self._gap_cache[r] = tuple(np.array(g, np.float64).reshape(-1, 2).T)
        return g

    def occupy(self, r, x, w):
        """Mark [x, x + w) of row r, and of the segments overlapping it at the same y, taken."""
        x, w = self._w(x), self._w(w)
        for r2 in self.level_rows[int(np.searchsorted(self.levels, round(float(self.rb[r, 1]), 4)))]:
            if self.rb[r2, 0] < x + w - 1e-6 and self.rb[r2, 2] > x + 1e-6:
                bisect.insort(self.ivs.setdefault(r2, []), [x, x + w, -1])
                self._gap_cache.pop(r2, None)
                self._room(r2)


def place_cells(d, cells, targets=None, max_rows=40):
    """Put cells one row high (new buffers, say) on free sites without moving any other cell: each, in the order given, on
    the spot nearest to its target (lower-left, um; default its present position), in the row's orientation. d.pos and
    d.orient change in place. Returns [(cell, x, y)]. RuntimeError, before anything moves, when a cell finds no room
    within max_rows rows; ValueError for a taller cell. algo.legalize(d, cells=...) handles taller cells and the
    power grid, and may move others. Time: a RowSpace, then a search of the rows near each
    cell: 0.02 s for 48 cells on ICCAD 2025 fpu (22k cells), 0.16 s for 15 on ariane (106k)."""
    cells = [int(c) for c in cells]
    space = RowSpace(d, skip=cells)
    pos = d.pos.detach().double().cpu().numpy()
    size = d.size.detach().double().cpu().numpy()
    targets = pos[cells] if targets is None else np.asarray(targets, np.float64).reshape(-1, 2)
    out, rows = [], []
    for c, (x, y) in zip(cells, targets):
        if abs(size[c, 1] - space.rh) > 1e-4:
            raise ValueError('place_cells: cell %d is not one row high' % c)
        hit = space.find(float(x), float(y), size[c, 0], max_rows)
        if hit is None:
            raise RuntimeError('place_cells: no free site for cell %d near (%.3f, %.3f)' % (c, x, y))
        space.occupy(hit[2], hit[0], size[c, 0])
        out.append((c, hit[0], hit[1])); rows.append(hit[2])
    for (c, x, y), r in zip(out, rows):
        d.pos.data[c, 0] = x; d.pos.data[c, 1] = y
        d.orient[c] = d.row_orient[r]; d.placed[c] = True
    d.update_orient()
    return out
