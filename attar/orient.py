"""Cell orientations: the DEF names, their ids in the IR, and the transforms OpenROAD applies (odb::dbTransform).

An orientation id indexes ORIENTS (the IR's c_orient / r_orient). ABCD[id] = (A, B, C, D) maps a master-frame point
to x' = A x + B y, y' = C x + D y; the placed shape is then shifted so that the master's box starts at the instance
location (DEF: the location is the lower-left of the placed box). Integer inputs stay integers, so OpenROAD's dbu
arithmetic is reproduced exactly.
"""
import numpy as np

ORIENTS = ['N', 'S', 'W', 'E', 'FN', 'FS', 'FW', 'FE']
ORIENT_ID = {o: i for i, o in enumerate(ORIENTS)}
ABCD = ((1, 0, 0, 1), (-1, 0, 0, -1), (0, -1, 1, 0), (0, 1, -1, 0),        # N, S (R180), W (R90), E (R270)
        (-1, 0, 0, 1), (1, 0, 0, -1), (0, -1, -1, 0), (0, 1, 1, 0))        # FN (MY), FS (MX), FW (MY R90), FE (MX R90)
ROTATED = (2, 3, 6, 7)            # W, E, FW, FE: width and height swap
FLIPS_Y = (1, 5)                  # S, FS: the master's bottom rail goes on top


def abcd(orient):
    """(A, B, C, D) int64 arrays for orientation ids (array-like)."""
    m = np.asarray(ABCD, np.int64)[np.asarray(orient, np.int64)]
    return m[..., 0], m[..., 1], m[..., 2], m[..., 3]


def rotate(name, x, y):
    """A point relative to a DEF pin's origin under the pin's orientation (name; an unknown one is N)."""
    A, B, C, D = ABCD[ORIENT_ID.get(name, 0)]
    return A * x + B * y, C * x + D * y


def place_rects(A, B, C, D, w, h, x, y, r):
    """Master-frame rectangles r (..., 4: x0, y0, x1, y1) of masters w x h placed at (x, y) under (A, B, C, D):
    (x0, y0, x1, y1) arrays. Broadcasts; integer arrays stay integer (numpy)."""
    ox = x - np.minimum(0, A * w + B * h); oy = y - np.minimum(0, C * w + D * h)
    xa, xb = A * r[..., 0] + B * r[..., 1], A * r[..., 2] + B * r[..., 3]
    ya, yb = C * r[..., 0] + D * r[..., 1], C * r[..., 2] + D * r[..., 3]
    return np.minimum(xa, xb) + ox, np.minimum(ya, yb) + oy, np.maximum(xa, xb) + ox, np.maximum(ya, yb) + oy


def place_rect(A, B, C, D, w, h, x, y, r):
    """place_rects for one rectangle in Python ints: (x0, y0, x1, y1)."""
    ox = x - min(0, A * w + B * h); oy = y - min(0, C * w + D * h)
    xa, xb = A * r[0] + B * r[1], A * r[2] + B * r[3]
    ya, yb = C * r[0] + D * r[1], C * r[2] + D * r[3]
    return min(xa, xb) + ox, min(ya, yb) + oy, max(xa, xb) + ox, max(ya, yb) + oy


def placed_box(A, w, h, x, y):
    """The box of a w x h master placed at (x, y) under an orientation whose matrix starts with A (0: rotated)."""
    return x, y, x + (w if A != 0 else h), y + (h if A != 0 else w)


def offset(o, px, py, w, h):
    """Torch: a point (px, py) relative to the master's lower-left in N -> relative to the placed lower-left under
    orientation ids o (one per point). All arguments are tensors of one length."""
    import torch
    cand = torch.stack([
        torch.stack([px, py], -1),          # N
        torch.stack([w - px, h - py], -1),  # S
        torch.stack([h - py, px], -1),      # W  (R90)
        torch.stack([py, w - px], -1),      # E  (R270)
        torch.stack([w - px, py], -1),      # FN (MY)
        torch.stack([px, h - py], -1),      # FS (MX)
        torch.stack([h - py, w - px], -1),  # FW (MY R90)
        torch.stack([py, px], -1),          # FE (MX R90)
    ], 0)
    return cand[o.long(), torch.arange(len(o), device=o.device)]
