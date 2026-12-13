"""Find a humanoid's joints from its meshes alone, with no markers to place.

The character stands upright (Z up) in a T or A pose and faces -Y, Blender's front view. Everything
here works on a point cloud sampled from the surface and on its front silhouette, so it does not
care whether the meshes are closed, split into pieces, or layered with clothes.

All positions are world space. Joint names use a `.L` / `.R` suffix for the character's own sides:
`.L` is +X.
"""

from __future__ import annotations


import math

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOIN_DROP = 0.04  # how far (share of height) the hip may sit under where the legs' surfaces join
THIGH_GAP = 0.04  # widest gap (share of height) between thighs that still count as touching
# How far above the legs' join the hip sits, in widths of the thigh's own curve just under it. The
# middle of where three artists put it (their hips sit 1.6% of the height above to 1.0% below it);
# 0.4, nearer the bone's real head, sat above all three.
HIP_RISE = 0.2
DEBUG: dict = {}  # tools/ fill this to inspect the hand pictures


class DetectError(Exception):
    """Raised when the meshes do not look like a standing humanoid."""


# --- geometry helpers --------------------------------------------------------------------------


def sample_surface(V, T, spacing, seed=0, tri=False):
    """Vertices plus random points on every triangle, about four per spacing-sized square (tri: also
    a triangle each point lies on, -1 for a vertex on none)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.minimum(np.ceil(area / (spacing * spacing) * 4.0), 5000).astype(np.int64)
    idx = np.repeat(np.arange(len(T)), n)
    rng = np.random.default_rng(seed)
    r1 = np.sqrt(rng.random(len(idx)))
    r2 = rng.random(len(idx))
    w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    P = a[idx] * w0[:, None] + b[idx] * w1[:, None] + c[idx] * w2[:, None]
    P = np.concatenate([V, P]).astype(np.float64)
    if not tri:
        return P
    vt = np.full(len(V), -1, np.int64)
    vt[T.ravel()] = np.repeat(np.arange(len(T)), 3)
    return P, np.concatenate([vt, idx])


def _weld(P, tol):
    """(first index, inverse) of points P grouped by their tol-sized cell, like np.unique(axis=0)
    on the rounded points but packed into one integer key, which sorts far faster."""
    k = np.round(P / tol).astype(np.int64)
    k -= k.min(0)
    span = k.max(0) + 1
    if float(span[0]) * float(span[1]) * float(span[2]) >= 2.0 ** 62:
        _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
        return first, inv.ravel()
    _, first, inv = np.unique((k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2], return_index=True,
                              return_inverse=True)
    return first, inv.ravel()


def _runs(row):
    """(start, end) pairs of True runs in a 1D bool array, end inclusive."""
    d = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return list(zip(d[0::2].tolist(), (d[1::2] - 1).tolist()))


def _dilate(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


def _close(m):
    return ~_dilate(~_dilate(m))


def _smooth(a, k=3):
    if len(a) < k:
        return a
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    return np.array([np.median(p[i:i + k]) for i in range(len(a))])


def _head_drop(ws, min_rows):
    """Index of the head's lowest row, read down from the top of a width profile: the row above
    the first one more than twice as wide as anything above it (a helmet on broad shoulders, a big
    block head on a body whose arms stick out under it), with the head at least min_rows tall.
    For bodies with no narrower neck between head and shoulders. None if nothing steps out."""
    n = len(ws)
    widest = 0.0
    for i in range(n - 1, 0, -1):
        widest = max(widest, ws[i])
        if ws[i - 1] > 2.0 * widest and n - i >= min_rows:
            return i
    return None


def _mirror(p, cx):
    return np.array([2.0 * cx - p[0], p[1], p[2]])


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


# --- the detector ------------------------------------------------------------------------------


class Body:
    """A sampled character with its front silhouette, and the queries detection needs."""

    def __init__(self, V, T):
        if len(V) < 8 or len(T) < 4:
            raise DetectError("The selection has almost no geometry.")
        lo, hi = V.min(0), V.max(0)
        self.H = float(hi[2] - lo[2])
        if self.H <= 1e-6:
            raise DetectError("The selection is flat, so there is no height to rig.")
        self.zmin = float(lo[2])
        self.vs = self.H / 160.0
        self.P, self._ptri = sample_surface(V, T, self.vs * 0.5, tri=True)
        self.skirt = None  # points of a skirt or gown around the legs (see _crotch_from_slices)
        self.V, self.T = V, T
        self.lo, self.hi = self.P.min(0), self.P.max(0)
        P, vs = self.P, self.vs
        ix = np.floor((P[:, 0] - self.lo[0]) / vs).astype(int)
        iz = np.floor((P[:, 2] - self.lo[2]) / vs).astype(int)
        F = np.zeros((ix.max() + 1, iz.max() + 1), bool)
        F[ix, iz] = True
        self.F = _close(F)
        self.nx, self.nz = self.F.shape
        self.warnings: list[str] = []
        self._sliceable = None
        self._piece = None
        self._boxes = None
        self.legs_join = False  # the legs' surfaces really meet where the slices found the crotch
        self.leg_seeds = {"L": [], "R": []}  # surface points of each leg's own curve, up the legs
        self.thighs = None  # each thigh's slice just under the crotch, when found by slicing
        self.hanging = False  # arms hang beside the body (hands may rest on the thighs)
        self.leg_track = {}  # side -> [(height, slice curve)] of each leg's curve, followed up from the shins
        self.leg_sections = []
        self.regions = {}  # surface points known to be an arm or the body (arms hanging close)
        self.arm_levels = {}  # side -> {slice height: index of that arm's curve}
        self.arm_tracks = {}  # side -> (centres, radii) down the arm
        self.no_arms = set()  # sides where what hangs beside the body runs down to the floor

    def loops_at(self, z, points=False):
        """Where a horizontal plane at height z cuts the mesh: (centre, radius) per closed curve.
        Surfaces that touch (legs pressed together, an arm against the ribs) stay separate curves."""
        if self._sliceable is None:
            A = self.V[self.T]
            flat = A.reshape(-1, 3)
            first, tri = _weld(flat, 1e-5 * self.H)
            self._sliceable = (A, tri.reshape(-1, 3), A[:, :, 2], flat[first])
            self._zrange = (A[:, :, 2].min(1), A[:, :, 2].max(1))
        A, tri, S, Vh = self._sliceable
        z = z + 1e-7 * self.H
        m = (self._zrange[0] < z) & (self._zrange[1] > z)  # once here, not on every slice's copy
        return _slice_loops(A[m], tri[m], S[m], z, points, Vh)

    def piece(self, vid):
        """Which connected piece a welded vertex (as loops_at(points="id") names it) belongs to."""
        if self._piece is None:
            if self._sliceable is None:
                self.loops_at(self.zmin)
            _, tri, _, Vh = self._sliceable
            self._piece = _components(len(Vh), tri)
        return int(self._piece[vid])

    def piece_boxes(self):
        """(lowest, highest) corners of each connected piece's box, one row a piece."""
        if self._boxes is None:
            self.piece(0)
            Vh = self._sliceable[3]
            o = np.argsort(self._piece, kind="stable")
            lab = self._piece[o]
            starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
            self._boxes = (np.minimum.reduceat(Vh[o], starts), np.maximum.reduceat(Vh[o], starts))
        return self._boxes

    def girth_at(self, p, d, reach):
        """Radius of the cross-section through p square to direction d (the curve nearest p)."""
        if self._sliceable is None:
            self.loops_at(self.zmin)
        A, tri, _, _ = self._sliceable
        cen = A.mean(1)
        m = np.linalg.norm(cen - p, axis=1) < reach
        if m.sum() < 4:
            return None
        loops = _slice_loops(A[m], tri[m], (A[m] - p) @ d, 1e-9)
        if not loops:
            return None
        c, r = min(loops, key=lambda lp: np.linalg.norm(lp[0] - p))
        return r if np.linalg.norm(c - p) < reach else None

    # grid <-> world
    def x(self, i):
        return self.lo[0] + (i + 0.5) * self.vs

    def z(self, k):
        return self.lo[2] + (k + 0.5) * self.vs

    def col(self, x):
        return int(np.clip((x - self.lo[0]) / self.vs, 0, self.nx - 1))

    def row(self, z):
        return int(np.clip((z - self.lo[2]) / self.vs, 0, self.nz - 1))

    def fz(self, f):
        """Row at a fraction of the height."""
        return self.row(self.zmin + f * self.H)

    def run_at(self, k, c):
        """The silhouette run of row k that holds column c, or the nearest one."""
        runs = _runs(self.F[:, k])
        if not runs:
            return None
        for s, e in runs:
            if s <= c <= e:
                return s, e
        return min(runs, key=lambda r: min(abs(r[0] - c), abs(r[1] - c)))

    def point_pieces(self):
        """The connected piece (as piece() names it) of each surface point P."""
        self.piece(0)
        tri = self._sliceable[1]
        t = np.maximum(self._ptri, 0)
        return np.where(self._ptri >= 0, self._piece[tri[t, 0]], -1)

    def pts(self, x0=-np.inf, x1=np.inf, z0=-np.inf, z1=np.inf, y0=-np.inf, y1=np.inf, no_skirt=False):
        P = self.P
        m = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 2] >= z0) & (P[:, 2] <= z1)
        if no_skirt and self.skirt is not None:
            m &= ~self.skirt
        if y0 > -np.inf or y1 < np.inf:
            m &= (P[:, 1] >= y0) & (P[:, 1] <= y1)
        return P[m]

    def yspan(self, x0, x1, z0, z1):
        q = self.pts(x0, x1, z0, z1)
        if len(q) < 3:
            return None
        return float(q[:, 1].min()), float(q[:, 1].max())


def _pieces(V, T, tol):
    """Connected piece label per vertex, joining vertices that sit in the same place (imports split
    a mesh along its seams)."""
    _, inv = _weld(V, tol)
    return _components(int(inv.max()) + 1, inv[T])[inv]


def _components(n, T):
    """Connected piece label per vertex of n vertices joined by triangles T."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]])
    parent = np.arange(n)
    while True:  # hook each root under the smallest root it touches, then jump to the roots
        a, b = parent[e[:, 0]], parent[e[:, 1]]
        m = a != b
        if not m.any():
            return parent
        e = e[m]
        np.minimum.at(parent, np.maximum(a[m], b[m]), np.minimum(a[m], b[m]))
        while True:
            jumped = parent[parent]
            if (jumped == parent).all():
                break
            parent = jumped


BIG_TWIN = 0.07  # how far (share of height) a big piece's box may sit from its twin's mirror image


def _joins_trunk(V, T, tp, i, trunk, Ci, ci, H):
    """Whether piece i (of triangle pieces tp) touches a trunk piece (mask over pieces), within a
    hundredth of the height, at one end of its long axis (Ci, ci: its spread and centre)."""
    pv = np.unique(T[tp == i])
    tv = np.unique(T[trunk[tp]])
    if len(tv) == 0:
        return False
    lo, hi = V[pv].min(0) - 0.02 * H, V[pv].max(0) + 0.02 * H
    tv = tv[((V[tv] >= lo) & (V[tv] <= hi)).all(1)]
    if len(tv) == 0:
        return False
    cell = 0.01 * H
    q0 = np.floor(lo / cell).astype(np.int64)
    n = np.floor((hi - lo) / cell).astype(np.int64) + 3
    key = lambda q: ((q[:, 0] + 1) * n[1] + q[:, 1] + 1) * n[2] + q[:, 2] + 1  # noqa: E731
    have = np.unique(key(np.floor(V[tv] / cell).astype(np.int64) - q0))
    qi = np.floor(V[pv] / cell).astype(np.int64) - q0
    near = np.zeros(len(pv), bool)
    for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T:
        near |= np.isin(key(qi + d), have)
    if not near.any():
        return False
    axis = np.linalg.eigh(Ci)[1][:, 2]
    t = (V[pv] - ci) @ axis
    return bool(np.median(np.abs(t[near])) > 0.5 * np.abs(t).max())


def _props(V, T, lab=None):
    """Triangles of loose pieces with no mirror twin: a sword or gun held in one hand, a pouch.

    Bodies are left-right symmetric and so is what they wear (gloves, boots, eyes come in pairs,
    a helmet mirrors onto itself); a prop is not. Left in, a held weapon lengthens or thickens
    one hand and the arm's joints slide along it. Returns a mask over T, or None. lab: each
    triangle's piece, when already worked out."""
    lo, hi = V.min(0), V.max(0)
    H = float(hi[2] - lo[2])
    if H <= 0 or len(T) < 8:
        return None
    lab = _pieces(V, T, 1e-5 * H)[T[:, 0]] if lab is None else lab
    ids, tp = np.unique(lab, return_inverse=True)
    if len(ids) < 2 or len(ids) > 3000:
        return None
    A = V[T]
    area = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
    pa = np.bincount(tp, weights=area, minlength=len(ids))
    blo = np.full((len(ids), 3), np.inf)
    bhi = np.full((len(ids), 3), -np.inf)
    np.minimum.at(blo, tp, A.min(1))
    np.maximum.at(bhi, tp, A.max(1))
    # The centre line from the legs, which nothing is held against: halfway between the tenth and
    # ninetieth area percentiles of the surface low down (two legs: the median falls in the gap).
    cen = A.mean(1)

    def centre_of(z0, z1):
        m = (cen[:, 2] > lo[2] + z0 * H) & (cen[:, 2] < lo[2] + z1 * H)
        if m.sum() < 8:
            return None
        o = np.argsort(cen[m, 0])
        cw = np.cumsum(area[m][o])
        xs = cen[m, 0][o]
        return 0.5 * float(xs[np.searchsorted(cw, 0.1 * cw[-1])] + xs[np.searchsorted(cw, 0.9 * cw[-1])])
    cx = centre_of(0.03, 0.3)
    if cx is None:
        return None
    pad = 0.005 * H  # flat pieces still have some volume to overlap
    vol = lambda a, b: np.prod(np.maximum(b - a + 2 * pad, 0.0), axis=-1)  # noqa: E731
    size = np.linalg.norm(bhi - blo, axis=1)
    alike = np.linalg.norm((bhi - blo)[:, None] - (bhi - blo)[None], axis=2)
    loose = (0.5 * size + 0.02 * H)[:, None]

    def mirrored(cx):
        """(twin per piece, iou, near) about the centre line cx."""
        mlo = blo.copy()
        mhi = bhi.copy()
        mlo[:, 0], mhi[:, 0] = 2 * cx - bhi[:, 0], 2 * cx - blo[:, 0]
        inter = vol(np.maximum(mlo[:, None], blo[None]), np.minimum(mhi[:, None], bhi[None]))
        iou = inter / np.maximum(vol(mlo, mhi)[:, None] + vol(blo, bhi)[None] - inter, 1e-30)
        # Or, for small pieces modelled a little off (a blockout's fingers): a piece of about the
        # same size where the mirror image lands. A piece near the middle (a crest on the head) may
        # sit as far off its own mirror image as half its size.
        near = np.linalg.norm(0.5 * (mlo + mhi)[:, None] - 0.5 * (blo + bhi)[None], axis=2)
        return ((iou > 0.3) | ((near < loose) & (alike < loose))).any(1), iou, near
    twin, iou, near = mirrored(cx)
    if len(ids) > 2:
        # A staff or spear held low lies across the legs' band and shifts it: then the centre line
        # from the body higher up gives more pieces a mirror twin (counted, not by area: a robe's
        # big box overlaps its mirror image either way; boots and buttons tell).
        for z0, z1 in ((0.3, 0.6), (0.6, 1.0)):
            c2 = centre_of(z0, z1)
            if c2 is not None and abs(c2 - cx) > 0.01 * H:
                t2 = mirrored(c2)
                if t2[0].sum() > twin.sum() + max(2, 0.1 * len(ids)):
                    cx, (twin, iou, near) = c2, t2
    # A piece a third of the height across (a modular limb, a shield, a guitar) needs more. Its
    # twin's box lies within a few hundredths of the height of its mirror image (a shield's mirror
    # image half overlaps the other forearm), or the twin has its shape, which turning it does not
    # change: the same area and the same spread along its own axes, give or take half its size from
    # where its mirror image lands (an arm hanging lower than the other: boxes alone took both arms
    # for props). Near the middle it is its own twin only if its shape mirrors onto itself (a
    # helmet, not a guitar held across the body).
    big = np.flatnonzero(size > 0.3 * H)
    if len(big):
        w = np.bincount(tp, weights=area, minlength=len(ids))[:, None]
        c = np.stack([np.bincount(tp, weights=area * cen[:, d], minlength=len(ids)) for d in range(3)], 1)
        c /= np.maximum(w, 1e-30)
        d = cen - c[tp]
        C = np.zeros((len(ids), 3, 3))
        for a in range(3):
            for b_ in range(a, 3):
                C[:, a, b_] = C[:, b_, a] = np.bincount(tp, weights=area * d[:, a] * d[:, b_], minlength=len(ids))
        C /= np.maximum(w, 1e-30)[:, :, None]
        sd = np.sqrt(np.maximum(np.linalg.eigvalsh(C), 0.0))
        mc = c.copy()
        mc[:, 0] = 2 * cx - c[:, 0]
        trunk = (blo[:, 0] < cx) & (bhi[:, 0] > cx) & (bhi[:, 0] - blo[:, 0] < 0.6 * H)  # not wings or a cape spread wide
        for i in big:
            same = ((iou[i] > 0.3) | ((near[i] < BIG_TWIN * H) & (alike[i] < BIG_TWIN * H))
                    | ((np.abs(pa - pa[i]) < 0.15 * np.maximum(pa, pa[i]))
                       & (np.linalg.norm(sd - sd[i], axis=1) < 0.15 * np.linalg.norm(sd[i]))
                       & (np.linalg.norm(c - mc[i], axis=1) < loose[i, 0])))
            same[i] = (np.linalg.norm(c[i] - mc[i]) < loose[i, 0]
                       and np.hypot(C[i, 0, 1], C[i, 0, 2]) < 0.25 * sd[i, 2] ** 2)
            # Or a limb modelled bent or posed its own way (no twin of its shape): it meets the trunk
            # at one end, as an arm at its shoulder; a held prop touches the hands, a guitar resting
            # on the belly touches it halfway along.
            twin[i] = same.any() or _joins_trunk(V, T, tp, i, trunk & (np.arange(len(ids)) != i), C[i], c[i], H)
    total = float(pa.sum())
    drop = ~twin & (pa < 0.2 * total)
    if not drop.any() or pa[drop].sum() > 0.3 * total:
        return None
    return drop[tp]


def _rods(V, T, lab):
    """Triangles of long thin rods of their own, held: a sword, spear or rifle, a pair of them held
    alike (twins, so not props). Over a fifth of the height long and six times as long as they are
    thick (a skeleton mini's arm bone is three times), sticking out past everything else by a fifth
    of their length. Left in, the arm ran out along the blade from the hand and the elbow and wrist
    slid down the arm."""
    if lab is None or len(T) < 8:
        return None
    H = float(V[:, 2].max() - V[:, 2].min())
    ids, tp = np.unique(lab, return_inverse=True)
    if len(ids) < 2 or len(ids) > 3000:
        return None
    o = np.argsort(tp, kind="stable")
    starts = np.flatnonzero(np.r_[True, tp[o][1:] != tp[o][:-1]])
    A = V[T[o]]
    blo, bhi = np.minimum.reduceat(A.min(1), starts), np.maximum.reduceat(A.max(1), starts)
    held, rodlike = {}, {}
    for i in np.flatnonzero((bhi - blo).max(1) > 0.2 * H):
        rows = np.flatnonzero(tp[o] == i)  # its triangles, a few thousand at most (a body has 1.3M)
        P = V[T[o[rows[:: max(1, len(rows) // 3000)]]].ravel()]
        q = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2].T
        ext = np.ptp(q, axis=0)
        if not (ext[0] > 0.2 * H and ext[0] > 6.0 * ext[1]):
            continue
        rodlike[i] = 0.5 * (blo[i] + bhi[i])
        # Held, not built in: past everything else (its twin is in the other hand); a pair of thin
        # shins or antennas reach as far as each other.
        others = np.arange(len(ids)) != i
        out = np.maximum(bhi[i] - bhi[others].max(0), blo[others].min(0) - blo[i]).max()
        if out > 0.2 * ext[0]:
            held[i] = (P[np.argsort(q[:, 0])[[0, -1]]], 0.5 * (blo[i] + bhi[i]))  # its two ends, its middle
    if not held:
        return None
    # In a hand, not part of the body: it reaches within a hand's length of an arm's tip found without
    # it, and neither end lies in the trunk's box (head to pelvis). An arm modelled as its own piece
    # (a mannequin's, 0.38 of the height long and seven times as thick) starts at the shoulder; a
    # ponytail at the head, a tail at the pelvis.
    rest = ~np.isin(tp, list(held))
    R = V[np.unique(T[rest])]
    if len(R) < 8:
        return None
    z0 = float(V[:, 2].min())
    cx = 0.5 * float(R[:, 0].min() + R[:, 0].max())
    up = R[R[:, 2] > z0 + 0.25 * H]
    tips = [up[np.argmax(up[:, 0])], up[np.argmin(up[:, 0])]] if len(up) else []
    # The trunk's sides: the span of triangles around the middle, joined while they overlap, over
    # its middle heights.
    At = V[T[rest]]
    tz0, tz1, tx0, tx1 = At[:, :, 2].min(1), At[:, :, 2].max(1), At[:, :, 0].min(1), At[:, :, 0].max(1)
    los, his = [], []
    for zc in np.arange(0.45, 0.75, 0.03):
        z = z0 + zc * H
        m = (tz0 <= z) & (tz1 >= z)
        if not m.any():
            continue
        iv = sorted(zip(tx0[m].tolist(), tx1[m].tolist()))
        lo_, hi_ = cx, cx
        grown = True
        while grown:
            grown = False
            for a0, a1 in iv:
                if a0 <= hi_ + 0.005 * H and a1 >= lo_ - 0.005 * H and (a0 < lo_ or a1 > hi_):
                    lo_, hi_ = min(lo_, a0), max(hi_, a1)
                    grown = True
        if hi_ > lo_:
            los.append(lo_)
            his.append(hi_)
    if not los:
        return None
    trunk = float(np.median([0.5 * (h - l) for l, h in zip(los, his)]))  # the trunk's half width
    # An arm's tip sticks out well past the trunk; without a modelled-apart arm the outermost point
    # is only the trunk's side (its shoulder), which the arm started at.
    arm_tips = [t for t in tips if abs(t[0] - cx) > max(1.4 * trunk, trunk + 0.05 * H)]
    keep = {}
    for i, (ends, _) in held.items():
        P = V[np.unique(T[tp == i])]
        keep[i] = any(np.linalg.norm(P - t, axis=1).min() < 0.08 * H for t in arm_tips)
        # A ponytail, a tail or an antenna: from the middle, not standing to the floor (a leg). Not
        # held, but no limb either: left out of the joints too, and skinned as a loose piece.
        ax = ends[1] - ends[0]
        upright = abs(ax[2]) > 0.85 * np.linalg.norm(ax) and P[:, 2].min() < z0 + 0.05 * H
        keep[i] = keep[i] or (any(abs(e[0] - cx) < 0.06 * H for e in ends) and not upright)
    # A mirror pair goes together (one of two reaching past a hand, the other not, past an axe in
    # that hand: lopsided arms).
    mx = float(V[:, 0].min() + V[:, 0].max())
    for i, ci in rodlike.items():
        for j, cj in rodlike.items():
            if i != j and np.linalg.norm(cj - ci * [-1, 1, 1] - [mx, 0, 0]) < 0.05 * H and keep.get(j):
                keep[i] = True
    rod = np.zeros(len(ids), bool)
    rod[[i for i, h in keep.items() if h]] = True
    return rod[tp] if rod.any() else None


HAT_WIDE = 1.5  # how much wider than the head under it a hat's brim is


def _hat(V, T, lab=None):
    """Triangles of a brimmed hat, or None: a piece at the very top that covers the top of the piece
    under it (the head) and spans HAT_WIDE times its width or more. A wizard's brim is wider than
    the arms held out under it: the hands would be found at its rim. A helmet, about as wide as the
    head, stays."""
    lo, hi = V.min(0), V.max(0)
    H = float(hi[2] - lo[2])
    if H <= 0 or len(T) < 8:
        return None
    lab = _pieces(V, T, 1e-5 * H)[T[:, 0]] if lab is None else lab
    ids, tp = np.unique(lab, return_inverse=True)
    if len(ids) < 2 or len(ids) > 3000:
        return None
    A = V[T]
    blo = np.full((len(ids), 3), np.inf)
    bhi = np.full((len(ids), 3), -np.inf)
    np.minimum.at(blo, tp, A.min(1))
    np.maximum.at(bhi, tp, A.max(1))
    w = bhi[:, 0] - blo[:, 0]
    # A hat sits on the head, starting in the top half: a body in one piece with its arms held out
    # and its legs separate (from 0.3 of the height up) was taken for a brim, and lost its arms.
    top = np.flatnonzero((bhi[:, 2] > hi[2] - 0.01 * H) & (blo[:, 2] > lo[2] + 0.45 * H))
    for k in top:
        # The head: a piece at least a tenth of the height wide whose top lies inside the hat's box;
        # the hat is far wider than it and than anything else beside it, starts above the head's
        # bottom and is shorter than it is wide. (A hooded robe with its arms held out, its face a
        # piece of its own, is wide too, but reaches below the face.)
        under = ((blo[:, 0] > blo[k, 0]) & (bhi[:, 0] < bhi[k, 0]) & (blo[:, 1] > blo[k, 1]) & (bhi[:, 1] < bhi[k, 1])
                 & (bhi[:, 2] > blo[k, 2]) & (bhi[:, 2] < bhi[k, 2]) & (w > 0.1 * H) & (blo[:, 2] < blo[k, 2]))
        if bhi[k, 2] - blo[k, 2] > w[k]:
            continue
        beside = (bhi[:, 2] > blo[k, 2]) & (np.arange(len(ids)) != k)
        if under.any() and w[k] > HAT_WIDE * w[beside].max():
            return tp == k
    return None


def detect(V, T, fingers=True):
    """Return (joints, info) for a humanoid made of world-space vertices V and triangles T."""
    V, T = np.asarray(V, np.float64), np.asarray(T, np.int64)
    all_v, all_t = V, T
    full_height = float(V[:, 2].max() - V[:, 2].min()) if len(V) else 0.0
    piece = _pieces(V, T, 1e-5 * full_height) if full_height > 0 and len(T) else None
    lab = piece[T[:, 0]] if piece is not None else None
    props = _props(V, T, lab)
    hat = _hat(V, T, lab)
    if hat is not None:
        props = hat if props is None else props | hat
    rods = _rods(V, T, lab)
    if rods is not None:
        props = rods if props is None else props | rods
    if props is not None:
        T = T[~props]  # the joints come from the body alone; props are skinned like any loose piece
        used = np.unique(T)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        V, T = V[used], remap[T]
    b = Body(V, T)
    H, vs, F = b.H, b.vs, b.F
    J: dict[str, np.ndarray] = {}

    # Centre line and crotch: legs apart leave the centre column empty up to the crotch.
    cx = 0.5 * (b.lo[0] + b.hi[0])
    c = b.col(cx)
    crotch_k = None
    for k in range(b.fz(0.12), b.fz(0.68)):
        if F[c - 1:c + 2, k:k + 3].all():
            crotch_k = k
            break
    legs_apart = (
        crotch_k is not None
        and crotch_k > b.fz(0.2)
        and (~F[c, b.fz(0.06):crotch_k]).mean() > 0.75
    )
    # Where the legs' own surfaces join: thighs that touch (or a tight layer over them) close the
    # front silhouette's gap well below it.
    join_z = _crotch_from_slices(b, cx) if legs_apart else None
    if not legs_apart:
        # Legs pressed together still slice into two separate curves up to the crotch.
        join_z = _crotch_from_slices(b, cx)
        if join_z is not None:
            crotch_k = b.row(join_z)
        else:
            b.warnings.append("Legs not apart: hips estimated")
            crotch_k = b.fz(0.47)
    if not b.legs_join:
        join_z = None
    # Floor-length skirt or gown on an adult body whose shoes peek out below the hem: the gap
    # stops at the skirt hem (< 0.26 * H) with a wide unbroken hem (> 0.22 * H at 0.20 * H) and
    # adult head proportions (< 0.18 * H wide at 0.85 * H; chibis have wide heads >= 0.20 * H).
    if b.z(crotch_k) - b.zmin < 0.26 * H:
        r_hem = b.run_at(b.fz(0.20), c)
        r_hd = b.run_at(b.fz(0.85), c)
        w_hem = (r_hem[1] - r_hem[0] + 1) * vs if r_hem else 0.0
        w_hd = (r_hd[1] - r_hd[0] + 1) * vs if r_hd else 0.0
        if w_hem > 0.22 * H and 0.0 < w_hd < 0.18 * H:
            legs_apart = False
            join_z = None
            b.thighs = {}
            crotch_k = b.fz(0.47)
            b.warnings.append("Long skirt or gown: hips estimated")

    # Refine the centre on the belly, where only the torso is in the central run.
    centres = []
    for k in range(crotch_k + b.row(b.zmin + 0.04 * H) - b.row(b.zmin), crotch_k + b.fz(0.2) - b.fz(0.0)):
        r = b.run_at(min(k, b.nz - 1), c)
        if r:
            centres.append(b.x(0.5 * (r[0] + r[1])))
    if centres:
        cx = float(np.median(centres))
        c = b.col(cx)

    # A hand touching the waist can pull the central run off the body's symmetry plane.
    rows = F[:, F.any(0)]
    mids = 0.5 * (rows.argmax(0) + len(rows) - 1 - rows[::-1].argmax(0))
    axis = float(np.median(mids))
    if abs(axis - c) > 2 and np.mean(abs(mids - axis) <= 2) > 0.65:
        cx, c = b.x(axis), b.col(b.x(axis))

    # Head top: highest silhouette near the centre.
    near = F[max(c - 3, 0):c + 4]
    k_top = int(np.flatnonzero(near.any(0)).max())
    top_z = b.z(k_top) + 0.5 * vs

    # Width of the central run from the crotch up.
    ks = np.arange(crotch_k, k_top + 1)
    runs = [b.run_at(k, c) for k in ks]
    w = np.array([(r[1] - r[0] + 1) if r else 0 for r in runs], float)
    ws = _smooth(w, 3)

    # Arms: the outermost silhouette above the knees is each hand's tip.
    tip_tops = {}  # each side's tip's top row, for the neck's lower bound

    def find_tips(k_min, k_max=None):
        tips, tip_top = {}, 0
        for side, sign in (("L", 1), ("R", -1)):
            sl = F[c + 1:, k_min:k_max] if sign > 0 else F[:c, k_min:k_max]
            cols = np.flatnonzero(sl.any(1))
            if len(cols) == 0:
                raise DetectError("Could not find the arms.")
            i_tip = (c + 1 + cols.max()) if sign > 0 else int(cols.min())
            rows_at = np.flatnonzero(F[i_tip, k_min:k_max]) + k_min
            tips[side] = (b.x(i_tip) + sign * 0.5 * vs, b.z(int(np.median(rows_at))))
            tip_top = max(tip_top, int(rows_at.max()))
            tip_tops.setdefault((k_min, k_max), {})[side] = int(rows_at.max())
        return tips, tip_top
    tips, tip_top = find_tips(b.fz(0.25))
    tops = dict(tip_tops[(b.fz(0.25), None)])
    # Arms held out (T or A pose) or hanging: hanging arms reach out less than 0.2 of the height.
    # Walked in from the outermost point, an arm held out is a run 0.21 of the height thick at most
    # (a coarse game character's); on both sides thicker than 0.4 it is something long hanging
    # beside the body, seen side on: legs beside a body with no arms (a walker mech, 0.6), traced
    # below as hanging arms. (A blocky soldier's broad hanging arms read 0.29 and 0.48: traced as
    # hanging, its joints came right but its loose gloves took the thighs' weights, so it stays
    # with arms held out for now.)
    walks = {s: _walk(b, sign, c, tips[s]) for s, sign in (("L", 1), ("R", -1))}
    # A chibi's horns, hat brim or ears can reach out past its hands posed down: walked in from such
    # a tip, the run is the head's, far thicker than an arm. Look for the hand again below it, by
    # that thickness, and keep what is found only if it walks in as an arm.
    # Both sides: a head is wider than the arms on both (a blocky soldier's one broad arm walk is
    # not a head).
    head_thick = all(walks[s][1] * vs > HEAD_WALK * H for s in walks)
    for s, sign in (("L", 1), ("R", -1)) if head_thick else ():
        thick = walks[s][1] * vs
        k_max = b.row(tips[s][1] - thick)
        if k_max <= b.fz(0.25) + 2:
            continue
        try:
            low = find_tips(b.fz(0.25), k_max)[0][s]
        except DetectError:  # nothing on one side in the band below: keep the tip
            continue
        w = _walk(b, sign, c, low)
        if 0 < w[1] * vs <= HEAD_WALK * H:
            tips[s], walks[s] = low, w
            tops[s] = tip_tops[(b.fz(0.25), k_max)][s]
    tip_top = max(tops.values())
    arm_reach = min(abs(tips["L"][0] - cx), abs(tips["R"][0] - cx))
    hanging = arm_reach < 0.2 * H or min(t for _, t in walks.values()) * vs > 0.4 * H
    b.hanging = hanging

    # Neck: the narrowest row that is narrow against both the head above and the shoulders below.
    n = len(ws)
    above = np.array([ws[i + 1:].max() if i + 1 < n else 0 for i in range(n)])
    below = np.array([ws[:i].max() if i > 0 else 0 for i in range(n)])
    lo_i = int(0.45 * n)
    # The neck is above the hands in any rest pose; on long legs the waist under T-pose arms would
    # pass for it. Arms held out level bound it from below on their own, down to 0.3 of the way up:
    # a chibi's head is half its height, and its neck (a skeleton mini's, 0.36 up) lay under 0.45,
    # where the skull's lower half passed for it and the shoulders sank under the arms. (Not an A
    # pose: its hands hang low, and the waist above them would pass for the neck.)
    if tip_top - crotch_k < 0.85 * n:
        level = not hanging and all(_level(w) for w, _ in walks.values())
        lo_i = max(int(0.3 * n) if level else lo_i, tip_top - crotch_k + 1)

    def narrowest(lo):
        best, at = 9.0, None
        for i in range(lo, n - 2):
            ref = min(above[i], below[i])
            if ref > 0 and ws[i] / ref < best:
                best, at = ws[i] / ref, i
        return best, at

    best, neck_i = narrowest(lo_i)
    clear_neck = neck_i is not None and best <= 0.92
    # Two broad shoulder caps above the top of a headless trunk.
    caps = _runs(F[:, k_top + 2:].any(1))
    headless = (not clear_neck and len(caps) == 2 and caps[0][1] < c < caps[1][0]
                and min(r - l for l, r in caps) * vs > 0.04 * H and arm_reach < 0.35 * H)
    if headless:
        b.hanging = hanging = True
    if not clear_neck:
        b.warnings.append("No clear neck: neck estimated")
        # Arms hanging (or none: a walker mech) and no neck narrower than the head: a head (a
        # helmet) on shoulders as wide as the body, or no head at all, the shoulders at the top.
        head_rows = int(0.03 * H / vs)
        neck_i = (_head_drop(ws, head_rows) or n - 1 - head_rows) if hanging else int(0.73 * n)
    if not hanging:
        # The neck is above where the arms' upper outline steps up onto the head: a mech's cockpit
        # can narrow under its arms, and the shoulders would follow the neck down.
        lines = [_shoulder_line(b, w, t) for w, t in walks.values() if len(w) >= 8]
        lines = [k for k in lines if k is not None]
        if lines and ks[neck_i] < max(lines):
            neck_i = min(int(max(lines) - crotch_k), n - 3)
    neck_k = int(ks[neck_i])
    neck_z = b.z(neck_k)
    # The shoulders: down from the neck to where the body is twice as wide, or, under a clear neck, to
    # the widest row before the width falls away (A-pose arms leaving the central run under a neck
    # that is not half the shoulders' width, a big head or hair as wide as them: down to the waist,
    # the shoulders sank under the neck's base).
    sh_i, peak = neck_i, ws[neck_i]
    while sh_i > 0 and ws[sh_i] < 2.0 * ws[neck_i] and (not clear_neck or ws[sh_i - 1] >= 0.6 * peak):
        sh_i -= 1
        peak = max(peak, ws[sh_i])
    neck_base_z = 0.5 * (neck_z + b.z(int(ks[sh_i])))
    neck_base_z = min(neck_base_z, neck_z - 0.01 * H)
    if headless:
        neck_base_z = neck_z - 0.01 * H
    head_z = neck_z + 0.18 * (top_z - neck_z)

    armpits = {}
    for side, sign in (("L", 1), ("R", -1)):
        # Armpit (the fallback when the arm cannot be walked in from the hand): going down from the
        # shoulders, where the arm leaves the central run.
        thr = max(3, int(0.025 * H / vs))
        k_ap = None
        prev = None
        for i in range(sh_i, 0, -1):
            r = runs[i]
            if not r:
                continue
            edge = r[1] if sign > 0 else r[0]
            if prev is not None and sign * (prev - edge) > thr:
                k_ap = int(ks[i])
                break
            prev = edge
        armpits[side] = k_ap

    def torso_y(z, frac=0.62, half=None):
        """A point between the front and back of the torso at height z (0 = front, 1 = back)."""
        r = b.run_at(b.row(z), c)
        hw = half if half is not None else (0.35 * (r[1] - r[0] + 1) * vs if r else 0.05 * H)
        sp = b.yspan(cx - hw, cx + hw, z - vs, z + vs)
        if sp is None:
            return 0.5 * (b.lo[1] + b.hi[1])
        return sp[0] + frac * (sp[1] - sp[0])

    side_joints = {}
    arm_top = top_z if headless else neck_base_z
    arms = {s: _arm_hanging(b, s, sign, cx, c, arm_top, fingers, b.z(crotch_k)) if hanging else None
            for s, sign in (("L", 1), ("R", -1))}
    no_arms = b.no_arms == {"L", "R"}
    if no_arms:
        # No arms (a walker mech): short level stubs at the top of the body's sides keep the
        # skeleton whole for engines and animators; skinning gives them no skin.
        b.warnings.append("No arms found: arm bones added, with no skin")
    for side, sign in (("L", 1), ("R", -1)):
        arm = _stub_arm(b, sign, cx, c, neck_base_z, torso_y) if no_arms else arms[side]
        if arm is None:
            arm = _arm(b, side, sign, cx, c, tips[side], armpits[side], neck_base_z, fingers)
        side_joints[side] = arm
    ARM = ("shoulder", "elbow", "wrist")
    out_of_body = [side_joints[s][k] for s in side_joints for k in ARM if not _enclosed(b, side_joints[s][k])]
    if not hanging and not no_arms and out_of_body:
        # An arm joint outside the body: the outermost silhouette above the knees was not a hand. It
        # was the hem of a skirt flaring wider than the hands (a ball gown): hands held out are above
        # the crotch. Or long ears sticking out of the head, the elbow in the air beside the neck:
        # the hands are below that joint. Trace again from each, and keep a retrace only when it
        # follows the arm clearly better (_arm_continuity); on a tie, the original stays.
        best = _arm_continuity(b, side_joints)
        low = b.row(min(p[2] for p in out_of_body))
        k_lo = max(crotch_k + 1, b.fz(0.25))
        for k_max in (None, low):
            if k_max is not None and k_max <= k_lo + 2:
                continue
            tips2, _ = find_tips(k_lo, k_max)
            redo = {s: _arm(b, s, 1 if s == "L" else -1, cx, c, tips2[s], armpits[s], neck_base_z, fingers)
                    for s in side_joints}
            score = _arm_continuity(b, redo, retrace=True)
            if score > best + 0.15:
                side_joints, tips, best = redo, tips2, score
    broken_low_pre = any(side_joints[s]["shoulder"][2] < b.zmin + 0.45 * H for s in side_joints)
    if not hanging and not no_arms and (broken_low_pre or not all(_level(w) for w, _ in walks.values())):
        # Arms posed down (an A pose to 70 degrees): the silhouette's armpit is not the arm's once the
        # arm lies along the trunk, and on a chibi the hands hang under where they were looked for.
        # Trace each arm in from its hand along its own cross-sections. Where on both sides the chain
        # found from the silhouette strays from that arm, its elbow or wrist over TRACE_OFF of the
        # height off it (a Kenney mini's, a gown's) or its shoulder sunk over TRACE_SUNK down the arm
        # from where the arm meets the trunk (q_casual_female's at 70 degrees, at the elbow), rebuild
        # it from the traced shoulder and fingertip. (A chain that follows its arm, its shoulder
        # near the traced one or further in, stays as it was: on the visible A poses the trace's
        # shoulder is no better there, 0.03 to 0.05 of the height off against today's 0.01 to 0.04.)
        tr = {s: _trace_arm(b, 1 if s == "L" else -1, cx, tips[s]) for s in side_joints} if not all(_level(w) for w, _ in walks.values()) else {s: None for s in side_joints}

        def strays(s):
            S, T, path, _, _ = tr[s]
            a = _unit(S - T)
            sunk = (S - side_joints[s]["shoulder"]) @ a  # how far down the arm from the traced shoulder
            return sunk > TRACE_SUNK * H or max(_off_path(path, side_joints[s][k]) for k in ("elbow", "wrist")) > TRACE_OFF * H
        # Both traces whole: a body's two arms are about as long (a trace lost early on one side,
        # its shoulder at the elbow, judged the other side's chain by a stub), and each at least
        # TRACE_WHOLE of the chain it would replace (both traces stopped at the cuff of a wide sleeve
        # or a cloak's edge are stubs from wrist to fingertip that agree with each other).
        whole = all(t is not None for t in tr.values()) and (
            min(np.linalg.norm(t[0] - t[1]) for t in tr.values()) > 0.75 * max(np.linalg.norm(t[0] - t[1]) for t in tr.values())
        ) and all(np.linalg.norm(t[0] - t[1]) > TRACE_WHOLE * np.linalg.norm(
            side_joints[s]["shoulder"] - side_joints[s]["hand_end"]) for s, t in tr.items())
        used_trace = False
        if whole and all(strays(s) for s in tr):
            side_joints = {s: _arm(b, s, 1 if s == "L" else -1, cx, c, tips[s], armpits[s], neck_base_z, fingers,
                                   traced=tr[s]) for s in side_joints}
            for s, t in tr.items():
                # Skinning keeps arm and trunk apart where they touch, as for arms hanging.
                b.regions[f"arm.{s}"] = t[4][0]
                if len(t[4][1]):
                    b.regions[f"body.{s}"] = t[4][1]
            used_trace = True
        min_cur_arm = min(
            float(np.linalg.norm(side_joints[s]["shoulder"] - side_joints[s]["hand_end"]))
            for s in side_joints
        )
        if not used_trace or min_cur_arm < 0.20 * H:
            # A block arm modelled as its own piece pushed into the trunk (a Kenney mini's, an
            # armoured trooper's, a robed mage's, or a posed-down multi-piece skeleton/barbarian):
            # posed down, its piece(s) show the whole arm.
            pa = {s: _piece_arm(b, 1 if s == "L" else -1, cx, tips[s]) for s in side_joints}
            sil_asym = max(
                float(np.linalg.norm(side_joints["L"][k] - _mirror(side_joints["R"][k], cx)))
                for k in ("shoulder", "hand_end")
            )
            min_sil_arm = min_cur_arm
            broken_low = any(side_joints[s]["shoulder"][2] < b.zmin + 0.45 * H for s in side_joints)
            if not all(v is not None for v in pa.values()) and (sil_asym > 0.15 * H or min_sil_arm < 0.20 * H or broken_low):
                pa_scan = {s: v if v is not None else _piece_arm(b, 1 if s == "L" else -1, cx, tips[s], scan_all=True, allow_hand_ext=(broken_low or min_sil_arm < 0.20 * H))
                           for s, v in pa.items()}
                if all(v is not None for v in pa_scan.values()):
                    ls = [float(np.linalg.norm(v[1] - v[0])) for v in pa_scan.values()]
                    zs = [float(v[0][2]) for v in pa_scan.values()]
                    if abs(zs[0] - zs[1]) < 0.05 * H and min(ls) > 0.62 * max(ls):
                        # When both shoulders match height closely but one side's extension ran onto
                        # an asymmetric held prop/cape, clamp the longer arm tip to the cleaner side's length.
                        if min(ls) <= 0.85 * max(ls):
                            L_ref = min(ls)
                            clamped = {}
                            for s, v in pa_scan.items():
                                S_v, T_v, _, rad_v, reg_v = v
                                if float(np.linalg.norm(T_v - S_v)) > 1.05 * L_ref:
                                    T_v = S_v + L_ref * _unit(T_v - S_v)
                                clamped[s] = (S_v, T_v, np.array([S_v, T_v]), rad_v, reg_v)
                            pa_scan = clamped
                        pa = pa_scan
            # Accept symmetric piece arms when the silhouette's chain is a stub on both sides
            # (walked in from the hand, it stopped where the arm met the trunk) OR when the left and
            # right silhouette arms strongly disagree (e.g. a hat/cape/staff misled one side) OR when
            # a silhouette shoulder fell below 45% of height (a low stub on hanging arms).
            stub = all(v is not None and np.linalg.norm(side_joints[s]["shoulder"] - side_joints[s]["hand_end"])
                       < 0.65 * np.linalg.norm(v[1] - v[0]) for s, v in pa.items())
            broken_asym = (all(v is not None for v in pa.values()) and sil_asym > 0.15 * H
                           and all(np.linalg.norm(side_joints[s]["shoulder"] - side_joints[s]["hand_end"])
                                   < 0.70 * np.linalg.norm(v[1] - v[0]) for s, v in pa.items()))
            if stub or broken_asym or (broken_low and all(v is not None for v in pa.values())):
                side_joints = {s: _arm(b, s, 1 if s == "L" else -1, cx, c, tips[s], armpits[s], neck_base_z, fingers,
                                       traced=pa[s]) for s in side_joints}
                for s, v in pa.items():
                    if len(v[4][0]):
                        b.regions[f"arm.{s}"] = v[4][0]
                    if len(v[4][1]):
                        b.regions[f"body.{s}"] = v[4][1]
    elif hanging and not no_arms:
        # Multi-piece hanging arms (e.g. skeleton warrior arms posed 70 deg down): horizontal slice
        # tracing can lose the track at a gap between upperarm/forearm/hand pieces, leaving a short
        # stub (< 20% H). Rescue when symmetric collinear arm pieces span >= 1.4x that stub.
        min_h_arm = min(
            float(np.linalg.norm(side_joints[s]["shoulder"] - side_joints[s]["hand_end"]))
            for s in side_joints
        )
        if min_h_arm < 0.20 * H:
            pa_h = {s: _piece_arm(b, 1 if s == "L" else -1, cx, tips[s], scan_all=True, allow_hand_ext=True)
                    for s in side_joints}
            if all(v is not None for v in pa_h.values()):
                ls = [float(np.linalg.norm(v[1] - v[0])) for v in pa_h.values()]
                zs = [float(v[0][2]) for v in pa_h.values()]
                if abs(zs[0] - zs[1]) < 0.05 * H and min(ls) > 0.85 * max(ls) and min(ls) > 1.4 * min_h_arm:
                    side_joints = {s: _arm(b, s, 1 if s == "L" else -1, cx, c, tips[s], armpits[s], neck_base_z, fingers,
                                           traced=pa_h[s]) for s in side_joints}
                    for s, v in pa_h.items():
                        if len(v[4][0]):
                            b.regions[f"arm.{s}"] = v[4][0]
                        if len(v[4][1]):
                            b.regions[f"body.{s}"] = v[4][1]
    # Arms of rigid pieces bend where the pieces meet only when both arms are built so: armour over
    # one upper arm moved that shoulder out, and averaged with the other side, both elbows moved.
    chained = [s for s in side_joints if side_joints[s].pop("_chain", False)]
    if len(chained) == 1:
        s = chained[0]
        side_joints[s] = _arm(b, s, 1 if s == "L" else -1, cx, c, tips[s], armpits[s], neck_base_z, fingers, False)
        side_joints[s].pop("_chain", None)
    for side, other in (("L", "R"), ("R", "L")):
        arm, twin = side_joints[side], side_joints[other]
        if arm.get("_cuff") and not twin.get("_cuff"):
            # A matching gauntlet ends at the wrist on a handless side.
            if np.linalg.norm(twin["hand_end"] - _mirror(arm["wrist"], cx)) < 0.06 * H:
                for joint in ("elbow", "wrist", "hand_end"):
                    twin[joint] = _mirror(arm[joint], cx)
                twin["_palm_n"] = arm["_palm_n"] * [-1, 1, 1]
    b.hand_tips = tips  # (x, z) of each hand's outermost point, after any retrace
    trouser_hip = _trouser_hip(b, cx, b.z(crotch_k), neck_base_z)
    for side, sign in (("L", 1), ("R", -1)):
        side_joints[side].update(_leg(b, side, sign, cx, c, crotch_k, legs_apart, join_z, trouser_hip))
    if not legs_apart and b.legs_join and all(b.leg_seeds.values()):
        # Legs pressed together touch from thigh to toe: tell skinning which surface is which leg.
        for side in ("L", "R"):
            b.regions[f"leg.{side}"] = b.leg_seeds[side]

    # Symmetrise: average each left joint with the mirrored right one.
    names_l = set(side_joints["L"])
    names_r = set(side_joints["R"])
    fl = {k for k in names_l if k.split("_")[0] in FINGERS}
    fr = {k for k in names_r if k.split("_")[0] in FINGERS}
    if fl != fr:
        # Finger detection disagreed between hands: keep the hand with more fingers on both.
        keep = "L" if len(fl) >= len(fr) else "R"
        other = "R" if keep == "L" else "L"
        for k in fl | fr:
            side_joints[other].pop(k, None)
        for k in (fl if keep == "L" else fr):
            side_joints[other][k] = _mirror(side_joints[keep][k], cx)
        side_joints[other]["hand_end"] = _mirror(side_joints[keep]["hand_end"], cx)
    for k in side_joints["L"]:
        if k.startswith("_"):
            continue
        avg = 0.5 * (side_joints["L"][k] + _mirror(side_joints["R"][k], cx))
        J[k + ".L"] = avg
        J[k + ".R"] = _mirror(avg, cx)
    for k in ("_palm_n",):
        nl = side_joints["L"][k]
        nr = side_joints["R"][k] * np.array([-1.0, 1.0, 1.0])
        J[k + ".L"] = _unit(nl + nr)
        J[k + ".R"] = J[k + ".L"] * np.array([-1.0, 1.0, 1.0])

    if not (no_arms or chained or hanging or headless):
        _shoulder_caps(b, J, cx, neck_base_z)

    from . import hinges
    hinged = headless and not no_arms and hinges.locate(all_v, all_t, J, full_height)
    assembly = None if hinged or no_arms else hinges.sockets(
        all_v, all_t, piece, cx, J["ankle.L"][2], J["shoulder.L"][2], full_height)
    helmet = assembly is not None and "head" in assembly[0]
    if assembly:
        centres = assembly[0]
        for name in ("hip", "knee"):
            mid = (centres[name + ".L"] + _mirror(centres[name + ".R"], cx)) / 2
            J[name + ".L"], J[name + ".R"] = mid, _mirror(mid, cx)
        if helmet:
            neck_base_z, head_z = centres["neck"][2], centres["head"][2]

    # Spine, from the hips to the base of the neck.
    hip_z = float(J["hip.L"][2])
    spine = {"hips": 0.0, "spine1": 0.22, "spine2": 0.45, "spine3": 0.7, "neck": 1.0}
    lean = math.tan(math.radians(25))
    for name, f in spine.items():
        z = hip_z + f * (neck_base_z - hip_z)
        y = torso_y(z, 0.6 if name != "neck" else 0.55)
        if name == "spine1":
            # The pelvis stands nearly upright (the hips control moves along it): a backpack that
            # deepens the torso above the hips must not tip it over.
            h = J["hips"]
            y = float(np.clip(y, h[1] - lean * (z - h[2]), h[1] + lean * (z - h[2])))
        J[name] = np.array([cx, y, z])
    neck_r = b.run_at(neck_k, c)
    neck_hw = 0.4 * (neck_r[1] - neck_r[0] + 1) * vs if neck_r else 0.03 * H
    sp = b.yspan(cx - neck_hw, cx + neck_hw, neck_z - vs, neck_z + vs)
    neck_y = 0.5 * (sp[0] + sp[1]) if sp else J["neck"][1]
    if helmet:
        J["neck"][1] = neck_y = centres["head"][1]
    J["head"] = np.array([cx, neck_y, head_z])
    J["head_top"] = np.array([cx, neck_y, top_z])
    J["root"] = np.array([cx, J["hips"][1], b.zmin])

    # Clavicles start near the top of the sternum.
    for side in ("L", "R"):
        s = J["shoulder." + side]
        z = 0.5 * (s[2] + neck_base_z)
        x = cx + 0.14 * (s[0] - cx)
        # No steeper than 25 degrees down to the shoulder, however high a big head puts the neck.
        z = min(z, s[2] + math.tan(math.radians(25)) * abs(s[0] - x))
        J["clavicle." + side] = np.array([x, torso_y(z, 0.4), z])

    if not helmet:
        eyes = _eyes(b, cx, J["head"][2], top_z)
        if eyes:
            J.update(eyes)
        J.update(_face_lite(b, cx, J))
    J.update(_skirt_helpers(b, cx, J))

    # Facing: toes should stick out further in front of the shin than the heel does behind it (from
    # the shin, not the ankle: a shoe is about as long in front of its ankle slice's middle as
    # behind). A foot that is no longer one way than the other (a blade, a peg), or shorter than
    # the shin is deep (a trouser leg tapering to the floor), says nothing: keep it as it is.
    shin = {s: side_joints[s]["_shin_y"] for s in ("L", "R")}
    fwd = (shin["L"] - J["toe.L"][1]) + (shin["R"] - J["toe.R"][1])
    back = (J["heel.L"][1] - shin["L"]) + (J["heel.R"][1] - shin["R"])
    feet = any(side_joints[s]["_foot_long"] for s in ("L", "R"))
    # A foot facing away sticks out behind by about its length (0.1 of height a foot); a foot nearly
    # as long behind the shin as in front (a bare or stubby game foot, toes 0.02 ahead and heel 0.03
    # behind) is no evidence: two such feet flipped a front-facing character by a hair.
    facing_back = bool(feet and fwd < back * 0.8 and back - fwd > 0.06 * H)
    # As clear the other way: the feet say it faces front. Neither: front and back look alike.
    facing = "back" if facing_back else "front" if feet and back < fwd * 0.8 and fwd - back > 0.06 * H else None
    if DEBUG.get("on"):
        DEBUG["facing"] = {"toes": round(float(fwd / H), 3), "heels": round(float(back / H), 3), "feet": bool(feet)}
    if facing_back:
        b.warnings.append("Faces +Y, away from the front view")

    info = {
        "height": full_height,  # of everything, props too, as the user measures it
        "warnings": b.warnings,
        "legs_apart": bool(legs_apart),
        "hinges": bool(hinged),
        "sockets": bool(assembly),
        "trousers": trouser_hip is not None,
        "seat_z": float(np.mean([side_joints[s]["_trunk_z"] for s in ("L", "R")])),
        "facing_back": bool(facing_back),
        "facing": facing,
        "fingers": sorted({k.split("_")[0] for k in J if k.split("_")[0] in FINGERS}),
        "eyes": "eye.L" in J,
        "face_lite": "jaw" in J,
        "skirt": "skirt_front_0" in J,
        "arms": not no_arms,
        "regions": {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in b.regions.items()
                    if len(v)},
        "centre_x": cx,
    }
    return J, info


def _skirt_helpers(b, cx, J):
    """Detect a knee- or floor-length tubular gown wrapping both legs as one unbroken surface across
    the centerline (front and back), and emit 4 two-segment skirt helper bone chains (front, back,
    left side, right side) sitting just inside the gown's surface from hip to knee to hem."""
    need = ("hip.L", "hip.R", "knee.L", "knee.R", "ankle.L", "ankle.R")
    if not all(k in J for k in need):
        return {}
    H = b.H
    hl, hr = J["hip.L"], J["hip.R"]
    kl, kr = J["knee.L"], J["knee.R"]
    al, ar = J["ankle.L"], J["ankle.R"]
    hip_z = 0.5 * (hl[2] + hr[2])
    knee_z = 0.5 * (kl[2] + kr[2])
    ankle_z = 0.5 * (al[2] + ar[2])
    leg_h = hip_z - ankle_z
    if leg_h < 0.15 * H:
        return {}
    cy = 0.5 * (hl[1] + hr[1])
    hip_hw = max(0.5 * abs(hl[0] - hr[0]), 0.03 * H)
    z_slices = np.linspace(ankle_z + 0.15 * leg_h, hip_z - 0.15 * leg_h, 7)
    hits_by_pc: dict[int, int] = {}
    for zk in z_slices:
        for _, _, vid_pts in b.loops_at(float(zk), points="id"):
            vid, pts_k = vid_pts
            if len(pts_k) < 12:
                continue
            spans_lr = (pts_k[:, 0].max() > cx + 0.7 * hip_hw) and (pts_k[:, 0].min() < cx - 0.7 * hip_hw)
            near_mid = np.abs(pts_k[:, 0] - cx) < 0.65 * hip_hw
            front_back = (near_mid.any()
                          and (pts_k[near_mid, 1].min() < cy - 0.02 * H)
                          and (pts_k[near_mid, 1].max() > cy + 0.02 * H))
            if spans_lr and front_back:
                pc = b.piece(vid)
                hits_by_pc[pc] = hits_by_pc.get(pc, 0) + 1
    gown_pcs = [pc for pc, cnt in hits_by_pc.items() if cnt >= 4]
    if not gown_pcs:
        return {}
    pp = b.point_pieces()
    gm = np.isin(pp, gown_pcs)
    Pg = b.P[gm]
    Pg = Pg[(Pg[:, 2] <= hip_z + 0.03 * H) & (Pg[:, 2] >= ankle_z - 0.05 * leg_h)]
    if len(Pg) < 40:
        return {}
    z0 = hip_z - 0.02 * leg_h
    z1 = min(knee_z, z0 - 0.06 * H)
    hem_z = max(float(Pg[:, 2].min()) + 0.02 * leg_h, ankle_z)
    z2 = min(hem_z, z1 - 0.06 * H)
    if z0 - z1 < 0.04 * H or z1 - z2 < 0.04 * H:
        return {}
    band_h = max(0.035 * H, 0.06 * leg_h)

    def _sample(zk, kind, fallback_xy):
        q = Pg[np.abs(Pg[:, 2] - zk) <= band_h]
        if len(q) < 6:
            return np.array([fallback_xy[0], fallback_xy[1], zk])
        if kind == "front":
            s = q[(np.abs(q[:, 0] - cx) <= 0.8 * hip_hw) & (q[:, 1] < cy)]
            y = cy + 0.75 * (float(np.percentile(s[:, 1], 15)) - cy) if len(s) >= 3 else fallback_xy[1]
            return np.array([cx, y, zk])
        if kind == "back":
            s = q[(np.abs(q[:, 0] - cx) <= 0.8 * hip_hw) & (q[:, 1] > cy)]
            y = cy + 0.75 * (float(np.percentile(s[:, 1], 85)) - cy) if len(s) >= 3 else fallback_xy[1]
            return np.array([cx, y, zk])
        # side.L (+X)
        s = q[(q[:, 0] > cx + 0.4 * hip_hw) & (np.abs(q[:, 1] - cy) <= 0.10 * H)]
        if len(s) >= 3:
            x = cx + 0.78 * (float(np.percentile(s[:, 0], 85)) - cx)
            y = float(np.median(s[:, 1]))
            return np.array([x, y, zk])
        return np.array([fallback_xy[0], fallback_xy[1], zk])

    out = {}
    zs = (z0, z1, z2)
    for k, zk in enumerate(zs):
        out[f"skirt_front_{k}"] = _sample(zk, "front", (cx, cy - 0.06 * H))
        out[f"skirt_back_{k}"] = _sample(zk, "back", (cx, cy + 0.06 * H))
        sl = _sample(zk, "side", (cx + 1.25 * hip_hw, cy))
        out[f"skirt_side_{k}.L"] = sl
        out[f"skirt_side_{k}.R"] = _mirror(sl, cx)
    return out


# --- lying down --------------------------------------------------------------------------------


HEM = 0.8  # an end at least this wide at its very end, against its widest nearby, is a hem


def _hem(w):
    """How wide an outline is at its very end (the first 5% of its length), against the widest it
    gets within its first fifth (`w`: widths along the body from that end). A fifth: further on,
    a short body's arms (a chibi, a game mini) outspan any hem. Gowns 0.98, heads 0.66 at most."""
    n = len(w)
    return float(np.median(w[:max(int(0.05 * n), 1)])) / max(float(w[:max(int(0.2 * n), 2)].max()), 1.0)


def lying_turn(V, T):
    """The rotation (3x3) that stands up a character lying on its back or front, head up, or None
    when it stands. Files from Y-up programs often arrive this way.

    Lying, the body is long across the floor and thin upward: the vertical is its depth, the
    smallest extent by far (a T pose's arm span can match its height, so the long axis alone does
    not say which way is up). Seen from above, the body mirrors across its spine: of the two
    floor axes, the one it mirrors across runs left to right, and the other runs from the feet to
    the head. The feet end is where the middle stays empty between the legs; with the legs
    together, where a long skirt's hem ends it, or else the end with less of the body."""
    V, T = np.asarray(V, np.float64), np.asarray(T, np.int64)
    if len(V) < 8 or len(T) < 4:
        return None
    lo, hi = V.min(0), V.max(0)
    ext = hi - lo
    # Its shape from the middle 80% of its surface along each axis: a bat or sword held out in
    # front, pointing up or down into the floor once the body lies down, is a small share of it.
    # Lying test copies rise at most 0.55 of their length (a backpack and a bat) and 1.12 of their
    # width, standing ones 1.66 of their width or more; a wide mech stands only 0.41 of its arm
    # span tall, so both lines count.
    A = V[T]
    area = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
    if area.sum() <= 0:
        return None
    C = A.mean(1)
    bulk = np.empty(3)
    for ax in range(3):
        o = np.argsort(C[:, ax])
        cw = np.cumsum(area[o]) / area.sum()
        pick = C[o, ax][np.minimum(np.searchsorted(cw, [0.1, 0.9]), len(o) - 1)]
        bulk[ax] = pick[1] - pick[0]
    if DEBUG.get("on"):
        DEBUG["lying_shape"] = [bulk[2] / max(bulk[0], bulk[1], 1e-12), bulk[2] / max(min(bulk[0], bulk[1]), 1e-12)]
    if not (bulk[2] < 0.6 * max(bulk[0], bulk[1]) and bulk[2] < 1.3 * min(bulk[0], bulk[1])):
        return None
    vs = max(ext[0], ext[1]) / 200.0
    P = sample_surface(V, T, 0.5 * vs)
    i = np.floor((P[:, 0] - lo[0]) / vs).astype(int)
    j = np.floor((P[:, 1] - lo[1]) / vs).astype(int)
    F = np.zeros((i.max() + 1, j.max() + 1), bool)
    F[i, j] = True
    F = _close(F)

    def mirrored(G):
        """(overlap with its mirror image, mirror column) for G mirrored across its rows' middle."""
        n = len(G)
        best = (-1.0, 0.5 * (n - 1))
        for s in range(-n // 4, n // 4 + 1):  # props held out to one side shift the middle
            M = np.zeros_like(G)
            src = G[::-1]
            if s >= 0:
                M[s:] = src[:n - s]
            else:
                M[:n + s] = src[-s:]
            iou = (G & M).sum() / max((G | M).sum(), 1)
            if iou > best[0]:
                best = (float(iou), 0.5 * (n - 1 + s))
        return best

    (ix, cx), (iy, cy) = mirrored(F), mirrored(F.T)
    lr = 0 if ix >= iy else 1  # the left-right axis
    iou, mid = (ix, cx) if lr == 0 else (iy, cy)
    if iou < 0.5:
        return None  # nothing mirrors: not a body lying on its back or front
    G = F if lr == 0 else F.T  # rows left to right, columns feet to head (or head to feet)
    filled = np.flatnonzero(G.any(0))
    a, b = int(filled.min()), int(filled.max())
    rows = np.arange(len(G))
    centre = G[np.abs(rows - mid) <= 1.0].any(0)
    n = b - a + 1
    k = int(0.45 * n)  # the legs' half, up to the crotch, at either end
    gap_lo, gap_hi = int((~centre[a:a + k]).sum()), int((~centre[b - k + 1:b + 1]).sum())
    if abs(gap_lo - gap_hi) > 0.05 * n:
        head_hi = gap_lo > gap_hi  # the empty middle between the legs (feet may touch) is at the feet
    else:
        # Legs together, in a gown, or a chibi. A long skirt's hem is the widest part of its end:
        # the outline only narrows from it toward the waist, where a head is narrower at its very
        # top than a little further down. With no hem at one end alone, the head end has more
        # body: head, shoulders and arms against shins and feet; a chibi's head alone outweighs
        # its short legs (the flare from a narrow head to the shoulders took a chibi's legs for
        # its shoulders, and the bulk alone a gown's hem for the head).
        w = G[:, a:b + 1].sum(0).astype(float)
        third = max(n // 3, 1)
        hem_lo, hem_hi = _hem(w), _hem(w[::-1])
        if (hem_lo >= HEM) != (hem_hi >= HEM):
            head_hi = hem_lo >= HEM
        else:
            head_hi = w[n - third:].sum() > w[:third].sum()
    if DEBUG.get("on"):
        DEBUG["lying"] = {"iou": (ix, iy), "mid": mid, "gaps": (gap_lo, gap_hi), "n": n, "head_hi": head_hi,
                          "thirds": (int(G[:, a:a + n // 3].sum()), int(G[:, b - n // 3 + 1:b + 1].sum())),
                          "w": G[:, a:b + 1].sum(0).tolist(), "centre": "".join("1" if c else "0" for c in centre[a:b + 1])}
    h = np.zeros(3)
    h[1 - lr] = 1.0 if head_hi else -1.0
    left = np.zeros(3)
    left[lr] = 1.0
    return np.array([left, np.cross(h, left), h])


def _mirror_iou(G):
    """How well a silhouette (rows across, columns up) matches its own mirror image, its middle
    free to shift (props held out to one side)."""
    n = len(G)
    best = 0.0
    for s in range(-n // 4, n // 4 + 1):
        M = np.zeros_like(G)
        src = G[::-1]
        if s >= 0:
            M[s:] = src[:n - s]
        else:
            M[:n + s] = src[-s:]
        best = max(best, float((G & M).sum() / max((G | M).sum(), 1)))
    return best


def _standing_points(V, T):
    """(surface points about every 1/300 of the height, floor, height) of a standing body."""
    V, T = np.asarray(V, np.float64), np.asarray(T, np.int64)
    lo, hi = V.min(0), V.max(0)
    H = float(hi[2] - lo[2])
    return (sample_surface(V, T, H / 300.0) if H > 0 else V), float(lo[2]), H


def _core_mirrors(P, vs, half):
    """[seen along Y, seen along X]: how well each outline (rows across, columns up, cells vs),
    cut to within `half` of its middle, matches its mirror image."""
    iou = []
    for a in (0, 1):
        Q = P[np.abs(P[:, a] - np.median(P[:, a])) < half]
        lo = Q.min(0)
        k = np.floor((Q[:, 2] - lo[2]) / vs).astype(int)
        i = np.floor((Q[:, a] - lo[a]) / vs).astype(int)
        F = np.zeros((i.max() + 1, k.max() + 1), bool)
        F[i, k] = True
        iou.append(_mirror_iou(_close(F)))
    return iou


def sideways(V, T):
    """True when a standing character faces +-X, its left and right along Y. A body mirrors across
    its spine: seen from the front its legs and trunk match their mirror image, seen from the side
    they do not (feet stick out in front; the seat, chest and face differ). Each outline is cut to
    0.15 of the height either side of its middle, so an arm held out or raised, or a shield or a
    staff held at one side, falls mostly outside it; the legs (below 0.3 of the height) and the
    whole height vote together. Test bodies turned four ways, raising an arm or holding a shield
    or staff, win their side by 0.08 or more, but a blocky game mini: 0.04 to 0.06 with a shield or
    staff, and a tie raising an arm (the raised hand makes it so much taller that the legs' band
    reaches its other arm). The line leans to leaving one as it stands."""
    if len(V) < 8 or len(T) < 4:
        return False
    P, floor, H = _standing_points(V, T)
    if H <= 0:
        return False
    legs = _core_mirrors(P[P[:, 2] < floor + 0.3 * H], H / 150.0, 0.15 * H)
    whole = _core_mirrors(P, H / 150.0, 0.15 * H)
    vote = 0.5 * ((legs[1] - legs[0]) + (whole[1] - whole[0]))
    if DEBUG.get("on"):
        DEBUG["sideways"] = [legs, whole, vote]
        facing_x(V, T)
    return vote > 0.03


def facing_x(V, T):
    """Which way a character standing sideways faces: +1 toward +X, -1 toward -X, 0 when its side
    outline cannot tell. Seen from the side, its feet stick out further in front of its shins than
    behind them. No feet to speak of (stilts, a hem to the floor: the outline at the floor hardly
    longer than the shins are deep), or a foot about as long either way, says nothing. Only the
    legs count: what stands at one side (a staff) is cut off as in `sideways`."""
    if len(V) < 8 or len(T) < 4:
        return 0
    P, floor, H = _standing_points(V, T)
    z = P[:, 2] - floor
    low = z < 0.3 * H
    P, z = P[low], z[low]
    near = np.abs(P[:, 1] - np.median(P[:, 1])) < 0.15 * H
    P, z = P[near], z[near]
    foot, shin = P[z < 0.03 * H, 0], P[(z > 0.12 * H) & (z < 0.2 * H), 0]
    if len(foot) < 10 or len(shin) < 10:
        return 0
    s0, s1 = np.percentile(shin, 2), np.percentile(shin, 98)
    mid = 0.5 * (s0 + s1)
    ahead, behind = np.percentile(foot, 99) - mid, mid - np.percentile(foot, 1)
    if DEBUG.get("on"):
        DEBUG["toes_x"] = [ahead / H, behind / H, (s1 - s0) / H]
    if ahead + behind < s1 - s0 + 0.04 * H or abs(ahead - behind) < 0.02 * H:
        return 0
    return 1 if ahead > behind else -1


# --- eyes --------------------------------------------------------------------------------------


def _eyes(b, cx, head_z, top_z):
    """A mirrored pair of small, round loose pieces in the head: eyeballs."""
    zt = b.V[b.T][:, :, 2]
    T = b.T[(zt.min(1) > head_z - 0.02 * b.H) & (zt.max(1) < top_z)]
    if len(T) == 0:
        return None
    used = np.unique(T)
    remap = np.full(len(b.V), -1)
    remap[used] = np.arange(len(used))
    V, T = b.V[used], remap[T]
    key = np.floor(V / (1e-5 * b.H)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    Tw = inv[T]
    n = int(inv.max()) + 1
    lab = np.arange(n)
    e = np.concatenate([Tw[:, [0, 1]], Tw[:, [1, 2]], Tw[:, [2, 0]]])
    while True:
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        np.minimum.at(new, e[:, 0], m)
        np.minimum.at(new, e[:, 1], m)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    pos = np.zeros((n, 3))
    pos[inv] = V
    comp = lab
    cands = []
    for c in np.unique(comp):
        P = pos[comp == c]
        if len(P) < 12:
            continue
        lo, hi = P.min(0), P.max(0)
        d = hi - lo
        size = d.max()
        ctr = 0.5 * (lo + hi)
        if not (0.004 * b.H < size < 0.07 * b.H and head_z < ctr[2] < top_z):
            continue
        if d.min() < 0.6 * size or abs(ctr[0] - cx) < 0.3 * size:
            continue
        cands.append((ctr, size))
    best = None
    for c1, s1 in cands:
        if c1[0] <= cx:
            continue
        for c2, s2 in cands:
            if c2[0] >= cx:
                continue
            err = np.linalg.norm(_mirror(c2, cx) - c1)
            if err < 0.25 * s1 and abs(s1 - s2) < 0.25 * s1 and (best is None or err < best[0]):
                best = (err, c1, s1)
    if best is None:
        return None
    _, c, size = best
    out = {}
    for side, p in (("L", c), ("R", _mirror(c, cx))):
        out[f"eye.{side}"] = p
        out[f"eye_end.{side}"] = p + np.array([0.0, -0.6 * size, 0.0])
    return out


def _face_lite(b, cx, J):
    """Jaw and upper/lower eyelids from the head geometry and detected eyeballs."""
    out = {}
    if "head" in J and "head_top" in J:
        head_z = float(J["head"][2])
        top_z = float(J["head_top"][2])
        neck_y = float(J["head"][1])
        head_h = top_z - head_z
        if head_h > 1e-6:
            q = b.pts(cx - 0.25 * head_h, cx + 0.25 * head_h, head_z, head_z + 0.35 * head_h)
            if len(q) >= 3:
                chin_y = float(np.percentile(q[:, 1], 2))
            else:
                chin_y = neck_y - 0.42 * head_h
            chin_y = min(chin_y, neck_y - 0.22 * head_h)
            out["jaw"] = np.array([cx, neck_y - 0.12 * head_h, head_z + 0.24 * head_h])
            out["jaw_end"] = np.array([cx, chin_y, head_z + 0.08 * head_h])
    if "eye.L" in J and "eye.R" in J and "eye_end.L" in J:
        # _eyes sets eye_end at -0.6 * eyeball_diameter, so true eyeball radius is norm / 1.2.
        eye_r = float(np.linalg.norm(J["eye_end.L"] - J["eye.L"]) / 1.2)
        for s in ("L", "R"):
            ec = J[f"eye.{s}"]
            out[f"eyelid_upper.{s}"] = ec.copy()
            out[f"eyelid_upper_end.{s}"] = ec + np.array([0.0, -0.85 * eye_r, 0.35 * eye_r])
            out[f"eyelid_lower.{s}"] = ec.copy()
            out[f"eyelid_lower_end.{s}"] = ec + np.array([0.0, -0.85 * eye_r, -0.30 * eye_r])
    elif "head" in J and "head_top" in J:
        # Merged sculpted-eye fallback for single-mesh organic faces (e.g. goblin, bartender) that
        # have no separate loose eyeball islands: verify sufficient facial density and symmetric
        # nose-bridge / orbital-socket relief so helmets and featureless blockouts stay untouched.
        head_z = float(J["head"][2])
        top_z = float(J["head_top"][2])
        head_h = top_z - head_z
        if head_h > 1e-6:
            P = b.V
            face = P[(P[:, 2] >= head_z + 0.25 * head_h) & (P[:, 2] <= head_z + 0.80 * head_h)
                     & (np.abs(P[:, 0] - cx) <= 0.45 * head_h)]
            if len(face) >= 240:
                y_med = float(np.median(face[:, 1]))
                front = face[face[:, 1] < y_med]
                if len(front) >= 140:
                    bands = []
                    for fz in (0.36, 0.43, 0.50, 0.57):
                        z0 = head_z + fz * head_h
                        sl = front[np.abs(front[:, 2] - z0) < 0.055 * head_h]
                        mid = sl[np.abs(sl[:, 0] - cx) < 0.07 * head_h]
                        el = sl[(sl[:, 0] - cx >= 0.12 * head_h) & (sl[:, 0] - cx <= 0.30 * head_h)]
                        er = sl[(cx - sl[:, 0] >= 0.12 * head_h) & (cx - sl[:, 0] <= 0.30 * head_h)]
                        if len(mid) >= 3 and len(el) >= 3 and len(er) >= 3:
                            ym = float(np.percentile(mid[:, 1], 10))
                            yl = float(np.percentile(el[:, 1], 10))
                            yr = float(np.percentile(er[:, 1], 10))
                            ye = 0.5 * (yl + yr)
                            diff = (ye - ym) / head_h
                            sym = abs(yl - yr) / head_h
                            if 0.015 < diff < 0.16 and sym < 0.035:
                                # Pick symmetric orbital center along X where the socket sits back
                                xl = float(np.clip(np.median(el[:, 0] - cx), 0.15 * head_h, 0.23 * head_h))
                                xr = float(np.clip(np.median(cx - er[:, 0]), 0.15 * head_h, 0.23 * head_h))
                                bands.append((diff, z0, 0.5 * (xl + xr), ye))
                    if len(bands) >= 2:
                        # Prefer the upper orbital band (eyes sit above the nose tip, ~0.45-0.55 head_h)
                        _, z_eye, x_eye, y_front = max(bands, key=lambda t: t[0] * (0.85 if t[1] < head_z + 0.40 * head_h else 1.0))
                        eye_r = 0.072 * head_h
                        y_ctr = y_front + 0.85 * eye_r
                        for s, sgn in (("L", 1.0), ("R", -1.0)):
                            ec = np.array([cx + sgn * x_eye, y_ctr, z_eye])
                            out[f"eyelid_upper.{s}"] = ec.copy()
                            out[f"eyelid_upper_end.{s}"] = ec + np.array([0.0, -0.85 * eye_r, 0.35 * eye_r])
                            out[f"eyelid_lower.{s}"] = ec.copy()
                            out[f"eyelid_lower_end.{s}"] = ec + np.array([0.0, -0.85 * eye_r, -0.30 * eye_r])
    return out


# --- slices ----------------------------------------------------------------------------------


def _crotch_from_slices(b, cx):
    """Follow each leg's curve up from the shins; the crotch is where the two become one."""
    H = b.H
    z = b.zmin + 0.15 * H
    loops = b.loops_at(z, points="id")
    # A leg's curve lies on its own side of the middle; a cape or skirt hanging between the legs
    # straddles it.
    left = [lp for lp in loops if lp[0][0] - cx > 0.5 * lp[1] and abs(lp[0][0] - cx) < 0.2 * H]
    right = [lp for lp in loops if cx - lp[0][0] > 0.5 * lp[1] and abs(lp[0][0] - cx) < 0.2 * H]
    if not left or not right:
        return None
    legs = [min(left, key=lambda lp: lp[0][0] - cx), min(right, key=lambda lp: cx - lp[0][0])]
    # A skirt or gown of its own: a piece whose curve here goes all the way round both legs, wider
    # than them and clear of them (a gown starting at the chest counts; a robe that is the legs'
    # own piece does not). Where a leg's curve has a gap, both legs' nearest curve was the skirt,
    # and the crotch went to the gap.
    own = {b.piece(lp[2][0]) for lp in legs}
    span = max(lp[0][0] for lp in legs) - min(lp[0][0] for lp in legs)
    mid = 0.5 * (legs[0][0][:2] + legs[1][0][:2])

    def wraps(lp):  # its curve goes all the way round the legs (a cape only lies behind them)
        q = lp[2][1][:, :2] - mid
        sectors = np.floor((np.arctan2(q[:, 1], q[:, 0]) + np.pi) / (np.pi / 4)).astype(int) % 8
        return len(np.unique(sectors)) == 8
    def outside(lp):  # and lies clear of both legs' own curves there
        q = lp[2][1][:, :2]
        return all(np.linalg.norm(q - lg[0][:2], axis=1).min() > lg[1] for lg in legs)
    skirt = {b.piece(lp[2][0]) for lp in loops
             if abs(lp[0][0] - cx) < 0.5 * lp[1] and lp[1] > span and wraps(lp) and outside(lp)} - own
    if skirt:
        b.skirt = np.isin(b.point_pieces(), list(skirt))
    step = 0.5 * b.vs
    track = ([(z, legs[0])], [(z, legs[1])])
    b.leg_track = {"L": track[0], "R": track[1]}
    while z < b.zmin + 0.7 * H:
        if len(track[0]) % 3 == 1:
            b.leg_sections.append((legs, loops))
        z += step
        loops = b.loops_at(z, points="id")
        if skirt:
            loops = [lp for lp in loops if b.piece(lp[2][0]) not in skirt]
        if not loops:
            return None
        # Each leg's curve here is the nearest one, among those around its middle if any are: where
        # the legs join, a hand hanging by the thigh lay nearer than the pelvis's curve, the trace
        # went up the arm and the join was never found.
        def nearest(lp):
            c = lp[0][[0, 1]]
            box = [i for i, o in enumerate(loops)
                   if (o[2][1][:, :2].min(0) < c).all() and (o[2][1][:, :2].max(0) > c).all()]
            return min(box or range(len(loops)), key=lambda i: np.linalg.norm(loops[i][0][[0, 1]] - c))
        near = [nearest(lp) for lp in legs]
        # A leg modelled as its own piece (a skeleton's thigh bone) ends inside a pelvis piece: its
        # piece has no curve left at this height, and its curve hops into one that spans the middle
        # and holds the leg's whole curve. It has joined the body there; following the other leg on
        # up took a bone's inward-curving head for the thigh. (A mech's thigh block ending beside
        # its pelvis block is not inside it; skin merging under shorts still has its curve.)
        here = {b.piece(lp[2][0]) for lp in loops}
        hop = any(b.piece(lp[2][0]) not in here and abs(loops[k][0][0] - cx) < loops[k][1]
                  and np.linalg.norm(loops[k][0][[0, 1]] - lp[0][[0, 1]]) + lp[1] < loops[k][1]
                  for k, lp in zip(near, legs))
        # One leg's nearest curve reaching past the other leg's middle is the pelvis's too: the legs
        # were followed up on different layers (Rain's left on her skin, her right on her trousers),
        # each already the whole pelvis, and the join was found 0.02 of her height late.
        xs = [loops[k][2][1][:, 0] for k in near]
        wrap = (xs[0].min() < legs[1][0][0] and xs[1].max() > legs[0][0][0]
                and abs(legs[0][2][1][:, 0].min() - legs[1][2][1][:, 0].max()) < THIGH_GAP * H)
        if near[0] == near[1] or hop or wrap:
            # Both legs' nearest curve is the same one: they have joined. Keep where each thigh was.
            # On a body of separate parts the legs only run into a hip piece. (A tight layer over
            # the legs is a piece of its own, and the trace may hop between it and the skin.)
            b.thighs = {"L": legs[0][:2], "R": legs[1][:2]}
            for i, s in enumerate(("L", "R")):
                # A thigh widens up to the crotch. A leg whose curve has shrunk to under half its
                # widest just under there is skin ending inside a garment, its last sliver off to
                # one side (Phil's legs inside his shorts: taken as the thigh, his hips went out to
                # the hem, 0.14 of his height from the middle against 0.074). Its middle is the
                # widest curve's; the hip's height still comes from the last curve's size (from the
                # widest's, Phil's hips rose 0.033 of his height and his thighs lagged sitting), but
                # the band the hip's depth is searched in is the widest's: the sliver's would hold
                # no points on a thigh running into a ball joint.
                def width(lp):
                    return float(np.ptp(lp[2][1][:, 0]))
                widest = max((lp for zz, lp in track[i] if zz > z - 0.06 * H), key=width)
                if width(legs[i]) < 0.5 * width(widest):
                    b.thighs[s] = (widest[0], legs[i][1], widest[1])
            b.legs_join = bool({b.piece(loops[k][2][0]) for k in near}
                               & {b.piece(legs[0][2][0]), b.piece(legs[1][2][0])})
            return z
        legs = [loops[near[0]], loops[near[1]]]
        track[0].append((z, legs[0]))
        track[1].append((z, legs[1]))
        # The slice tells skin apart where it touches: these curves are each leg's own.
        b.leg_seeds["L"].append(legs[0][2][1])
        b.leg_seeds["R"].append(legs[1][2][1])
    return None


# --- legs --------------------------------------------------------------------------------------


def _floor_under(b, x, y, z):
    """Mask over b.piece_boxes(): the pieces with a surface crossing the vertical line through
    (x, y) below height z."""
    lo, _ = b.piece_boxes()
    A, tri, _, _ = b._sliceable
    labels = np.unique(b._piece)
    ids = np.searchsorted(labels, b._piece[tri[:, 0]])
    m = (A[:, :, 0].min(1) <= x) & (A[:, :, 0].max(1) >= x) & (A[:, :, 1].min(1) <= y) & (A[:, :, 1].max(1) >= y) \
        & (A[:, :, 2].min(1) < z)
    out = np.zeros(len(lo), bool)
    for t in np.flatnonzero(m):
        a, b_, c = A[t]
        # where the line meets the triangle's plane, if inside it (seen from above)
        d = (b_[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b_[1] - a[1])
        if abs(d) < 1e-20:
            continue
        u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d
        v = ((b_[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b_[1] - a[1])) / d
        if u >= 0 and v >= 0 and u + v <= 1 and a[2] + u * (b_[2] - a[2]) + v * (c[2] - a[2]) < z:
            out[ids[t]] = True
    return out


def _leg_piece_top(b, sign, cx, hip_x, crotch_z):
    """Top of a leg modelled as its own piece (a game mini's block leg pushed up into its pelvis),
    or None: the piece just under the crotch at the hip's side, wholly on that side of the middle,
    taller than wide, from at least halfway down to well above the crotch (not a thigh plate, nor a
    boot that stops near it), its top hidden inside a piece that spans the middle. Such a leg
    pivots no higher than where it enters that piece."""
    lo, hi = b.piece_boxes()
    pad = 0.005 * b.H
    z = crotch_z - 0.03 * b.H
    side = (lo[:, 0] - cx > -pad) if sign > 0 else (hi[:, 0] - cx < pad)
    ext = hi - lo
    ok = (side & (lo[:, 0] - pad < hip_x) & (hip_x < hi[:, 0] + pad) & (lo[:, 2] < z) & (z < hi[:, 2])
          & (ext[:, 2] > ext[:, 0]) & (hi[:, 2] < crotch_z + 0.15 * b.H) & (hi[:, 2] > crotch_z + 0.025 * b.H)
          & (lo[:, 2] < 0.5 * (b.zmin + crotch_z)))
    if not ok.any():
        return None
    k = int(np.flatnonzero(ok)[np.argmax(hi[ok, 2])])
    mid = (lo[:, 0] < cx) & (hi[:, 0] > cx) & (lo[:, 2] < hi[k, 2]) & (hi[:, 2] > hi[k, 2])
    # A pelvis: a piece with a floor between the legs under the leg's top. A dress or tunic open at
    # its hem has none, and the hip went to its hem.
    mid &= _floor_under(b, cx, 0.5 * (lo[k, 1] + hi[k, 1]), hi[k, 2])
    if not mid.any():
        return None
    # Where it enters the piece it is pushed into (that piece's bottom): pivoting at the leg block's
    # top folded a Kenney mini's trousers sitting (stretch 3.6x, 1.4x here).
    return min(float(lo[mid, 2].max()), float(hi[k, 2]))


def _own_legs(b, cx):
    """{side: piece} when both legs' curves, followed up to the crotch, end on pieces of their own,
    each wholly on its side of the middle (not the body, nor one leg on a garment and the other on
    the skin under it); else None."""
    out = {}
    pp = b.point_pieces()
    for side, sign in (("L", 1), ("R", -1)):
        track = b.leg_track.get(side)
        if not track:
            return None
        pc = b.piece(track[-1][1][2][0])
        x = b.P[pp == pc, 0]
        if not len(x) or (sign * (x - cx)).min() < -0.25 * b.vs:
            return None
        out[side] = pc
    return out


def _hip_above_join(b, side, crotch_z, join_z):
    """Hip height from where the legs' surfaces join, for thighs that touch below the crotch, or
    None. Inner thighs touching (or overlapping in the front view) close the silhouette's centre
    well under the real crotch, and a hip measured up from there sits mid-thigh. Where the two
    legs' own curves lie side by side all the way from the silhouette's closing up to their join,
    the hip is HIP_RISE of the thigh's own width above the join. Something else filling the gap between legs still apart (a
    mech's pelvis block, a cloth between the legs) is not thighs touching."""
    H = b.H
    tl, tr = b.leg_track.get("L"), b.leg_track.get("R")
    if not tl or not tr or len(tl) != len(tr) or not b.legs_join:  # a body of separate parts has no crotch
        return None
    if join_z - crotch_z < 0.02 * H:  # the silhouette shows the crotch
        return None
    gaps = [float(l[2][1][:, 0].min() - r[2][1][:, 0].max())
            for (z, l), (_, r) in zip(tl, tr) if crotch_z <= z <= join_z]
    if not gaps or max(gaps) > THIGH_GAP * H:
        return None
    # A flap hanging between the legs' middles (an apron over trousers) closes the silhouette
    # too: the crotch is hidden, not shut by thighs, and the hip stays where it was.
    for (z, l), (_, r) in zip(tl, tr):
        if crotch_z <= z <= join_z - 0.01 * H:
            lo, hi = sorted((float(r[0][0]), float(l[0][0])))
            pad = 0.25 * (hi - lo)
            if any(lo + pad < lp[0][0] < hi - pad and lp[1] > 0.02 * H for lp in b.loops_at(z)):
                return None
    track = b.leg_track[side]
    z_t = join_z - 0.03 * H
    lp = min(track, key=lambda e: abs(e[0] - z_t))[1]
    return join_z + HIP_RISE * float(np.ptp(lp[2][1][:, 0]))


def _trouser_hip(b, cx, crotch_z, neck_z):
    """A pair of wide hems can close the silhouette far below the seat."""
    if not b.thighs or not b.leg_track or b.skirt is not None:
        return None
    seat = b.leg_track["L"][-1][0]
    if seat < crotch_z + 2 * b.vs or seat >= neck_z:
        return None
    widths = []
    for legs, loops in b.leg_sections:
        # The tracked curve can be the skin inside the shorts. Measure the outside too.
        row = []
        for leg, sign in zip(legs, (1, -1)):
            around = [np.ptp(points[:, 0]) for centre, radius, (_, points) in loops
                      if 0.7 * radius < sign * (centre[0] - cx) < 3.5 * radius
                      and np.linalg.norm(centre[:2] - leg[0][:2]) < 0.75 * radius
                      and (sign * (points[:, 0] - cx)).min() > -radius * 0.5
                      and np.ptp(points[:, 0]) > 0.7 * np.ptp(points[:, 1])]
            row.append(max(around, default=0.0))
        widths.append(row)
    for i in range(3, len(widths) - 2):
        below = np.median(widths[i - 3:i], axis=0)
        above = np.median(widths[i:i + 3], axis=0)
        width = float(above.mean())
        if min(below) > 3 * b.vs and np.all(above > 1.4 * below) and seat + 1.5 * width < neck_z:
            # A dropped crotch can join below the body. Find the seat's full depth above it.
            zs = seat + np.linspace(0.5, 1.25, 7) * width
            depth = []
            for z in zs:
                central = [np.ptp(p[:, 1]) for centre, radius, (_, p) in b.loops_at(z, points="id")
                           if abs(centre[0] - cx) < 0.4 * radius and np.ptp(p[:, 0]) > 1.5 * width]
                depth.append(max(central, default=0.0))
            if 0 < depth[0] < 0.92 * max(depth):
                return float(zs[np.argmax(depth)])
            return float(zs[0])
    return None


def _leg(b, side, sign, cx, c, crotch_k, legs_apart, join_z=None, trouser_hip=None):
    H, vs = b.H, b.vs
    crotch_z = b.z(crotch_k)
    k_t = max(crotch_k - max(2, int(0.03 * H / vs)), 1)
    # The thigh's silhouette run just under the crotch.
    runs = [r for r in _runs(b.F[:, k_t]) if (r[0] > c if sign > 0 else r[1] < c)]
    if runs and legs_apart:
        s, e = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - c))
        # An arm posed down onto the hip (a block-armed mini's) runs into the thigh's silhouette
        # just under the crotch: lower down, where the two part, the thigh's run is its own, its
        # outer edge steps in by over half its width, and the arm goes on down as a run of its own
        # beside it, under what was the joined run, its hand at the joined run's outer end. (Not a
        # skeleton mini's pelvis shell over thin thigh bones: its hip sank 3% of the height.)
        for k in range(k_t - 1, max(k_t - int(0.1 * H / vs), 0), -1):
            lower = [r for r in _runs(b.F[:, k]) if (r[0] > c if sign > 0 else r[1] < c)]
            if not lower:
                break
            s2, e2 = min(lower, key=lambda r: abs(0.5 * (r[0] + r[1]) - c))
            if ((e - e2) if sign > 0 else (s2 - s)) > 0.5 * (e2 - s2 + 1):
                arm = [r for r in lower if (e2 < r[0] <= e if sign > 0 else s <= r[1] < s2)]
                tip = getattr(b, "hand_tips", {}).get(side)
                on_hip = tip is not None and abs(tip[0] - b.x(e if sign > 0 else s)) < 0.05 * H                     and abs(tip[1] - b.z(k_t)) < 0.1 * H  # that arm's hand is right there, on the hip
                if on_hip and any(r[1] - r[0] + 1 >= 0.5 * (e2 - s2 + 1) for r in arm):
                    s, e = s2, e2
                break
        thigh_w = (e - s + 1) * vs
        hip_x = b.x(0.5 * (s + e))
        hip_z = crotch_z + 0.45 * thigh_w
        depth_w = thigh_w
    elif b.thighs:  # legs pressed together: the thigh's own slice
        centre, radius, *widest = b.thighs[side]
        thigh_w = 2.0 * radius * 0.85
        hip_x = float(centre[0])
        hip_z = crotch_z + 0.45 * thigh_w
        # A leg narrowing inside a garment searches its hip's depth across its widest curve (the
        # sliver's band would hold no points on a thigh running into a ball joint); the knee keeps
        # the thigh's own width.
        depth_w = 2.0 * widest[0] * 0.85 if widest else thigh_w
    else:
        thigh_w = 0.1 * H
        hip_x = cx + sign * 0.09 * H
        hip_z = crotch_z + 0.45 * thigh_w
        depth_w = thigh_w
    if join_z is not None:
        # The hip is never far under where the legs' surfaces join, wherever the silhouette closes.
        hip_z = max(hip_z, join_z - JOIN_DROP * H)
    trunk_z = hip_z
    if join_z is not None:
        above = _hip_above_join(b, side, crotch_z, join_z)
        if above is not None:
            hip_z = max(hip_z, above)
    if trouser_hip is not None:
        hip_z = trunk_z = max(hip_z, trouser_hip)
    else:
        top = _leg_piece_top(b, sign, cx, hip_x, crotch_z)
        if top is not None:
            hip_z = min(hip_z, top)
    # The seat and boot follow the visible leg, even when the hip turns higher inside the torso.
    trunk_z = min(trunk_z, hip_z)
    leg_len = trunk_z - b.zmin

    def leg_points(z0, z1, xc=None, half=None):
        if sign > 0:
            x0, x1 = cx + 0.25 * vs, np.inf
        else:
            x0, x1 = -np.inf, cx - 0.25 * vs
        if xc is not None:
            x0, x1 = max(x0, xc - half), min(x1, xc + half)
        return b.pts(x0, x1, z0, z1, no_skirt=True)

    def centre(z, xc, half):
        q = leg_points(z - vs, z + vs, xc, half)
        if len(q) < 3:
            return None
        return np.array([0.5 * (q[:, 0].min() + q[:, 0].max()), 0.5 * (q[:, 1].min() + q[:, 1].max()), z])

    hip = centre(hip_z, hip_x, 0.6 * depth_w)
    hip_y = hip[1] if hip is not None else 0.0
    # Front to back, the hip sits in the piece that is deepest there, the body: an open jacket's
    # front hanging before the hips, or a cape behind them, is a thin shell (a jacket pulled
    # q_shaun's right hip forward 0.03 of his height, and his thighs lagged sitting).
    P = b.P
    m = ((np.abs(P[:, 0] - hip_x) <= 0.6 * depth_w) & (sign * (P[:, 0] - cx) > 0.25 * vs)
         & (np.abs(P[:, 2] - hip_z) <= vs))
    if b.skirt is not None:
        m &= ~b.skirt
    if m.sum() >= 3:
        pp = b.point_pieces()[m]
        q = P[m]
        depth = {p: np.ptp(q[pp == p, 1]) for p in np.unique(pp)}
        # A leg that is its own piece and reaches up to the hip (a mini's block leg pushed into its
        # trunk) keeps the hip on its own line: the trunk around it is deeper but not the leg.
        track = b.leg_track.get(side)
        leg = b.piece(track[-1][1][2][0]) if track else None
        q = q[pp == (leg if leg in depth and (pp == leg).sum() >= 3 else max(depth, key=depth.get))]
        hip_y = 0.5 * float(q[:, 1].min() + q[:, 1].max())
        legs = _own_legs(b, cx)
        if legs and not (pp == legs[side]).any():
            # Both legs are pieces of their own that stop just under the hip, inside a shell of
            # the trunk wrapped round their tops (a skeleton mini's leg piece of foot, shin and
            # lower thigh): the hip is on the leg's line, its top's middle. The deeper trunk there
            # put a held-out skeleton's hip 2% of its height forward of its legs, and their skin
            # above the knee rode the shin, lagging the thigh 0.098 of its height sitting.
            lp = P[b.point_pieces() == legs[side]]
            top = float(lp[:, 2].max())
            if hip_z - 0.05 * H <= top:
                band = lp[(lp[:, 2] > top - 0.02 * H) & (np.abs(lp[:, 0] - hip_x) <= 0.6 * depth_w)]
                if len(band) >= 3:
                    hip_y = 0.5 * float(band[:, 1].min() + band[:, 1].max())
    if b.thighs and b.legs_join and abs(b.thighs["L"][0][1] - b.thighs["R"][0][1]) <= 0.005 * H:
        # The thigh's own slice: hands resting on the thighs would pull the box centre forward. Not
        # when the two thighs' slices disagree front to back, whatever the arms do: the legs were
        # followed up on different layers (q_shaun's right one on the skin under his shorts, 0.012
        # of his height further forward than the left on the shorts).
        hip_y = float(b.thighs[side][0][1])
    hip = np.array([hip_x, hip_y, hip_z])

    # Foot: depth (front to back) of each slice near the floor shrinks to shin depth above the ankle.
    shin_lo, shin_hi = b.zmin + 0.25 * leg_len, b.zmin + 0.4 * leg_len
    depths, mids = [], []
    for z in np.arange(shin_lo, shin_hi, vs):
        q = leg_points(z - 0.5 * vs, z + 0.5 * vs)
        if len(q) > 3:
            depths.append(q[:, 1].max() - q[:, 1].min())
            mids.append(0.5 * (q[:, 1].max() + q[:, 1].min()))
    shin_d = float(np.median(depths)) if depths else 0.06 * H
    ankle_z = None
    for z in np.arange(b.zmin + 0.015 * H, b.zmin + 0.3 * leg_len, 0.5 * vs):
        q = leg_points(z - 0.5 * vs, z + 0.5 * vs)
        if len(q) > 3 and (q[:, 1].max() - q[:, 1].min()) < 1.35 * shin_d:
            ankle_z = z
            break
    if ankle_z is None:
        ankle_z = b.zmin + 0.09 * leg_len
    ankle_z = float(np.clip(ankle_z, b.zmin + 0.025 * H, b.zmin + 0.3 * leg_len))
    ankle = centre(ankle_z, None, None)
    # A flared boot can be as deep as its sole. Follow the instep back to the shin.
    if ankle is not None and mids:
        shin_y = float(np.median(mids))
        low = leg_points(b.zmin, b.zmin + 0.02 * H)
        if len(low) >= 3:
            offset = abs(shin_y - 0.5 * (low[:, 1].min() + low[:, 1].max()))
            depth = max(vs, np.ptp(low[:, 1]))
            if 0.55 < shin_d / depth < 1.12 and offset > 3 * vs and abs(ankle[1] - shin_y) > 0.6 * offset:
                for z in np.arange(ankle_z + vs, b.zmin + 0.27 * leg_len, vs):
                    q = leg_points(z - 0.5 * vs, z + 0.5 * vs)
                    if len(q) < 3 or not 0.55 < np.ptp(q[:, 1]) / depth < 1.15:
                        break
                    p = centre(z, None, None)
                    if p is not None and abs(p[1] - shin_y) < 0.15 * offset:
                        ankle_z, ankle = z, p
                        break
    sole = leg_points(b.zmin - vs, b.zmin + 0.45 * (ankle_z - b.zmin))
    if ankle is None or len(sole) < 4:
        raise DetectError("Could not find the feet.")
    t = sole[np.argmin(sole[:, 1])]
    h = sole[np.argmax(sole[:, 1])]
    toe = np.array([t[0], t[1], b.zmin + 0.25 * (ankle_z - b.zmin)])
    heel = np.array([ankle[0], h[1], b.zmin])
    ball = heel + 0.72 * (toe - heel)
    ball[2] = b.zmin + 0.3 * (ankle_z - b.zmin)

    # Knee where the leg narrows above the calf; a leg that shows none (a block or an armoured
    # leg, a leg of pieces) has it halfway down. Halfway alone followed a hip raised above pressed
    # thighs and put the bend into the calf.
    knee_z = _knee_from_shape(leg_points, hip, ankle, H, DEBUG if "knee" in DEBUG else None)
    if knee_z is not None:
        # A leg of parts (a blockout's thigh and shin pieces meeting at a knee ball, an armoured
        # leg) narrows at the parts' seam: its knee stays halfway, as its parts' skin expects
        # (moved onto a blockout's knee ball, its thighs' tops crumpled raised to the side).
        # Only the leg's own parts count, a piece above ending there and one below starting there,
        # each one leg's width across: not a shell around it (shorts or a skirt round both legs, a
        # cape), nor a knee pad or a boot's top with the leg going on through it.
        P, pp = b.P, b.point_pieces()
        xm = 0.5 * (hip[0] + ankle[0])
        m = (np.abs(P[:, 2] - knee_z) < 0.01 * H) & (np.abs(P[:, 0] - xm) < 0.08 * H) & (sign * (P[:, 0] - cx) > 0)
        above = below = False
        for pc in np.unique(pp[m]):
            q = P[pp == pc]
            if np.ptp(q[:, 0]) > 2.0 * thigh_w or (sign * (q[:, 0] - cx) <= 0).any():
                continue
            lo, hi = float(q[:, 2].min()), float(q[:, 2].max())
            above |= abs(lo - knee_z) < 0.04 * H and hi > knee_z + 0.08 * H
            below |= abs(hi - knee_z) < 0.04 * H and lo < knee_z - 0.08 * H
        if above and below:
            knee_z = None
    if knee_z is None:
        knee_z = ankle_z + 0.5 * (hip_z - ankle_z)
    xm = 0.5 * (hip[0] + ankle[0])
    knee = centre(knee_z, xm, 0.6 * thigh_w)
    if knee is None:
        knee = 0.5 * (hip + ankle)
    knee = _bend(hip, knee, ankle, np.array([0.0, -1.0, 0.0]), 0.015)
    # The shin's centre, front to back, for the facing test: a shoe is long at ankle height.
    shin_y = float(np.median(mids)) if mids else float(ankle[1])
    return {"hip": hip, "knee": knee, "ankle": ankle, "ball": ball, "toe": toe, "heel": heel, "_shin_y": shin_y,
            "_foot_long": bool(h[1] - t[1] > 0.8 * shin_d), "_trunk_z": trunk_z}


def _gap_run(v, at, gap):
    """Mask of the values in v that form one run with no gap over `gap`, the run nearest `at`."""
    o = np.sort(v)
    cuts = np.flatnonzero(np.diff(o) > gap)
    lo = np.concatenate([[o[0]], o[cuts + 1]])
    hi = np.concatenate([o[cuts], [o[-1]]])
    i = int(np.argmin(np.maximum(lo - at, 0) + np.maximum(at - hi, 0)))
    return (v >= lo[i]) & (v <= hi[i])


KNEE_DIP = 0.93  # how much narrower than the calf's widest a leg must get to show its knee


def _knee_from_shape(leg_points, hip, ankle, H, dbg=None):
    """Knee height where the leg bends, from its own shape, or None: the narrowest the leg gets
    above the calf's widest, below the thigh (or a garment's hem: a sudden widening ends the
    search). None when the leg shows no calf narrowing into a knee (a straight block leg)."""
    L = hip[2] - ankle[2]
    step = 0.005 * H
    zs = np.arange(ankle[2] + 0.25 * L, ankle[2] + 0.75 * L, step)
    g = []
    # The leg's side once, then each slice of it (filtering every point per slice took a dense
    # body 0.8 s a leg).
    A = leg_points(zs[0] - step, zs[-1] + step)
    order = np.argsort(A[:, 2])
    A, az = A[order], A[order, 2]
    for z in zs:
        t = (z - ankle[2]) / L
        xm = ankle[0] + t * (hip[0] - ankle[0])
        q = A[np.searchsorted(az, z - step):np.searchsorted(az, z + step, side="right")]
        q = q[np.abs(q[:, 0] - xm) <= 0.08 * H]
        if len(q) < 6:
            g.append(np.nan)
            continue
        q = q[_gap_run(q[:, 0], xm, 0.01 * H)]
        q = q[_gap_run(q[:, 1], float(np.median(q[:, 1])), 0.01 * H)]
        g.append(float(np.ptp(q[:, 0])) if len(q) >= 6 else np.nan)
    g = np.array(g)
    if dbg is not None:
        dbg.setdefault("knee", []).append(((zs - ankle[2]) / L, g))
    if np.isnan(g).mean() > 0.2:
        return None
    g = np.where(np.isnan(g), np.nanmedian(g), g)
    g = _smooth(g, 3)
    t = (zs - ankle[2]) / L
    # The calf bulges out of the shin in the leg's lower half; a knee guard's or a boot top's
    # bulge higher up, or a block leg as wide at the shin, is no calf.
    lower = t <= 0.5
    i_calf = int(np.argmax(np.where(lower, g, -np.inf)))
    if g[i_calf] < 1.1 * g[0]:
        return None
    end = len(g)
    for i in range(i_calf + 1, len(g)):
        if g[i] > 1.3 * g[i - 1]:  # a hem: the knee is under it
            end = i
            break
    if end - i_calf < 2:
        return None
    i_k = i_calf + int(np.argmin(g[i_calf:end]))
    if g[i_k] > KNEE_DIP * g[i_calf] or t[i_k] < 0.4:
        return None
    # A leg of pieces (a rod shin into a knee ball, a gap between parts) jumps in girth below the
    # knee: the narrowest there is a gap, not where the leg bends.
    r = g[1:i_k + 1] / np.maximum(g[:i_k], 1e-12)
    if (r > 1.3).any() or (r < 1 / 1.3).any():
        return None
    # The thigh widens again above it (or a hem covers it).
    up = g[i_k:min(end, i_k + int(0.15 * L / step)) + 1]
    if end == len(g) and up.max() < (2 - KNEE_DIP) * g[i_k]:
        return None
    # The middle of the narrow band, not its narrowest slice: a realistic leg is narrowest in
    # front just under the kneecap, with the joint above it.
    narrow = g <= g[i_k] + 0.25 * (g[i_calf] - g[i_k])
    lo = hi = i_k
    while lo - 1 > i_calf and narrow[lo - 1]:
        lo -= 1
    while hi + 1 < end and narrow[hi + 1]:
        hi += 1
    return float(0.5 * (zs[lo] + zs[hi]))


# How far up from the armpit to the shoulder's top a hanging arm's shoulder sits: 0.45 put every
# base mesh's 0.015 to 0.04 of the height high (the realistic, stylized and blockout bodies with their
# arms down, true joints kept); 0.2 brings each within 0.03.
HANG_SHOULDER = 0.2
FOREARM = 0.8  # least forearm and hand, against the upper arm, beyond a hanging arm's elbow bend
PIECE_IN = 0.05  # how far (share of height) an arm piece's inner end may pull the shoulder in
BLOCK_ARM = 0.11  # how thick (share of height) an arm piece's box is for a game mini's block arm


# --- arms --------------------------------------------------------------------------------------


def _inside(b, p):
    """Surface in every one of the six axis directions from p, within a sample spacing or two of
    the ray: p is inside a closed body (not under a skirt open at its hem, not in the air)."""
    d = b.P - p
    r = 2.0 * b.vs
    for ax in range(3):
        off = np.linalg.norm(np.delete(d, ax, axis=1), axis=1) < r
        if not (off & (d[:, ax] > 0)).any() or not (off & (d[:, ax] < 0)).any():
            return False
    return True


def _arm_continuity(b, arms, retrace=False):
    """How well arm chains follow arms, 0 to 1 (averaged over the sides): the share of points along
    shoulder-elbow-wrist inside the body and no thicker around than three times the wrist's radius
    (not in the air, not run onto a bigger piece: a gown's side, the trunk). A retrace searched in
    a narrower band may stop short of the real hand: when the body goes on past its tip, along its
    forearm, it loses half (a long arm hanging past the crotch cut at the crotch)."""
    scores = []
    for sj in arms.values():
        S, E, W = (np.asarray(sj[k], float) for k in ("shoulder", "elbow", "wrist"))
        pts = [S + t * (E - S) for t in np.linspace(0, 1, 10)] + [E + t * (W - E) for t in np.linspace(0.1, 1, 9)]
        dist = np.array([np.sqrt(np.min(np.einsum("ij,ij->i", b.P - p, b.P - p))) for p in pts])
        thick = 3.0 * float(np.median(dist[-4:])) + 0.01 * b.H
        sc = float(np.mean([d <= thick and _inside(b, p) for p, d in zip(pts, dist)]))
        if retrace:
            T = np.asarray(sj["hand_end"], float)
            dr = _unit(T - W)
            if any(_inside(b, T + dr * f * b.H) for f in (0.04, 0.08)):
                sc -= 0.5
        scores.append(sc)
    return float(np.mean(scores))


def _enclosed(b, p):
    """Whether point p lies inside or on the body: within 0.02 of the height of its surface, or with
    surface in every one of the six axis directions from it (within a sample spacing or two of the
    ray). A point under a skirt open at its hem, or out in the air beside the body, sees open space
    some way; a wrist found just off a hanging hand's skin is on it."""
    P = b.P
    d = P - p
    if np.min(np.einsum("ij,ij->i", d, d)) < (0.02 * b.H) ** 2:
        return True
    r = 2.0 * b.vs
    for ax in range(3):
        off = np.linalg.norm(np.delete(d, ax, axis=1), axis=1) < r
        if not (off & (d[:, ax] > 0)).any() or not (off & (d[:, ax] < 0)).any():
            return False
    return True


def _walk(b, sign, c, tip2):
    """Walk in from the hand along the arm, a silhouette column at a time, following the arm's own
    run: [(column, bottom row, top row)] from the hand inward, and the arm's thickness in rows (the
    median run over 15% to 50% of the way in)."""
    F = b.F
    i_tip = b.col(tip2[0])
    prev = (b.row(tip2[1]),) * 2
    walk = []
    for i in range(i_tip, c, -sign):
        runs = _runs(F[i])
        if not runs:
            continue
        over = [r for r in runs if r[0] <= prev[1] and r[1] >= prev[0]]
        mid = 0.5 * (prev[0] + prev[1])
        r = (max(over, key=lambda q: min(q[1], prev[1]) - max(q[0], prev[0])) if over
             else min(runs, key=lambda q: abs(0.5 * (q[0] + q[1]) - mid)))
        walk.append((i, r[0], r[1]))
        prev = r
    n = len(walk)
    if n < 8:
        return walk, 0.0
    return walk, float(np.median([t - bt + 1 for _, bt, t in walk[int(0.15 * n):max(int(0.5 * n), int(0.15 * n) + 1)]]))


HEAD_WALK = 0.31  # walks in from both tips thicker than this (share of height) ran onto a head, not arms
# (a horned chibi's read 0.33 and 0.34; a blocky soldier's broad arms 0.29 and 0.48)
LEVEL = 15  # degrees from horizontal within which an arm walked in from its hand is held out level


def _level(walk):
    """Whether the outer half of an arm's walk (`_walk`) runs within LEVEL of horizontal (T poses
    walk under 10 degrees, A poses over 23)."""
    w = walk[:max(len(walk) // 2, 2)]
    if len(w) < 3:
        return False
    x = np.array([i for i, _, _ in w], float)
    y = np.array([0.5 * (p + q) for _, p, q in w])
    return abs(float(np.polyfit(x, y, 1)[0])) < np.tan(np.radians(LEVEL))


def _shoulder_line(b, walk, thick):
    """The row where the arm's upper outline, walked in from the hand, jumps up onto the head (a
    neck or a mech's cockpit), or None when it rises smoothly into the neck."""
    for k in range(1, len(walk)):
        if walk[k][2] - walk[k - 1][2] > max(2.0 * thick, 0.06 * b.H / b.vs):
            return walk[k - 1][2]
    return None


def _armpit(b, sign, c, tip2):
    """The armpit: walking in from the hand along the arm (`_walk`), the corner where the skin under
    the arm drops away down the torso's flank.

    Returns (column, row of the arm's underside there), or None. Unlike scanning rows down from the
    shoulder, this holds when the arm's underside is not flat (a sleeve hanging lower by the body, a
    fist lower than the forearm)."""
    vs = b.vs
    walk, thick = _walk(b, sign, c, tip2)
    n = len(walk)
    if n < 8:
        return None
    # The walk's runs are columns: an arm sloping down (an A pose) reads thicker by 1/cos of its
    # slope, and its armpit's drop fell short of 1.5 such thicknesses (a 35-degree arm's by 10%).
    w = walk[:max(n // 2, 3)]
    slope = np.polyfit([i for i, _, _ in w], [0.5 * (p + q) for _, p, q in w], 1)[0]
    thick *= math.cos(math.atan(abs(float(slope))))
    drop = max(1.5 * thick, 0.04 * b.H / vs)
    look = int(drop) + 2  # a flank at 45 degrees still drops this far within this many columns
    B = np.array([bt for _, bt, _ in walk])
    for k in range(max(int(0.1 * n), 1), n):
        if B[k] < B[max(k - look, 0):k].max() - drop:  # well under the arm: the torso's flank
            # Back up the flank to where it meets the arm's underside: the flank falls two rows a
            # column or more, the arm's underside less.
            i = k - 1
            while i > 0 and B[i - 1] - B[i] >= 2:
                i -= 1
            return walk[i][0], int(B[i])
    return None


def _arm_piece_end(b, sign, cx, S, t_up):
    """(x, z, how far the shoulder may move) of the pivot of an upper arm modelled as its own piece
    (a game mini's block arm pushed into the side of its torso), or None. Seen from the front such
    an arm's root hides behind whatever overlaps it (a block head above, a pelvis block below), but
    the piece's inner end shows where its shoulder is. S: the shoulder (x, z) found from the
    silhouette, which must lie in the piece; t_up: the arm's half thickness. Only pieces wholly on
    this side of the body, no taller than the arm and longer along it than across (not a
    blockout's shoulder ball, around the joint, nor a block hanging down), whose inner end is
    hidden inside the torso."""
    lo, hi = b.piece_boxes()
    pad = 0.005 * b.H
    holds = ((lo[:, 0] - pad < S[0]) & (S[0] < hi[:, 0] + pad) & (lo[:, 2] - pad < S[1]) & (S[1] < hi[:, 2] + pad))
    inner = lo[:, 0] if sign > 0 else -hi[:, 0]  # how far in each piece reaches, toward the middle
    ext = hi - lo
    ok = (holds & (inner - sign * cx > 0.02 * b.H) & (ext[:, 2] < 3.0 * t_up)
          & (ext[:, 0] > 1.1 * np.maximum(ext[:, 1], ext[:, 2])))
    if not ok.any():
        return None
    k = int(np.flatnonzero(ok)[np.argmin(inner[ok])])
    x = lo[k, 0] if sign > 0 else hi[k, 0]
    # Its inner end hidden inside the torso: body in front of it and behind it there (a strap or a
    # prop behind the shoulder, seen only from the front, is not the arm).
    q = b.pts(x - 2 * pad, x + 2 * pad, lo[k, 2], hi[k, 2])
    if len(q) == 0 or q[:, 1].min() > lo[k, 1] - pad or q[:, 1].max() < hi[k, 1] + pad:
        return None
    z = 0.5 * (lo[k, 2] + hi[k, 2])
    Vh = b._sliceable[3]
    pv = Vh[b._piece == np.unique(b._piece)[k]]  # the boxes' rows follow the sorted piece labels
    _, sv, vt = np.linalg.svd(pv - pv.mean(0), full_matrices=False)
    ax = vt[0] if abs(vt[0][0]) > 1e-9 else np.array([1.0, 0.0, 0.0])
    slope = float(ax[2] / ax[0])
    # Only a block clearly longer one way than any other has an axis to read (a near cube's longest
    # direction is any of them), and only one within 60 degrees of level is an arm turned down.
    axial = sv[0] > 1.5 * sv[1] and abs(slope) < math.tan(math.radians(60))

    def z_at(px):
        """Height of the piece's own axis at px: a block turned down (an A pose) pivots at its upper
        end, not at its box's middle height; a level one (under 5 degrees) at the middle."""
        if not axial or abs(slope) < math.tan(math.radians(5)):
            return z
        return float(pv[:, 2].mean() + slope * (px - pv[:, 0].mean()))
    # A block arm (its box BLOCK_ARM of the height thick or more: KayKit's are 0.12, Kenney's 0.14)
    # pushed over halfway in from the torso's side (the side of the pieces that span the middle, at
    # the arm's height) toward the middle, as a KayKit or Kenney mini's arm is, pivots halfway along
    # its hidden part, moving the shoulder at most the torso's half width. A thin piece reaching
    # that deep (a skeleton's arm bone 0.07 thick, a modular arm mesh running into the chest, 0.105
    # with its hand) says nothing about the shoulder.
    zlo, zhi = lo[k, 2] + 0.2 * ext[k, 2], hi[k, 2] - 0.2 * ext[k, 2]
    mid = (lo[:, 0] < cx) & (hi[:, 0] > cx) & (lo[:, 2] < zlo) & (hi[:, 2] > zhi)
    if mid.any():
        edge_x = hi[mid, 0].max() if sign > 0 else lo[mid, 0].min()
        if (x - cx) * sign < 0.5 * (edge_x - cx) * sign:
            if min(ext[k, 1], ext[k, 2]) < BLOCK_ARM * b.H:
                return None
            return x + 0.5 * (edge_x - x), z_at(x + 0.5 * (edge_x - x)), (edge_x - cx) * sign / b.H
    # An end just under the torso's skin, at least 0.1 of the height from the middle, is the pivot,
    # at most PIECE_IN in: deeper inside the outline folded the shoulder raising it.
    if inner[k] - sign * cx < 0.1 * b.H:
        return None
    return x, z_at(x), PIECE_IN


FORE_HAND = 1.3  # a forearm piece this many times the upper arm's length or more holds the hand too


def _arm_chain(b, sign, cx, S, T, t_up):
    """(shoulder, elbow) of an arm built from rigid pieces end to end (a skeleton mini's bones: an
    upper arm piece, a forearm piece starting where it ends, a hand), or None. Such an arm bends
    only where its pieces meet: the elbow goes there, and the shoulder at the centre of the upper
    piece's inner end, half its thickness in (a skeleton's humerus pushed into its ribcage pivots
    0.03 of the height in from its end; the silhouette put the shoulder at the ribcage's side,
    0.06 out, and the elbow 0.05 out, inside the forearm piece, which bent in its middle).
    S: the shoulder found so far, which must lie in the upper piece; T: the hand's tip; t_up: the
    arm's half thickness. Only thin pieces (not a block arm), wholly on this side, each lying along
    the arm's line and starting where the one before it ends (a prop beside the hand, a tray, a
    banner, does not). The forearm piece is about as long as the upper one with a hand piece after
    it, or clearly longer, the hand and forearm in one: a one-piece arm with a hand of its own is
    two pieces too, but the outer one is short, and their meeting is the wrist, not the elbow. The
    wrist is None when the hand is no piece of its own. The caller uses it only when both arms have
    one (armour over one upper arm is not an arm of rigid pieces)."""
    if 2.0 * t_up >= BLOCK_ARM * b.H:
        return None
    b.piece(0)
    Vh, lab = b._sliceable[3], b._piece
    a = _unit(T - S)
    rel = Vh - S
    along = rel @ a
    perp = np.linalg.norm(rel - np.outer(along, a), axis=1)
    L = float((T - S) @ a)
    reach = 1.5 * t_up
    near = (perp < 2.5 * reach / 1.5) & (along > -L) & (along < 1.05 * L)
    ids = np.unique(lab[near])
    span = {}
    e1 = _unit(np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0]))
    e2 = np.cross(a, e1)
    for p in ids:
        m = lab == p
        if ((Vh[m, 0] - cx) * sign < 0.02 * b.H).any():
            continue
        if not (perp[m] < reach).all():
            # Further out only a pad of armour wrapping the arm (its points round the arm's line, in six of
            # eight directions, out to 2.5 arm thicknesses); a strap or a bow limb lies to one side.
            q2 = rel[m] - np.outer(along[m], a)
            ang = np.arctan2(q2 @ e2, q2 @ e1)
            wraps = len(np.unique(np.floor((ang + np.pi) / (np.pi / 4)).astype(int) % 8)) >= 6
            if not (wraps and (perp[m] < 2.5 * t_up).all()):
                continue
        q = rel[m] - np.outer(along[m], a)
        e = np.ptp(q, axis=0)
        # Along the arm's line: its longest spread runs within 25 degrees of it.
        _, _, vt = np.linalg.svd(Vh[m] - Vh[m].mean(0), full_matrices=False)
        if abs(float(vt[0] @ a)) < np.cos(np.radians(25)):
            continue
        span[int(p)] = (float(along[m].min()), float(along[m].max()), float(np.sort(e)[1]))  # thickness: the box's lesser side square to the arm
    up = [p for p, (lo, hi, th) in span.items() if lo <= 0.0 <= hi and th < BLOCK_ARM * b.H and hi - lo > 1.5 * th]
    if not up:
        # Or a block on a thin bone: a skeleton mini's upper arm is its shoulder pad, as thick as it is
        # long, with the thin forearm bone coming out of its end (the silhouette took the pad for
        # trunk and put the shoulder at its outer end). Only with a forearm piece under 0.6 of its
        # thickness starting there.
        up = [p for p, (lo, hi, th) in span.items() if lo <= 0.02 * b.H and hi >= -0.02 * b.H and hi - lo > 0.8 * th
              and any(q != p and abs(l2 - hi) < 0.03 * b.H and t2 < 0.6 * th and h2 - l2 > 2.0 * t2
                      for q, (l2, h2, t2) in span.items())]
    if len(up) > 1:
        # A pad or sleeve of armour around the upper arm's bone lies along it too: the bone is the
        # thinnest, and the others wrap it (span all of it).
        bone = min(up, key=lambda p: span[p][2])
        if all(span[p][0] <= span[bone][0] + span[p][2] and span[p][1] >= span[bone][1] - span[p][2]
               for p in up if p != bone):
            up = [bone]
    if len(up) > 1:
        # The shoulder so far sits where two pieces meet end to end: the upper arm is the one
        # reaching further in, and the other starts where it ends. (A skeleton mini's big hood hid
        # its shoulder from the front, and the silhouette's armpit fell at the elbow.)
        inner = min(up, key=lambda p: span[p][0])
        if all(p == inner or (abs(span[p][0] - span[inner][1]) < span[inner][2] and span[p][1] > span[inner][1])
               for p in up):
            up = [inner]
    if len(up) != 1:
        return None
    lo, hi, th = span[up[0]]
    if not 0.25 < (hi - lo) / max(L - lo, 1e-12) < 0.65:  # an upper arm alone, not the whole arm
        return None

    def end_centre(p, s):  # middle of piece p's cross-section near s along the arm
        q = Vh[(lab == p) & (np.abs(along - s) < 0.5 * th)]
        return q.mean(0) if len(q) else None

    def joins(p, q, s):  # piece q starts on piece p's line where p ends, about s along the arm
        e0, e1 = end_centre(p, s), end_centre(q, s)
        return e0 is not None and e1 is not None and np.linalg.norm(e1 - e0) < 1.5 * th
    fore = [p for p, (l2, h2, _) in span.items()
            if p != up[0] and lo + 0.5 * (hi - lo) < l2 < hi + 0.01 * b.H and h2 > hi + 0.3 * (hi - lo)
            and 0.6 < (h2 - l2) / (hi - lo) < 2.6 and joins(up[0], p, 0.5 * (hi + l2))]
    if not fore:
        return None
    f = min(fore, key=lambda p: span[p][0])
    l2, h2, _ = span[f]
    # A hand piece starting where the forearm piece ends: the wrist bends there.
    hand = [p for p, (l3, h3, _) in span.items()
            if p not in (up[0], f) and l2 + 0.5 * (h2 - l2) < l3 < h2 + 0.01 * b.H and h3 > h2 + 0.3 * (h2 - l2)
            and joins(f, p, 0.5 * (h2 + l3))]
    if (h2 - l2) / (hi - lo) > (FORE_HAND if hand else 2.6) or (not hand and (h2 - l2) / (hi - lo) < FORE_HAND):
        return None  # a forearm alone with a hand after it, or a forearm and hand in one
    l3 = min((span[p][0] for p in hand), default=None)
    m = np.isin(lab, up + [f] + hand)

    def centre(s):  # middle of the arm's cross-section s along it
        q = Vh[m & (np.abs(along - s) < 0.25 * th)]
        return 0.5 * (q.min(0) + q.max(0)) if len(q) >= 3 else S + s * a

    return centre(lo + 0.5 * th), centre(0.5 * (hi + l2)), centre(0.5 * (h2 + l3)) if hand else None


TRACE_GROW = 1.8  # a cross-section this many times the arm's widest just before it is the trunk
TRACE_TRUNK = 0.08  # and at least this radius (share of height): a fist's, a sleeve's or a pad's is less
TRACE_GAP = 0.05  # a gap along the arm (share of height) the trace steps over: a hand modelled apart
TRACE_OFF = 0.06  # an arm chain with a joint this far (share of height) off the traced arm is not the arm's
TRACE_SUNK = 0.06  # nor one whose shoulder lies this far (share of height) down the arm from the traced one
TRACE_WHOLE = 0.6  # a traced arm shorter than this share of the silhouette's chain is a stub, not the arm


def _cut_near(b, q, u, reach):
    """Curves where the plane through q square to u cuts the mesh near q (`_slice_loops`, with ids):
    the triangles whose bounding ball comes within `reach` of q."""
    if getattr(b, "_tri_ball", None) is None:
        b.piece(0)
        A = b._sliceable[0]
        cen = A.mean(1)
        b._tri_ball = (cen, np.linalg.norm(A - cen[:, None, :], axis=2).max(1))
    A, tri, _, Vh = b._sliceable
    cen, rad = b._tri_ball
    # The triangles within 0.02 of the height more, kept while the trace stays within that of where
    # they were gathered: the same triangles, in the same order, as testing all of them every step.
    near = getattr(b, "_tri_near", None)
    if near is None or near[2] != reach or np.linalg.norm(q - near[0]) > 0.02 * b.H:
        near = (q, np.flatnonzero(np.linalg.norm(cen - q, axis=1) < reach + rad + 0.02 * b.H), reach)
        b._tri_near = near
    idx = near[1]
    # Only a triangle whose ball reaches the plane can be cut: far fewer than the ball around q holds.
    idx = idx[np.abs((cen[idx] - q) @ u) <= rad[idx]]
    idx = idx[np.linalg.norm(cen[idx] - q, axis=1) < reach + rad[idx]]
    if len(idx) < 4:
        return []
    return _slice_loops(A[idx], tri[idx], (A[idx] - q) @ u, 0.0, "id", Vh)


def _follow(b, p, u, n_max, stop=None, gap=0.0, marks=None):
    """Follow a limb's own cross-section from p along u, a slice square to its line at each step, its
    line re-aimed from the centres found. Returns (centres, radii, why it stopped, the first centre
    inside another piece's curve, where the curve began to grow onto the trunk), the last two indices
    or None. The limb's own piece is followed first (an arm modelled apart runs on inside the trunk);
    a gap up to `gap` of the height is stepped over (a hand modelled apart from its sleeve). `marks`, a
    list, gets each step's (points of the limb's curve, points of trunk-sized curves beside it)."""
    H, vs = b.H, b.vs
    ds = 0.5 * vs
    C, R, pcs, arcs = [], [], [], []
    why, entered, rise, arc = "len", None, None, 0.0
    for i in range(1, n_max + 1):
        lim = 1.5 * max(R[-1] if R else 0.0, 2 * vs) + ds + (0 if C else 0.1 * H)
        lp = loops = None
        for k in range(1, int(gap * H / ds) + 2 if C else 2):
            q = p + k * ds * u
            loops = _cut_near(b, q, u, 0.12 * H)
            own = [o for o in loops if pcs and b.piece(o[2][0]) == pcs[-1] and np.linalg.norm(o[0] - q) <= lim]
            cand = min(own or loops, key=lambda o: np.linalg.norm(o[0] - q)) if loops else None
            if cand is not None and np.linalg.norm(cand[0] - q) <= lim:
                lp = cand
                break
        if lp is None:
            if i * ds < 0.03 * H and not C:
                p = p + ds * u  # off the very tip of a hand, in the air
                continue
            why = "lost"
            break
        c, r, ids = lp
        pc = b.piece(ids[0])
        if len(C) >= 6 and entered is None and any(
                o is not lp and b.piece(o[2][0]) != pc and o[1] > max(2.0 * r, TRACE_TRUNK * H)
                and 1.5 * r < np.linalg.norm(o[0] - c) < 1.05 * o[1] - r
                for o in loops):
            entered = len(C)  # inside another piece's bigger curve, off its middle: an arm pushed into a trunk
        if stop is not None and stop(c):
            why = "mid"
            break
        if C:
            arc += float(np.linalg.norm(c - C[-1]))
        C.append(c)
        R.append(r)
        pcs.append(pc)
        arcs.append(arc)
        if marks is not None:
            marks.append((ids[1], [o[2][1] for o in loops if o is not lp and o[1] > max(TRACE_GROW * r, TRACE_TRUNK * H)]))
        if rise is None and arc > 0.12 * H:
            a = np.array(arcs)
            w = (a > max(arc - 0.15 * H, 0.02 * H)) & (a < arc - 0.05 * H)
            if w.sum() >= 4:
                base = float(np.max(_smooth(np.array(R), 5)[w]))
                if r > TRACE_GROW * base and r > base + 2 * vs and r > TRACE_TRUNK * H:
                    j = len(R) - 1
                    while j > 0 and R[j - 1] > 1.15 * base:
                        j -= 1
                    rise = j
        if rise is not None and arc - arcs[rise] > 0.05 * H:
            why = "grow"
            break
        p = c
        if len(C) >= 4 and rise is None:
            P = np.array(C[-int(max(4, 0.04 * H / ds)):])
            _, _, vt = np.linalg.svd(P - P.mean(0))
            d = vt[0] if vt[0] @ u > 0 else -vt[0]
            u = _unit(0.5 * u + 0.5 * d)
    return np.array(C).reshape(-1, 3), np.array(R), why, entered, rise


def _protrusion_dir(b, tip2):
    """The direction, from its tip inward, of whatever ends at tip2 in the front silhouette: the main
    axis of the silhouette within 0.12 of the height of it."""
    i0, k0 = b.col(tip2[0]), b.row(tip2[1])
    rad = int(0.12 * b.H / b.vs)
    i_lo, k_lo = max(i0 - rad, 0), max(k0 - rad, 0)
    ii, kk = np.nonzero(b.F[i_lo:i0 + rad + 1, k_lo:k0 + rad + 1])
    ii, kk = ii + i_lo, kk + k_lo
    m = (ii - i0) ** 2 + (kk - k0) ** 2 <= rad * rad
    X = np.stack([b.x(ii[m]), b.z(kk[m])], 1)
    mid = X.mean(0)
    _, _, vt = np.linalg.svd(X - mid)
    d = vt[0] if vt[0] @ (mid - np.asarray(tip2, float)) >= 0 else -vt[0]
    return np.array([d[0], 0.0, d[1]])


def _trace_arm(b, sign, cx, tip2):
    """Trace an arm in from its hand along its own cross-sections, whatever its pose, to where it joins
    the trunk. Returns (shoulder, fingertip, centres from the fingertip in, the arm's radius, (points of
    the arm's surface, points of the trunk's beside it)) or None.

    The trace first runs out past tip2 to the arm's real end (a hand hanging below where the tips were
    looked for), then in. The shoulder is where the arm meets the trunk: where its cross-section starts
    growing onto the trunk's (a body of one skin: at the true shoulder within 0.01 of the height on
    T-, A- and arms-down poses of Quaternius, CesiumMan and realistic bodies), or where it first lies
    inside another piece's curve (an arm modelled apart pushed into its trunk: a KayKit mini's), or
    where the trace is lost after following an arm at least 0.15 of the height long."""
    H = b.H
    u = _protrusion_dir(b, tip2)
    q = b.pts(tip2[0] - 0.03 * H, tip2[0] + 0.03 * H, tip2[1] - 0.03 * H, tip2[1] + 0.03 * H)
    T = np.array([tip2[0], 0.5 * (q[:, 1].min() + q[:, 1].max()) if len(q) else 0.0, tip2[1]])
    n = int(0.3 * H / (0.5 * b.vs))
    out = _follow(b, T, -u, n)[0]
    start = out[-1] if len(out) else T
    marks = []
    C, R, why, entered, rise = _follow(b, start, u, 4 * n, stop=lambda p: (p[0] - cx) * sign < 0.02 * H, gap=TRACE_GAP,
                                       marks=marks)
    ends = [i for i in (entered, rise) if i is not None]
    if not ends and why in ("lost", "mid") and len(C) >= 10:
        if float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()) > 0.15 * H:
            ends = [len(C) - 1]
    if not ends or min(ends) < 10:
        return None
    j = min(ends)
    r = float(np.percentile(R[int(0.2 * j):max(int(0.9 * j), int(0.2 * j) + 1)], 90))
    # Surface the slices told apart, for skinning (as the hanging tracer marks it): the arm's own curve
    # up to a little short of the shoulder, where it starts to merge, and the trunk's curves beside it.
    m = marks[:max(j - int(0.03 * H / (0.5 * b.vs)), 1)]
    arm = np.concatenate([a for a, _ in m])
    body = [q for _, bs in m for q in bs]
    return C[j], C[0], C[:j + 1], r, (arm, np.concatenate(body) if body else np.zeros((0, 3)))


def _off_path(path, p):
    """Distance from p to a polyline."""
    A, B = path[:-1], path[1:]
    d = B - A
    t = np.clip(np.einsum("ij,ij->i", p - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(A + t[:, None] * d - p, axis=1)))


def _arm(b, side, sign, cx, c, tip2, k_ap, neck_base_z, want_fingers, chained=True, traced=None):
    """An arm held out (T or A pose): shoulder from the silhouette's armpit, the arm's line, wrist at its
    narrowest. `traced`: (shoulder, fingertip) from `_trace_arm`, used instead of the silhouette's."""
    H, vs, F = b.H, b.vs, b.F
    if traced is not None:
        S, T, path, r, _ = traced
        # Only the arm's own surface: within a little over its widest radius of its line (an arm
        # hanging close to the trunk has the trunk's flank within 0.07 of the height of it).
        return _arm_along(b, sign, cx, S, T, r, S[0], want_fingers, chained, reach=min(0.07, 1.6 * r / H))
    tx, tz = tip2
    ap = _armpit(b, sign, c, tip2)
    if ap is not None:
        edge_x = b.x(ap[0]) + sign * 0.5 * vs
        k_ap = ap[1]
    else:
        if k_ap is None:
            k_ap = b.row(neck_base_z - 0.12 * H)
        r = b.run_at(k_ap, c)
        edge_x = b.x(r[1] if sign > 0 else r[0]) + sign * 0.5 * vs if r else cx + sign * 0.12 * H
    ap_z = b.z(k_ap)

    # Trace the arm's centre line in the front silhouette, across the arm at each step.
    S0 = np.array([edge_x, ap_z + 0.03 * H])
    T0 = np.array([tx, tz])
    d = _unit(T0 - S0)
    perp = np.array([-d[1], d[0]])
    mids, thick = [], []
    span = np.arange(-0.15 * H, 0.15 * H, 0.5 * vs)
    for f in np.linspace(0.12, 0.95, 40):
        Q = S0 + f * (T0 - S0)
        line = Q[None, :] + span[:, None] * perp[None, :]
        ii = np.clip(((line[:, 0] - b.lo[0]) / vs).astype(int), 0, b.nx - 1)
        kk = np.clip(((line[:, 1] - b.lo[2]) / vs).astype(int), 0, b.nz - 1)
        on = F[ii, kk]
        rr = _runs(on)
        if not rr:
            continue
        mid = len(span) // 2
        s, e = min(rr, key=lambda q: 0 if q[0] <= mid <= q[1] else min(abs(q[0] - mid), abs(q[1] - mid)))
        mids.append((f, line[(s + e) // 2]))
        thick.append((f, (e - s + 1) * 0.5 * vs))
    up = [m for f, m in mids if f <= 0.45]
    t_up = float(np.median([t for f, t in thick if f <= 0.45])) if thick else 0.06 * H
    if len(up) >= 3:
        A = np.array(up)
        mean = A.mean(0)
        _, _, vt = np.linalg.svd(A - mean)
        ax = vt[0] if vt[0] @ d > 0 else -vt[0]
    else:
        mean, ax = S0, d
    sx = edge_x + sign * 0.25 * t_up
    if abs(ax[0]) > 0.2:
        sz = mean[1] + ax[1] * (sx - mean[0]) / ax[0]
    else:
        sz = ap_z + 0.5 * t_up
    sz = float(np.clip(sz, ap_z + 0.2 * t_up, neck_base_z - 0.02 * H))
    end = _arm_piece_end(b, sign, cx, (sx, sz), t_up)
    if end is not None and (sx - end[0]) * sign > 0.02 * H:
        # Toward the arm piece's pivot, at most as far as _arm_piece_end allows.
        mv = np.array([end[0] - sx, end[1] - sz])
        mv *= min(1.0, end[2] * H / max(float(np.linalg.norm(mv)), 1e-12))
        sx, sz = sx + mv[0], sz + mv[1]

    def ymid_near(px, pz, rad):
        q = b.pts(px - rad, px + rad, pz - rad, pz + rad)
        if len(q) < 3:
            return None
        return 0.5 * (q[:, 1].min() + q[:, 1].max())

    up_pt = mids[min(len(mids) - 1, 4)][1] if mids else S0
    sy = ymid_near(up_pt[0], up_pt[1], 0.6 * t_up)
    sy = sy if sy is not None else 0.0
    S = np.array([sx, sy, sz])
    ty = ymid_near(tx - sign * 0.02 * H, tz, 0.03 * H)
    T = np.array([tx, ty if ty is not None else sy, tz])
    return _arm_along(b, sign, cx, S, T, t_up, edge_x, want_fingers, chained)


def _arm_along(b, sign, cx, S, T, t_up, edge_x, want_fingers, chained=True, reach=0.07):
    """Elbow, wrist and hand of an arm from its shoulder S to its fingertip T: the wrist at the arm's
    narrowest before the hand, the elbow 0.56 of the way to it (or where rigid pieces meet). t_up: the
    upper arm's half thickness; edge_x: where the arm leaves the trunk; reach: how far (share of height)
    from the line S-T the arm's surface may lie."""
    H = b.H
    chain = _arm_chain(b, sign, cx, S, T, t_up) if chained else None
    if chain is not None:
        S = chain[0]

    # Girth along the arm: the wrist is the narrowest point before the hand widens.
    a = _unit(T - S)
    L = float(np.linalg.norm(T - S))
    e1 = _unit(np.cross(a, [0.0, 1.0, 0.0]))
    if np.linalg.norm(e1) < 0.5:
        e1 = np.array([0.0, 0.0, 1.0])
    e2 = _unit(np.cross(e1, a))
    rel = b.P - S
    along = rel @ a
    radial = np.linalg.norm(rel - np.outer(along, a), axis=1)
    beyond = (b.P[:, 0] - edge_x) * sign > -0.02 * H
    keep = (radial < reach * H) & beyond & (along > 0.15 * L) & (along < 1.02 * L)
    q, qa = rel[keep], along[keep]

    def slab(s):
        """(girth, centre) of the arm's cross-section s along it, or (nan, None)."""
        m = np.abs(qa - s) < 0.008 * L
        if m.sum() < 4:
            return np.nan, None
        p1, p2 = q[m] @ e1, q[m] @ e2
        return ((p1.max() - p1.min()) + (p2.max() - p2.min()),
                S + s * a + 0.5 * (p1.max() + p1.min()) * e1 + 0.5 * (p2.max() + p2.min()) * e2)

    steps = np.arange(0.35, 1.0, 0.01) * L
    girth, centres = zip(*(slab(s) for s in steps))
    g = np.array(girth)
    # The wrist sits about two thirds of the way to the fingertips, a little sooner under a cartoon's
    # big hands; past four fifths the narrow fingers would pass for it.
    win = (steps >= 0.55 * L) & (steps <= 0.8 * L) & ~np.isnan(g)
    cuff = False
    if win.any():
        gs = g.copy()
        gs[np.isnan(gs)] = np.nanmax(g)
        gs = _smooth(gs, 5)
        wi = int(np.flatnonzero(win)[np.argmin(gs[win])])
        s_w = steps[wi]
        # If the search stopped on an expanding sleeve, find the abrupt drop at its far rim.
        if chain is None and s_w < 0.58 * L and gs[wi] > gs[wi - 8]:
            band = gs[(steps > 0.63 * L) & (steps < 0.81 * L)]
            width = np.median(band)
            rim = np.flatnonzero((steps >= 0.77 * L) & (steps < 0.91 * L) & (gs < 0.58 * width))
            if len(rim) and width > 1.65 * min(gs[:12]) and np.ptp(band) < 0.15 * width:
                wi = int(rim[0])
                s_w = steps[wi]
                cuff = True
    else:
        s_w, wi = 0.76 * L, None
    wrist = centres[wi] if wi is not None and centres[wi] is not None else S + s_w * a
    # The elbow at 0.56 of the way to the wrist: the nearest girth sample, or on an upper arm too short
    # to reach them (they start at 0.35 of the arm) its own cross-section, where snapping to the first
    # sample pushed a cartoon's elbow out.
    s_e = steps[int(np.argmin(gs[:12]))] if cuff else 0.56 * s_w
    elbow = centres[int(np.argmin(np.abs(steps - s_e)))] if s_e >= steps[0] else slab(s_e)[1]
    elbow = elbow if elbow is not None else S + s_e * a
    if chain is not None:
        elbow = chain[1]
        if chain[2] is not None:
            wrist = chain[2]
    elbow = _bend(S, np.array(elbow, float), np.array(wrist, float), np.array([0.0, 1.0, 0.0]), 0.015)

    out = {"shoulder": S, "elbow": elbow, "wrist": np.array(wrist, float), "_chain": chain is not None}
    if cuff:
        out["_cuff"] = True
    hand = _hand(b, sign, out["wrist"], T, edge_x) if want_fingers else None
    if hand:
        out.update(hand)
    else:
        out["hand_end"] = T
        out["_palm_n"] = _palm_normal(T - out["wrist"], None, sign)
    return out


def _shoulder_caps(b, joints, cx, neck):
    """On sloping arms, locate the ball under the deltoid instead of at the armpit."""
    s, e, w = (joints[name + ".L"] for name in ("shoulder", "elbow", "wrist"))
    length = np.linalg.norm(e - s)
    if not .085 * b.H < length < .25 * b.H:
        return
    # The shoulder outline blends into the arm in a T pose and the torso as the arm hangs.
    confidence = np.interp((s[2] - e[2]) / length, (.5, .7, .84, .91), (0., 1., 1., 0.))
    if not confidence:
        return
    # Only a joined shoulder has a continuous contour from the neck into the upper arm.
    lo, hi = b.piece_boxes()
    if not np.any((lo[:, 0] < cx) & (hi[:, 0] > (s[0] + e[0]) / 2) &
                  (lo[:, 2] < e[2]) & (hi[:, 2] > s[2])):
        return
    cloud = b.P[(abs(b.P[:, 1] - s[1]) < .075 * b.H) &
                (b.P[:, 2] >= s[2] - .11 * b.H) & (b.P[:, 2] <= neck + .06 * b.H)]
    caps, radii = [], []
    for sign in (1, -1):
        x = cx + sign * (cloud[:, 0] - cx)
        p = cloud[(x > s[0] - .085 * b.H) & (x < s[0] + .10 * b.H)].copy()
        p[:, 0] = cx + sign * (p[:, 0] - cx)
        t = (p - s) @ (e - s) / length ** 2
        arm = p[(t > .43) & (t < .72) & (p[:, 0] > s[0] - .02 * b.H)]
        if len(arm) < 15:
            return
        lo, hi = np.percentile(arm[:, 1], [3, 97])
        radius = (hi - lo) / 2
        if not .012 * b.H < radius < .35 * length:
            return
        radii.append(radius)
        x = s[0] - .52 * radius
        estimates = []
        for _ in range(3):
            strip = p[abs(p[:, 0] - x) < .26 * radius]
            if len(strip) < 14:
                return
            top = np.percentile(strip[:, 2], 98)
            depth = top - strip[:, 2]
            cap = strip[(depth > .45 * radius) & (depth < 1.6 * radius)]
            if len(cap) < 6:
                return
            lo, hi = np.percentile(cap[:, 1], [2, 98])
            y = (lo + hi) / 2
            r = np.clip((hi - lo) / 2, radius, 1.55 * radius)
            z = top - .84 * r
            ring = p[(abs(p[:, 2] - z) < .25 * radius) & (abs(p[:, 1] - y) < 1.15 * radius)]
            if len(ring) < 8:
                return
            x = np.percentile(ring[:, 0], 97) - 1.18 * r
            estimates.append((x, y, z))
        caps.append(np.mean(estimates, axis=0))
    radius = min(radii)
    delta = np.mean(caps, axis=0) - s
    if (np.linalg.norm(caps[0] - caps[1]) > .7 * radius or abs(delta[1]) > .55 * radius or
            abs(delta[0]) > min(1.8 * radius, .39 * (s[0] - cx)) or
            not .3 * radius < delta[2] < min(1.95 * radius, neck - s[2])):
        return
    delta *= [.75, .35, .9]
    delta *= confidence
    shoulder = s + delta
    elbow = _bend(shoulder, e + .45 * delta, w, np.array([0., 1., 0.]), .015)
    for name, point in (("shoulder", shoulder), ("elbow", elbow)):
        joints[name + ".L"], joints[name + ".R"] = point, _mirror(point, cx)


def _bend(a, mid, c, toward, min_frac):
    """Put a middle joint (knee, elbow) in the plane its limb bends in, bent a little `toward`.

    Limbs bend straight forward or back; a joint off that plane would make IK swing sideways."""
    d = _unit(c - a)
    f = _unit(toward - (toward @ d) * d)
    n = np.cross(d, f)
    mid = mid - ((mid - a) @ n) * n
    t = (mid - a) @ d
    off = (mid - a - t * d) @ f
    length = np.linalg.norm(c - a)
    if off < min_frac * length:
        mid = mid + (min_frac * length - off) * f
    return mid


def _palm_normal(u, pca_n, sign=1, flat=True):
    """The back of the hand: the measured palm normal when the hand is flat, else a guess.

    The back of a T or A pose hand faces up and outward, which also settles the measured normal's
    sign."""
    u = _unit(u)
    guess = np.zeros(3)
    for w in (np.array([0.0, 0.0, 1.0]), np.array([float(sign), 0.0, 0.0])):
        guess += w - (w @ u) * u
    if np.linalg.norm(guess) < 1e-6:
        guess = np.array([0.0, 1.0, 0.0])
    guess = _unit(guess - (guess @ u) * u)
    if pca_n is None or not flat:
        return guess
    n = _unit(pca_n - (pca_n @ u) * u)
    return n if n @ guess > 0 else -n


# --- hands -------------------------------------------------------------------------------------


def _walled(P, p, r):
    """Surface of P in every one of the six axis directions from p, within r of the ray: p is
    inside what P closes round (`_inside` against a chosen set of points)."""
    d = P - p
    for ax in range(3):
        off = np.linalg.norm(np.delete(d, ax, axis=1), axis=1) < r
        if not (off & (d[:, ax] > 0)).any() or not (off & (d[:, ax] < 0)).any():
            return False
    return True


def _piece_arm(b, sign, cx, tip2, scan_all=False, allow_hand_ext=False):
    """An arm posed down that is a piece of its own (not the biggest piece, the trunk), long and
    narrow, its inner end nearer the middle than its outer end: (shoulder, fingertip, [], radius,
    (empty, empty)) in `_trace_arm`'s form, or None. The shoulder is the middle of the piece's inner
    end; the fingertip the furthest surface along its line beyond its outer end (a hand of its own).
    When `scan_all` is True (e.g. the silhouette's chain was a stub on a cape/hat), scan all
    non-trunk pieces on side `sign` whose outer end stays off the floor (not a leg)."""
    H = b.H
    P, pp = b.P, b.point_pieces()
    ids, cnt = np.unique(pp, return_counts=True)
    trunk = ids[np.argmax(cnt)]
    if scan_all:
        cand = [pc for pc in ids if pc != trunk]
    else:
        near = (np.abs(P[:, 0] - tip2[0]) < 0.03 * H) & (np.abs(P[:, 2] - tip2[1]) < 0.03 * H)
        if not near.any():
            return None
        cand = [pc for pc in np.unique(pp[near]) if pc != trunk]
    best = None
    for pc in cand:
        Q = P[pp == pc]
        if len(Q) < 20:
            continue
        if scan_all:
            # Must lie cleanly on side `sign` and stay above the floor (exclude legs/feet and centered pieces).
            if sign * (float(Q[:, 0].mean()) - cx) < 0.05 * H:
                continue
            if float(Q[:, 2].min()) < 0.08 * H or float(Q[:, 2].max()) > 0.90 * H:
                continue
        c0, a, _ = _fit_line(Q[:: max(1, len(Q) // 2000)])
        t = (Q - c0) @ a
        L = float(np.ptp(t))
        rad = float(np.median(np.linalg.norm((Q - c0) - np.outer(t, a), axis=1)))
        if L < (0.12 if allow_hand_ext else 0.15) * H or rad > (0.27 if allow_hand_ext else 0.25) * L:
            continue
        ends = [Q[t <= t.min() + 0.08 * L].mean(0), Q[t >= t.max() - 0.08 * L].mean(0)]
        inner, outer = sorted(ends, key=lambda e: abs(e[0] - cx))
        if sign * (outer[0] - cx) < 0:
            continue
        if scan_all and not (b.zmin + 0.32 * H <= inner[2] <= b.zmin + 0.85 * H):
            continue
        if abs(outer[0] - cx) - abs(inner[0] - cx) < (0.025 if allow_hand_ext else 0.05) * H or inner[2] < outer[2]:
            continue
        # Its inner end in or against the trunk, a piece across the body's middle: a sword or a
        # staff held pointing down and out ends in the hand.
        others = pp != pc
        touch = np.unique(pp[(np.linalg.norm(P - inner, axis=1) < 0.03 * H) & others])
        if not any(P[pp == q, 0].min() < cx < P[pp == q, 0].max() for q in touch) and not _walled(P[others], inner, 2.0 * b.vs):
            continue
        if best is None or L > best[0]:
            best = (L, inner, outer, rad, pc)
    if best is None:
        return None
    L, S, O, rad, best_pc = best
    a = _unit(O - S)
    t = (P - S) @ a
    off = np.linalg.norm((P - S) - np.outer(t, a), axis=1)
    # On along its line past its outer end while the surface goes on (a hand of its own), not on
    # down a leg beyond a gap.
    tb = np.sort(t[(t > 0.5 * L) & (off < 2.0 * rad)])
    end = L
    if len(tb):
        gaps = np.flatnonzero(np.diff(tb) > 0.03 * H)
        end = float(tb[gaps[0]] if len(gaps) else tb[-1])
    if end > (3.2 if allow_hand_ext else 1.1) * L:
        # A hand of its own beyond the piece (an armoured trooper's): where along the line the
        # wrist and fingertip lie is a guess, and its skin tore when guessed.
        return None
    T = S + (end if (allow_hand_ext and end > L) else L) * a
    S = S + rad * a  # the joint's middle, a radius in from the piece's end
    # Supply exact mesh vertices of all collinear pieces along this arm (upper arm, forearm, hand)
    # vs centerline-trunk pieces using `b._ptri` (never including the trunk or opposite arm!).
    arm_pcs = {best_pc}
    if allow_hand_ext and end > L:
        on_arm = (t >= -0.02 * H) & (t <= end + 0.02 * H) & (off < 2.0 * rad)
        for q in np.unique(pp[on_arm]):
            if q == trunk or q in arm_pcs:
                continue
            Qq = P[pp == q]
            # Must stay on this side of the centerline and stay off the floor (never absorb trunk/legs)
            if (sign * (Qq[:, 0] - cx) > 0.02 * H).all() and float(Qq[:, 2].min()) > b.zmin + 0.08 * H:
                arm_pcs.add(int(q))
    arm_vi = np.unique(b.T[b._ptri[np.isin(pp, list(arm_pcs))]])
    mid_pcs = [q for q in ids if q not in arm_pcs and P[pp == q, 0].min() < cx - 0.02 * H and P[pp == q, 0].max() > cx + 0.02 * H]
    body_vi = np.unique(b.T[b._ptri[np.isin(pp, mid_pcs)]]) if mid_pcs else np.zeros(0, np.int64)
    body_vi = np.setdiff1d(body_vi, arm_vi)
    arm_pts = b.V[arm_vi[:: max(1, len(arm_vi) // 800)]] if len(arm_vi) else np.zeros((0, 3))
    body_pts = b.V[body_vi[:: max(1, len(body_vi) // 1200)]] if len(body_vi) else np.zeros((0, 3))
    return S, T, np.array([S, T]), rad, (arm_pts, body_pts)


def _fit_line(P):
    """Least-squares line through points: (centre, unit direction, mean squared distance)."""
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    d = vt[0]
    off = (P - c) - np.outer((P - c) @ d, d)
    return c, d, float((off ** 2).sum(1).mean())


def _stub_arm(b, sign, cx, c, neck_base_z, torso_y):
    """Arm bones for a body with no arms: level, held out from the top of the body's side, about a
    third of the height long in all (no skin follows them)."""
    H = b.H
    z = neck_base_z - 0.04 * H
    r = b.run_at(b.row(z), c)
    edge = b.x(r[1] if sign > 0 else r[0]) + sign * 0.5 * b.vs if r else cx + sign * 0.1 * H
    S = np.array([edge - sign * 0.02 * H, torso_y(z, 0.5), z])
    out = np.array([float(sign), 0.0, 0.0])
    E = S + 0.15 * H * out
    W = E + 0.13 * H * out
    return {"shoulder": S, "elbow": _bend(S, E, W, np.array([0.0, 1.0, 0.0]), 0.015), "wrist": W,
            "hand_end": W + 0.07 * H * out, "_palm_n": _palm_normal(out, None, sign)}


def _arm_hanging(b, side, sign, cx, c, neck_base_z, want_fingers, crotch_z):
    """An arm hanging at the side or bent: follow it down through horizontal slices of the mesh.

    In the front silhouette such an arm merges with the torso, but it is still its own surface, so
    each slice below the armpit cuts it as its own curve."""
    H, vs = b.H, b.vs
    track = []  # (z, centre, radius), top to bottom
    armpit = None
    z = neck_base_z - 0.04 * H
    step = 0.5 * vs
    arm_pts, levels, torso_pts = [], [], []
    beside = []  # under the crotch: another curve of about its size lies apart from it, on its side
    while z > b.zmin + 0.2 * H:
        loops = b.loops_at(z, points=True)
        if loops:
            torso = min(loops, key=lambda lp: abs(lp[0][0] - cx) - 0.1 * lp[1])
            half = torso[1]
            if track:  # follow the arm's own curve down, by its nearest centre
                last = track[-1][1]
                near = min(loops, key=lambda lp: np.linalg.norm(lp[0][[0, 1]] - last[[0, 1]]))
                if np.linalg.norm(near[0][[0, 1]] - last[[0, 1]]) > 1.5 * max(track[-1][2], 2 * vs) + step:
                    break  # nothing continues the arm: past the fingertips
                if (near[0][0] - cx) * sign < 0.01 * H:
                    break  # crossed the middle: hands clasped in front, the rest is the other hand
                gap = 1.5 * max(track[-1][2], 2 * vs) + step  # what continues the arm lies within this of it
                if z < crotch_z and near[1] > 1.25 * track[-1][2] and any(
                        lp is not near and (lp[0][0] - cx) * sign > 0.01 * H and lp[1] < near[1]
                        and np.linalg.norm(lp[0][[0, 1]] - last[[0, 1]]) < gap for lp in loops):
                    break  # jumped onto a bigger curve while the hand's own goes on beside: it rests on the thigh
                track.append((z, near[0], near[1]))
                # The slice tells skin apart where it touches: this curve is arm. Once both arms are
                # traced, every other curve at these heights is body (see detect()).
                arm_pts.append(near[2])
                levels.append((round(z, 9), next(i for i, lp in enumerate(loops) if lp is near)))
                # The torso's own curve, above the crotch and clearly bigger than the arm, is body
                # for sure (a hand clasped at the middle is neither).
                if torso is not near and z > crotch_z + 0.02 * H and torso[1] > 1.8 * near[1]:
                    torso_pts.append(torso[2])
                if z < crotch_z:  # a hand by the thigh has the thigh beside it; a leg has nothing
                    beside.append(any(
                        # clearly on its side, not across the middle (a robe's one curve is beside
                        # neither arm)
                        lp is not near and (lp[0][0] - cx) * sign > max(0.6 * lp[1], 0.02 * H) and lp[1] > 0.5 * near[1]
                        and np.linalg.norm(lp[0][[0, 1]] - near[0][[0, 1]]) > max(lp[1], near[1])
                        for lp in loops))
            else:
                out_loops = [lp for lp in loops if lp is not torso and (lp[0][0] - cx) * sign > 0.6 * half
                             and lp[1] < 0.8 * half]
                if out_loops:
                    arm = max(out_loops, key=lambda lp: (lp[0][0] - cx) * sign)
                    armpit = z
                    track.append((z, arm[0], arm[1]))
        z -= step
    if armpit is None or len(track) < 8:
        return None
    if track[-1][0] < crotch_z - 0.1 * H and sum(beside) < 0.5 * len(beside):
        # Followed down well past the crotch as the only curve of its size on its side: a leg
        # beside a body with no arms (a walker mech), not an arm. A long arm, a sleeve to the knees
        # or a sword held point down hangs beside the thigh, a separate curve as big or bigger.
        b.no_arms.add(side)
        return None
    if arm_pts:
        b.regions[f"arm.{side}"] = np.concatenate(arm_pts)
        if torso_pts:
            b.regions[f"body.{side}"] = np.concatenate(torso_pts)
        b.arm_levels[side] = dict(levels)
        b.arm_tracks[side] = (np.array([t[1] for t in track]), np.array([t[2] for t in track]))
    zs = np.array([t[0] for t in track])
    P = np.array([t[1] for t in track])
    R = np.array([t[2] for t in track])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    total = arc[-1]

    # Shoulder: the upper arm's line, carried up to just under the top of the shoulder.
    top = P[arc <= 0.35 * total]
    lc, ld, _ = _fit_line(top if len(top) >= 3 else P[:3])
    if ld[2] > 0:
        ld = -ld
    col = b.col(float(top[0][0]))
    rows = np.flatnonzero(b.F[max(col - 1, 0):col + 2].any(0))
    acromion = b.z(int(rows.max())) if len(rows) else armpit + 0.05 * H
    acromion = min(acromion, neck_base_z)
    sz = armpit + HANG_SHOULDER * (acromion - armpit)
    t = (sz - lc[2]) / ld[2] if abs(ld[2]) > 1e-6 else 0.0
    S = lc + t * ld
    S[0] = cx + sign * max((S[0] - cx) * sign, 0.5 * (abs(top[0][0] - cx)))

    T = P[-1] + _unit(P[-1] - P[max(len(P) - 4, 0)]) * step

    # Elbow: where two straight lines through the arm's path meet, if they bend.
    best, bi = np.inf, None
    for i in range(3, len(P) - 3):
        _, _, e1 = _fit_line(np.vstack([S, P[:i]]))
        _, _, e2 = _fit_line(P[i:])
        if e1 + e2 < best:
            best, bi = e1 + e2, i
    elbow, bent_wrist = None, None
    if bi is not None:
        _, d1, _ = _fit_line(np.vstack([S, P[:bi]]))
        _, d2, _ = _fit_line(P[bi:])
        # A bend with less arm beyond it than FOREARM of the arm before it is the wrist's (a hand
        # turned back from a forearm reaching forward: a woman's base mesh, arms 75 degrees down, had
        # its elbow put there; its wrist is there): forearm and hand are longer than the upper arm on any body.
        if math.degrees(math.acos(min(1.0, abs(float(d1 @ d2))))) > 12:
            if total - arc[bi] > FOREARM * (arc[bi] + float(np.linalg.norm(P[0] - S))):
                elbow = P[bi].copy()
            else:
                bent_wrist = bi

    def girth(i):
        d = _unit(P[min(i + 2, len(P) - 1)] - P[max(i - 2, 0)])
        return b.girth_at(P[i], d, 2.5 * max(R[i], 2 * vs))

    # Wrist: the narrowest cross-section, cut square to the arm (a forearm reaching forward is cut
    # at a slant by horizontal slices). With a bent elbow, look about one upper arm past it;
    # otherwise in the far part of the arm.
    if elbow is not None:
        upper = float(np.linalg.norm(elbow - S))
        ea = arc[bi]
        window = np.flatnonzero((arc > ea + 0.7 * upper) & (arc < ea + 1.1 * upper))
    else:
        window = np.flatnonzero((arc > 0.6 * total) & (arc < 0.88 * total))
    if len(window) == 0:
        window = np.array([min(len(P) - 1, int(0.75 * len(P)))])
    g = np.array([girth(i) or np.inf for i in window])
    if np.isfinite(g).any():
        g[~np.isfinite(g)] = g[np.isfinite(g)].max()
        # The last slice about as narrow as the narrowest, where the hand starts: a skeleton's
        # forearm bone is as thin all along, and its narrowest slice lay mid-forearm.
        gs = _smooth(g, 5)
        wi = int(window[np.flatnonzero(gs <= 1.1 * gs.min())[-1]])
    else:
        wi = int(window[len(window) // 2])
    if bent_wrist is not None:
        wi = bent_wrist  # the bend too near the hand to be the elbow is where the hand turns: the wrist
    wrist = P[wi].copy()
    if elbow is None:
        L = np.linalg.norm(wrist - S)
        k = int(np.argmin(np.abs(np.linalg.norm(P - S, axis=1) - 0.56 * L)))
        elbow = P[k].copy()
    elbow = _bend(S, elbow, wrist, np.array([0.0, 1.0, 0.0]), 0.015)

    out = {"shoulder": S, "elbow": elbow, "wrist": wrist}
    hand = None
    if want_fingers:
        # Hands hang by the thighs: keep only surface near the arm's own path.
        keep_line = np.vstack([wrist, P[wi:], T])
        reach = 1.6 * float(R[wi:].max())
        hand = _hand(b, sign, wrist, T, None, near_path=(keep_line, reach))
    if hand:
        out.update(hand)
    else:
        out["hand_end"] = T
        out["_palm_n"] = _palm_normal(T - wrist, None, sign)
    return out


def _hand(b, sign, W, T, edge_x, near_path=None):
    """Fingers from slices across the hand.

    Each slice of the mesh at a fixed distance from the wrist falls into one closed loop per finger,
    even where fingers touch, because touching fingers are still separate surfaces. Walking from the
    fingertips toward the wrist, each loop's centre traces a finger's axis until it joins the palm
    at the web between fingers."""
    V, Tr = b.V, b.T
    A = V[Tr]
    cen = A.mean(1)

    def near_hand(u, Lh):
        rel = cen - W
        al = rel @ u
        rad = np.linalg.norm(rel - np.outer(al, u), axis=1)
        keep = (al > -0.2 * Lh) & (al < 1.4 * Lh) & (rad < 0.8 * Lh)
        if near_path is None:
            return keep & ((cen[:, 0] - edge_x) * sign > 0)
        path, reach = near_path
        d = np.min(np.linalg.norm(cen[:, None, :] - path[None, :, :], axis=2), axis=1)
        return keep & (d < reach)

    # The hand's own axis runs from the wrist to its farthest point (the longest fingertip), which
    # on a hanging hand is not the arm's outermost point.
    u = _unit(T - W)
    Lh = float(np.linalg.norm(T - W))
    if Lh < 1e-6:
        return None
    for _ in range(2):
        sel = near_hand(u, Lh)
        if sel.sum() < 8:
            return None
        pts = A[sel].reshape(-1, 3)
        ahead = pts[(pts - W) @ u > 0]
        far = ahead[np.argmax(np.linalg.norm(ahead - W, axis=1))]
        u, Lh = _unit(far - W), float(np.linalg.norm(far - W))
    sel = near_hand(u, Lh)
    A = A[sel]
    # Weld by position: generated meshes are split along texture seams, which would break each
    # slice into pieces.
    flat = A.reshape(-1, 3)
    _, first, tri = np.unique(np.round(flat / (1e-5 * b.H)).astype(np.int64), axis=0,
                              return_index=True, return_inverse=True)
    tri = tri.reshape(-1, 3)
    Vh = flat[first]

    # Palm normal from the spread of the hand's surface across its own axis.
    P = sample_surface(Vh, tri, Lh / 100.0, seed=1)
    q = P - W
    qa = q @ u
    q = q[(qa > 0.1 * Lh) & (qa < 0.9 * Lh)] - np.outer(qa[(qa > 0.1 * Lh) & (qa < 0.9 * Lh)], u)
    if len(q) > 10:
        ev, evec = np.linalg.eigh(np.cov(q.T))
        n = _palm_normal(u, evec[:, 1], sign, flat=ev[1] < 0.5 * ev[2])
    else:
        n = _palm_normal(u, None, sign)
    v = _unit(np.cross(n, u))
    if v[1] < 0:  # v points from the thumb side (front) toward the little finger
        v = -v

    S = (A - W) @ u  # (m, 3) distance of each triangle corner along the hand
    step = Lh / 60.0
    tracks, done = [], []
    for sv in np.arange(min(S.max(), 1.3 * Lh) - 0.5 * step, 0.12 * Lh, -step) + 1e-7 * Lh:
        loops = _slice_loops(A, tri, S, sv)
        # Double-walled or layered hand meshes (e.g. inner skin + outer glove/claw shell) slice into
        # concentric loops per finger; keep only the outermost loop at each centre so concentric shells
        # do not merge with each other on every slice and kill the finger track.
        if len(loops) >= 2:
            kept = []
            for c, r in sorted(loops, key=lambda lp: -lp[1]):
                if all(np.linalg.norm(c - kc) > 0.65 * max(r, kr) for kc, kr in kept):
                    kept.append((c, r))
            loops = kept
        alive = [t for t in tracks if t["alive"]]
        claims = {}
        for li, (c, r) in enumerate(loops):
            for t in alive:
                pc, pr = t["pts"][-1][1], t["pts"][-1][2]
                if np.linalg.norm(c - pc) < 0.75 * (r + pr) + 0.5 * step:
                    claims.setdefault(li, []).append(t)
        taken = {}
        for li, ts in claims.items():
            for t in ts:
                taken.setdefault(id(t), []).append(li)
        for t in alive:
            if id(t) not in taken:
                t["alive"] = False
        for li, (c, r) in enumerate(loops):
            ts = claims.get(li, [])
            if len(ts) == 1 and len(taken[id(ts[0])]) == 1:
                ts[0]["pts"].append((sv, c, r))
            elif len(ts) >= 2:
                for t in ts:
                    t["alive"] = False
                    t["web"] = (sv, c)
                    done.append(t)
                tracks.append({"pts": [(sv, c, r)], "alive": True, "merged": True})
            elif not ts:
                tracks.append({"pts": [(sv, c, r)], "alive": True, "merged": False})
            else:  # one track split into several loops going down: keep the nearest
                t = ts[0]
                best = min(taken[id(t)], key=lambda k: np.linalg.norm(loops[k][0] - t["pts"][-1][1]))
                if best == li:
                    t["pts"].append((sv, c, r))
                else:
                    tracks.append({"pts": [(sv, c, r)], "alive": True, "merged": False})
        tracks = [t for t in tracks if t["alive"]]

    fingers = []
    for t in done:
        if t.get("merged"):
            continue
        pts = t["pts"]
        length = pts[0][0] - t["web"][0]
        if length < 0.12 * Lh or len(pts) < 4:
            continue
        line = np.array([p[1] for p in pts])
        d = _unit(line[0] - line[-1])
        tip = line[0] + d * 0.5 * step
        fingers.append({"line": line, "tip": tip, "web_s": t["web"][0], "len": length,
                        "t": float(np.mean((line - W) @ v)), "dir": d})
    # Double-walled meshes slice into two loops per finger: keep one.
    uniq = []
    for f in sorted(fingers, key=lambda f: -f["len"]):
        if all(np.linalg.norm(f["line"].mean(0) - g["line"].mean(0)) > 0.05 * Lh for g in uniq):
            uniq.append(f)
    fingers = uniq
    # A real articulated hand has at least 3 distinct finger tracks (e.g. 4-finger cartoon/goblin
    # or 5-finger human); 1–2 loops on a blocky/mitten hand are silhouette/bevel noise.
    if len(fingers) < 3:
        return None

    # Thumb: joins the palm nearest the wrist, on the front edge.
    fingers.sort(key=lambda f: f["t"])
    thumb = None
    others = [f["web_s"] for f in fingers[1:]]
    if fingers[0]["web_s"] < 0.85 * float(np.median(others)):
        thumb = fingers[0]
    rest = [f for f in fingers if f is not thumb]
    rest = sorted(sorted(rest, key=lambda f: -f["len"])[:4], key=lambda f: f["t"])
    names = ["index", "middle", "ring", "pinky"][: len(rest)]

    out = {}
    for name, f in zip(names, rest):
        # The knuckle sits behind the web, about a third of the visible finger; on short/stubby
        # cartoon or goblin hands where the web sits far out (> 0.62 * Lh), back the knuckle up
        # cleanly into the palm edge so the whole finger bends instead of just the tip.
        pts = [f["tip"]] + list(f["line"])
        back = max(0.29 * f["len"], (f["web_s"] - 0.56 * Lh) if f["web_s"] > 0.62 * Lh else 0.0)
        back = min(back, 0.55 * f["web_s"])
        base = f["line"][-1] - f["dir"] * back
        pts = pts[::-1]
        pts.insert(0, base)
        for k, p in enumerate(_split(pts, (0.0, 0.45, 0.75, 1.0)), 1):
            out[f"{name}_{k}"] = p
    if thumb is not None:
        pts = [thumb["tip"]] + list(thumb["line"])
        pts = pts[::-1]
        mcp = pts[0]
        ip_tip = _split(pts, (0.0, 0.55, 1.0))
        out["thumb_1"] = W + 0.35 * (mcp - W) - v * 0.06 * Lh
        out["thumb_2"] = ip_tip[0]
        out["thumb_3"] = ip_tip[1]
        out["thumb_4"] = ip_tip[2]
    if DEBUG.get("on"):
        DEBUG.setdefault("hands", []).append({"fingers": fingers, "thumb": thumb is not None, "W": W, "u": u,
                                              "v": v, "n": n, "Lh": Lh})
    mids = [out[f"{nm}_1"] for nm in ("middle", "index") if f"{nm}_1" in out]
    out["hand_end"] = mids[0] if mids else W + 0.5 * (T - W)
    out["_palm_n"] = n
    return out


def _slice_loops(A, tri, S, sv, points=False, Vh=None):
    """Closed (or open) curves where the plane s = sv cuts the triangles: (centre, radius) each.
    With `points`, also the ends of the cut edges (vertices of that surface; needs welded Vh)."""
    lo, hi = S.min(1), S.max(1)
    m = (lo < sv) & (hi > sv)
    if not m.any():
        return []
    A, tri, S = A[m], tri[m], S[m]
    cross, P, K = [], [], []
    for a, b2 in ((0, 1), (1, 2), (2, 0)):
        sa, sb = S[:, a], S[:, b2]
        c = (sa - sv) * (sb - sv) < 0
        f = np.where(c, (sv - sa) / np.where(c, sb - sa, 1.0), 0.0)
        P.append(A[:, a] + f[:, None] * (A[:, b2] - A[:, a]))
        K.append(np.minimum(tri[:, a], tri[:, b2]) * (1 << 31) + np.maximum(tri[:, a], tri[:, b2]))
        cross.append(c)
    cross, P, K = np.stack(cross, 1), np.stack(P, 1), np.stack(K, 1)
    two = np.flatnonzero(cross.sum(1) == 2)  # each cut triangle leaves one segment, between its two cut edges
    first = np.argmax(cross[two], axis=1)
    second = 2 - np.argmax(cross[two][:, ::-1], axis=1)
    seg_pts = list(zip(P[two, first], P[two, second]))
    seg_keys = list(zip(K[two, first].tolist(), K[two, second].tolist()))
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k1, k2 in seg_keys:
        r1, r2 = find(k1), find(k2)
        if r1 != r2:
            parent[r1] = r2
    groups, ends = {}, {}
    for (p1, p2), (k1, k2) in zip(seg_pts, seg_keys):
        r = find(k1)
        groups.setdefault(r, []).extend((p1, p2))
        ends.setdefault(r, set()).update((k1, k2))
    loops = []
    for r, g in groups.items():
        if len(g) < 8:
            continue
        g = np.array(g)
        c = g.mean(0)
        verts = None
        if points == "id":  # a vertex of this surface (to tell which piece it is on), and its points
            ks = np.array(sorted(ends[r]), np.int64)
            verts = (int(ks[0] >> 31), np.concatenate([Vh[ks >> 31], Vh[ks & ((1 << 31) - 1)]]))
        elif points and Vh is not None:
            ks = np.array(sorted(ends[r]), np.int64)
            verts = np.concatenate([Vh[ks >> 31], Vh[ks & ((1 << 31) - 1)]])
        loops.append((c, float(np.linalg.norm(g - c, axis=1).max()), verts))
    if loops:
        big = max(lp[1] for lp in loops)
        loops = [lp for lp in loops if lp[1] > 0.08 * big]
    return loops if points else [(c, r) for c, r, _ in loops]


def _split(pts, fracs):
    """Points at the given fractions of a polyline's length."""
    pts = [np.asarray(p, float) for p in pts]
    seg = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]
    total = sum(seg) or 1.0
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
    out = []
    for f in fracs:
        i = int(np.clip(np.searchsorted(cum, f) - 1, 0, len(seg) - 1))
        t = (f - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
        out.append(pts[i] + np.clip(t, 0, 1) * (pts[i + 1] - pts[i]))
    return out


def gather(objects, depsgraph):
    """World-space vertices and triangles of evaluated mesh objects, as numpy arrays."""
    verts, tris, offset = [], [], 0
    for ob in objects:
        ev = ob.evaluated_get(depsgraph)
        me = ev.to_mesh()
        try:
            me.calc_loop_triangles()
            nv = len(me.vertices)
            if nv == 0 or len(me.loop_triangles) == 0:
                continue
            co = np.empty(nv * 3, np.float64)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            mw = np.array(ev.matrix_world)
            co = co @ mw[:3, :3].T + mw[:3, 3]
            t = np.empty(len(me.loop_triangles) * 3, np.int64)
            me.loop_triangles.foreach_get("vertices", t)
            verts.append(co)
            tris.append(t.reshape(-1, 3) + offset)
            offset += nv
        finally:
            ev.to_mesh_clear()
    if not verts:
        raise DetectError("Select the character's meshes first.")
    return np.concatenate(verts), np.concatenate(tris)
