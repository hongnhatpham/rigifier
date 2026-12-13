"""Blend weights fitted to practice poses: the weight step of SSDR / DemBones, with the example
meshes generated instead of supplied.

Bone heat places each blend by distance and sight lines, never by the pose the skin will take, so
under linear blend skinning a raised arm pinches its armpit, a bent hip tears its seat and a bent
knee crumples. Here, for a dozen practice poses built from the bones' own axes:

1. a target shape: skin outside the blend zones moves rigidly with its bone, and each zone settles
   between those as rigidly as it can (as-rigid-as-possible: a best rotation per point, then a
   sparse Laplacian system solved by conjugate gradient);
2. each zone point's weights over its few candidate bones (non-negative, summing to one) that
   best reproduce its target positions across all poses, pulled toward its neighbours' weights.

Bones that every practice pose moves together (a hand and its fingers, the head on the chest) act
as one group: the poses cannot tell them apart, so their split keeps bone heat's. Where the fitted
weights crease the skin in more practice poses than bone heat's did, bone heat's stay.

Coarse game meshes are left alone: a few rings carry a whole joint there, and the solve moved
their blends a ring too far down the limb (seams of separate pieces tore at the hips).

`untear` then checks the finished weights of loose pieces and coarse bodies in the practice poses
plus a few one-sided ones, and eases the weight jumps that would still tear an edge.
"""

from __future__ import annotations

import time

import numpy as np

from .skeleton import ROLE, SWING, swing_pole

# A point is in a blend zone when no bone group holds more than this (then two rings around).
# Wider zones (0.97) let the solve pull blends away from where bone heat put them: realistic bodies
# lost their raised arms' armpits and the T-pose bodies crumpled more in squat and sit.
ZONE = 0.7
RINGS = 2  # rings around the zones that are solved too, at typical density
EDGE = 0.0077  # that typical edge length, as a share of height (skin.EDGE)
COARSE = 1.5  # meshes whose edges are this much longer than typical are left alone
LAM = 0.002  # pull toward the neighbours' weights, per pose
CANDIDATES = 6  # groups each zone point is solved over
ARAP_ITERS = 4  # local-global rounds for the target shapes
CG_FIRST, CG_NEXT = 60, 20  # conjugate gradient steps in the first round and the next ones
SOLVE_ITERS = 4  # rounds of the weight solve (each refreshes the neighbours' pull)
GUARD_RINGS = 2  # rings over which bone heat's weights blend back in where the fit creased more
SHORT = 0.4  # an edge under this share of the mean length of the edges around it is two points on one spot


# --- the skeleton ------------------------------------------------------------------------------


class Skeleton:
    """Rest frames of every bone of a rig in world space, and forward kinematics."""

    def __init__(self, rig):
        mw = np.array(rig.matrix_world)
        bones = list(rig.data.bones)
        self.names = [b.name for b in bones]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.role = {str(b.get(ROLE, b.name)): i for i, b in enumerate(bones)}
        self.parent = [self.index[b.parent.name] if b.parent else -1 for b in bones]
        self.rest = np.array([mw @ np.array(b.matrix_local) for b in bones])
        self.head = np.array([mw[:3, :3] @ np.array(b.head_local) + mw[:3, 3] for b in bones])
        self.tail = np.array([mw[:3, :3] @ np.array(b.tail_local) + mw[:3, 3] for b in bones])
        self.inv_rest = np.linalg.inv(self.rest)
        order, seen = [], set()

        def visit(i):
            if i not in seen:
                if self.parent[i] >= 0:
                    visit(self.parent[i])
                seen.add(i)
                order.append(i)

        for i in range(len(bones)):
            visit(i)
        self.order = order
        # Shoulder helpers (controls.py): an aim from the pole (skeleton.swing_pole) turns SWING of
        # the way toward the upper arm's tail; the helper points where it carries the halfway tip.
        # The upper arm cancels roll. The forearm takes the hand's roll without its bend.
        self.twist = {}
        for side in "LR":
            for helper, driver, sign in (("upperarm_twist.", "upperarm.", -1), ("forearm_twist.", "hand.", 1)):
                if helper + side in self.role and driver + side in self.role:
                    self.twist[self.role[helper + side]] = self.role[driver + side], sign
        self.swing = {}
        for r, i in self.role.items():
            if r.startswith("upperarm_swing.") and f"upperarm.{r[-1]}" in self.role:
                rest = np.array(bones[i].matrix_local)  # rig space, as controls.py builds it
                neck = bones[self.role["head"]].head_local if "head" in self.role else None
                pole = mw[:3, :3] @ np.array(swing_pole(r[-1], rest[:3, 3], neck))
                self.swing[i] = (self.role[f"upperarm.{r[-1]}"], pole / max(np.linalg.norm(pole), 1e-12))

        self.skirt = {r: i for r, i in self.role.items() if r.startswith("skirt_")}

    def axis(self, i, k):
        a = self.rest[i, :3, k]
        return a / max(np.linalg.norm(a), 1e-12)

    def posed(self, local):
        """Posed frames (bones x 4 x 4, world) for local rotations {bone index: 3x3}."""
        skirt_rot = {}
        if self.skirt and "thigh.L" in self.role and "thigh.R" in self.role:
            def _eul_xz(M):
                if M is None:
                    return 0.0, 0.0
                # XYZ Euler: R = Rz @ Ry @ Rx -> R[2,1] = sin(x)*cos(y), R[2,2] = cos(x)*cos(y),
                # R[1,0] = sin(z)*cos(y), R[0,0] = cos(z)*cos(y)
                rx = float(np.arctan2(M[2, 1], M[2, 2]))
                rz = float(np.arctan2(M[1, 0], M[0, 0]))
                return rx, rz

            lx, lz = _eul_xz(local.get(self.role["thigh.L"]))
            rx, rz = _eul_xz(local.get(self.role["thigh.R"]))
            sx, _ = _eul_xz(local.get(self.role.get("shin.L")))
            sy, _ = _eul_xz(local.get(self.role.get("shin.R")))
            front = max(lx, rx, 0.)
            spread = .4 * (max(lz, 0.) + min(rz, 0.))
            back = .35 * max(0., min(lx, rx)) + min(0., lx + .75 * sx, rx + .75 * sy)
            tuck = min(0., lx + sx - back, rx + sy - back)
            spec = {
                "skirt_front_01": (front, spread),
                "skirt_front_02": (max(-1.9 * front, .55 * min(0., sx, sy) - .3 * front), 0.),
                "skirt_back_01": (back, spread),
                "skirt_back_02": (-.65 * max(back, 0.) + .65 * tuck, 0.),
            }
            for side, x, z, knee, sign in (("L", lx, max(lz, 0.), sx, 1), ("R", rx, min(rz, 0.), sy, -1)):
                upper = max(x, .6 * x) + .05 * front + .35 * min(0., max(0., x) + .65 * knee)
                flare = .15 * max(0., lz, -rz) + max(.23 * x, -.3 * knee - .25 * x, 0.)
                outward = 1.2 * z + sign * flare
                lower = max(-1.9 * max(upper, .7), .75 * min(0., knee) - .25 * max(0., upper))
                spec["skirt_side_01." + side] = (upper, outward)
                spec["skirt_side_02." + side] = (lower, 0.)
            for sr, (ex, ez) in spec.items():
                if sr in self.skirt and (abs(ex) > 1e-9 or abs(ez) > 1e-9):
                    x, z = _rotation(0, ex), _rotation(2, ez)
                    skirt_rot[self.skirt[sr]] = x @ z if sr.startswith("skirt_side_01.") else z @ x
        out = np.zeros((len(self.names), 4, 4))
        for i in self.order:
            R = np.eye(4)
            if i in local:
                R[:3, :3] = local[i]
            elif i in skirt_rot:
                R[:3, :3] = skirt_rot[i]
            elif i in self.twist:
                driver, sign = self.twist[i]
                if driver in local:
                    R[:3, :3] = _rotation(1, sign * _twist(local[driver]))
            p = self.parent[i]
            base = self.rest[i] if p < 0 else out[p] @ self.inv_rest[p] @ self.rest[i]
            out[i] = base @ R
        for i, (u, pole) in self.swing.items():
            p = self.parent[i]
            turn = (out[p] @ self.inv_rest[p])[:3, :3] if p >= 0 else np.eye(3)
            pole = turn @ pole  # the aim and its tip ride the clavicle
            y = out[i, :3, 1] / max(np.linalg.norm(out[i, :3, 1]), 1e-12)
            mid = pole + turn @ self.axis(i, 1)
            mid = mid / max(np.linalg.norm(mid), 1e-12)
            want = (out[u] @ self.inv_rest[u] @ np.r_[self.tail[u], 1.0])[:3] - out[i, :3, 3]
            tip = _toward(pole, want, SWING) @ mid
            out[i, :3, :3] = _toward(y, tip, 1.0) @ out[i, :3, :3]
        return out

    def skinning(self, local):
        """Skinning matrices (bones x 4 x 4, world): rest to posed."""
        return self.posed(local) @ self.inv_rest


def _toward(a, b, share):
    """The rotation turning unit direction a `share` of the shortest way toward direction b."""
    b = b / max(np.linalg.norm(b), 1e-12)
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis), float(np.clip(a @ b, -1.0, 1.0))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        # Opposite: any axis across a turns it the whole way (the rig keeps this out of reach).
        axis = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        s = np.linalg.norm(axis)
    k = axis / s
    ang = share * np.arctan2(s, c)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _twist(R):
    """The turn of rotation R about its own Y axis (swing-twist), in radians."""
    w = np.sqrt(max(1.0 + R[0, 0] + R[1, 1] + R[2, 2], 0.0)) / 2
    if w < 1e-6:
        return np.pi
    return 2 * np.arctan2((R[0, 2] - R[2, 0]) / (4 * w), w)


def _rotation(k, angle):
    """Rotation about local axis k (0 X, 1 Y, 2 Z)."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.eye(3)
    a, b = [(1, 2), (2, 0), (0, 1)][k]
    R[a, a], R[a, b], R[b, a], R[b, b] = c, -s, s, c
    return R


def _axis_angle(axis, angle):
    """Rodrigues rotation matrix about arbitrary unit axis by `angle` radians."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / max(float(np.linalg.norm(k)), 1e-12)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _turn(sk, i, k, degrees, want):
    """A local rotation of bone i about its axis k by `degrees`, signed so its tail sets off toward
    the world direction `want`."""
    moves = np.cross(sk.axis(i, k), sk.tail[i] - sk.head[i])
    return _rotation(k, np.radians(degrees) * (1.0 if moves @ want >= 0 else -1.0))


def _outward(sk, i):
    """Sideways, away from the body's middle."""
    centre = sk.head[sk.role["pelvis"]] if "pelvis" in sk.role else sk.head[0]
    return np.array([np.sign(sk.head[i][0] - centre[0]) or 1.0, 0.0, 0.0])


def _perp(v, d):
    d = d / max(np.linalg.norm(d), 1e-12)
    v = v - (v @ d) * d
    return v / max(np.linalg.norm(v), 1e-12)


UP, FRONT, BACK = np.array([0, 0, 1.0]), np.array([0, -1.0, 0]), np.array([0, 1.0, 0])


def practice(sk):
    """The practice poses, each {bone index: local rotation}, built from the bones' own axes (bones
    bend about local X; Z is the roll target): shoulders raised 60, 120 and 160 degrees with the
    clavicle taking a third, arms forward 90 and back 45, hips bent 60 and 110 and spread 45,
    elbows and knees bent 130, the spine twisted 40 each way. Both sides at once."""
    r = sk.role
    poses = []

    def sided(fn):
        pose = {}
        for s in ("L", "R"):
            fn(pose, s)
        if pose:
            poses.append(pose)

    def raise_arm(deg):
        def fn(pose, s):
            c, u = r.get(f"clavicle.{s}"), r.get(f"upperarm.{s}")
            if u is None:
                return
            if c is not None:
                pose[c] = _turn(sk, c, 0, deg / 3, UP)
            want = _perp(_outward(sk, u) + UP, sk.tail[u] - sk.head[u])
            pose[u] = _turn(sk, u, 2, deg * (2 / 3 if c is not None else 1), want)
        return fn

    def swing(bone, k, deg, want):
        def fn(pose, s):
            i = r.get(f"{bone}.{s}")
            if i is not None:
                pose[i] = _turn(sk, i, k, deg, want(i) if callable(want) else want)
        return fn

    for deg in (60, 120, 160):
        sided(raise_arm(deg))
    sided(swing("upperarm", 0, 90, FRONT))
    sided(swing("upperarm", 0, 45, BACK))
    sided(swing("thigh", 0, 60, FRONT))
    sided(swing("thigh", 0, 110, FRONT))
    sided(swing("thigh", 2, 45, lambda i: _outward(sk, i)))
    sided(swing("forearm", 0, 130, FRONT))
    sided(swing("shin", 0, 130, BACK))  # apart from the elbows: bent together they hid each other
    spine = [r[n] for n in ("spine_01", "spine_02", "spine_03") if n in r]
    if spine:
        for sign in (1, -1):
            poses.append({i: _rotation(1, np.radians(sign * 40 / len(spine))) for i in spine})
    return poses


def checks(sk):
    """Poses to check finished skin for tears in: the practice poses, each thigh swung forward 90
    and out 45 on its own (both at once hide a seam down the middle of the seat), and the head
    turned 60 each way and nodded 40, the neck taking a third."""
    r = sk.role
    poses = practice(sk)
    for s in ("L", "R"):
        i = r.get(f"thigh.{s}")
        if i is not None:
            poses.append({i: _turn(sk, i, 0, 90, FRONT)})
            poses.append({i: _turn(sk, i, 2, 60, _outward(sk, i))})
    neck, head = r.get("neck"), r.get("head")
    for k, deg in ((1, 60), (1, -60), (0, 40)):
        pose = {}
        if neck is not None:
            pose[neck] = _rotation(k, np.radians(deg / 3))
        if head is not None:
            pose[head] = _rotation(k, np.radians(deg * (2 / 3 if neck is not None else 1)))
        if pose:
            poses.append(pose)
    # Low-clavicle overhead raise (clavicle 15 deg, upperarm raised 70 deg above horizon) and
    # combined reach pose (arm forward + elbow bent + forearm/wrist twist): match real animation
    # extremes that high-clavicle practice raises or isolated bends miss.
    raise_low = {}
    for s in ("L", "R"):
        c, u = r.get(f"clavicle.{s}"), r.get(f"upperarm.{s}")
        if u is None:
            continue
        if c is not None:
            raise_low[c] = _turn(sk, c, 0, 15, UP)
        d = sk.tail[u] - sk.head[u]
        d = d / max(np.linalg.norm(d), 1e-12)
        below = float(np.degrees(np.arcsin(np.clip(-d[2], -1.0, 1.0))))
        want = _perp(_outward(sk, u) + UP, sk.tail[u] - sk.head[u])
        raise_low[u] = _turn(sk, u, 2, below + 70.0, want)
    if raise_low:
        poses.append(raise_low)
    reach = {}
    for s, sign in (("L", 1), ("R", -1)):
        u, fa, ha = r.get(f"upperarm.{s}"), r.get(f"forearm.{s}"), r.get(f"hand.{s}")
        if u is not None:
            d = sk.tail[u] - sk.head[u]
            d = d / max(np.linalg.norm(d), 1e-12)
            below = float(np.degrees(np.arcsin(np.clip(-d[2], -1.0, 1.0))))
            lift = _turn(sk, u, 2, below, _perp(_outward(sk, u) + UP, d))
            ax_z = sk.rest[u][:3, :3].T @ UP
            swing = _axis_angle(ax_z, np.radians(-sign * 75.0))
            reach[u] = swing @ lift
        if fa is not None:
            reach[fa] = _rotation(0, np.radians(-95))
        if ha is not None:
            reach[ha] = _rotation(1, np.radians(sign * 80)) @ _rotation(0, np.radians(30))
    if reach:
        poses.append(reach)
    # Squat with ankle dorsiflexion (shin leans forward over planted foot): catches shoe/ankle tears
    # missed when thigh and shin are bent in isolation without foot counter-rotation.
    squat = {}
    for s in ("L", "R"):
        th, sh, ft = r.get(f"thigh.{s}"), r.get(f"shin.{s}"), r.get(f"foot.{s}")
        if th is not None:
            squat[th] = _turn(sk, th, 0, 75, FRONT)
        if sh is not None:
            squat[sh] = _turn(sk, sh, 0, 105, BACK)
        if ft is not None:
            squat[ft] = _turn(sk, ft, 0, 35, UP)
    if squat:
        poses.append(squat)
    return poses


# --- mesh helpers ------------------------------------------------------------------------------


def _edges(T):
    if not len(T):
        return np.empty((0, 2), np.int64)
    n = int(T.max()) + 1
    a, b = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).T
    ids = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    return np.column_stack(np.divmod(np.unique(ids), n))


def _cot_weights(V, T, e, n):
    """Cotangent weights per undirected edge e (rows i < j), kept positive and within reason (a
    decimated mesh has slivers)."""
    w = np.zeros(len(e))
    key = e[:, 0] * n + e[:, 1]
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # the angle at c faces edge (a, b)
        u, v = V[T[:, a]] - V[T[:, c]], V[T[:, b]] - V[T[:, c]]
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-20)
        ij = np.sort(T[:, [a, b]], 1)
        k = np.searchsorted(key, ij[:, 0] * n + ij[:, 1])
        w += np.bincount(k, weights=0.5 * cot, minlength=len(e))
    med = float(np.median(w[w > 0])) if (w > 0).any() else 1.0
    return np.clip(w, 0.05 * med, 20 * med)


def _grow(mask, e, n):
    m = mask.copy()
    for _ in range(n):
        g = m.copy()
        g[e[m[e[:, 0]], 1]] = True
        g[e[m[e[:, 1]], 0]] = True
        m = g
    return m


def _neighbour_mean(X, e):
    """Mean of each point's neighbours' rows (its own where it has none)."""
    n = len(X)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    cnt = np.bincount(src, minlength=n).astype(float)
    acc = np.stack([np.bincount(src, weights=X[dst, j], minlength=n) for j in range(X.shape[1])], 1)
    out = X.copy()
    has = cnt > 0
    out[has] = acc[has] / cnt[has, None]
    return out


def _cg(matvec, b, x, diag, iters, tol=1e-6):
    """Conjugate gradient on every column at once, Jacobi-preconditioned."""
    r = b - matvec(x)
    z = r / diag[:, None]
    p = z.copy()
    rz = (r * z).sum(0)
    stop = tol * np.maximum(np.linalg.norm(b, axis=0), 1e-30)
    for _ in range(iters):
        if (np.linalg.norm(r, axis=0) <= stop).all():
            break
        Ap = matvec(p)
        alpha = rz / np.maximum((p * Ap).sum(0), 1e-300)
        x += alpha * p
        r -= alpha * Ap
        z = r / diag[:, None]
        rz2 = (r * z).sum(0)
        p = z + (rz2 / np.maximum(rz, 1e-300)) * p
        rz = rz2
    return x


# --- target shapes -----------------------------------------------------------------------------


def arap(V, X, free, e, w, iters):
    """As-rigid-as-possible: move the `free` rows of X (points x 3, posed) so every edge keeps its
    rest shape (V) as well as a rotation per point allows; the other rows stay put. e, w: the
    undirected edges and their weights."""
    n = len(V)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    ww = np.concatenate([w, w])
    fi = np.flatnonzero(free)
    if not len(fi):
        return X
    loc = np.full(n, -1)
    loc[fi] = np.arange(len(fi))
    rot = np.zeros(n, bool)  # rotations are needed at free points and their neighbours
    rot[fi] = True
    rot[dst[free[src]]] = True
    sel = rot[src]
    rs, rd, rw = src[sel], dst[sel], ww[sel]
    r0 = V[rs] - V[rd]
    ri = np.flatnonzero(rot)
    # The free block of the Laplacian as sorted directed edges, and fixed neighbours' pull.
    ff = free[src] & free[dst]
    fs, fd, fw = loc[src[ff]], loc[dst[ff]], ww[ff]
    o = np.argsort(fs, kind="stable")
    fs, fd, fw = fs[o], fd[o], fw[o]
    starts = np.searchsorted(fs, np.arange(len(fi)))
    nonempty = np.bincount(fs, minlength=len(fi)) > 0
    deg = np.bincount(src, weights=ww, minlength=n)[fi]
    eps = 1e-4 * float(np.median(deg))
    diag = deg + eps
    fx = free[src] & ~free[dst]
    xs, xd, xw = loc[src[fx]], dst[fx], ww[fx]

    def matvec(x):
        y = diag[:, None] * x
        if len(fs):
            y[nonempty] -= np.add.reduceat(fw[:, None] * x[fd], starts[nonempty], axis=0)
        return y

    anchor = X[fi].copy()  # a zone touching nothing fixed stays where it started (eps is tiny)
    pull = np.stack([np.bincount(xs, weights=xw * X[xd, a], minlength=len(fi)) for a in range(3)], 1)
    R = np.tile(np.eye(3), (n, 1, 1))
    for it in range(iters):
        d = X[rs] - X[rd]
        S = np.zeros((n, 3, 3))
        for a in range(3):
            for b in range(3):
                S[:, a, b] = np.bincount(rs, weights=rw * r0[:, a] * d[:, b], minlength=n)
        U, _, Vt = np.linalg.svd(S[ri])
        Rk = np.swapaxes(Vt, 1, 2) @ np.swapaxes(U, 1, 2)
        bad = np.linalg.det(Rk) < 0
        if bad.any():
            U[bad, :, 2] *= -1
            Rk[bad] = np.swapaxes(Vt[bad], 1, 2) @ np.swapaxes(U[bad], 1, 2)
        R[ri] = Rk
        sel_f = free[rs]
        Rs = R[rs[sel_f]] + R[rd[sel_f]]
        re = 0.5 * rw[sel_f, None] * np.einsum("mab,mb->ma", Rs, r0[sel_f])
        b = np.stack([np.bincount(loc[rs[sel_f]], weights=re[:, a], minlength=len(fi)) for a in range(3)], 1)
        b += pull + eps * anchor
        X[fi] = _cg(matvec, b, X[fi].copy(), diag, CG_FIRST if it == 0 else CG_NEXT)
    return X


# --- weights -----------------------------------------------------------------------------------


FOLD = np.radians(40)  # a crease: two faces bending this much further than at rest


def _creases(V, T, weights, Sg):
    """For each weight set (points x groups) in `weights`: per point, how often across the poses
    (group transforms Sg) the edges around it crease."""
    n = len(V)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    f = np.tile(np.arange(len(T)), 3)
    key = e[:, 0] * n + e[:, 1]
    o = np.argsort(key, kind="stable")
    key, f, e = key[o], f[o], e[o]
    pair = np.flatnonzero(key[1:] == key[:-1])  # an edge two faces share
    f1, f2, ee = f[pair], f[pair + 1], e[pair]

    def angle(X):
        fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        return np.arccos(np.clip((fn[f1] * fn[f2]).sum(1), -1.0, 1.0))

    ang0 = angle(V)
    hom = np.c_[V, np.ones(n)]
    K = Sg.shape[1]
    out = [np.zeros(n) for _ in weights]
    for p in range(len(Sg)):
        carried = (hom @ Sg[p, :, :3, :].transpose(2, 0, 1).reshape(4, -1)).reshape(n, K, 3)
        for C, bad in zip(weights, out):
            bad += np.bincount(ee[angle(np.einsum("nk,nka->na", C, carried)) - ang0 > FOLD].ravel(), minlength=n)
    return out


def _simplex_qp(H, g, valid):
    """min c'Hc - 2g'c over c >= 0, sum c = 1, c zero where not `valid`; batched over rows, a few
    unknowns: every support is tried and the best feasible kept (exact: the problem is convex)."""
    n, k = g.shape
    best = np.full(n, np.inf)
    out = np.zeros((n, k))
    for m in range(1, 1 << k):
        S = [j for j in range(k) if m >> j & 1]
        ok = valid[:, S].all(1)
        if not ok.any():
            continue
        s, rows = len(S), np.flatnonzero(ok)
        A = np.zeros((len(rows), s + 1, s + 1))
        A[:, :s, :s] = 2 * H[rows][:, S][:, :, S]
        A[:, :s, s] = 1.0
        A[:, s, :s] = 1.0
        rhs = np.zeros((len(rows), s + 1))
        rhs[:, :s] = 2 * g[rows][:, S]
        rhs[:, s] = 1.0
        sol = np.linalg.solve(A, rhs[..., None])[..., 0][:, :s]
        c = np.zeros((len(rows), k))
        c[:, S] = sol
        val = np.einsum("ij,ijk,ik->i", c, H[rows], c) - 2 * (g[rows] * c).sum(1)
        take = (sol >= -1e-9).all(1) & (val < best[rows])
        best[rows[take]] = val[take]
        out[rows[take]] = np.clip(c[take], 0.0, None)
    out[~np.isfinite(best), 0] = 1.0
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


def fit(V, T, W, rig, names, height, report=None, guard_collapse=False):
    """Weights W (points x bones in `names`) on the mesh (V, T) refitted in their blend zones to
    target shapes over the practice poses. Returns new weights; W is left alone."""
    t0 = time.time()
    sk = Skeleton(rig)
    poses = practice(sk)
    if not poses or len(V) == 0 or len(T) == 0:
        return W
    cols = [sk.index[n] for n in names]
    S = np.array([sk.skinning(p)[cols] for p in poses])  # poses x bones x 4 x 4
    # Bones every pose moves together form one group.
    key = np.concatenate([np.round(S[:, :, :3, :3], 6).transpose(1, 0, 2, 3).reshape(len(cols), -1),
                          np.round(S[:, :, :3, 3] / max(height, 1e-9), 6).transpose(1, 0, 2).reshape(len(cols), -1)], 1)
    _, first, cls = np.unique(key, axis=0, return_index=True, return_inverse=True)
    cls = cls.ravel()
    K = len(first)
    onehot = np.zeros((len(cols), K))
    onehot[np.arange(len(cols)), cls] = 1.0
    C = W @ onehot
    has = W.sum(1) > 0
    n = len(V)
    e = _edges(T)
    # Rings reach the same share of the body at any density: on a coarse game mesh two rings would
    # spread a joint's bend down half the limb.
    edge = float(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean()) / max(height, 1e-9)
    if edge > COARSE * EDGE:
        return W
    rings = int(round(RINGS * min(1.0, EDGE / max(edge, 1e-9))))
    core = has & (C.max(1) < ZONE)
    zone = _grow(core, e, rings) & has
    if not zone.any():
        return W
    # Work on the zones and two rings around them (for rotations, and their edges).
    act = _grow(zone, e, 2)
    ai = np.flatnonzero(act)
    loc = np.full(n, -1)
    loc[ai] = np.arange(len(ai))
    ea = loc[e[act[e[:, 0]] & act[e[:, 1]]]]
    Ta = loc[T[act[T].all(1)]]
    c0 = V[ai].mean(0)
    Va = (V[ai] - c0) / height  # in heights, centred
    Sg = S[:, first].copy()  # one transform per group, in the same units
    Sg[:, :, :3, 3] = (Sg[:, :, :3, 3] + Sg[:, :, :3, :3] @ c0 - c0) / height
    Ca = C[ai] / np.maximum(C[ai].sum(1, keepdims=True), 1e-12)
    hom = np.c_[Va, np.ones(len(Va))]
    w = _cot_weights(Va, Ta, ea, len(ai)) if len(Ta) else np.ones(len(ea))
    za = zone[ai]
    # Which groups each point's neighbourhood holds (to find where a pose bends the zone).
    near = Ca
    for _ in range(max(rings, 1)):
        near = _neighbour_mean(near, ea)
    used = (near > 1e-4) | (Ca > 1e-4)
    targets = np.zeros((len(poses), len(ai), 3))
    moved = 0
    for p in range(len(poses)):
        carried = (hom @ Sg[p, :, :3, :].transpose(2, 0, 1).reshape(4, -1)).reshape(len(ai), K, 3)
        X = np.einsum("nk,nka->na", Ca, carried)  # linear blend skinning with the weights so far
        # Groups that this pose moves alike count as one: only where they part is the zone free.
        _, pc = np.unique(np.round(Sg[p, :, :3, :].reshape(K, -1), 6), axis=0, return_inverse=True)
        pc = pc.ravel()
        lo = np.where(used, pc[None, :], K).min(1)
        hi = np.where(used, pc[None, :], -1).max(1)
        free = za & _grow(za & (hi > lo), ea, rings)
        moved += int(free.sum())
        targets[p] = arap(Va, X, free, ea, w, ARAP_ITERS) if free.any() else X
    t_shapes = time.time() - t0
    # The weight solve, per zone point, over its likeliest groups: more than the 4 it keeps, or at
    # the middle of the body one thigh would win by a hair of asymmetry and a lifted leg tore there.
    zi = np.flatnonzero(za)
    likely = 0.5 * near + 0.5 * Ca
    k = min(CANDIDATES, K)
    cand = np.argsort(-likely[zi], 1)[:, :k]
    valid = np.take_along_axis(likely[zi], cand, 1) > 1e-4
    valid[:, 0] = True
    Q = np.zeros((len(zi), k, len(poses), 3))
    for j in range(k):
        Q[:, j] = np.einsum("pzab,zb->zpa", Sg[:, cand[:, j], :3, :], hom[zi])
    # Every pose counts alike: a big pose's misses are big, and would decide every blend.
    size = np.sqrt(((targets - Va[None]) ** 2).sum(2).mean(1))
    pw = 1.0 / np.maximum(size, 1e-6)
    pw /= pw.mean()
    Q = (Q * pw[None, None, :, None]).reshape(len(zi), k, -1)
    tgt = (targets[:, zi].transpose(1, 0, 2) * pw[None, :, None]).reshape(len(zi), -1)
    lam = LAM * len(poses)
    H = np.einsum("zcm,zdm->zcd", Q, Q) + lam * np.eye(k)[None]
    h = np.einsum("zcm,zm->zc", Q, tgt)
    cur = Ca.copy()
    for _ in range(SOLVE_ITERS):
        bar = _neighbour_mean(cur, ea)[zi]
        c = _simplex_qp(H, h + lam * np.take_along_axis(bar, cand, 1), valid)
        row = np.zeros((len(zi), K))
        np.put_along_axis(row, cand, c, 1)
        cur[zi] = row
    kept = 0
    if len(Ta):
        # Never crease worse than bone heat did: where the fitted weights fold the skin around a
        # point in more practice poses than the old ones, the old ones stay (blended in over a
        # couple of rings, so the two meet without a seam). Collapse is left to the fit: guarding
        # it too undid the hips' gains (generated_tnc's seat tore again).
        new, old = _creases(Va, Ta, (cur, Ca), Sg)
        # One point creasing more amid neighbours that crease less is no worse a blend: kept as it
        # was among refitted neighbours, it stood out as a step that tore the seat in sit.
        ring = _neighbour_mean(np.c_[new, old], ea)
        worse = (new > old) & (ring[:, 0] >= ring[:, 1])
        if guard_collapse:
            # In repin refits, also refuse any refitted point where faces newly collapse under
            # COLLAPSE * rest_area across practice poses compared to the transported weights Ca.
            a0 = _areas(Va[None], Ta)[0]
            hom = np.c_[Va, np.ones(len(Va))]
            col_new = np.zeros(len(Va))
            col_old = np.zeros(len(Va))
            for p_i in range(len(Sg)):
                carried = (hom @ Sg[p_i, :, :3, :].transpose(2, 0, 1).reshape(4, -1)).reshape(len(Va), K, 3)
                xn = np.einsum("nk,nka->na", cur, carried)
                xo = np.einsum("nk,nka->na", Ca, carried)
                bn = _areas(xn[None], Ta)[0] < COLLAPSE * a0
                bo = _areas(xo[None], Ta)[0] < COLLAPSE * a0
                if bn.any():
                    col_new += np.bincount(Ta[bn].ravel(), minlength=len(Va))
                if bo.any():
                    col_old += np.bincount(Ta[bo].ravel(), minlength=len(Va))
            worse |= (col_new > col_old)
        keep = worse.astype(float)
        for _ in range(GUARD_RINGS):
            keep = np.maximum(keep, _neighbour_mean(keep[:, None], ea)[:, 0])
        cur = (1.0 - keep[:, None]) * cur + keep[:, None] * Ca
        kept = int(worse[zi].sum())
    # Back to bones: each group's share split among its bones as before, or as nearby where the
    # group is new to the point, or onto its first bone.
    Wz = W[ai[zi]]
    Wn = W[ai]
    for _ in range(max(rings, 1)):
        Wn = _neighbour_mean(Wn, ea)
    Wn = Wn[zi]
    own, nb = Wz @ onehot, Wn @ onehot
    prop = np.where(own[:, cls] > 1e-9, Wz / np.maximum(own[:, cls], 1e-12),
                    np.where(nb[:, cls] > 1e-9, Wn / np.maximum(nb[:, cls], 1e-12), 0.0))
    lone = np.zeros(len(cols))
    lone[first] = 1.0
    prop = np.where(prop @ onehot @ onehot.T > 1e-9, prop, lone[None, :])
    newW = cur[zi][:, cls] * prop
    out = W.copy()
    out[ai[zi]] = newW / np.maximum(newW.sum(1, keepdims=True), 1e-12)
    # An edge far shorter than those around it cannot carry a blend (two points almost on each other
    # belong to different rings, and their weights part by a ring's worth): its ends share theirs.
    L = np.linalg.norm(Va[ea[:, 0]] - Va[ea[:, 1]], axis=1)
    src = np.r_[ea[:, 0], ea[:, 1]]
    around = np.bincount(src, weights=np.r_[L, L], minlength=len(ai)) / np.maximum(np.bincount(src, minlength=len(ai)), 1)
    short = ea[(L < SHORT * np.minimum(around[ea[:, 0]], around[ea[:, 1]])) & za[ea[:, 0]] & za[ea[:, 1]]]
    if len(short):
        rows = out[ai]
        acc = rows.copy()
        cnt = np.ones(len(ai))
        np.add.at(acc, short[:, 0], rows[short[:, 1]])
        np.add.at(acc, short[:, 1], rows[short[:, 0]])
        np.add.at(cnt, short.ravel(), 1.0)
        out[ai] = acc / cnt[:, None]
    if report is not None:
        report(f"blends fitted to {len(poses)} practice poses: {len(zi)} of {n} points, {K} bone groups, {rings} rings, "
               f"{moved} point-poses shaped, {kept} kept as they were, {time.time() - t0:.1f} s (shapes {t_shapes:.1f} s)")
    return out


# An edge stretched past TEAR times its rest length in a check pose has its ends' weights eased
# together. 3, where the suite calls an edge torn: at 2 the eased pieces spread their bend over more
# edges and creased more than before (a pocket on the seat).
TEAR = 3.0
EASE = 0.25  # how far each end moves toward its stretched neighbours per round
EASE_ROUNDS = 60
COLLAPSE = 0.3  # a face shrunk under this share of its rest area has collapsed


def _cap_influences(W, k):
    """Keep each row's top `k` weights and renormalize to 1 (in place on a copy)."""
    if k is None or W.shape[1] <= k:
        return W
    out = W.copy()
    over = (out > 0).sum(1) > k
    if over.any():
        sub = out[over]
        idx = np.argpartition(-sub, k, axis=1)[:, :k]
        keep = np.zeros_like(sub, bool)
        np.put_along_axis(keep, idx, True, axis=1)
        sub = np.where(keep, sub, 0.0)
        s = sub.sum(1, keepdims=True)
        out[over] = np.divide(sub, s, out=np.zeros_like(sub), where=s > 0)
    return out


def _planted_leg(rig, side, values):
    """Solve the control rig's knee hinge in the plane defined by the ankle and pole."""
    from mathutils import Matrix, Vector
    from . import controls

    lower = rig.pose.bones.get("mch_shin_ik." + side)
    if not lower or not (lower.lock_ik_y and lower.lock_ik_z):
        return
    ik = next((c for c in lower.constraints if c.type == "IK" and c.pole_target == rig), None)
    bones = rig.data.bones
    if not ik or ik.pole_subtarget not in bones:
        return
    top, bottom = lower.parent.bone, lower.bone
    thigh, shin, foot = [b.matrix_local.to_3x3() for b in (top, bottom, bones["foot." + side])]
    pole = bones[ik.pole_subtarget].head_local
    u, v = top.tail_local - top.head_local, bottom.tail_local - bottom.head_local
    hips = bones["c_hips"].matrix_local.to_3x3() @ values["c_hips"][1] if "c_hips" in values else Vector()
    target = u + v - hips
    ctl = "c_foot_ik." + side
    if ctl in values:
        basis = bones[ctl].matrix_local.to_3x3()
        channel, value = values[ctl]
        if channel == "rot":
            change = foot.transposed() @ basis
            return np.eye(3), np.eye(3), np.array(change @ value.to_matrix() @ change.transposed())
        target += basis @ value

    # A sideways knee offset stays constant as the shin rotates about its local X.
    way, straight, fold = controls._rest_fold(top, bottom, pole)
    if rig.get("rf_bend_back", {}).get("leg." + side):
        way, fold = -way, -fold
    den = 2 * (shin.transposed() @ u).yz.length * bottom.length
    if den < 1e-12 or target.length < 1e-9:
        return
    cosine = (target.length_squared - u.length_squared - v.length_squared) / den
    angle = straight + way * np.arccos(np.clip(cosine, -1., 1.))
    angle = float(np.clip(angle, lower.ik_min_x, lower.ik_max_x))

    def frame(x, y):
        y = y.normalized()
        z = x.cross(y).normalized()
        return Matrix([y.cross(z), y, z]).transposed()

    # Blender aims at the pole before the knee folds. Carry that orientation along the bend.
    start = (straight if fold < 0 else 0.) + way * controls.PREBEND
    axis = thigh @ Matrix.Rotation(-ik.pole_angle, 3, 'Y').col[0]
    for step, theta in enumerate(np.linspace(start, angle, 17)):
        turn = Matrix.Rotation(float(theta), 3, 'X')
        bend = shin @ turn @ shin.transposed()
        direction = (u + bend @ v).normalized()
        if step == 0:
            reach = frame(pole - top.head_local - hips, target) @ frame(axis, direction).transposed()
        else:
            reach = reach @ direction.rotation_difference(previous).to_matrix()
        previous = direction
    if reach.determinant() < .99:
        return
    return (np.array(thigh.transposed() @ reach @ thigh), np.array(turn),
            np.array(foot.transposed() @ (reach @ bend).transposed() @ foot))


def _follow_arm(sk, rig, pose, side):
    """Follow the elbow with the clavicle, carrying the FK arm without rotating it."""
    from mathutils import Matrix, Vector
    from . import controls

    ctrl = rig.pose.bones.get("c_clavicle." + side)
    c, u = sk.role.get("clavicle." + side), sk.role.get("upperarm." + side)
    if not ctrl or not ctrl.get("follow") or u not in pose or c is None:
        return
    manual = Matrix(pose.get(c, np.eye(3)))
    x, _, z = manual.to_euler("XYZ")
    weight = ctrl["follow"] * max(0., 1. - (abs(x) + abs(z)) / controls.FOLLOW_YIELD)
    if not weight:
        return
    arm = rig.data.bones[sk.names[u]]
    basis = arm.matrix_local.to_3x3()
    rest = arm.tail_local - arm.head_local
    elbow = basis @ Matrix(pose[u]) @ basis.transposed() @ rest
    shift = Vector((0., controls.FOLLOW_FORWARD * (elbow.y - rest.y), max(0., elbow.z - max(0., rest.z))))
    clav = ctrl.bone.tail_local - ctrl.bone.head_local
    turn = clav.rotation_difference(clav + weight * shift).to_matrix()
    frame = ctrl.bone.matrix_local.to_3x3()
    rot = (frame.transposed() @ turn @ frame).to_euler("XYZ")
    limit = controls.FOLLOW_LIMIT
    rot.x, rot.z = np.clip([rot.x, rot.z], -limit, limit)
    turn = rot.to_matrix()
    pose[c] = np.array(manual @ turn)
    change = frame.transposed() @ basis
    pose[u] = np.array(change.transposed() @ turn.transposed() @ change @ Matrix(pose[u]))


def compound_poses(sk, rig):
    """Play the inspection poses on the rest skeleton without touching the artist's timeline."""
    from . import motion
    for kind in motion.TEST_POSES:
        pose = {}
        values = motion._pose(rig, kind)
        for control, (channel, value) in values.items():
            name = control.removeprefix("c_").replace("_fk.", ".")
            if channel == "rot" and name in sk.index:
                pose[sk.index[name]] = np.array(value.to_matrix())
        for side, _ in motion.SIDES:
            _follow_arm(sk, rig, pose, side)
            if kind in ("squat", "twist"):
                angles = _planted_leg(rig, side, values)
                if angles is not None:
                    for key, rot in zip(("thigh.", "shin.", "foot."), angles):
                        pose[sk.role[key + side]] = rot
                    continue
            # A free knee has no fixed axis to solve around.
            if kind == "squat" or (kind == "twist" and side == "L"):
                hip, knee = (50, 100) if kind == "squat" else (70, 110)
                for bone, angle, direction in (("thigh", hip, FRONT), ("shin", knee, BACK),
                                                ("foot", knee - hip, UP)):
                    i = sk.role.get(f"{bone}.{side}")
                    if i is not None:
                        pose[i] = _turn(sk, i, 0, angle, direction)
        yield pose
        if kind in ("step", "twist"):
            mirrored = {}
            reflection = np.diag([-1., 1., 1.])
            for i, rot in pose.items():
                stem, _, side = sk.names[i].partition(".")
                twin = sk.index.get(f"{stem}.{'L' if side == 'R' else 'R'}", i) if side else i
                change = sk.inv_rest[twin, :3, :3] @ reflection @ sk.rest[i, :3, :3]
                mirrored[twin] = change @ rot @ np.linalg.inv(change)
            yield mirrored


def _strained(S, V, W, edges, moved, lengths, tear, min_len):
    """Bound temporary memory independently of sculpt density and number of bones."""
    changed = np.flatnonzero(moved[edges[:, 0]] | moved[edges[:, 1]])
    bad = []
    for start in range(0, len(changed), 50000):
        batch = changed[start:start + 50000]
        e = edges[batch]
        use = np.abs(W[e[:, 0]] - W[e[:, 1]]).sum(1) > 1e-3
        if not use.any():
            continue
        e = e[use]
        pts, loc = np.unique(e, return_inverse=True)
        X = _carried(S, V[pts], W[pts])
        a, b = loc.reshape(-1, 2).T
        far = np.linalg.norm(X[:, a] - X[:, b], axis=2).max(0)
        bad.append(e[(far > tear * lengths[batch[use]]) & (far > min_len)])
    return np.concatenate(bad) if bad else edges[:0]


def untear(V, T, W, rig, names, mask, extra_poses=(), max_influences=None, ignore_collapse=None,
           tear=TEAR, allow_collapse=False, min_len=0.0, final=False):
    """Ease weight jumps that would tear, in place, on the points in `mask`: wherever an edge
    stretches past TEAR times its rest length in a check pose, both ends move toward each other's
    weights, round after round, until no edge does. Equal weights cannot stretch an edge, so the
    jump spreads over as many edges as the pose needs, at any mesh density: on a coarse game mesh
    a hair tuft or a collar takes the head's weights at one point and the shoulder's at the next,
    and one long edge tore when the head turned. When `max_influences` is set, each eased row stays
    within that limit inside the loop so a later top-k cut cannot reopen the tear. When
    `ignore_collapse` (bool mask over `T`) is set, inner-wall garment lining triangles do not block
    easing of outer-surface tears. When `min_len > 0`, only edges whose stretched length exceeds
    `min_len` are eased (targeting genuine visible tears). Returns how many points were eased."""
    sk = Skeleton(rig)
    cols = [sk.index[n] for n in names]
    poses = list(compound_poses(sk, rig)) if final else checks(sk)
    poses += list(extra_poses(sk) if callable(extra_poses) else extra_poses)
    S = np.array([sk.skinning(p)[cols][:, :3, :] for p in poses])  # poses x bones x 3 x 4
    t_keep = mask[T].all(1)
    Tm = T[t_keep]
    Tm_col = Tm[~ignore_collapse[t_keep]] if ignore_collapse is not None else Tm
    e = _edges(Tm)
    L0 = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    e, L0 = e[L0 > 0], L0[L0 > 0]
    eased = np.zeros(len(V), bool)
    moved = np.ones(len(V), bool)  # only edges at points that just moved can change
    for _ in range(EASE_ROUNDS):
        bad = _strained(S, V, W, e, moved, L0, tear, min_len)
        if not len(bad):
            break
        src, dst = np.r_[bad[:, 0], bad[:, 1]], np.r_[bad[:, 1], bad[:, 0]]
        u, k = np.unique(src, return_inverse=True)
        acc = np.zeros((len(u), W.shape[1]))
        np.add.at(acc, k, W[dst])
        ease = 0.16 if final else EASE
        new = _cap_influences((1 - ease) * W[u] + ease * acc / np.bincount(k)[:, None], max_influences)
        if final:
            new = np.round(new, 3)
        # Never collapse a face that held: blending two bones that turn far apart shrinks the skin
        # between them (a robot's plates folded flat when their jumps were eased).
        at = np.zeros(len(V), bool)
        at[u] = True
        tri = Tm_col[at[Tm_col].any(1)] if not allow_collapse else np.zeros((0, 3), dtype=np.int64)
        if len(tri):
            vt, lt = np.unique(tri, return_inverse=True)
            lt = lt.reshape(-1, 3)
            Wt = W[vt].copy()
            pos = np.searchsorted(vt, u)
            in_vt = (pos < len(vt)) & (vt[np.minimum(pos, len(vt) - 1)] == u)
            if in_vt.any():
                Wt[pos[in_vt]] = new[in_vt]
            a0 = _areas(V[vt][None], lt)[0]
            held = _areas(_carried(S, V[vt], W[vt]), lt) >= COLLAPSE * a0
            lost = (held & (_areas(_carried(S, V[vt], Wt), lt) < COLLAPSE * a0)).any(0)
            refuse = np.zeros(len(V), bool)
            refuse[vt[lt[lost]].ravel()] = True
            u, new = u[~refuse[u]], new[~refuse[u]]
            if not len(u):
                break
        W[u] = new
        eased[u] = True
        moved[:] = False
        moved[u] = True
    return int(eased.sum())


def _carried(S, P, W):
    """Points P with weights W (rows) under linear blend skinning in every pose: poses x points x 3.
    Each point's matrices are blended first (one matrix product), then it moves once per pose."""
    cols = np.flatnonzero(W.any(0))
    M = (W[:, cols] @ S[:, cols].transpose(1, 0, 2, 3).reshape(len(cols), -1)).reshape(len(P), len(S), 3, 4)
    X = (M[..., :3] * P[:, None, None, :]).sum(3) + M[..., 3]
    return X.transpose(1, 0, 2)


def _areas(X, T):
    """Triangle areas per pose: X poses x points x 3, T triangles into those points."""
    return 0.5 * np.linalg.norm(np.cross(X[:, T[:, 1]] - X[:, T[:, 0]], X[:, T[:, 2]] - X[:, T[:, 0]]), axis=2)
