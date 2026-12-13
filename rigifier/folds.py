"""Ease cloth and skin folds inside the rig's weight budget."""

from __future__ import annotations

import numpy as np

from . import fit


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _length(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v / np.maximum(_length(v), 1e-12)[:, None]


def _pairs(T, n):
    """Edges with two consistently wound triangles, followed by their opposite vertices."""
    sides = np.concatenate([T, T[:, [1, 2, 0]], T[:, [2, 0, 1]]])
    a, b = sides[:, :2].T
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    order = np.argsort(key)
    start = np.flatnonzero(np.diff(key[order], prepend=-1))
    i = start[np.diff(start, append=len(order)) == 2]
    f, g = sides[order[i]], sides[order[i + 1]]
    both = (f[:, 0] == g[:, 1]) & (f[:, 2] != g[:, 2])
    return np.column_stack([f[both], g[both, 2]])


def _bend(X, pairs, gradient=False):
    """Signed dihedral angle and its derivative at each of the four vertices."""
    a, b, c, d = (X[i] for i in pairs.T)
    e, u, v = b - a, c - a, d - a
    p, q = np.cross(e, u), np.cross(v, e)
    angle = np.arctan2(_dot(np.cross(p, q), _unit(e)), _dot(p, q))
    if not gradient:
        return angle
    length = _length(e)
    gc = -p * (length / np.maximum(_dot(p, p), 1e-18))[:, None]
    gd = -q * (length / np.maximum(_dot(q, q), 1e-18))[:, None]
    gb = -(gc * _dot(e, u)[:, None] + gd * _dot(e, v)[:, None]) / np.maximum(length**2, 1e-18)[:, None]
    return angle, np.stack([-gb - gc - gd, gb, gc, gd], axis=1)


def _area(X, T, gradient=False):
    a, b, c = (X[i] for i in T.T)
    face = np.cross(b - a, c - a)
    if not gradient:
        return _length(face)
    n = _unit(face)
    return _length(face), np.stack([np.cross(b - c, n), np.cross(c - a, n), np.cross(a - b, n)], axis=1)


def _pinched(P, T, W, S, soft):
    """On a sculpt, scan slices of the surface and solve only around compressed faces."""
    faces = T[soft[T].any(1)]
    loss = np.zeros(len(P))
    for start in range(0, len(faces), 40000):
        tri = faces[start:start + 40000]
        rows, local = np.unique(tri, return_inverse=True)
        local = local.reshape(-1, 3)
        rest = _area(P, tri)
        poses = fit._carried(S, P[rows], W[rows])
        smallest = np.minimum.reduce([_area(X, local) for X in poses])
        np.maximum.at(loss, tri, (.41 * rest - smallest)[:, None])
    seed = loss > 0
    patch = np.zeros(len(P), bool)
    patch[faces[seed[faces].any(1)]] = True
    patch &= soft
    if patch.sum() > 60000:
        # Prioritize folds with the greatest loss of surface area.
        score = loss.copy()
        np.maximum.at(score, faces, (.5 * loss[faces].max(1))[:, None])
        rows = np.flatnonzero(patch)
        patch[rows[np.argpartition(-score[rows], 60000)[60000:]]] = False
    return patch


def _restore_blend(P, T, W, soft, pinched):
    """Recover a sculpt's crease where interpolation spread the bend over too much skin."""
    from . import skin

    faces = T[soft[T].any(1)]
    edges = fit._edges(faces)
    lengths = _length(P[edges[:, 0]] - P[edges[:, 1]])
    rings = min(16, round(2 * fit.EDGE / max(np.median(lengths), 1e-9)))
    if rings < 3:
        return False
    nearby = pinched
    fade = np.zeros(len(P))
    for _ in range(rings):
        fade[nearby] += 1. / rings
        nearby = fit._grow(nearby, edges, 1)
    region = (fade > 0) & soft
    w = W[region]
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    # Preserve complex blends where several independent bones share the surface.
    pair = np.partition(w, -2, axis=1)[:, -2:].sum(1)
    strength = .7 * skin._smooth((pair - .84) / .15) * skin._smooth(fade[region])
    W[region] = w + strength[:, None] * (skin._smooth(w) - w)
    skin._relax(W, faces, region, 3, e=edges)
    smooth = np.where(w > 0, W[region], 0.)
    W[region] = smooth / np.maximum(smooth.sum(1, keepdims=True), 1e-12)
    return True


def _patches(P, T, W, S, cols, free):
    """Keep a collar around each crease so the next row can't simply fold in its place."""
    n = len(P)
    edges = fit._edges(T)
    pairs = _pairs(T, n)
    max_angle = abs(_bend(P, pairs)) + np.radians(7)
    area = _area(P, T)
    span = np.maximum(_length(P[edges[:, 0]] - P[edges[:, 1]]), .0016)
    for s, X in zip(S, fit._carried(S, P, W)):
        seed = np.zeros(n, bool)
        seed[pairs[abs(_bend(X, pairs)) > max_angle]] = True
        seed[T[_area(X, T) < .37 * area]] = True
        seed[edges[_length(X[edges[:, 0]] - X[edges[:, 1]]) > 2 * span]] = True
        if not seed.any():
            continue
        near = fit._grow(seed, edges, 1) & free.any(axis=1)
        b, f, e = (near[geom].any(axis=1) for geom in (pairs, T, edges))
        points, local = np.unique(np.r_[pairs[b].ravel(), T[f].ravel(), edges[e].ravel()]), np.empty(n, np.int32)
        if not len(points):
            continue
        local[points] = np.arange(len(points))
        # Weight transferred from the strongest bone has a linear effect on the posed point.
        skin = np.einsum("nkjd,nd->nkj", s[cols[points]], np.c_[P[points], np.ones(len(points))])
        effect = (skin[:, 1:] - skin[:, :1]) * free[points, :, None]
        yield points, X[points], effect, local[pairs[b]], local[T[f]], local[edges[e]], max_angle[b], area[f], span[e]


def _minimize(base, patches, drape=False):
    """Diagonally preconditioned descent on the existing weights, with a bounded change."""
    def energy(x):
        loss = .25 * np.sum(x * x)
        grad, diag = .25 * x, np.full_like(x, .25)
        for points, initial, effect, pairs, faces, edges, angle, area, span in patches:
            X = initial + np.einsum("ijk,ij->ik", effect, x[points])

            def add(indices, derivatives, error, factor):
                nonlocal loss
                if not len(indices):
                    return
                if factor is None:
                    # Robust loss lets an intentional deep crease stay sharp.
                    r = (error / .13)**2
                    loss += .13**2 * np.log1p(r).sum()
                    factor = (1 / (1 + r))[:, None, None]
                else:
                    loss += np.sum(factor * error**2)
                    if np.ndim(factor):
                        factor = factor[:, None, None]
                jac = np.einsum("nijk,nik->nij", effect[indices], derivatives)
                rows = points[indices].ravel()
                np.add.at(grad, rows, (factor * jac * error[:, None, None]).reshape(-1, x.shape[1]))
                np.add.at(diag, rows, (factor * jac**2).reshape(-1, x.shape[1]))

            theta, g = _bend(X, pairs, True)
            active = abs(theta) > .9 * angle
            excess = np.sign(theta) * np.maximum(abs(theta) - angle, 0)
            add(pairs[active], g[active], excess[active], 1. if drape else None)
            now, g = _area(X, faces, True)
            active = now < .47 * area
            # Losing a broad panel costs more than pinching one tiny triangle in a sculpt.
            size = np.clip(area[active] / fit.EDGE**2, 1., 7.)
            add(faces[active], g[active] / area[active, None, None],
                np.minimum(now[active] / area[active] - .37, 0), 3.25 * size)
            d = X[edges[:, 0]] - X[edges[:, 1]]
            active = _length(d) > 1.75 * span
            u = _unit(d[active]) / span[active, None]
            add(edges[active], np.stack([u, -u], axis=1), np.maximum(_length(d[active]) / span[active] - 2, 0), 3.)
        return loss, grad / diag

    x = np.zeros_like(base[:, 1:])
    loss, direction = energy(x)
    step = .4
    # A closing face may need more travel than a surface that only creased.
    cap = np.full((len(base), 1), .3 if drape else .09)
    for points, initial, _, _, faces, _, _, area, _ in patches:
        cap[points[faces[_area(initial, faces) < .32 * area]]] = .18
    for _ in range(50 if drape else 16):
        for _ in range(5):
            trial = np.clip(x - step * direction, np.maximum(-cap, -base[:, 1:]), cap)
            trial *= cap / np.maximum(cap, abs(trial.sum(axis=1, keepdims=True)))
            score, delta = energy(trial)
            if score < loss:
                break
            step *= .5
        if score >= loss:
            break
        loss, x, direction = score, trial, delta
        step = min(.65, step * 1.14)
    return np.column_stack([-x.sum(axis=1), x])


def ease(V, T, W, rig, names, height, movable, *, drape=False, transported=False):
    """Balance fold angle, face area and stretch across independent and combined bends."""
    soft = movable if drape else movable & ((W > .0005).sum(axis=1) > 1)
    if not soft.any():
        return 0
    sk = fit.Skeleton(rig)
    bones = [sk.index[n] for n in names]
    poses = list(fit.compound_poses(sk, rig))
    if drape:
        hips = {sk.role["thigh.L"], sk.role["thigh.R"]}
        poses = [p for p in poses if hips.intersection(p)]
    else:
        poses += fit.practice(sk)
    S = np.stack([sk.skinning(p)[bones, :3] for p in poses])
    S[:, :, :, 3] /= height
    if soft.sum() > 60000:
        P = V / height
        pinched = _pinched(P, T, W, S, soft)
        if transported and pinched.any() and _restore_blend(P, T, W, soft, pinched):
            pinched = _pinched(P, T, W, S, soft)
        soft = pinched
    points, local = np.unique(T[soft[T].any(axis=1)], return_inverse=True)
    if not len(points):
        return 0
    P, T = V[points] / height, local.reshape(-1, 3)
    T = T[_area(P, T) > 1e-10]
    if not len(T):
        return 0
    weights = W[points]
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    rank = weights
    if drape:
        # Let either adjoining panel reach a seam, even where the initial blend used one bone.
        a, b = fit._edges(T).T
        around = np.zeros_like(weights)
        np.add.at(around, a, weights[b])
        np.add.at(around, b, weights[a])
        around[:, [not n.startswith("skirt_") and n != "pelvis" for n in names]] = 0
        rank = np.where(weights > .001, 1 + weights, around / (around.sum(1, keepdims=True) + .001))
    cols = np.argsort(-rank, axis=1)[:, :4]
    base = np.take_along_axis(weights, cols, axis=1)
    free = soft[points, None] & (np.take_along_axis(rank, cols[:, 1:], axis=1) > .0001)
    patches = list(_patches(P, T, weights, S, cols, free))
    if not patches:
        return 0
    delta = _minimize(base, patches, drape)
    moved = (np.abs(delta) > 1e-7).any(axis=1)
    W[points[moved, None], cols[moved]] = base[moved] + delta[moved]
    return int(moved.sum())
