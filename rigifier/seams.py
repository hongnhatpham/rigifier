"""Fasten rigid trim and overlapping garment edges through the range of a bend."""

from __future__ import annotations

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import fit, skin

OVERLAP = .009  # search radius as a share of character height


def _overlaps(P, T, piece, lo, hi, size, active):
    """Find two open surfaces that cover each other's rims, even between vertices."""
    border = skin.borders(len(P), T)
    sheets = (np.bincount(piece[border], minlength=len(size)) >= 8) & (size > .12)
    if sheets.sum() < 2:
        return
    normals = skin.normals(P, T)
    spans = {}
    for k in np.flatnonzero(sheets):
        near = active & sheets[piece] & (piece != k)
        near &= (P > lo[k] - OVERLAP).all(1) & (P < hi[k] + OVERLAP).all(1)
        if (near & border).sum() < 8:
            continue
        faces = T[piece[T[:, 0]] == k]
        ids, local = np.unique(faces, return_inverse=True)
        tree = BVHTree.FromPolygons(P[ids].tolist(), local.reshape(-1, 3).tolist(), all_triangles=True)
        hits = [(i, q, f, d) for i in np.flatnonzero(near)
                for q, _, f, d in [tree.find_nearest(P[i], OVERLAP)] if q is not None]
        if len(hits) < 8:
            continue
        i, q, j, d = map(np.asarray, zip(*hits))
        f = faces[j]
        bary = skin._barycentric(q, *P[f].transpose(1, 0, 2))
        # The inside of a lowered arm faces the shirt, the skin it covers faces out with it.
        facing = np.einsum("ij,ijk,ik->i", bary, normals[f], normals[i])
        outside = (np.einsum("ij,ij->i", P[i] - q, normals[i]) > .35 * d) & (facing > .25)
        rim = border[i] & (d < OVERLAP / 2)
        for a in np.unique(piece[i[rim]]):
            own = piece[i] == a
            edge = i[rim & own]
            keep = own & (facing > 0)
            if len(edge) < 8 or np.linalg.norm(np.ptp(P[edge], axis=0)) < .05 or keep.sum() < 8:
                continue
            spans[a, k] = i[keep], f[keep], bary[keep], d[keep], outside[keep]
            if (k, a) in spans:
                yield tuple(map(np.concatenate, zip(spans[a, k], spans[k, a])))


def _couple(P, T, W, overlaps, active, S, limit):
    """Share motion across a cut in the body under clothing only if a bend pulls it open."""
    changed = np.zeros(len(P), bool)
    edges = fit._edges(T)
    for i, f, bary, distance, _ in overlaps:
        rows, local = np.unique(np.column_stack((i, f)), return_inverse=True)
        X = fit._carried(S, P[rows], W[rows])
        j, face = local.reshape(-1, 4)[:, 0], local.reshape(-1, 4)[:, 1:]
        across = np.einsum("ij,kijd->kid", bary, X[:, face])
        gap = np.linalg.norm(X[:, j] - across, axis=2).max(0) - distance
        if np.count_nonzero(gap > np.maximum(.001, distance)) < max(6, .1 * len(i)):
            continue
        seed = np.zeros(len(P), bool)
        seed[i] = True
        patch = fit._grow(seed, edges, 2) & active
        share = .5 * skin._smooth(2 - 2 * distance / OVERLAP)
        for step in range(4):
            target = np.einsum("ij,ijk->ik", bary, W[f])
            W[i] += share[:, None] * (target - W[i])
            if step == 0:
                skin._relax(W, T, patch, 5, .55, edges)
        W[patch] = skin.clean(W[patch], limit, 0.)
        changed |= patch
    return fit._grow(changed, edges, 3) & active


def _cover(P, T, W, overlaps, patch, active, S, limit):
    """Hold the outer layer to the finished skin while the surrounding fabric takes the strain."""
    edges = fit._edges(T)
    for i, f, bary, d, outside in overlaps:
        use = outside & patch[i]
        if not use.any():
            continue
        rows = i[use]
        target = np.einsum("ij,ijk->ik", bary[use], W[f[use]])
        share = skin._smooth(2 - 2 * d[use] / OVERLAP)
        base = W.copy()
        base[rows] = skin.clean(W[rows] + share[:, None] * (target - W[rows]), limit, 0.)
        fixed = np.zeros(len(P), bool)
        fixed[rows] = True
        band = fit._grow(fixed, edges, 5) & active
        fixed[rows] = share == 1
        _relax(W, base, np.arange(len(P)), fixed, P, edges, S, band, limit)


def contacts(P, piece, radius):
    """Pairs of points on separate surfaces that touch in the rest mesh."""
    if not len(P) or piece.min() == piece.max():
        return np.empty((0, 2), int)
    tree = KDTree(len(P))
    for i, point in enumerate(P):
        tree.insert(point, i)
    tree.balance()
    return np.array([(i, j) for i, point in enumerate(P) for _, j, _ in tree.find_range(point, radius)
                     if i < j and piece[i] != piece[j]], int).reshape(-1, 2)


def _trim(P, T, W, piece, size, rigid, names, active, objects):
    """A loop or buckle can be sewn to the middle of a face, far from any vertex."""
    waist = np.array([name.partition(".")[0].split("_0")[0] in ("thigh", "pelvis", "spine")
                      for name in names])
    candidates = np.flatnonzero(rigid & (size[piece] < .066) & waist[W.argmax(1)])
    cloth = T[(size[piece[T[:, 0]]] > .15) & ~rigid[T[:, 0]]]
    if not len(candidates) or not len(cloth):
        return []
    tree = BVHTree.FromPolygons(P.tolist(), cloth.tolist(), all_triangles=True)
    hits = [(i, loc, face) for i in candidates for loc, _, face, _ in [tree.find_nearest(P[i], .0016)]
            if loc is not None]
    if not hits:
        return []
    points, locations, indices = zip(*hits)
    points, faces = np.array(points), cloth[list(indices)]
    bary = skin._barycentric(np.array(locations), *P[faces].transpose(1, 0, 2))
    samples = np.einsum("ni,nij->nj", bary, W[faces])
    pins = []
    for k in np.unique(piece[points]):
        use = (piece[points] == k) & (objects[points] == objects[faces[:, 0]])
        if use.sum() < 3 or not active[faces[use]].any():
            continue
        before = W[points[use][0]].argmax()
        weights = samples[use].mean(0)
        after = weights.argmax()
        if not waist[after] or weights[after] < .45 or weights[before] > .35:
            continue
        W[piece == k] = 0
        W[piece == k, after] = 1
        a, b = np.nonzero(use[:, None] & (bary > .5))
        pins.extend(zip(points[a], faces[a, b]))
    return pins


def _attachments(n, edges, pairs, rigid):
    """Adjacent fasteners on the same patch cannot pull it in different directions."""
    joins = np.vstack((edges[rigid[edges].all(1)], pairs))
    group = skin._groups(n, joins)
    anchored = np.isin(group, group[rigid]) & ~rigid
    if anchored.any():
        near = fit._grow(anchored, edges, 1) & ~rigid
        region = skin._groups(n, np.vstack((joins, edges[near[edges].all(1)])))
        pins = np.flatnonzero(anchored)
        first = np.empty(n, int)
        first[region[pins]] = pins
        group = skin._groups(n, np.vstack((joins, np.column_stack((pins, first[region[pins]])))))
    return group


def _relax(W, base, group, fixed, P, edges, S, patch, limit):
    """Spread tension through fabric without separating the points in a seam."""
    edges = edges[patch[edges].any(1)]
    lengths = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)

    def spans(weights, e, grouped=False):
        rows, local = np.unique(e, return_inverse=True)
        X = fit._carried(S, P[rows], weights[group[rows] if grouped else rows])
        a, b = local.reshape(-1, 2).T
        return np.linalg.norm(X[:, a] - X[:, b], axis=2).max(0)

    bound = np.maximum(.003, np.maximum(2.3 * lengths, np.minimum(2.79 * lengths, spans(W, edges))))
    moved = patch
    for _ in range(80):
        ids = np.flatnonzero(moved[edges].any(1))
        if not len(ids):
            break
        excess = 1 - bound[ids] / np.maximum(spans(base, edges[ids], True), 1e-12)
        use = excess > .001
        a, b = group[edges[ids[use]]].T
        src, dst = np.r_[a, b], np.r_[b, a]
        allow = ~fixed[src] & (src != dst)
        if not allow.any():
            break
        src, dst = src[allow], dst[allow]
        force = np.clip(1.2 * excess[use], .08, .9)
        factor = np.tile(force, 2)[allow] * np.where(fixed[dst], 1., .52)
        u, loc = np.unique(src, return_inverse=True)
        delta = np.zeros((len(u), W.shape[1]))
        np.add.at(delta, loc, (base[dst] - base[src]) * factor[:, None])
        new = skin.clean(base[u] + delta / np.bincount(loc)[:, None], limit, 0.)
        changed = np.zeros(len(base), bool)
        changed[u] = abs(new - base[u]).sum(1) > 1e-5
        moved = changed[group]
        base[u] = new
    W[patch] = base[group[patch]]


def fasten(V, T, W, rig, names, piece, height, active, limit, parts, inv, pairs=None):
    """Couple touching pieces only where the currently edited surface would pull apart."""
    if not len(T) or piece.min() == piece.max() or not active.any():
        return
    P = V / height
    _, label = np.unique(piece, return_inverse=True)
    n = len(P)
    lo = np.full((label.max() + 1, 3), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, label, P)
    np.maximum.at(hi, label, P)
    size = np.linalg.norm(hi - lo, axis=1)
    owners = np.empty(len(size), int)
    owners[label] = W.argmax(1)
    hard = size < .112
    np.logical_and.at(hard, label, W[np.arange(n), owners[label]] > .98)
    rigid = hard[label]
    overlaps = list(_overlaps(P, T, label, lo, hi, size, active))
    if pairs is None:
        pairs = contacts(P, label, .0011)
    a, b = pairs.T
    pairs = pairs[(active[a] | active[b]) & (np.minimum(W[a], W[b]).sum(1) > .004)]
    original = W.copy()
    objects = np.empty(n, int)
    for i, (_, off, count) in enumerate(parts):
        objects[inv[off:off + count]] = i
    pins = _trim(P, T, W, label, size, rigid, names, active, objects)
    if pins:
        pairs = np.vstack((pairs, np.array(pins)))
    if not len(pairs) and not overlaps:
        return
    sk = fit.Skeleton(rig)
    bones = [sk.index[name] for name in names]
    S = np.stack([sk.skinning(p)[bones, :3] for p in fit.compound_poses(sk, rig)])
    S[..., 3] /= height
    if overlaps:
        patch = _couple(P, T, W, overlaps, active, S, limit)
        if patch.any():
            fit.untear(V, T, W, rig, names, patch, tear=2.82, min_len=.0036 * height,
                       max_influences=limit, allow_collapse=True, final=True)
            _cover(P, T, W, overlaps, patch, active, S, limit)
        if not len(pairs):
            return
    gaps = fit._strained(S, P, W, pairs, active, np.zeros(len(pairs)), 0., .004)
    if not len(gaps) and not pins:
        return
    edges = fit._edges(T)
    group = _attachments(n, edges, pairs, rigid)
    base = np.zeros((group.max() + 1, W.shape[1]))
    np.add.at(base, group, W)
    base = skin.clean(base, limit, 0.)
    fixed = np.zeros(len(base), bool)
    fixed[group[rigid]] = True
    base[fixed] = np.eye(W.shape[1])[base[fixed].argmax(1)]
    changed = abs(base[group] - original).sum(1) > .001
    patch = fit._grow(changed, edges, 7)
    patch |= np.isin(group, group[patch])
    _relax(W, base, group, fixed, P, edges, S, patch, limit)
