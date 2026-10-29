"""Skin weights from distances measured through the inside of the body (geodesic voxel binding).

Bone heat measures straight-line distance, so a thigh can pull skin on the other leg and an arm can
pull the ribs it rests against. Here distance is measured inside a voxel copy of the body: to reach
the other leg you must go up through the hips, so it never wins.

1. Voxelize: mark voxels the surface passes through, flood the outside in from the grid's border;
   everything the flood cannot reach is solid (open meshes still close at voxel scale).
2. Grow distance from every bone at once through the solid, keeping for each voxel its nearest and
   second-nearest bone (sweeps along each axis, both directions, until nothing changes).
3. Blend the two bones by their distances, read the weights at each vertex, smooth over the mesh.
"""

from __future__ import annotations

import math

import numpy as np

from .detect import sample_surface

INF = np.float32(1e9)


def voxelize(V, T, h, pad=2):
    """Solid occupancy grid of the mesh at voxel size h. Returns (solid, origin)."""
    lo = V.min(0) - pad * h
    hi = V.max(0) + pad * h
    shape = np.ceil((hi - lo) / h).astype(int) + 1
    P = sample_surface(V, T, h * 0.45)
    idx = np.floor((P - lo) / h).astype(int)
    surf = np.zeros(shape, bool)
    surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    out = np.zeros(shape, bool)
    out[0], out[-1], out[:, 0], out[:, -1], out[:, :, 0], out[:, :, -1] = True, True, True, True, True, True
    out &= ~surf
    while True:
        grow = out.copy()
        grow[1:] |= out[:-1]
        grow[:-1] |= out[1:]
        grow[:, 1:] |= out[:, :-1]
        grow[:, :-1] |= out[:, 1:]
        grow[:, :, 1:] |= out[:, :, :-1]
        grow[:, :, :-1] |= out[:, :, 1:]
        grow &= ~surf
        if (grow == out).all():
            break
        out = grow
    return ~out, lo


def _merge(d1, b1, d2, b2, cd, cb):
    """Fold a candidate (distance, bone) into the two nearest distinct bones, in place."""
    same = cb == b1
    better1 = (cd < d1) & ~same
    # Same bone as the best: just keep the shorter distance.
    np.minimum(d1, np.where(same, cd, INF), out=d1)
    # A different bone beats the best: the best moves to second.
    nd2 = np.where(better1, d1, d2)
    nb2 = np.where(better1, b1, b2)
    d1[...] = np.where(better1, cd, d1)
    b1[...] = np.where(better1, cb, b1)
    d2[...] = nd2
    b2[...] = nb2
    # A different bone beats only the second (and is not the best).
    better2 = (cd < d2) & (cb != b1) & ~better1
    d2[...] = np.where(better2, cd, d2)
    b2[...] = np.where(better2, cb, b2)


def geodesic_two(solid, seeds, h, max_rounds=12):
    """Nearest and second-nearest seed label per voxel, by distance through the solid.

    seeds: (label, i, j, k) arrays. Returns d1, b1, d2, b2 grids (b = -1 where unreached)."""
    shape = solid.shape
    d1 = np.full(shape, INF, np.float32)
    d2 = np.full(shape, INF, np.float32)
    b1 = np.full(shape, -1, np.int32)
    b2 = np.full(shape, -1, np.int32)
    lab, si, sj, sk = seeds
    d1[si, sj, sk] = 0.0
    b1[si, sj, sk] = lab
    blocked = ~solid
    steps = [(a, b, math.sqrt(1 + a * a + b * b) * h) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    for _ in range(max_rounds):
        before = float(d1[solid].sum() + np.minimum(d2[solid], 1e6).sum())
        for axis in range(3):
            # Bring the sweep axis to the front, so slices are views along it.
            D1, B1, D2, B2, BL = (np.moveaxis(x, axis, 0) for x in (d1, b1, d2, b2, blocked))
            n = D1.shape[0]
            for order in (range(1, n), range(n - 2, -1, -1)):
                step = -1 if order.start == 1 else 1
                for s in order:
                    prev = s + step
                    pd1, pb1, pd2, pb2 = D1[prev], B1[prev], D2[prev], B2[prev]
                    cd1, cb1, cd2, cb2 = D1[s], B1[s], D2[s], B2[s]
                    for a, b, c in steps:
                        # Neighbour (a, b) in the previous slice, shifted onto this slice's cells.
                        src = (slice(max(0, -a), pd1.shape[0] - max(0, a)), slice(max(0, -b), pd1.shape[1] - max(0, b)))
                        dst = (slice(max(0, a), pd1.shape[0] - max(0, -a)), slice(max(0, b), pd1.shape[1] - max(0, -b)))
                        for pd, pb in ((pd1, pb1), (pd2, pb2)):
                            cand = pd[src] + np.float32(c)
                            _merge(cd1[dst], cb1[dst], cd2[dst], cb2[dst], cand, pb[src])
                    blk = BL[s]
                    cd1[blk], cb1[blk], cd2[blk], cb2[blk] = INF, -1, INF, -1
        after = float(d1[solid].sum() + np.minimum(d2[solid], 1e6).sum())
        if abs(before - after) <= 1e-6 * max(abs(after), 1.0):
            break
    return d1, b1, d2, b2


def bone_weights(V, T, P, segments, height, res=128, band=0.6):
    """Weights at points P from bones given as (head, tail) segments, measured through the solid
    of (V, T). Rows of the result are points, columns bones; rows may be all zero where no solid
    voxel is near (the caller fills those)."""
    h = height / res
    solid, lo = voxelize(V, T, h)
    lab, I, J, K = [], [], [], []
    shape = np.array(solid.shape)
    for j, (a, c) in enumerate(segments):
        if a is None:  # bones left out of the solve
            continue
        m = max(2, int(np.linalg.norm(c - a) / (0.5 * h)))
        for f in np.linspace(0.02, 0.98, m):
            ijk = np.clip(np.floor((a + f * (c - a) - lo) / h).astype(int), 0, shape - 1)
            if solid[tuple(ijk)]:
                lab.append(j)
                I.append(ijk[0])
                J.append(ijk[1])
                K.append(ijk[2])
    if not lab:  # no bone inside the solid: no weights here, the caller falls back to nearest bones
        return np.zeros((len(P), len(segments)))
    seeds = (np.array(lab, np.int32), np.array(I, np.int64), np.array(J, np.int64), np.array(K, np.int64))
    d1, b1, d2, b2 = geodesic_two(solid, seeds, h)
    # Blend the two nearest bones: half and half where they are equally far, fading out as the
    # second bone gets farther. The fade is measured against the distance to the nearest bone,
    # which is the body's thickness there, so thick joints blend wide and fingers blend tight.
    gap = (np.minimum(d2, 1e6) - d1) / np.maximum(band * d1, h)
    w2 = np.where(b2 >= 0, 0.5 * np.exp(-gap * gap), 0.0).astype(np.float32)
    w1 = 1.0 - w2

    W = np.zeros((len(P), len(segments)))
    g = (P - lo) / h - 0.5
    i0 = np.floor(g).astype(int)
    t = g - i0
    rows = np.arange(len(P))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = np.clip(i0 + (dx, dy, dz), 0, shape - 1)
                tt = (np.where(dx, t[:, 0], 1 - t[:, 0]) * np.where(dy, t[:, 1], 1 - t[:, 1])
                      * np.where(dz, t[:, 2], 1 - t[:, 2]))
                ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
                ok = solid[ii, jj, kk] & (b1[ii, jj, kk] >= 0)
                bb1, bb2, ww = b1[ii, jj, kk], b2[ii, jj, kk], w1[ii, jj, kk]
                np.add.at(W, (rows[ok], bb1[ok]), (tt * ww)[ok])
                ok2 = ok & (bb2 >= 0)
                np.add.at(W, (rows[ok2], bb2[ok2]), (tt * (1 - ww))[ok2])
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0)
