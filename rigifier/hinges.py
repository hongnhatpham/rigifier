"""Mechanical elbow and knee pivots shared by two separate rigid shells."""

from __future__ import annotations

import numpy as np

from . import detect


def _axes(V, piece, centres, height):
    _, site = detect._weld(V - V.min(0), height * 1e-5)
    twins = np.flatnonzero(np.bincount(site)[site] == 2)
    pairs = twins[np.argsort(site[twins])].reshape(-1, 2)
    pairs = pairs[piece[pairs[:, 0]] != piece[pairs[:, 1]]]
    if len(pairs) < 8 or len(centres) != 4:
        return {}
    parts, inverse, counts = np.unique(np.sort(piece[pairs], axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
    axes = {}
    for i in np.flatnonzero((counts >= 2) & (counts <= 8)):
        seam = pairs[inverse.ravel() == i]
        p = V[seam[:, 0]]
        a, b = p[p[:, 0].argmin()], p[p[:, 0].argmax()]
        if b[0] - a[0] < 0.04 * height or np.linalg.norm(b[1:] - a[1:]) > 0.001 * height:
            continue
        mid = (a + b) * 0.5
        joint = min(centres, key=lambda k: np.linalg.norm(mid - centres[k]))
        if np.linalg.norm(mid - centres[joint]) > 0.065 * height:
            continue
        lower, upper = sorted(parts[i], key=lambda pc: V[piece == pc, 2].mean())
        if min(V[piece == upper, 2].max() - mid[2], mid[2] - V[piece == lower, 2].min()) < 0.08 * height:
            continue
        if joint in axes:
            return {}
        axes[joint] = mid, lower, upper, seam.ravel()
    # A duplicated texture seam or a single pair of pads is not a mechanical skeleton.
    return axes if len({pc for _, lo, hi, _ in axes.values() for pc in (lo, hi)}) == 8 else {}


def locate(V, T, joints, height):
    piece = detect._components(len(V), T)
    centres = {k: v for k, v in joints.items() if k.startswith(("elbow.", "knee."))}
    axes = _axes(V, piece, centres, height)
    if not axes:
        return False
    # A tool can extend one forearm casing below the opposite wrist.
    wrist = max(V[piece == axes[f"elbow.{s}"][1], 2].min() for s in "LR")
    for side in "LR":
        mid = axes[f"elbow.{side}"][0]
        if not joints[f"hand_end.{side}"][2] < wrist < mid[2] - 0.06 * height:
            return False
    for side in "LR":
        mid = axes[f"elbow.{side}"][0]
        joints[f"knee.{side}"] = axes[f"knee.{side}"][0]
        joints[f"elbow.{side}"] = mid
        joints[f"wrist.{side}"] = np.array([mid[0], mid[1], wrist])
        joints[f"hand_end.{side}"][1] = mid[1]
    return True


def bind(W, rig, names, V, piece, height, limit):
    """Attach each plate to one bone and keep both copies of a hinge edge together."""
    inv = np.asarray(rig.matrix_world.inverted())
    V = V @ inv[:3, :3].T + inv[:3, 3]
    bones = rig.data.bones
    cols = {n: j for j, n in enumerate(names)}
    centres = {n: np.array(bones[n].head_local) for n in names if n.startswith(("forearm.", "shin."))}
    axes = _axes(V, piece, centres, height)
    if not axes:
        return False
    cx = bones["pelvis"].head_local.x
    main = {"upperarm", "forearm", "hand", "thigh", "shin", "foot", "clavicle",
            "spine_01", "spine_02", "spine_03", "pelvis", "neck", "head"}
    ids = [i for i, n in enumerate(names) if n.split(".")[0] in main]
    heads = np.array([bones[names[i]].head_local for i in ids])
    d = np.array([bones[names[i]].tail_local for i in ids]) - heads
    sides = np.array([1 if names[i].endswith(".L") else -1 if names[i].endswith(".R") else 0 for i in ids])
    _, labels = np.unique(piece, return_inverse=True)
    lo = np.full((int(labels.max()) + 1, 3), np.inf)
    hi = -lo
    np.minimum.at(lo, labels, V)
    np.maximum.at(hi, labels, V)
    centre = (lo + hi) * 0.5
    side = np.where((lo[:, 0] < cx) & (cx < hi[:, 0]), 0, np.where(centre[:, 0] > cx, 1, -1))
    delta = centre[:, None] - heads
    u = np.clip((delta * d).sum(2) / np.maximum((d * d).sum(1), 1e-14), 0.1, 0.9)
    dist = np.linalg.norm(delta - u[:, :, None] * d, axis=2)
    dist[side[:, None] != sides] = np.inf
    W[:] = 0
    W[np.arange(len(W)), np.array(ids)[dist.argmin(1)[labels]]] = 1
    for name, (mid, lower, upper, seam) in axes.items():
        a = cols[name]
        b = cols[("thigh." if name.startswith("shin.") else "upperarm.") + name[-1]]
        for pc, column in ((lower, a), (upper, b)):
            rows = piece == pc
            W[rows] = 0
            W[rows, column] = 1
        pads = (np.linalg.norm(centre - mid, axis=1) < 0.04 * height)[labels]
        pads[seam] = True
        W[pads] = 0
        W[pads, a] = 1 if limit == 1 else 0.5
        if limit > 1:
            W[pads, b] = 0.5
    return True
