"""Keep nearby surfaces on the right side of a bend, even where they touch at rest."""

from __future__ import annotations

import numpy as np

from . import fit, skin


def _shoulders(W, V, T, rig, names, movable, height):
    """Follow the rib cage up to the armpit where the arm joins the trunk."""
    col = {name: j for j, name in enumerate(names)}
    if "spine_02" not in col or rig.get("rf_no_arms"):
        return
    points = V / height
    z = points[:, 2]
    centre = (rig.matrix_world @ rig.data.bones["pelvis"].head_local).x / height
    edges = None
    corrected = np.zeros(len(V), bool)
    for side, sign in (("L", 1), ("R", -1)):
        upper = rig.data.bones.get(f"upperarm.{side}")
        if upper is None:
            continue
        shoulder, elbow = np.array([rig.matrix_world @ p for p in (upper.head_local, upper.tail_local)]) / height
        x = (points[:, 0] - centre) * sign
        sx = (shoulder[0] - centre) * sign
        if shoulder[2] - elbow[2] < 0.045 or sx < 0.02:
            continue
        arm = np.array([n.endswith(f".{side}") and n.split(".")[0].split("_0")[0] in skin.ARM_BONES
                        for n in names])
        mass = W[:, arm].sum(axis=1)
        ribs = (z < shoulder[2] - 0.04) & (z > elbow[2] - 0.05)
        if not (movable & ribs & (x < sx) & (x > 0) & (mass > 0.4)).any():
            continue
        if edges is None:
            edges = skin._edges(T)
        anchor = (np.linalg.norm(points - elbow, axis=1) < 0.048) & (mass > 0.8) & movable
        for level in np.linspace(shoulder[2] + 0.02, elbow[2] + 0.012, 16):
            band = (z < level) & (z > elbow[2] - 0.14) & movable
            chest = band & ribs & (np.abs(x) < 0.35 * sx)
            if min(chest.sum(), (band & anchor).sum()) < 4:
                continue
            labels = skin._groups(len(V), edges[band[edges].all(axis=1)])
            trunk = band & np.isin(labels, labels[chest])
            if (trunk & anchor).any():
                continue
            fade = skin._smooth((level - z) / 0.038) * trunk * (x > 0)
            spill = mass * fade
            if spill.max() > 0.4:
                W[:, arm] *= 1 - fade[:, None]
                W[:, col["spine_02"]] += spill
                patch = skin._rings(T, spill > 0.001, 2, edges) & movable
                skin._relax(W, T, patch, 5, 0.45, edges)
                corrected |= patch
            break
    if corrected.any():
        skin._swing(W, V, T, rig, names, movable, hang_range=(25.0, 52.0))


def _trousers(W, V, rig, names, movable):
    """Separate the insides of the two trouser legs, easing off at the seat and knees."""
    if not rig.get("rf_trousers"):
        return
    left, right = names.index("thigh.L"), names.index("thigh.R")
    legs = [rig.data.bones[f"thigh.{s}"] for s in ("L", "R")]
    a, b = [np.array(rig.matrix_world @ leg.head_local) for leg in legs]
    hip = 0.5 * (a + b)
    length = hip[2] - np.mean([(rig.matrix_world @ leg.tail_local).z for leg in legs])
    gap = a[0] - b[0]
    if length <= 0 or gap <= 0:
        return
    x = V[:, 0] - hip[0]
    u = (hip[2] - V[:, 2]) / length
    mass = W[:, left] + W[:, right]
    band = movable & (mass > 0.3) & (np.abs(x) < 0.75 * gap) & (u > 0.05) & (u < 1.1)
    ramp = skin._smooth((u[band] - 0.05) / 0.25) * skin._smooth((1.1 - u[band]) / 0.27)
    fraction = skin._smooth(0.5 + x[band] / (0.135 * gap))
    delta = mass[band] * fraction - W[band, left]
    change = np.where(delta * x[band] > 0, delta * ramp, 0.0)
    W[band, left] += change
    W[band, right] -= change


def waistband(W, V, T, rig, names, piece, movable, layers):
    """Use the top and inseam of loose shorts to locate the transition off the pelvis."""
    if not rig.get("rf_trousers") or len(np.unique(piece)) < 2:
        return
    thighs = [names.index("thigh." + s) for s in "LR"]
    shins = [names.index("shin." + s) for s in "LR"]
    pelvis = names.index("pelvis")
    joints = np.array([rig.matrix_world @ rig.data.bones[names[j]].head_local for j in thighs + shins])
    x, _, hip = joints[:2].mean(0)
    length = hip - joints[2:, 2].mean()
    if length <= 0:
        return
    lo = np.full((piece.max() + 1, 3), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, piece, V)
    np.maximum.at(hi, piece, V)
    across = (lo[:, 0] < x - .2 * length) & (hi[:, 0] > x + .2 * length)
    candidate = across & (lo[:, 2] < hip - .6 * length) & (hi[:, 2] > hip) & (hi[:, 2] < hip + .5 * length)
    z = V[:, 2]
    for k in np.flatnonzero(candidate):
        shorts = (piece == k) & movable
        if not shorts.any() or W[shorts][:, thighs].mean(0).min() < .15:
            continue
        faces = T[piece[T[:, 0]] == k]
        side = V[faces, 0] > x
        middle = faces[side.any(1) & ~side.all(1)]
        if not len(middle):
            continue
        top, crotch = hi[k, 2], z[middle].min()
        if not .2 * length < top - crotch < length:
            continue
        bottom = max(crotch, hip - .25 * length)
        band = max(top - .1 * length, bottom + .05 * length)
        anchor = np.zeros(len(V))
        anchor[shorts] = skin._smooth((z[shorts] - bottom) / (band - bottom))
        tucked = across & (lo[:, 2] > top - .17 * length) & (lo[:, 2] < top + .04 * length)
        trim = tucked[piece] & movable
        anchor[trim] = skin._smooth((top + .27 * length - z[trim]) / (.25 * length))
        if k not in layers:
            # No continuous leg under the cloth to copy. Let the open cuffs bend at their own knee.
            for j in range(2):
                rows = shorts & ((V[:, 0] > x) == (j == 0)) & (z < crotch)
                mix = skin._smooth((crotch - z[rows]) / (.25 * length))
                thigh = skin._smooth(.5 + (z[rows] - joints[2 + j, 2]) / (.5 * length))
                W[rows] *= 1 - mix[:, None]
                W[rows, thighs[j]] += mix * thigh
                W[rows, shins[j]] += mix * (1 - thigh)
        take = np.maximum(anchor - W[:, pelvis], 0.) / np.maximum(1 - W[:, pelvis], 1e-8)
        W *= 1 - take[:, None]
        W[:, pelvis] += take


def _accessories(W, V, names, plan, height, rig):
    """Keep the links of a compact chain together when they straddle several bones."""
    inv, piece = plan["inv"], plan["piece"]
    for _, first, count in plan["parts"]:
        rows = inv[first:first + count]
        if len(rows) < 6 or np.linalg.norm(np.ptp(V[rows], axis=0)) > 0.30 * height:
            continue
        pieces = np.unique(piece[rows])
        if len(pieces) < 3 or W[rows].max(axis=1).min() < 0.995:
            continue
        ids = np.unique(W[rows].argmax(axis=1))
        carriers = {names[j].split(".")[0].split("_0")[0] for j in ids}
        if carriers <= {"spine", "clavicle", "neck"} and "spine" in carriers:
            torso = [j for j in ids if names[j].startswith("spine")]
            j = torso[W[np.ix_(rows, torso)].sum(axis=0).argmax()]
        elif (len(pieces) >= 4 and carriers <= {"pelvis", "spine", "thigh"} and "thigh" in carriers):
            root = rig.matrix_world @ rig.data.bones["pelvis"].head_local
            if not (V[rows, 2].min() <= root.z <= V[rows, 2].max()):
                continue
            j = names.index("pelvis")
        else:
            continue
        W[rows] = 0
        W[rows, j] = 1


def finish(W, rig, names, plan, movable, height, limit):
    """Project the final skin into the weight budget while easing visible strain."""
    V, T = plan["Vw"], plan["Tw"]
    if len(V) <= 60000:
        _accessories(W, V, names, plan, height, rig)
        _shoulders(W, V, T, rig, names, movable, height)
        _trousers(W, V, rig, names, movable)
        waistband(W, V, T, rig, names, plan["piece"], movable, plan["layers"])
        W[:] = fit._cap_influences(W, limit)
    return fit.untear(V, T, W, rig, names, movable, tear=2.82, min_len=0.0036 * height,
                      max_influences=limit, allow_collapse=True, final=True)
