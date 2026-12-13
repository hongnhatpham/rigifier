"""Rigid assemblies with rotating sockets or shared hinge edges."""

from __future__ import annotations

import numpy as np

from . import detect


def sockets(V, T, piece, cx, ankle, shoulder, height):
    """Find an articulated pelvis, two thighs and two shins by removing their ball joints."""
    if piece is None or height <= 0:
        return
    ids, part, count = np.unique(piece, return_inverse=True, return_counts=True)
    n = len(ids)
    if n < 9 or n > 3000 or (count >= 20).sum() < 4:
        return
    origin = np.array([cx, 0, V[:, 2].min()])
    P = (V - origin) / height
    lo = np.full((n, 3), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, part, P)
    np.maximum.at(hi, part, P)
    c, span = (hi + lo) / 2, hi - lo
    size = span.max(1)
    roundish = (count >= 20) & (span.min(1) > .85 * size) & (size > .03) & (size < .18)
    if roundish.sum() < 4 or span[:, 2].max() > .36:
        return
    r = np.linalg.norm(P - c[part], axis=1)
    radius = np.bincount(part, r) / count
    variance = np.bincount(part, (r - radius[part]) ** 2) / count
    balls = np.flatnonzero(roundish & (variance < (.04 * radius) ** 2))
    pairs = []
    for i in balls:
        if not (.02 < c[i, 0] < .25 and .12 < c[i, 2] < .65):
            continue
        twin = balls[(abs(size[balls] - size[i]) < .1 * size[i]) &
                     (np.linalg.norm(c[balls] - c[i] * [-1, 1, 1], axis=1) < .1 * size[i])]
        if len(twin) == 1:
            pairs.append((i, twin[0]))
    if len(pairs) != 2:
        return
    hips, knees = sorted(pairs, key=lambda p: -c[p[0], 2])
    leg = c[hips[0]] - c[knees[0]]
    if not (.12 < leg[2] < .36 and np.linalg.norm(leg[:2]) < .55 * leg[2]):
        return

    from mathutils.bvhtree import BVHTree
    from . import skin
    tree = BVHTree.FromPolygons(P.tolist(), T.tolist(), all_triangles=True)
    hits = np.asarray(tree.overlap(tree), int).reshape(-1, 2)
    a, b = part[T[hits, 0]].T
    links = np.unique(np.sort(np.column_stack((a, b))[a != b], axis=1), axis=0)
    top = c[hips[0], 2] + size[hips[0]]
    lower = (c[:, 2] > (ankle - origin[2]) / height) & (c[:, 2] < top) & (hi[:, 2] < top + .055)
    edges = links[lower[links].all(1)]
    pivots = hips + knees
    group = skin._groups(n, edges[~np.isin(edges, pivots).any(1)])
    adjacent = {}
    for i in pivots:
        near = edges[(edges == i).any(1)]
        for g in np.unique(group[near[near != i]]):
            adjacent.setdefault(g, set()).add(i)
    targets = {frozenset(hips): "pelvis"}
    joints = {}
    for side, hip, knee in zip("LR", hips, knees):
        targets[frozenset((hip, knee))] = "thigh." + side
        targets[frozenset((knee,))] = "shin." + side
        joints["hip." + side] = c[hip] * height + origin
        joints["knee." + side] = c[knee] * height + origin
    mounts = {}
    for g, touching in adjacent.items():
        name = targets.get(frozenset(touching))
        if not name:
            continue
        members = np.flatnonzero(group == g)
        if len(touching) == 1 and lo[members, 2].min() > c[next(iter(touching)), 2] - .08:
            continue
        if name in mounts:
            return
        mounts[name] = members.tolist()
    if len(mounts) != len(targets):
        return
    mounts["pelvis"].extend(hips)
    for side, knee in zip("LR", knees):
        mounts["thigh." + side].append(knee)

    # A neck socket must actually separate the head from the torso.
    for i in balls:
        if abs(c[i, 0]) > .1 * size[i] or c[i, 2] <= (shoulder - origin[2]) / height:
            continue
        near = (links == i).any(1)
        cut = skin._groups(n, links[~near])
        touching = links[near]
        groups = np.unique(cut[touching[touching != i]])
        if len(groups) != 2:
            continue
        head, trunk = sorted(groups, key=lambda g: -lo[cut == g, 2].min())
        if (lo[cut == head, 2].min() < c[i, 2] - size[i] or hi[cut == head, 2].max() < .96
                or not np.all(cut[list(hips)] == trunk)):
            continue
        joints["head"] = c[i] * height + origin
        joints["neck"] = joints["head"] - [0, 0, size[i] * height / 2]
        mounts["head"] = [i, *np.flatnonzero(cut == head)]
        break
    return joints, mounts, part, links


def bind_sockets(W, rig, names, V, T, piece, height):
    """Keep each casing and its fasteners rigid, with the socket on the parent link."""
    from . import seams, skin
    bones = rig.data.bones
    if not {"pelvis", "foot.L", "upperarm.L"} <= set(names):
        return False
    inv = np.asarray(rig.matrix_world.inverted())
    P = V @ inv[:3, :3].T + inv[:3, 3]
    found = sockets(P, T, piece, bones["pelvis"].head_local.x, bones["foot.L"].head_local.z,
                    bones["upperarm.L"].head_local.z, height)
    if not found:
        return False
    _, mounts, part, links = found
    if not mounts.keys() <= set(names):
        return False
    if "head" in mounts:
        n = int(part.max()) + 1
        loose = np.bincount(links.ravel(), minlength=n) == 1
        contacts = part[seams.contacts(P / height, part, .0011)]
        groups = skin._groups(n, np.vstack((contacts, links[loose[links].any(1)])))
        votes = np.zeros((groups.max() + 1, len(names)))
        np.add.at(votes, groups[part], W)
        connected = skin._groups(n, links)
        rows = connected[part] == connected[mounts["head"][0]]
        W[rows] = 0
        W[rows, votes.argmax(1)[groups[part[rows]]]] = 1
    for name, members in mounts.items():
        rows = np.isin(part, members)
        W[rows] = 0
        W[rows, names.index(name)] = 1
    return True


def shoulders(W, rig, names, V, piece):
    """Recognize paired ball-and-socket shoulders on articulated figures."""
    if len(np.unique(piece)) < 5:
        return
    cols = {name: j for j, name in enumerate(names)}
    attachments = []
    for side in "LR":
        arm = cols.get("upperarm." + side)
        shoulder = cols.get("clavicle." + side)
        if arm is None or shoulder is None:
            return
        bone = rig.data.bones[names[arm]]
        h, e = np.array([rig.matrix_world @ p for p in (bone.head_local, bone.tail_local)])
        length = np.linalg.norm(e - h)
        if length < 1e-9:
            return
        ids = [cols[n + "." + side] for n in ("upperarm", "upperarm_swing", "upperarm_twist")
               if n + "." + side in cols]
        mass = W[:, ids].sum(1)
        socket, shaft = [], []
        for k in np.unique(piece[mass > .1]):
            rows = np.flatnonzero(piece == k)
            if len(rows) < 12 or (mass[rows] + W[rows, shoulder]).min() < .95:
                continue
            P = (V[rows] - h) / length
            centre = (P.max(0) + P.min(0)) / 2
            span = np.ptp(P, axis=0)
            if span.min() < 1e-5:
                continue
            along = P @ ((e - h) / length)
            if span.min() > .64 * span.max():
                radius = np.linalg.norm(2 * (P - centre) / span, axis=1)
                if np.linalg.norm(centre) < .4 and span.min() > .15 and radius.std() < .2:
                    socket.append(rows)
            elif (mass[rows].mean() > .55 and along.min() < .4 and
                  .7 < along.max() < 1.4 and np.ptp(along) > .6):
                shaft.append(rows)
        if len(socket) != 1 or len(shaft) != 1:
            return
        # Only split an assembly that already spans the clavicle and arm.
        if W[np.r_[socket[0], shaft[0]], shoulder].max() < .05:
            return
        attachments.extend(((socket[0], shoulder), (shaft[0], arm)))
    for rows, j in attachments:
        W[rows] = 0
        W[rows, j] = 1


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


def bind(W, rig, names, V, piece, height, limit, reference=None):
    """Attach each plate to one bone and keep both copies of a hinge edge together."""
    inv = np.asarray(rig.matrix_world.inverted())
    V = V @ inv[:3, :3].T + inv[:3, 3]
    bones = rig.data.bones
    cols = {n: j for j, n in enumerate(names)}
    centres = {n: np.array(reference[n][:3] if reference and n in reference else bones[n].head_local)
               for n in names if n.startswith(("forearm.", "shin."))}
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
