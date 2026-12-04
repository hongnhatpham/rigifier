"""One-click modular creature and custom rig presets for Rigifier.

Each preset builds `(core_bones, modules_list)` sized to a mesh bounding box `(lo, hi)` in
rig/world space (facing `-Y`, left on `+X`, floor at `lo[2]`). When mesh geometry `(V, T)` is
supplied, `build_preset` fits the template joints directly to the mesh surface and leg columns
while preserving coplanar limb IK planes, minimum bone lengths, and L/R mirror symmetry.
"""

from __future__ import annotations

import math

import numpy as np

from . import base

DEFAULT_LO = (-0.5, -0.5, 0.0)
DEFAULT_HI = (0.5, 0.5, 1.5)

PRESETS = (
    ("custom", "Blank Custom Rig", "Root + Body core only — add any limbs, tentacles, cloth or sockets"),
    ("quadruped", "Quadruped (4-Legged)", "Spine, neck/head, tail, 3-joint front & digitigrade hind legs with foot roll, ears & aim eyes"),
    ("arachnid", "Spider / Arachnid", "8 multi-jointed spider legs (5 segments each), abdomen, mandibles & aim eyes"),
    ("winged", "Dragon / Winged", "Spine, neck/head, tail, digitigrade legs with foot roll, 3-joint wings & cloth membrane/cape"),
    ("octopus", "Octopus / Tentacles", "6 radial 8-segment Spline-IK tentacles with Curl + aim eyes"),
)

VALID_PRESETS = {p[0] for p in PRESETS}


def _pt(x: float, y: float, z: float) -> list[float]:
    return [float(x), float(y), float(z)]


def _pair(mod: dict, cx: float) -> list[dict]:
    """Normalize a left-side module and append its exact mirrored right-side twin."""
    left = base.normalize(mod)
    return [left, base.mirror_module(left, cx)]


def _planar_wing_joints(origin: np.ndarray, span: float) -> list[list[float]]:
    """Build a strictly coplanar 3-segment sweeping wing arch on the +X (left) side."""
    u = np.array([0.94, 0.24, 0.22], dtype=np.float64)
    u /= np.linalg.norm(u)
    v_raw = np.array([0.0, 0.20, 1.0], dtype=np.float64)
    v = v_raw - u * float(v_raw @ u)
    v /= np.linalg.norm(v)
    # Shoulder -> elbow -> wrist apex -> wing tip (strictly convex arch in (u, v) plane).
    coords = (
        (0.00, 0.00),
        (0.28, 0.14),
        (0.62, 0.24),
        (1.00, 0.04),
    )
    return [_pt(*(origin + (au * span) * u + (av * span) * v)) for au, av in coords]


def _quadruped(cx: float, cy: float, z0: float, S: float, w: float) -> tuple[dict, list[dict]]:
    core_bones = {
        "root": (_pt(cx, cy, z0), _pt(cx, cy + 0.12 * S, z0)),
        "body": (_pt(cx, cy + 0.36 * S, z0 + 0.56 * S), _pt(cx, cy + 0.20 * S, z0 + 0.56 * S)),
    }

    mods: list[dict] = []

    # 1. Spine: 4 segs, 3 handles, parent "body", running forward along -Y.
    mods.append(base.normalize({
        "name": "spine",
        "kind": "tentacle",
        "side": "",
        "parent": "body",
        "handles": 3,
        "radius": 0.08 * S,
        "joints": [
            _pt(cx, cy + 0.20 * S, z0 + 0.56 * S),
            _pt(cx, cy + 0.08 * S, z0 + 0.555 * S),
            _pt(cx, cy - 0.04 * S, z0 + 0.56 * S),
            _pt(cx, cy - 0.16 * S, z0 + 0.575 * S),
            _pt(cx, cy - 0.28 * S, z0 + 0.585 * S),
        ],
    }))

    # 2. Neck / head: 3 segs, 2 handles, parent "spine_04", rising forward-up.
    mods.append(base.normalize({
        "name": "neck",
        "kind": "tentacle",
        "side": "",
        "parent": "spine_04",
        "handles": 2,
        "radius": 0.06 * S,
        "joints": [
            _pt(cx, cy - 0.28 * S, z0 + 0.585 * S),
            _pt(cx, cy - 0.38 * S, z0 + 0.67 * S),
            _pt(cx, cy - 0.47 * S, z0 + 0.74 * S),
            _pt(cx, cy - 0.59 * S, z0 + 0.73 * S),
        ],
    }))

    # 3. Tail: 6 segs, 3 handles, parent "body", sweeping backward +Y.
    tail_joints = []
    for i in range(7):
        t = i / 6.0
        ty = cy + (0.36 + 0.48 * t) * S
        tz = z0 + (0.56 - 0.18 * t + 0.04 * math.sin(math.pi * t)) * S
        tail_joints.append(_pt(cx, ty, tz))
    mods.append(base.normalize({
        "name": "tail",
        "kind": "tentacle",
        "side": "",
        "parent": "body",
        "handles": 3,
        "radius": 0.035 * S,
        "joints": tail_joints,
    }))

    # 4. Front legs L/R: 3 segs, bend_back=False, end_effector="foot", parent "spine_04", to floor z0.
    lx = cx + 0.14 * S
    mods.extend(_pair({
        "name": "front_leg",
        "kind": "limb",
        "side": "L",
        "parent": "spine_04",
        "bend_back": False,
        "end_effector": "foot",
        "radius": 0.045 * S,
        "joints": [
            _pt(lx, cy - 0.26 * S, z0 + 0.54 * S),
            _pt(lx, cy - 0.17 * S, z0 + 0.34 * S),
            _pt(lx, cy - 0.25 * S, z0 + 0.14 * S),
            _pt(lx, cy - 0.28 * S, z0),
        ],
    }, cx))

    # 5. Hind legs L/R: 3 segs, bend_back=True, end_effector="foot", parent "body", digitigrade to floor z0.
    mods.extend(_pair({
        "name": "hind_leg",
        "kind": "limb",
        "side": "L",
        "parent": "body",
        "bend_back": True,
        "end_effector": "foot",
        "radius": 0.05 * S,
        "joints": [
            _pt(lx, cy + 0.30 * S, z0 + 0.54 * S),
            _pt(lx, cy + 0.20 * S, z0 + 0.35 * S),
            _pt(lx, cy + 0.38 * S, z0 + 0.17 * S),
            _pt(lx, cy + 0.28 * S, z0),
        ],
    }, cx))

    # 6. Ears L/R: 2 segs, 2 handles, parent "neck_03".
    mods.extend(_pair({
        "name": "ear",
        "kind": "tentacle",
        "side": "L",
        "parent": "neck_03",
        "handles": 2,
        "radius": 0.02 * S,
        "joints": [
            _pt(cx + 0.06 * S, cy - 0.48 * S, z0 + 0.77 * S),
            _pt(cx + 0.095 * S, cy - 0.47 * S, z0 + 0.85 * S),
            _pt(cx + 0.115 * S, cy - 0.45 * S, z0 + 0.92 * S),
        ],
    }, cx))

    # 7. Eyes L/R: aim, parent "neck_03", pointing forward -Y.
    mods.extend(_pair({
        "name": "eye",
        "kind": "aim",
        "side": "L",
        "parent": "neck_03",
        "radius": 0.018 * S,
        "joints": [
            _pt(cx + 0.045 * S, cy - 0.53 * S, z0 + 0.75 * S),
            _pt(cx + 0.045 * S, cy - 0.59 * S, z0 + 0.75 * S),
        ],
    }, cx))

    return core_bones, mods


def _arachnid(cx: float, cy: float, z0: float, S: float, w: float) -> tuple[dict, list[dict]]:
    core_bones = {
        "root": (_pt(cx, cy, z0), _pt(cx, cy + 0.12 * S, z0)),
        "body": (_pt(cx, cy + 0.14 * S, z0 + 0.28 * S), _pt(cx, cy - 0.26 * S, z0 + 0.28 * S)),
    }

    mods: list[dict] = []

    # 1. Abdomen: 3 segs, 2 handles, parent "body", extending back +Y.
    mods.append(base.normalize({
        "name": "abdomen",
        "kind": "tentacle",
        "side": "",
        "parent": "body",
        "handles": 2,
        "radius": 0.12 * S,
        "joints": [
            _pt(cx, cy + 0.14 * S, z0 + 0.28 * S),
            _pt(cx, cy + 0.30 * S, z0 + 0.34 * S),
            _pt(cx, cy + 0.46 * S, z0 + 0.35 * S),
            _pt(cx, cy + 0.62 * S, z0 + 0.29 * S),
        ],
    }))

    # 2. 4 leg pairs (8 legs total), 5 segments each, spread cleanly along the thorax sides
    # (x = +-0.16*w .. +-0.20*w, spaced along Y from front to rear thorax) and arched to floor z0.
    # Each leg lies strictly in its own vertical radial plane so IK pole placement has 0.000 mm drift.
    w_ref = max(w, 0.6 * S)
    leg_specs = (
        # (name, sx_w_frac, sy_s_frac, azimuth_deg_from_+X, reach_k, peak_k)
        ("leg1", 0.16, -0.20, -48.0, 0.62, 0.48),
        ("leg2", 0.20, -0.10, -16.0, 0.58, 0.46),
        ("leg3", 0.20, 0.00, 16.0, 0.58, 0.46),
        ("leg4", 0.16, 0.10, 48.0, 0.64, 0.50),
    )
    for lname, sx_w, sy_s, az_deg, reach_k, peak_k in leg_specs:
        ang = math.radians(az_deg)
        ux = math.cos(ang)
        uy = math.sin(ang)
        x_base = cx + sx_w * w_ref
        y_base = cy + sy_s * S
        reach = reach_k * S
        # 6 joints -> 5 segments: coxa -> femur apex -> patella -> tibia -> metatarsus -> tarsus on floor z0.
        profile = (
            (0.00, 0.27),
            (0.14, 0.33),
            (0.36, peak_k),
            (0.62, 0.36),
            (0.84, 0.17),
            (1.00, 0.00),
        )
        joints = [
            _pt(x_base + ux * (rf * reach), y_base + uy * (rf * reach), z0 + zf * S)
            for rf, zf in profile
        ]
        mods.extend(_pair({
            "name": lname,
            "kind": "limb",
            "side": "L",
            "parent": "body",
            "bend_back": False,
            "end_effector": "none",
            "radius": 0.022 * S,
            "joints": joints,
        }, cx))

    # 3. Mandibles L/R: 2 segs, parent "body", pointing forward-down -Y.
    mods.extend(_pair({
        "name": "mandible",
        "kind": "limb",
        "side": "L",
        "parent": "body",
        "bend_back": False,
        "end_effector": "none",
        "radius": 0.022 * S,
        "joints": [
            _pt(cx + 0.065 * S, cy - 0.26 * S, z0 + 0.26 * S),
            _pt(cx + 0.080 * S, cy - 0.35 * S, z0 + 0.23 * S),
            _pt(cx + 0.045 * S, cy - 0.38 * S, z0 + 0.15 * S),
        ],
    }, cx))

    # 4. Eyes L/R: aim, parent "body", pointing forward -Y.
    mods.extend(_pair({
        "name": "eye",
        "kind": "aim",
        "side": "L",
        "parent": "body",
        "radius": 0.018 * S,
        "joints": [
            _pt(cx + 0.045 * S, cy - 0.27 * S, z0 + 0.31 * S),
            _pt(cx + 0.045 * S, cy - 0.33 * S, z0 + 0.31 * S),
        ],
    }, cx))

    return core_bones, mods


def _winged(cx: float, cy: float, z0: float, S: float, w: float) -> tuple[dict, list[dict]]:
    core_bones = {
        "root": (_pt(cx, cy, z0), _pt(cx, cy + 0.14 * S, z0)),
        "body": (_pt(cx, cy + 0.24 * S, z0 + 0.56 * S), _pt(cx, cy + 0.08 * S, z0 + 0.58 * S)),
    }

    mods: list[dict] = []

    # 1. Spine: 4 segs, 3 handles, parent "body".
    mods.append(base.normalize({
        "name": "spine",
        "kind": "tentacle",
        "side": "",
        "parent": "body",
        "handles": 3,
        "radius": 0.085 * S,
        "joints": [
            _pt(cx, cy + 0.08 * S, z0 + 0.58 * S),
            _pt(cx, cy - 0.02 * S, z0 + 0.61 * S),
            _pt(cx, cy - 0.12 * S, z0 + 0.65 * S),
            _pt(cx, cy - 0.22 * S, z0 + 0.69 * S),
            _pt(cx, cy - 0.31 * S, z0 + 0.72 * S),
        ],
    }))

    # 2. Neck / head: 4 segs, 3 handles, parent "spine_04", graceful S-curve without roll flips.
    mods.append(base.normalize({
        "name": "neck",
        "kind": "tentacle",
        "side": "",
        "parent": "spine_04",
        "handles": 3,
        "radius": 0.055 * S,
        "joints": [
            _pt(cx, cy - 0.31 * S, z0 + 0.72 * S),
            _pt(cx, cy - 0.41 * S, z0 + 0.81 * S),
            _pt(cx, cy - 0.49 * S, z0 + 0.90 * S),
            _pt(cx, cy - 0.58 * S, z0 + 0.96 * S),
            _pt(cx, cy - 0.70 * S, z0 + 0.94 * S),
        ],
    }))

    # 3. Tail: 8 segs, 4 handles, parent "body", long sweeping dragon tail.
    tail_joints = []
    for i in range(9):
        t = i / 8.0
        ty = cy + (0.24 + 0.92 * t) * S
        tz = z0 + (0.56 - 0.40 * t + 0.06 * math.sin(2.0 * math.pi * t) - 0.04 * math.sin(math.pi * t)) * S
        tail_joints.append(_pt(cx, ty, tz))
    mods.append(base.normalize({
        "name": "tail",
        "kind": "tentacle",
        "side": "",
        "parent": "body",
        "handles": 4,
        "radius": 0.045 * S,
        "joints": tail_joints,
    }))

    # 4. Hind legs L/R: 3 segs, bend_back=True, end_effector="foot", parent "body", to floor z0.
    lx = cx + 0.15 * S
    mods.extend(_pair({
        "name": "hind_leg",
        "kind": "limb",
        "side": "L",
        "parent": "body",
        "bend_back": True,
        "end_effector": "foot",
        "radius": 0.055 * S,
        "joints": [
            _pt(lx, cy + 0.18 * S, z0 + 0.55 * S),
            _pt(lx, cy + 0.06 * S, z0 + 0.36 * S),
            _pt(lx, cy + 0.25 * S, z0 + 0.18 * S),
            _pt(lx, cy + 0.13 * S, z0),
        ],
    }, cx))

    # 5. Wings L/R: 3 segs, bend_back=False, end_effector="hand", parent "spine_04", sweeping up & outward.
    wing_origin = np.array([cx + 0.10 * S, cy - 0.24 * S, z0 + 0.74 * S], dtype=np.float64)
    mods.extend(_pair({
        "name": "wing",
        "kind": "limb",
        "side": "L",
        "parent": "spine_04",
        "bend_back": False,
        "end_effector": "hand",
        "radius": 0.045 * S,
        "joints": _planar_wing_joints(wing_origin, 0.96 * S),
    }, cx))

    # 6. Cape / membrane: cloth, 4 segs x 3 cols, heavy_cloth, parent "spine_03", trailing behind back.
    cape_joints = []
    for i in range(5):
        t = i / 4.0
        cape_joints.append(_pt(cx, cy + (-0.12 + 0.46 * t) * S, z0 + (0.68 - 0.42 * t) * S))
    mods.append(base.normalize({
        "name": "cape",
        "kind": "cloth",
        "side": "",
        "parent": "spine_03",
        "radius": 0.03 * S,
        "joints": cape_joints,
        "sim": {
            "preset": "heavy_cloth",
            "grid_cols": 3,
            "width": 0.30 * S,
            "pin_count": 1,
            "use_colliders": True,
        },
    }))

    # 7. Eyes L/R: aim, parent "neck_04", pointing forward -Y.
    mods.extend(_pair({
        "name": "eye",
        "kind": "aim",
        "side": "L",
        "parent": "neck_04",
        "radius": 0.02 * S,
        "joints": [
            _pt(cx + 0.05 * S, cy - 0.61 * S, z0 + 0.96 * S),
            _pt(cx + 0.05 * S, cy - 0.68 * S, z0 + 0.96 * S),
        ],
    }, cx))

    return core_bones, mods


def _octopus(cx: float, cy: float, z0: float, S: float, w: float) -> tuple[dict, list[dict]]:
    core_bones = {
        "root": (_pt(cx, cy, z0), _pt(cx, cy + 0.12 * S, z0)),
        "body": (_pt(cx, cy, z0 + 0.36 * S), _pt(cx, cy, z0 + 0.66 * S)),
    }

    mods: list[dict] = []

    # 1. 6 radial 8-segment Spline-IK tentacles around 360 deg, curving smoothly down to floor z0 and outward.
    for k in range(6):
        ang = math.radians(30.0 + 60.0 * k)
        dx = math.sin(ang)
        dy = -math.cos(ang)
        joints = []
        for i in range(9):
            t = i / 8.0
            r = (0.10 + 0.68 * t) * S
            z = z0 + 0.34 * S * ((1.0 - t) ** 1.65)
            joints.append(_pt(cx + dx * r, cy + dy * r, z))
        mods.append(base.normalize({
            "name": f"tentacle_{k + 1:02d}",
            "kind": "tentacle",
            "side": "",
            "parent": "body",
            "handles": 4,
            "radius": 0.035 * S,
            "joints": joints,
        }))

    # 2. Eyes L/R: aim, parent "body", pointing forward -Y.
    mods.extend(_pair({
        "name": "eye",
        "kind": "aim",
        "side": "L",
        "parent": "body",
        "radius": 0.025 * S,
        "joints": [
            _pt(cx + 0.08 * S, cy - 0.13 * S, z0 + 0.44 * S),
            _pt(cx + 0.08 * S, cy - 0.21 * S, z0 + 0.44 * S),
        ],
    }, cx))

    return core_bones, mods


def _custom(cx: float, cy: float, z0: float, S: float, w: float) -> tuple[dict, list[dict]]:
    core_bones = {
        "root": (_pt(cx, cy, z0), _pt(cx, cy + 0.10 * S, z0)),
        "body": (_pt(cx, cy, z0 + 0.45 * S), _pt(cx, cy, z0 + 0.65 * S)),
    }
    return core_bones, []


_BUILDERS = {
    "custom": _custom,
    "quadruped": _quadruped,
    "arachnid": _arachnid,
    "winged": _winged,
    "octopus": _octopus,
}


# --- mesh-aware fitting ------------------------------------------------------------------------


def _make_spatial(V: np.ndarray, T):
    """Build (bvh, kd, V_sub) for fast interior, surface, and nearest-vertex queries."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    step = max(1, len(V) // 20000)
    V_sub = np.ascontiguousarray(V[::step], dtype=np.float64)

    kd = KDTree(len(V_sub))
    for i, p in enumerate(V_sub):
        kd.insert(Vector(p), i)
    kd.balance()

    bvh = None
    if T is not None:
        T_arr = np.asarray(T)
        if T_arr.ndim == 2 and len(T_arr) > 0 and T_arr.shape[1] >= 3:
            bvh = BVHTree.FromPolygons(V.tolist(), T_arr[:, :3].tolist(), all_triangles=True)
    return bvh, kd, V_sub


def _is_inside(bvh, p: np.ndarray) -> bool:
    """True when `p` lies inside the mesh volume (ray-cast majority + nearest-normal check)."""
    if bvh is None:
        return False
    from mathutils import Vector

    v = Vector(p)
    loc, normal, _, dist = bvh.find_nearest(v)
    if loc is None:
        return False
    if dist < 1e-6:
        return True

    votes = 0
    for d in (
        Vector((1.0, 0.13, 0.07)).normalized(),
        Vector((-0.11, 1.0, 0.09)).normalized(),
        Vector((0.07, -0.13, 1.0)).normalized(),
    ):
        hits = 0
        orig = v
        for _ in range(24):
            hloc, _, _, _ = bvh.ray_cast(orig, d)
            if hloc is None:
                break
            hits += 1
            orig = hloc + d * 1e-5
        if hits % 2 == 1:
            votes += 1
    if votes >= 2:
        return True
    # Handles overlapping closed multi-part primitives where ray parity can be even inside overlap.
    return (v - loc).dot(normal) < 0.0


def _pull_inside(bvh, kd, p: np.ndarray, radius: float, S: float) -> np.ndarray:
    """Keep `p` inside the mesh; if outside, snap to nearest surface pulled inward by 0.5*radius."""
    from mathutils import Vector

    p = np.asarray(p, dtype=np.float64)
    if bvh is not None:
        if _is_inside(bvh, p):
            return p.copy()
        loc, normal, _, _ = bvh.find_nearest(Vector(p))
        if loc is None:
            return p.copy()
        loc_np = np.array(loc, dtype=np.float64)
        nrm_np = np.array(normal, dtype=np.float64)
        inward = min(0.5 * max(radius, 0.005 * S), 0.04 * S)
        for frac in (1.0, 0.4, 0.15):
            cand = loc_np - nrm_np * (inward * frac)
            if _is_inside(bvh, cand):
                return cand
        return loc_np
    co, _, _ = kd.find(Vector(p))
    return np.array(co, dtype=np.float64) if co is not None else p.copy()


def _mesh_is_symmetric(kd, V_sub: np.ndarray, cx: float, S: float) -> bool:
    """Check whether `V_sub` is roughly mirror-symmetric across `x = cx`."""
    from mathutils import Vector

    step = max(1, len(V_sub) // 512)
    sample = V_sub[::step]
    if len(sample) == 0:
        return True
    dists = []
    for p in sample:
        _, _, d = kd.find(Vector((2.0 * cx - p[0], p[1], p[2])))
        dists.append(d)
    return float(np.median(dists)) < 0.04 * S


def _kmeans_xy(pts: np.ndarray, k: int, iters: int = 8) -> list[np.ndarray]:
    """Partition 3D points into `k` clusters in XY, initialized from Y quantiles, sorted front-to-back."""
    if len(pts) < k or k <= 0:
        return []
    if k == 1:
        return [pts]
    order = np.argsort(pts[:, 1])
    pts_sorted = pts[order]
    centers = np.zeros((k, 2), dtype=np.float64)
    for i in range(k):
        idx = int(round(((i + 0.5) / k) * (len(pts_sorted) - 1)))
        centers[i] = pts_sorted[idx, :2]

    xy = pts[:, :2]
    labels = np.zeros(len(pts), dtype=np.int64)
    for _ in range(iters):
        d2 = ((xy[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                centers[i] = xy[mask].mean(axis=0)

    clusters = [pts[labels == i] for i in range(k) if np.any(labels == i)]
    clusters.sort(key=lambda c: float(np.median(c[:, 1])))
    return clusters


def _enforce_coplanar_limb(pts: list[np.ndarray], orig_pts: list[np.ndarray], S: float) -> list[np.ndarray]:
    """Project intermediate joints of an N-segment limb onto a single bend plane through (p0, pn)
    so Blender's pole-target IK solver has 0.000 mm rest drift."""
    if len(pts) <= 2:
        return pts
    p0, pn = pts[0], pts[-1]
    chord = pn - p0
    c_len = float(np.linalg.norm(chord))
    if c_len < 1e-6:
        return pts
    c_hat = chord / c_len

    # Estimate dominant bend direction from fitted intermediate joints; fall back to template plane.
    def _bend_from(seq: list[np.ndarray]) -> np.ndarray | None:
        a, b = seq[0], seq[-1]
        ch = b - a
        ln = float(np.linalg.norm(ch))
        if ln < 1e-6:
            return None
        ch /= ln
        offs = [p - a - ch * float((p - a) @ ch) for p in seq[1:-1]]
        M = sum((np.outer(o, o) for o in offs), np.zeros((3, 3), dtype=np.float64))
        eigvals, eigvecs = np.linalg.eigh(M)
        if float(eigvals[-1]) <= 1e-10:
            return None
        v = eigvecs[:, -1]
        v = v - c_hat * float(v @ c_hat)
        vn = float(np.linalg.norm(v))
        if vn < 1e-6:
            return None
        v /= vn
        # Orient consistently with first significant offset.
        for o in offs:
            if float(np.linalg.norm(o)) > 1e-5 * ln:
                if float(v @ o) < 0.0:
                    v = -v
                break
        return v

    bend = _bend_from(pts)
    orig_bend = _bend_from(orig_pts)
    if bend is None:
        bend = orig_bend
    if bend is None:
        for cand in (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
            v = cand - c_hat * float(cand @ c_hat)
            vn = float(np.linalg.norm(v))
            if vn > 1e-3:
                bend = v / vn
                break
    else:
        bend = bend - c_hat * float(bend @ c_hat)
        bn = float(np.linalg.norm(bend))
        if bn > 1e-6:
            bend /= bn

    # Project intermediate joints strictly into the plane spanned by (c_hat, bend).
    # When the template limb curves to one side (C-curve, e.g. quadruped leg), keep intermediate
    # joints on that same side of the chord so Blender's single-pole IK has 0.000 mm rest drift.
    orig_ch = orig_pts[-1] - orig_pts[0]
    orig_ln = max(float(np.linalg.norm(orig_ch)), 1e-6)
    orig_hat = orig_ch / orig_ln
    orig_signs = []
    if orig_bend is not None:
        for op in orig_pts[1:-1]:
            op_perp = float((op - orig_pts[0] - orig_hat * float((op - orig_pts[0]) @ orig_hat)) @ orig_bend)
            orig_signs.append(1 if op_perp > 1e-4 * orig_ln else (-1 if op_perp < -1e-4 * orig_ln else 0))
    one_sided = bool(orig_signs) and all(s >= 0 for s in orig_signs) and any(s > 0 for s in orig_signs)
    bend_sign = 1.0
    if one_sided and orig_bend is not None and float(bend @ orig_bend) < 0.0:
        bend = -bend

    out = [p0.copy()]
    max_perp = 0.0
    for p in pts[1:-1]:
        rel = p - p0
        along = float(rel @ c_hat)
        perp = float(rel @ bend)
        if one_sided and perp < 0.005 * c_len:
            perp = 0.005 * c_len
        max_perp = max(max_perp, abs(perp))
        out.append(p0 + c_hat * along + bend * perp)
    out.append(pn.copy())

    # If all intermediate joints ended up nearly collinear (e.g. straight cylinder leg), nudge gently
    # along the template bend direction so the IK hinge never becomes singular.
    min_sagitta = 0.015 * c_len
    if max_perp < min_sagitta and orig_bend is not None:
        nudge_dir = orig_bend - c_hat * float(orig_bend @ c_hat)
        nn = float(np.linalg.norm(nudge_dir))
        if nn > 1e-4:
            nudge_dir /= nn
            n_mid = len(out) - 2
            for idx in range(1, len(out) - 1):
                t = idx / (n_mid + 1.0)
                w_arc = math.sin(math.pi * t)
                rel = out[idx] - p0
                along = float(rel @ c_hat)
                out[idx] = p0 + c_hat * along + nudge_dir * (min_sagitta * w_arc)
    return out


def _enforce_min_lengths(pts: list[np.ndarray], min_len: float) -> list[np.ndarray]:
    """Ensure every consecutive segment has length >= `min_len` without collapsing tips."""
    if len(pts) < 2:
        return pts
    out = [p.copy() for p in pts]
    chord = out[-1] - out[0]
    fallback = chord / float(np.linalg.norm(chord)) if float(np.linalg.norm(chord)) > 1e-6 else np.array([0.0, 0.0, -1.0])
    for i in range(len(out) - 1):
        d = out[i + 1] - out[i]
        ln = float(np.linalg.norm(d))
        if ln < min_len:
            axis = d / ln if ln > 1e-8 else (
                (out[i] - out[i - 1]) / max(float(np.linalg.norm(out[i] - out[i - 1])), 1e-8)
                if i > 0 else fallback
            )
            out[i + 1] = out[i] + axis * min_len
    return out


def _fit_floor_leg(
    mod: dict,
    cluster: np.ndarray | None,
    V_sub: np.ndarray,
    bvh,
    kd,
    cx: float,
    z0: float,
    h: float,
    S: float,
) -> dict:
    """Snap a floor-touching leg (vertical quadruped/winged leg or sprawling arachnid leg) to `V`."""
    m = base.normalize(mod)
    orig = [np.asarray(j, dtype=np.float64) for j in m["joints"]]
    n = len(orig)
    radius = float(m.get("radius", 0.04 * S))
    side = m.get("side", "")

    # Target foot/ankle tip on the floor: use the lowest contact slice of the leg cluster so a
    # slanted digitigrade shin/metatarsus above the foot does not pull the foot XY backward.
    if cluster is not None and len(cluster) >= 3:
        fz = float(cluster[:, 2].min())
        low = cluster[cluster[:, 2] <= fz + 0.035 * h]
        if len(low) < 3:
            order = np.argsort(cluster[:, 2])
            low = cluster[order[: max(3, len(cluster) // 3)]]
        fx = float(np.median(low[:, 0]))
        fy = float(np.median(low[:, 1]))
    else:
        fx, fy, fz = float(orig[-1][0]), float(orig[-1][1]), z0
        tip_pull = _pull_inside(bvh, kd, np.array([fx, fy, fz]), radius, S)
        fx, fy = float(tip_pull[0]), float(tip_pull[1])
        fz = max(z0, min(float(tip_pull[2]), z0 + 0.08 * h))

    tip = np.array([fx, fy, fz], dtype=np.float64)
    horiz_span = math.hypot(orig[-1][0] - orig[0][0], orig[-1][1] - orig[0][1])
    vert_drop = abs(orig[0][2] - orig[-1][2])
    is_vertical = (m.get("end_effector") == "foot") or (horiz_span < 0.45 * max(vert_drop, 1e-6))

    if is_vertical:
        # Vertical leg: shoulder/hip sits above the real leg column, clamped inside torso/upper leg.
        z_root = orig[0][2]
        # Find leg-column / upper-leg vertices near (fx, fy) to refine hip/shoulder Z and X.
        col_mask = (np.hypot(V_sub[:, 0] - fx, V_sub[:, 1] - fy) < 0.22 * S)
        if side == "L":
            col_mask &= V_sub[:, 0] > cx
        elif side == "R":
            col_mask &= V_sub[:, 0] < cx
        col_pts = V_sub[col_mask]

        if len(col_pts) >= 8:
            z_top = float(np.percentile(col_pts[:, 2], 82))
            z_root = float(np.clip(z_top, fz + 0.25 * h, z0 + 0.85 * h))

        # Check horizontal slice around z_root near fy to place hip/shoulder cleanly inside torso side.
        y_root = fy + 0.5 * (orig[0][1] - orig[-1][1])
        x_root = fx
        root_cand = np.array([x_root, y_root, z_root], dtype=np.float64)
        if bvh is not None and not _is_inside(bvh, root_cand):
            root_cand = _pull_inside(bvh, kd, root_cand, radius, S)
            # Keep hip/shoulder on the correct side of cx.
            if side == "L" and root_cand[0] < cx + 0.02 * S:
                root_cand[0] = cx + 0.02 * S
            elif side == "R" and root_cand[0] > cx - 0.02 * S:
                root_cand[0] = cx - 0.02 * S

        # Raise the ankle/carpal joint to true wrist height above the sole so lifting the paw
        # bends cleanly at the wrist without pinching the lower leg cuff.
        ankle_tip = tip.copy()
        if m.get("end_effector") == "foot":
            ankle_tip[2] = fz + min(0.085 * h, 0.30 * max(root_cand[2] - fz, 0.01 * S))
            if bvh is not None and not _is_inside(bvh, ankle_tip):
                ankle_tip = _pull_inside(bvh, kd, ankle_tip, 0.5 * radius, S)
                ankle_tip[2] = max(fz + 0.04 * h, min(ankle_tip[2], fz + 0.11 * h))

        z_span_orig = max(orig[0][2] - orig[-1][2], 1e-6)
        pts = [root_cand]
        for i in range(1, n - 1):
            frac = (orig[i][2] - orig[-1][2]) / z_span_orig
            zk = ankle_tip[2] + frac * (root_cand[2] - ankle_tip[2])
            # Interpolate XY between root and ankle, preserving subtle anatomical bend offset.
            lin_xy = ankle_tip[:2] + frac * (root_cand[:2] - ankle_tip[:2])
            orig_lin_xy = orig[-1][:2] + frac * (orig[0][:2] - orig[-1][:2])
            bend_off = orig[i][:2] - orig_lin_xy
            pk = np.array([lin_xy[0] + 0.35 * bend_off[0], lin_xy[1] + 0.35 * bend_off[1], zk], dtype=np.float64)

            # Snap intermediate joint tightly to the local leg-column cross-section centroid
            # so hock and knee joints stay inside thin quadruped legs.
            sl_mask = (np.abs(V_sub[:, 2] - zk) < 0.07 * h) & (np.hypot(V_sub[:, 0] - pk[0], V_sub[:, 1] - pk[1]) < 0.16 * S)
            if side == "L":
                sl_mask &= V_sub[:, 0] > cx
            elif side == "R":
                sl_mask &= V_sub[:, 0] < cx
            sl_pts = V_sub[sl_mask]
            if len(sl_pts) >= 4:
                sl_xy = np.median(sl_pts[:, :2], axis=0)
                pk[:2] = 0.90 * sl_xy + 0.10 * pk[:2]
            if bvh is not None and not _is_inside(bvh, pk):
                pk = _pull_inside(bvh, kd, pk, 0.6 * radius, S)
            pts.append(pk)
        pts.append(ankle_tip)

        # Keep strictly coplanar for 0.000 mm IK rest drift, then pull any out-of-tube joint
        # back inside along the limb's bend plane so thin wolf/fox legs never protrude.
        pts = _enforce_coplanar_limb(pts, orig, S)
        if bvh is not None:
            for _ in range(2):
                changed_in = False
                for i in range(1, len(pts) - 1):
                    if not _is_inside(bvh, pts[i]):
                        pts[i] = _pull_inside(bvh, kd, pts[i], 0.35 * radius, S)
                        changed_in = True
                if not changed_in:
                    break
                pts = _enforce_coplanar_limb(pts, orig, S)
        pts = _enforce_min_lengths(pts, 0.01 * S)
        m["joints"] = [[float(c) for c in p] for p in pts]

        # Populate explicit floor-aligned end_joints clamped strictly inside the paw cluster
        # so toe/heel bones never poke out past thin wolf/fox paws.
        if m.get("end_effector") == "foot":
            af = pts[-1]
            if cluster is not None and len(cluster) >= 4:
                y_front = float(np.percentile(cluster[:, 1], 6))
                y_back = float(np.percentile(cluster[:, 1], 94))
                paw_fwd = max(float(af[1]) - y_front, 0.015 * S)
                paw_back = max(y_back - float(af[1]), 0.01 * S)
                ball_y = float(af[1]) - 0.35 * paw_fwd
                toe_y = float(af[1]) - 0.62 * paw_fwd
                heel_y = float(af[1]) + 0.60 * paw_back
            else:
                ball_y = float(af[1]) - 0.04 * S
                toe_y = float(af[1]) - 0.07 * S
                heel_y = float(af[1]) + 0.02 * S
            m["end_joints"] = [
                _pt(af[0], ball_y, fz),
                _pt(af[0], toe_y, fz),
                _pt(af[0], heel_y, fz),
            ]
    else:
        # Sprawling radial leg (e.g. arachnid): keep root on thorax side, trace tightly along
        # the actual leg mesh tube in its radial plane so bones never poke outside thin legs.
        p0 = orig[0].copy()
        if bvh is not None and not _is_inside(bvh, p0):
            p0 = _pull_inside(bvh, kd, p0, radius, S)
        dxy = tip[:2] - p0[:2]
        reach = float(np.linalg.norm(dxy))
        if reach < 0.03 * S:
            u_xy = (orig[-1][:2] - orig[0][:2])
            un = float(np.linalg.norm(u_xy))
            u_xy = u_xy / un if un > 1e-6 else np.array([1.0 if side != "R" else -1.0, 0.0])
            reach = max(horiz_span, 0.1 * S)
            tip[:2] = p0[:2] + u_xy * reach
        else:
            u_xy = dxy / reach

        perp_xy = np.array([-u_xy[1], u_xy[0]], dtype=np.float64)
        rel_all = V_sub[:, :2] - p0[:2]
        along_all = rel_all @ u_xy
        lat_all = np.abs(rel_all @ perp_xy)
        leg_tube = V_sub[(along_all >= -0.02 * reach) & (along_all <= 1.05 * reach) & (lat_all < 0.065 * S)]

        orig_reach = max(horiz_span, 1e-6)
        pts = [p0]
        for i in range(1, n - 1):
            rf = math.hypot(orig[i][0] - orig[0][0], orig[i][1] - orig[0][1]) / orig_reach
            xy_i = p0[:2] + u_xy * (rf * reach)
            zk = orig[i][2]
            # Refine Z and XY from the thin leg tube's tight cross-section at this radial station.
            if len(leg_tube) >= 4:
                lt_rel = leg_tube[:, :2] - p0[:2]
                lt_al = lt_rel @ u_xy
                sl_pts = leg_tube[np.abs(lt_al - rf * reach) < 0.06 * reach]
                if len(sl_pts) < 3:
                    sl_pts = leg_tube[np.hypot(leg_tube[:, 0] - xy_i[0], leg_tube[:, 1] - xy_i[1]) < 0.06 * S]
                if len(sl_pts) >= 3:
                    zk = float(np.median(sl_pts[:, 2]))
                    xy_i = np.median(sl_pts[:, :2], axis=0)
            else:
                sl_mask = np.hypot(V_sub[:, 0] - xy_i[0], V_sub[:, 1] - xy_i[1]) < 0.06 * S
                sl_pts = V_sub[sl_mask]
                if len(sl_pts) >= 3:
                    zk = float(np.median(sl_pts[:, 2]))
            pk = np.array([xy_i[0], xy_i[1], zk], dtype=np.float64)
            if bvh is not None and not _is_inside(bvh, pk):
                pk = _pull_inside(bvh, kd, pk, radius, S)
            pts.append(pk)
        pts.append(tip)

        # Project strictly onto the vertical radial plane through (p0, tip), then pull any
        # out-of-tube joint (including segment midpoints) back inside along the radial plane
        # so thin spider leg segments stay seated inside the mesh while keeping 0.000 mm IK drift.
        pts = _enforce_coplanar_limb(pts, orig, S)
        if bvh is not None:
            for _ in range(2):
                changed_in = False
                for i in range(1, len(pts) - 1):
                    if not _is_inside(bvh, pts[i]):
                        pulled = _pull_inside(bvh, kd, pts[i], 0.45 * radius, S)
                        d_p = pulled[:2] - pts[0][:2]
                        al_p = float(d_p @ u_xy)
                        pts[i] = np.array([pts[0][0] + u_xy[0] * al_p, pts[0][1] + u_xy[1] * al_p, pulled[2]], dtype=np.float64)
                        changed_in = True
                if not changed_in:
                    break
                pts = _enforce_coplanar_limb(pts, orig, S)
        pts = _enforce_min_lengths(pts, 0.01 * S)
        m["joints"] = [[float(c) for c in p] for p in pts]
    return base.normalize(m)


def _fit_chain_to_mesh(
    mod: dict,
    V_sub: np.ndarray,
    bvh,
    kd,
    root_anchor: np.ndarray | None,
    tip_target: np.ndarray | None,
    cx: float,
    S: float,
    lock_midline_x: bool = False,
) -> dict:
    """Fit a tentacle/spine/neck/tail chain between `root_anchor` and `tip_target` inside the mesh."""
    m = base.normalize(mod)
    orig = [np.asarray(j, dtype=np.float64) for j in m["joints"]]
    n = len(orig)
    radius = float(m.get("radius", 0.04 * S))

    p0 = root_anchor.copy() if root_anchor is not None else orig[0].copy()
    pn = tip_target.copy() if tip_target is not None else orig[-1].copy()
    if lock_midline_x:
        p0[0] = cx
        pn[0] = cx

    if bvh is not None and not _is_inside(bvh, p0):
        p0 = _pull_inside(bvh, kd, p0, radius, S)
        if lock_midline_x:
            p0[0] = cx
    if bvh is not None and not _is_inside(bvh, pn):
        pn = _pull_inside(bvh, kd, pn, radius, S)
        if lock_midline_x:
            pn[0] = cx

    # Reposition intermediate joints by mapping template curve between new endpoints.
    orig_chord = orig[-1] - orig[0]
    new_chord = pn - p0
    orig_len = max(float(np.linalg.norm(orig_chord)), 1e-6)
    new_len = max(float(np.linalg.norm(new_chord)), 1e-6)
    scale_ratio = min(max(new_len / orig_len, 0.3), 2.5)
    t_hat = new_chord / new_len

    pts = [p0]
    for i in range(1, n - 1):
        frac = i / float(n - 1)
        orig_lin = orig[0] + frac * orig_chord
        orig_off = orig[i] - orig_lin
        pk = p0 + frac * new_chord + orig_off * min(scale_ratio, 1.0)
        if lock_midline_x:
            pk[0] = cx

        # Local cross-section slice perpendicular to chain chord.
        rel = V_sub - pk
        along = rel @ t_hat
        perp = np.linalg.norm(rel - np.outer(along, t_hat), axis=1)
        mask = (np.abs(along) < 0.08 * S) & (perp < 0.25 * S)
        if lock_midline_x:
            mask &= np.abs(V_sub[:, 0] - cx) < 0.22 * S
        sl = V_sub[mask]
        if len(sl) >= 5:
            cent = np.median(sl, axis=0)
            pk = 0.70 * cent + 0.30 * pk
            if lock_midline_x:
                pk[0] = cx
        if bvh is not None and not _is_inside(bvh, pk):
            pk = _pull_inside(bvh, kd, pk, radius, S)
            if lock_midline_x:
                pk[0] = cx
        pts.append(pk)
    pts.append(pn)

    pts = _enforce_min_lengths(pts, 0.01 * S)
    m["joints"] = [[float(c) for c in p] for p in pts]
    return base.normalize(m)


def _fit_to_mesh(
    core_bones: dict,
    mods: list[dict],
    V: np.ndarray,
    T,
    lo: np.ndarray,
    hi: np.ndarray,
    S: float,
) -> tuple[dict, list[dict]]:
    """Fit preset `core_bones` and `mods` onto real mesh geometry `(V, T)`."""
    if len(V) < 8:
        return core_bones, mods

    w = float(hi[0] - lo[0])
    d = float(hi[1] - lo[1])
    h = float(hi[2] - lo[2])
    cx = 0.5 * float(lo[0] + hi[0])
    z0 = float(lo[2])

    bvh, kd, V_sub = _make_spatial(V, T)
    is_sym = _mesh_is_symmetric(kd, V_sub, cx, S)

    # Record original parent bone tips so dependent accessories (eyes, ears, cape) follow cleanly.
    orig_tips: dict[str, np.ndarray] = {
        "root": np.asarray(core_bones["root"][1], dtype=np.float64),
        "body": np.asarray(core_bones["body"][1], dtype=np.float64),
    }
    for m in mods:
        js = m["joints"]
        suf = base.suffix_of(m)
        for seg_i in range(1, len(js)):
            orig_tips[f"{m['name']}_{seg_i:02d}{suf}"] = np.asarray(js[seg_i], dtype=np.float64)

    fitted: list[dict | None] = [None] * len(mods)

    # 1. Identify & fit floor-touching legs first (their roots anchor torso hip/shoulder Y).
    V_bot = V_sub[V_sub[:, 2] <= z0 + 0.15 * h]
    floor_leg_idx: dict[str, list[int]] = {"L": [], "R": [], "": []}
    for idx, m in enumerate(mods):
        if m["kind"] == "limb" and float(m["joints"][-1][2]) <= z0 + 0.15 * h:
            side = m.get("side", "")
            if is_sym and side == "R":
                continue
            floor_leg_idx.setdefault(side, []).append(idx)

    for side, indices in floor_leg_idx.items():
        if not indices:
            continue
        indices.sort(key=lambda i: float(mods[i]["joints"][-1][1]))
        if side == "L":
            side_bot = V_bot[V_bot[:, 0] > cx + 0.025 * w]
        elif side == "R":
            side_bot = V_bot[V_bot[:, 0] < cx - 0.025 * w]
        else:
            side_bot = V_bot

        clusters = _kmeans_xy(side_bot, len(indices))
        use_clusters = (
            len(clusters) == len(indices)
            and all(len(c) >= 3 for c in clusters)
            and all(
                float(np.linalg.norm(np.median(clusters[i][:, :2], axis=0) - np.median(clusters[j][:, :2], axis=0))) >= 0.04 * S
                for i in range(len(clusters))
                for j in range(i + 1, len(clusters))
            )
        )
        for pos, idx in enumerate(indices):
            if use_clusters:
                cl = clusters[pos]
            else:
                tip_xy = np.asarray(mods[idx]["joints"][-1][:2], dtype=np.float64)
                near = side_bot[np.linalg.norm(side_bot[:, :2] - tip_xy, axis=1) < 0.35 * S] if len(side_bot) else side_bot
                cl = near if len(near) >= 3 else None
            fitted[idx] = _fit_floor_leg(mods[idx], cl, V_sub, bvh, kd, cx, z0, h, S)

    # 2. Fit core `body` bone using midline torso vertices (and fitted hip/shoulder Y when available).
    body_h = np.asarray(core_bones["body"][0], dtype=np.float64)
    body_t = np.asarray(core_bones["body"][1], dtype=np.float64)
    hind_fit = next((fitted[i] for i, m in enumerate(mods) if m["name"] == "hind_leg" and m.get("side") == "L" and fitted[i]), None)
    front_fit = next((fitted[i] for i, m in enumerate(mods) if m["name"] == "front_leg" and m.get("side") == "L" and fitted[i]), None)

    if hind_fit is not None:
        hy = float(hind_fit["joints"][0][1])
        hz = float(hind_fit["joints"][0][2])
        body_h = np.array([cx, hy + 0.04 * S, hz], dtype=np.float64)
        # Snap body_h to midline torso centroid at this Y if available (above leg/belly clutter).
        t_sl = V_sub[(np.abs(V_sub[:, 0] - cx) < 0.22 * w) & (np.abs(V_sub[:, 1] - body_h[1]) < 0.12 * S) & (V_sub[:, 2] > z0 + 0.35 * h)]
        if len(t_sl) >= 5:
            body_h[2] = float(np.percentile(t_sl[:, 2], 60))
        body_h = _pull_inside(bvh, kd, body_h, 0.08 * S, S)
        body_h[0] = cx

        span_y = abs(float(core_bones["body"][0][1]) - float(core_bones["body"][1][1]))
        body_t = body_h + np.array([0.0, -max(span_y, 0.08 * S), 0.0], dtype=np.float64)
        body_t = _pull_inside(bvh, kd, body_t, 0.08 * S, S)
        body_t[0] = cx
    else:
        body_h = _pull_inside(bvh, kd, body_h, 0.08 * S, S)
        body_t = _pull_inside(bvh, kd, body_t, 0.08 * S, S)
        if is_sym:
            body_h[0] = cx
            body_t[0] = cx

    if float(np.linalg.norm(body_t - body_h)) < 0.02 * S:
        d_orig = np.asarray(core_bones["body"][1]) - np.asarray(core_bones["body"][0])
        dn = float(np.linalg.norm(d_orig))
        body_t = body_h + (d_orig / dn if dn > 1e-6 else np.array([0.0, -1.0, 0.0])) * (0.08 * S)

    core_bones = {
        "root": (_pt(cx, float(core_bones["root"][0][1]), z0), _pt(cx, float(core_bones["root"][1][1]), z0)),
        "body": (_pt(*body_h), _pt(*body_t)),
    }

    new_tips: dict[str, np.ndarray] = {
        "root": np.asarray(core_bones["root"][1], dtype=np.float64),
        "body": body_t.copy(),
    }

    def _record_tips(mod_d: dict) -> None:
        js = mod_d["joints"]
        suf = base.suffix_of(mod_d)
        for seg_i in range(1, len(js)):
            new_tips[f"{mod_d['name']}_{seg_i:02d}{suf}"] = np.asarray(js[seg_i], dtype=np.float64)

    for m in fitted:
        if m is not None:
            _record_tips(m)

    # 3. Fit remaining modules in topological order.
    for idx, m in enumerate(mods):
        if fitted[idx] is not None:
            continue
        side = m.get("side", "")
        if is_sym and side == "R":
            continue
        kind = m["kind"]
        name = m["name"]
        parent = m.get("parent", "body")
        radius = float(m.get("radius", 0.04 * S))
        orig = [np.asarray(j, dtype=np.float64) for j in m["joints"]]
        parent_delta = new_tips.get(parent, orig_tips.get(parent, np.zeros(3))) - orig_tips.get(parent, np.zeros(3))

        if kind == "tentacle" and name == "spine":
            # Spine runs from body tail to front-leg shoulder Y (or front torso).
            tip_t = orig[-1] + parent_delta
            if front_fit is not None:
                fy = float(front_fit["joints"][0][1])
                fz = float(front_fit["joints"][0][2])
                tip_t = np.array([cx, fy, fz], dtype=np.float64)
                t_sl = V_sub[(np.abs(V_sub[:, 0] - cx) < 0.22 * w) & (np.abs(V_sub[:, 1] - fy) < 0.12 * S) & (V_sub[:, 2] > z0 + 0.35 * h)]
                if len(t_sl) >= 5:
                    tip_t[2] = float(np.percentile(t_sl[:, 2], 60))
            fitted[idx] = _fit_chain_to_mesh(m, V_sub, bvh, kd, body_t, tip_t, cx, S, lock_midline_x=is_sym)

        elif kind == "tentacle" and name == "neck":
            root_a = new_tips.get(parent, orig[0] + parent_delta)
            # Head/snout extremity at front (-Y) of the mesh above the legs.
            front_pts = V_sub[(V_sub[:, 1] <= lo[1] + 0.14 * d) & (V_sub[:, 2] > z0 + 0.20 * h)]
            if len(front_pts) < 5:
                front_pts = V_sub[V_sub[:, 1] <= lo[1] + 0.18 * d]
            if len(front_pts) >= 5:
                tip_t = np.median(front_pts, axis=0)
                if is_sym:
                    tip_t[0] = cx
                tip_t = _pull_inside(bvh, kd, tip_t, radius, S)
                if is_sym:
                    tip_t[0] = cx
            else:
                tip_t = orig[-1] + parent_delta
            fitted[idx] = _fit_chain_to_mesh(m, V_sub, bvh, kd, root_a, tip_t, cx, S, lock_midline_x=is_sym)

        elif kind == "tentacle" and name in ("tail", "abdomen"):
            root_a = body_h.copy()
            rear_pts = V_sub[(V_sub[:, 1] >= hi[1] - 0.14 * d) & (V_sub[:, 2] > z0 + 0.10 * h)]
            if len(rear_pts) < 5:
                rear_pts = V_sub[V_sub[:, 1] >= hi[1] - 0.18 * d]
            if len(rear_pts) >= 5:
                tip_t = np.median(rear_pts, axis=0)
                if is_sym:
                    tip_t[0] = cx
                tip_t = _pull_inside(bvh, kd, tip_t, radius, S)
                if is_sym:
                    tip_t[0] = cx
            else:
                tip_t = orig[-1] + parent_delta
            fitted[idx] = _fit_chain_to_mesh(m, V_sub, bvh, kd, root_a, tip_t, cx, S, lock_midline_x=is_sym)

        elif kind == "tentacle" and name == "ear":
            shifted = [p + parent_delta for p in orig]
            shifted[0] = _pull_inside(bvh, kd, shifted[0], radius, S)
            # Snap ear tip toward highest local vertices near shifted tip if mesh has ears.
            ear_near = V_sub[np.linalg.norm(V_sub - shifted[-1], axis=1) < 0.22 * S]
            if len(ear_near) >= 4:
                top_i = int(np.argmax(ear_near[:, 2]))
                shifted[-1] = _pull_inside(bvh, kd, ear_near[top_i], radius, S)
            else:
                shifted[-1] = _pull_inside(bvh, kd, shifted[-1], radius, S)
            for k in range(1, len(shifted) - 1):
                shifted[k] = _pull_inside(bvh, kd, 0.5 * (shifted[0] + shifted[-1]), radius, S)
            shifted = _enforce_min_lengths(shifted, 0.01 * S)
            mm = base.normalize(m)
            mm["joints"] = [[float(c) for c in p] for p in shifted]
            fitted[idx] = base.normalize(mm)

        elif kind == "tentacle":
            # Radial tentacles (octopus) or generic chains: snap tip in radial sector & pull interior.
            p0 = _pull_inside(bvh, kd, orig[0] + parent_delta, radius, S)
            ray_xy = orig[-1][:2] - np.array([cx, 0.5 * float(lo[1] + hi[1])])
            ang0 = math.atan2(float(ray_xy[1]), float(ray_xy[0]))
            rel_xy = V_sub[:, :2] - np.array([cx, 0.5 * float(lo[1] + hi[1])])
            angs = np.arctan2(rel_xy[:, 1], rel_xy[:, 0])
            da = np.abs(np.arctan2(np.sin(angs - ang0), np.cos(angs - ang0)))
            sector = V_sub[da < math.radians(28.0)]
            if len(sector) >= 5:
                rads = np.linalg.norm(sector[:, :2] - p0[:2], axis=1)
                outer = sector[rads >= np.percentile(rads, 90)]
                tip_t = np.median(outer, axis=0) if len(outer) else orig[-1] + parent_delta
                tip_t = _pull_inside(bvh, kd, tip_t, radius, S)
            else:
                tip_t = _pull_inside(bvh, kd, orig[-1] + parent_delta, radius, S)
            fitted[idx] = _fit_chain_to_mesh(m, V_sub, bvh, kd, p0, tip_t, cx, S, lock_midline_x=False)

        elif kind == "limb":
            # Non-floor limbs (wings, spider mandibles).
            p0 = _pull_inside(bvh, kd, orig[0] + parent_delta, radius, S)
            if name == "wing":
                side_mask = (V_sub[:, 0] > cx + 0.30 * w) if side != "R" else (V_sub[:, 0] < cx - 0.30 * w)
                wing_pts = V_sub[side_mask]
                if len(wing_pts) >= 5:
                    ext = wing_pts[:, 0] if side != "R" else -wing_pts[:, 0]
                    tip_pool = wing_pts[ext >= np.percentile(ext, 92)]
                    tip_t = _pull_inside(bvh, kd, np.median(tip_pool, axis=0), radius, S)
                else:
                    tip_t = _pull_inside(bvh, kd, orig[-1] + parent_delta, radius, S)
            elif name == "mandible":
                # Keep spider chelicerae/mandibles near the front midline so they never snap sideways onto leg1.
                s_sign = 1.0 if side != "R" else -1.0
                front_y = float(body_t[1])
                mand_mask = (
                    (s_sign * (V_sub[:, 0] - cx) >= 0.01 * w)
                    & (s_sign * (V_sub[:, 0] - cx) <= 0.16 * w)
                    & (V_sub[:, 1] <= front_y + 0.05 * S)
                )
                mand_pts = V_sub[mand_mask]
                if len(mand_pts) >= 4:
                    p0 = _pull_inside(bvh, kd, np.percentile(mand_pts, 65, axis=0), radius, S)
                    p0[0] = float(np.clip(p0[0], cx - 0.14 * w, cx + 0.14 * w))
                    front_tip = mand_pts[np.argmin(mand_pts[:, 1])]
                    tip_t = _pull_inside(bvh, kd, front_tip, radius, S)
                    tip_t[0] = float(np.clip(tip_t[0], cx - 0.14 * w, cx + 0.14 * w))
                else:
                    tip_t = _pull_inside(bvh, kd, orig[-1] + parent_delta, radius, S)
                    tip_t[0] = float(np.clip(tip_t[0], cx - 0.14 * w, cx + 0.14 * w))
            else:
                tip_t = _pull_inside(bvh, kd, orig[-1] + parent_delta, radius, S)

            mm = _fit_chain_to_mesh(m, V_sub, bvh, kd, p0, tip_t, cx, S, lock_midline_x=False)
            pts = [np.asarray(j, dtype=np.float64) for j in mm["joints"]]
            pts = _enforce_coplanar_limb(pts, orig, S)
            pts = _enforce_min_lengths(pts, 0.01 * S)
            mm["joints"] = [[float(c) for c in p] for p in pts]
            fitted[idx] = base.normalize(mm)

        elif kind in ("aim", "socket"):
            p0 = _pull_inside(bvh, kd, orig[0] + parent_delta, radius, S)
            aim_dir = orig[-1] - orig[0]
            alen = max(float(np.linalg.norm(aim_dir)), 0.02 * S)
            aim_hat = aim_dir / max(float(np.linalg.norm(aim_dir)), 1e-6)
            mm = base.normalize(m)
            mm["joints"] = [[float(c) for c in p0], [float(c) for c in (p0 + aim_hat * alen)]]
            fitted[idx] = base.normalize(mm)

        elif kind == "cloth":
            mm = base.normalize(m)
            mm["columns"] = [
                [[float(c) for c in (np.asarray(p, dtype=np.float64) + parent_delta)] for p in col]
                for col in mm["columns"]
            ]
            mm["joints"] = mm["columns"][len(mm["columns"]) // 2]
            fitted[idx] = base.normalize(mm)

        else:
            fitted[idx] = base.normalize(m)

        if fitted[idx] is not None:
            _record_tips(fitted[idx])

    # 4. Exact L/R mirror symmetry for right-side modules when mesh is symmetric.
    if is_sym:
        by_name_l = {m["name"]: m for m in fitted if m is not None and m.get("side") == "L"}
        for idx, m in enumerate(mods):
            if fitted[idx] is None and m.get("side") == "R":
                left = by_name_l.get(m["name"])
                fitted[idx] = base.mirror_module(left, cx) if left is not None else base.normalize(m)

    out_mods = [base.normalize(m) for m in fitted if m is not None]
    return core_bones, out_mods


def build_preset(
    preset_id: str,
    lo=None,
    hi=None,
    V=None,
    T=None,
) -> tuple[dict, list[dict]]:
    """Build `(core_bones, modules_list)` for `preset_id` fitted to bounding box `(lo, hi)`
    and optionally snapped directly to mesh geometry `(V, T)`.

    `lo` and `hi` are `(x, y, z)` corners in rig/world space; when either is omitted (and `V` is
    not provided), defaults to `lo=(-0.5, -0.5, 0.0)`, `hi=(0.5, 0.5, 1.5)`.
    """
    if preset_id not in _BUILDERS:
        raise ValueError(f"Unknown preset: {preset_id!r} (expected one of {sorted(_BUILDERS)})")

    V_arr = None
    if V is not None:
        V_arr = np.asarray(V, dtype=np.float64)
        if V_arr.ndim == 2 and len(V_arr) > 0:
            lo = V_arr.min(axis=0)
            hi = V_arr.max(axis=0)
        else:
            V_arr = None

    if lo is None or hi is None:
        lo, hi = DEFAULT_LO, DEFAULT_HI

    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    w = float(hi_arr[0] - lo_arr[0])
    d = float(hi_arr[1] - lo_arr[1])
    h = float(hi_arr[2] - lo_arr[2])
    cx = 0.5 * float(lo_arr[0] + hi_arr[0])
    cy = 0.5 * float(lo_arr[1] + hi_arr[1])
    z0 = float(lo_arr[2])
    S = max(h, d * 0.7, w * 0.7, 0.02)

    core_bones, mods = _BUILDERS[preset_id](cx, cy, z0, S, w)
    if V_arr is not None:
        core_bones, mods = _fit_to_mesh(core_bones, mods, V_arr, T, lo_arr, hi_arr, S)
    return core_bones, mods
