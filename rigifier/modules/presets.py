"""One-click modular creature and custom rig presets for Rigifier.

Each preset builds `(core_bones, modules_list)` sized to a mesh bounding box `(lo, hi)` in
rig/world space (facing `-Y`, left on `+X`, floor at `lo[2]`). Every module dict is normalized
through `base.normalize(...)`, ordered topologically so every parent bone exists before its
children, and uses `base.mirror_module(mod, cx)` for exact left/right symmetry.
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


def _quadruped(cx: float, cy: float, z0: float, S: float) -> tuple[dict, list[dict]]:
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


def _arachnid(cx: float, cy: float, z0: float, S: float) -> tuple[dict, list[dict]]:
    core_bones = {
        "root": (_pt(cx, cy, z0), _pt(cx, cy + 0.12 * S, z0)),
        "body": (_pt(cx, cy + 0.06 * S, z0 + 0.28 * S), _pt(cx, cy - 0.18 * S, z0 + 0.28 * S)),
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
            _pt(cx, cy + 0.06 * S, z0 + 0.28 * S),
            _pt(cx, cy + 0.22 * S, z0 + 0.34 * S),
            _pt(cx, cy + 0.39 * S, z0 + 0.35 * S),
            _pt(cx, cy + 0.54 * S, z0 + 0.29 * S),
        ],
    }))

    # 2. 4 leg pairs (8 legs total), 5 segments each, fanned front-to-back along Y and arched to floor z0.
    # Each leg lies strictly in its own vertical radial plane so IK pole placement has 0.000 mm drift.
    leg_specs = (
        # (name, socket_x_off, socket_y_off, azimuth_deg_from_+X, reach, peak_z)
        ("leg1", 0.10, -0.12, -48.0, 0.62, 0.48),
        ("leg2", 0.11, -0.05, -16.0, 0.58, 0.46),
        ("leg3", 0.11, 0.02, 18.0, 0.58, 0.46),
        ("leg4", 0.10, 0.09, 50.0, 0.64, 0.50),
    )
    for lname, sx_off, sy_off, az_deg, reach_k, peak_k in leg_specs:
        ang = math.radians(az_deg)
        ux = math.cos(ang)
        uy = math.sin(ang)
        x_base = cx + sx_off * S
        y_base = cy + sy_off * S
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
            _pt(cx + 0.055 * S, cy - 0.18 * S, z0 + 0.26 * S),
            _pt(cx + 0.070 * S, cy - 0.27 * S, z0 + 0.23 * S),
            _pt(cx + 0.035 * S, cy - 0.30 * S, z0 + 0.15 * S),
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
            _pt(cx + 0.04 * S, cy - 0.19 * S, z0 + 0.30 * S),
            _pt(cx + 0.04 * S, cy - 0.25 * S, z0 + 0.30 * S),
        ],
    }, cx))

    return core_bones, mods


def _winged(cx: float, cy: float, z0: float, S: float) -> tuple[dict, list[dict]]:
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


def _octopus(cx: float, cy: float, z0: float, S: float) -> tuple[dict, list[dict]]:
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


def _custom(cx: float, cy: float, z0: float, S: float) -> tuple[dict, list[dict]]:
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


def build_preset(
    preset_id: str,
    lo=None,
    hi=None,
) -> tuple[dict, list[dict]]:
    """Build `(core_bones, modules_list)` for `preset_id` fitted to bounding box `(lo, hi)`.

    `lo` and `hi` are `(x, y, z)` corners in rig/world space; when either is omitted, defaults to
    `lo=(-0.5, -0.5, 0.0)`, `hi=(0.5, 0.5, 1.5)`.
    """
    if preset_id not in _BUILDERS:
        raise ValueError(f"Unknown preset: {preset_id!r} (expected one of {sorted(_BUILDERS)})")
    if lo is None or hi is None:
        lo, hi = DEFAULT_LO, DEFAULT_HI

    w = float(hi[0]) - float(lo[0])
    d = float(hi[1]) - float(lo[1])
    h = float(hi[2]) - float(lo[2])
    _ = w  # kept for clarity alongside d, h
    cx = 0.5 * (float(lo[0]) + float(hi[0]))
    cy = 0.5 * (float(lo[1]) + float(hi[1]))
    z0 = float(lo[2])
    S = max(h, d * 0.7, 0.5)

    return _BUILDERS[preset_id](cx, cy, z0, S)
