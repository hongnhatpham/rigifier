"""Shared schema, helpers, and registry contract for Rigifier custom rig modules.

Every custom module (N-joint limb, Spline-IK tentacle, cloth/hair simulation chain or sheet,
rigid socket, aim bone) lives in the rig's plan (`rig["rf_parts"]`, JSON) and implements:

    bone_names(mod) -> list[str]
    build_deform(arm, mod, height) -> list[EditBone]
    sync_from_bones(rig, mod) -> dict
    build_controls(ctx, mod) -> None
    setup_pose(ctx, mod) -> None
    snap(context, rig, mod, to_ik) -> bool   # optional, for FK/IK modules
    ui_info(rig, mod) -> dict               # optional, control names & capabilities
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import bpy
import numpy as np
from mathutils import Vector

from ..skeleton import ROLE

PLAN = "rf_parts"
PREFIX = "part:"
MOD_TAG = "rf_mod"
MOD_KIND = "rf_mod_kind"
MECH_COLL = "RF_Mechanisms"

KINDS = (
    ("limb", "Limb (IK/FK)", "Adjustable N-joint limb (2..12 segments) with IK, pole, stretch & FK"),
    ("tentacle", "Tentacle / Tail", "Spline-IK + FK + Curl chain for tentacles, tails, whips & necks"),
    ("hair", "Hair / Ribbon Sim", "Dynamic 1D strand driven by Blender Cloth physics + IK/FK blend"),
    ("cloth", "Cloth Sheet / Cape", "Dynamic 2D cloth grid (capes, skirts, coats) with Cloth sim + IK/FK"),
    ("aim", "Aim / Look-At", "Single bone with look-at IK target and FK fallback (eyes, turrets)"),
    ("socket", "Rigid Socket", "Single FK attachment bone (weapons, hats, props, armour)"),
)

VALID_KINDS = {k for k, _, _ in KINDS}

SIM_PRESETS = {
    "hair": {
        "mass": 0.15,
        "tension_stiffness": 18.0,
        "compression_stiffness": 18.0,
        "shear_stiffness": 12.0,
        "bending_stiffness": 1.2,
        "air_damping": 1.8,
        "tension_damping": 8.0,
        "bending_damping": 2.5,
        "pin_stiffness": 1.0,
    },
    "light_cloth": {
        "mass": 0.2,
        "tension_stiffness": 10.0,
        "compression_stiffness": 10.0,
        "shear_stiffness": 8.0,
        "bending_stiffness": 0.3,
        "air_damping": 1.2,
        "tension_damping": 4.0,
        "bending_damping": 0.5,
        "pin_stiffness": 1.0,
    },
    "heavy_cloth": {
        "mass": 0.6,
        "tension_stiffness": 40.0,
        "compression_stiffness": 40.0,
        "shear_stiffness": 25.0,
        "bending_stiffness": 3.0,
        "air_damping": 1.5,
        "tension_damping": 10.0,
        "bending_damping": 3.0,
        "pin_stiffness": 1.0,
    },
    "stiff": {
        "mass": 0.35,
        "tension_stiffness": 60.0,
        "compression_stiffness": 60.0,
        "shear_stiffness": 40.0,
        "bending_stiffness": 12.0,
        "air_damping": 2.5,
        "tension_damping": 15.0,
        "bending_damping": 6.0,
        "pin_stiffness": 1.0,
    },
}


@dataclass
class BuildContext:
    """Shared context passed from controls.py into every module's build_controls & setup_pose."""

    rig: Any
    scene: Any
    height: float
    radii: dict = field(default_factory=dict)
    shapes: dict = field(default_factory=dict)
    eb: Any = None
    pb: Any = None
    bones: Any = None
    made: dict = field(default_factory=dict)
    # Edit-mode bone factories
    new: Callable | None = None
    flat: Callable | None = None
    # Pose-mode helpers
    con: Callable | None = None
    copy: Callable | None = None
    look: Callable | None = None
    put: Callable | None = None
    rad: Callable | None = None
    driver: Callable | None = None
    average: Callable | None = None
    prop: Callable | None = None
    switch: Callable | None = None


def suffix_of(mod: dict) -> str:
    return f".{mod['side']}" if mod.get("side") else ""


def mod_key(mod: dict) -> str:
    """Unique identifier for a single-sided or centre module instance (e.g. 'leg_extra.L', 'tail')."""
    return f"{mod['name']}{suffix_of(mod)}"


def ctl_name(prefix: str, mod: dict, tag: str = "") -> str:
    """Blender-friendly control/mechanism bone name with .L/.R ALWAYS at the end so side
    colouring, picker mirroring, and X-mirror work natively (e.g. 'c_spider_leg_ik.L')."""
    return f"{prefix}_{mod['name']}{tag}{suffix_of(mod)}"


def normalize(mod: dict) -> dict:
    """Return a normalized copy of a module dict, upgrading legacy v0.5 rf_parts dicts cleanly."""
    m = dict(mod)
    kind = m.get("kind")
    if kind not in VALID_KINDS:
        # Legacy v0.5 parts without a kind become tentacles (preserving Curl + upgrading with Spline-IK)
        kind = "tentacle"
    m["kind"] = kind
    m.setdefault("name", "part")
    m.setdefault("side", "")
    m.setdefault("parent", "root")
    m.setdefault("radius", 0.03)

    if kind == "cloth":
        cols = m.get("columns")
        if not cols:
            base_js = m.get("joints") or [[0.0, 0.0, 0.5], [0.0, 0.0, 0.0]]
            n_cols = int(m.get("sim", {}).get("grid_cols", 3))
            width = float(m.get("sim", {}).get("width", max(0.18, 4.0 * float(m["radius"]))))
            cols = make_grid_columns(base_js, n_cols, width)
        m["columns"] = [[[float(c) for c in p] for p in col] for col in cols]
        m["joints"] = m["columns"][len(m["columns"]) // 2]
        m.setdefault("sim", {})
        m["sim"] = {
            "preset": m["sim"].get("preset", "heavy_cloth"),
            "grid_cols": len(m["columns"]),
            "width": float(m["sim"].get("width", max(0.18, 4.0 * float(m["radius"])))),
            "pin_count": int(m["sim"].get("pin_count", 1)),
            "use_colliders": bool(m["sim"].get("use_colliders", True)),
        }
    elif kind == "hair":
        m.setdefault("joints", [[0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
        m["joints"] = [[float(c) for c in p] for p in m["joints"]]
        m.setdefault("sim", {})
        m["sim"] = {
            "preset": m["sim"].get("preset", "hair"),
            "grid_cols": 1,
            "width": float(m["sim"].get("width", max(0.03, 1.5 * float(m["radius"])))),
            "pin_count": int(m["sim"].get("pin_count", 1)),
            "use_colliders": bool(m["sim"].get("use_colliders", True)),
        }
    else:
        m.setdefault("joints", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])
        m["joints"] = [[float(c) for c in p] for p in m["joints"]]

    if kind == "limb":
        if len(m["joints"]) < 3:
            m["joints"] = resample_joints(m["joints"], 2)
        m.setdefault("bend_back", False)
        if m.get("end_effector") not in ("none", "foot", "hand"):
            m["end_effector"] = "none"
        m.setdefault("ik_default", True)
    elif kind == "tentacle":
        if len(m["joints"]) < 2:
            m["joints"] = resample_joints(m["joints"], 4)
        segs = len(m["joints"]) - 1
        m.setdefault("handles", int(np.clip(round(segs / 2) + 1, 2, 5)))
        m.setdefault("ik_default", True)
    elif kind in ("hair", "cloth"):
        m.setdefault("sim_default", True)
        m.setdefault("ik_default", True)
    elif kind == "aim":
        if len(m["joints"]) > 2:
            m["joints"] = [m["joints"][0], m["joints"][-1]]
        m.setdefault("ik_default", True)
    elif kind == "socket":
        if len(m["joints"]) > 2:
            m["joints"] = [m["joints"][0], m["joints"][-1]]
        m.setdefault("ik_default", False)
    return m


def load(rig) -> list[dict]:
    """Load and normalize all custom modules from `rig`."""
    raw = rig.get(PLAN, "[]")
    items = json.loads(raw) if isinstance(raw, str) else list(raw)
    return [normalize(m) for m in items]


def save(rig, mods: list[dict]) -> None:
    """Persist custom modules to `rig`."""
    rig[PLAN] = json.dumps([normalize(m) for m in mods])


def resample_joints(joints: list[list[float]], segments: int) -> list[list[float]]:
    """Resample a 3D polyline into `segments + 1` evenly spaced points along arc length."""
    segments = max(1, int(segments))
    pts = [np.asarray(p, dtype=np.float64) for p in joints]
    if len(pts) < 2:
        p0 = pts[0] if pts else np.zeros(3)
        pts = [p0, p0 + np.array([0.0, 0.0, 0.2])]
    lens = [0.0]
    for a, b in zip(pts, pts[1:]):
        lens.append(lens[-1] + float(np.linalg.norm(b - a)))
    total = lens[-1]
    if total < 1e-9:
        p0 = pts[0]
        return [[float(c) for c in (p0 + np.array([0.0, 0.0, 0.1 * i / segments]))]
                for i in range(segments + 1)]
    out = []
    for k in range(segments + 1):
        target = total * (k / segments)
        if k == 0:
            out.append(pts[0].tolist())
            continue
        if k == segments:
            out.append(pts[-1].tolist())
            continue
        idx = 0
        while idx + 1 < len(lens) - 1 and lens[idx + 1] < target:
            idx += 1
        span = max(lens[idx + 1] - lens[idx], 1e-12)
        t = (target - lens[idx]) / span
        p = pts[idx] * (1.0 - t) + pts[idx + 1] * t
        out.append([float(c) for c in p])
    return out


def make_grid_columns(center_joints: list[list[float]], n_cols: int, width: float) -> list[list[list[float]]]:
    """Expand a centre polyline into `n_cols` parallel chains spread across width."""
    n_cols = max(2, int(n_cols))
    pts = [np.asarray(p, dtype=np.float64) for p in center_joints]
    d = pts[-1] - pts[0]
    dn = np.linalg.norm(d)
    d = d / dn if dn > 1e-9 else np.array([0.0, 0.0, -1.0])
    # Spread perpendicular to the chain direction, preferring world X (across a cape/skirt).
    side = np.array([1.0, 0.0, 0.0])
    side = side - d * float(side @ d)
    if np.linalg.norm(side) < 0.2:
        side = np.array([0.0, 1.0, 0.0])
        side = side - d * float(side @ d)
    side = side / max(float(np.linalg.norm(side)), 1e-9)
    cols = []
    for c in range(n_cols):
        u = (c / (n_cols - 1) - 0.5) * width
        cols.append([[float(v) for v in (p + side * u)] for p in pts])
    return cols


def resample_module(mod: dict, segments: int, grid_cols: int | None = None) -> dict:
    """Return a copy of `mod` with adjusted segment count (and optional column count for cloth)."""
    m = normalize(mod)
    if m["kind"] in ("socket", "aim"):
        return m
    min_seg = 2 if m["kind"] == "limb" else 1
    segments = max(min_seg, min(24, int(segments)))
    if m["kind"] == "cloth":
        cols = [resample_joints(col, segments) for col in m["columns"]]
        if grid_cols is not None and int(grid_cols) != len(cols):
            center = resample_joints(m["joints"], segments)
            width = float(m["sim"].get("width", 0.25))
            cols = make_grid_columns(center, max(2, min(12, int(grid_cols))), width)
        m["columns"] = cols
        m["joints"] = cols[len(cols) // 2]
        m["sim"]["grid_cols"] = len(cols)
    else:
        m["joints"] = resample_joints(m["joints"], segments)
        if m["kind"] == "tentacle":
            m["handles"] = int(np.clip(m.get("handles", 3), 2, min(6, segments + 1)))
    return m


def convert_module(mod: dict, new_kind: str) -> dict:
    """Convert an existing module to a different kind while preserving its joints and parent."""
    if new_kind not in VALID_KINDS:
        raise ValueError(f"Unknown module kind: {new_kind}")
    m = normalize(mod)
    old_kind = m["kind"]
    if old_kind == new_kind:
        return m
    base = {
        "name": m["name"],
        "kind": new_kind,
        "side": m["side"],
        "parent": m["parent"],
        "joints": list(m["joints"]),
        "radius": m["radius"],
    }
    if new_kind == "limb" and len(base["joints"]) < 3:
        base["joints"] = resample_joints(base["joints"], 2)
    elif new_kind in ("tentacle", "hair", "cloth") and len(base["joints"]) < 3:
        base["joints"] = resample_joints(base["joints"], 4)
    elif new_kind in ("socket", "aim") and len(base["joints"]) > 2:
        base["joints"] = [base["joints"][0], base["joints"][-1]]
    return normalize(base)


def mirror_module(mod: dict, centre_x: float = 0.0) -> dict:
    """Mirror a sided module across X = `centre_x` in rig space."""
    m = normalize(mod)
    twin = dict(m)
    if m["side"] == "L":
        twin["side"] = "R"
    elif m["side"] == "R":
        twin["side"] = "L"
    twin["joints"] = [[2.0 * centre_x - j[0], j[1], j[2]] for j in m["joints"]]
    if "end_joints" in m and m["end_joints"]:
        twin["end_joints"] = [[2.0 * centre_x - j[0], j[1], j[2]] for j in m["end_joints"]]
    if "columns" in m:
        twin["columns"] = [[[2.0 * centre_x - j[0], j[1], j[2]] for j in col] for col in reversed(m["columns"])]
    pp = m["parent"]
    if pp and pp.endswith((".L", ".R")):
        twin["parent"] = pp[:-1] + ("R" if pp[-1] == "L" else "L")
    return normalize(twin)


def default_roll_z(head: Vector, tail: Vector) -> Vector:
    """Consistent bone Z roll target so chains bend cleanly about local X."""
    d = (tail - head).normalized() if (tail - head).length > 1e-9 else Vector((0, 0, 1))
    return Vector((0, -1, 0)) if abs(d.z) > 0.8 else Vector((0, 0, 1))


def tag_deform(eb_bone, role_name: str, mod: dict, z: Vector) -> None:
    """Apply standard Rigifier deform bone tags and roll metadata."""
    eb_bone.align_roll(z)
    eb_bone["rf_z"] = tuple(float(c) for c in z)
    eb_bone.use_deform = True
    eb_bone[ROLE] = PREFIX + role_name
    eb_bone[MOD_TAG] = mod_key(mod)
    eb_bone[MOD_KIND] = mod["kind"]


def tag_control(eb_bone, mod: dict) -> None:
    """Tag a control or mechanism edit bone with its owning module."""
    eb_bone[MOD_TAG] = mod_key(mod)
    eb_bone[MOD_KIND] = mod["kind"]


def mech_collection(scene):
    """Hidden collection holding module auxiliary objects (Spline-IK curves, Cloth proxies, Colliders)."""
    coll = bpy.data.collections.get(MECH_COLL)
    if coll is None:
        coll = bpy.data.collections.new(MECH_COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    coll.hide_render = True
    return coll


def rig_id(rig) -> str:
    """Return a stable per-rig ID stored in `rig['rf_id']`, generating one if absent."""
    rid = rig.get("rf_id")
    if not rid:
        rid = uuid.uuid4().hex[:12]
        rig["rf_id"] = rid
    return str(rid)


def is_owned_by(ob, rig) -> bool:
    """Return True if auxiliary object `ob` belongs to `rig` (survives rig renames)."""
    if ob is None or rig is None:
        return False
    oid = ob.get("rf_owner_id")
    if oid:
        return str(oid) == rig_id(rig)
    return ob.get("rf_owner") == rig.name


def tag_aux(ob, rig, mod: dict | None = None) -> None:
    """Tag an auxiliary object with stable rig ownership (`rf_owner_id`, `rf_owner`, optional `rf_mod`)."""
    ob["rf_owner_id"] = rig_id(rig)
    ob["rf_owner"] = rig.name
    if mod is not None:
        ob[MOD_TAG] = mod_key(normalize(mod))


def find_sim_proxies(rig) -> list:
    """Return all Cloth/Hair simulation proxy mesh objects owned by `rig` (rename-proof)."""
    return [
        ob for ob in bpy.data.objects
        if ob.type == "MESH"
        and is_owned_by(ob, rig)
        and (ob.get("rf_sim_proxy") == 1 or ob.name.startswith("RF_SIM_"))
    ]


def cleanup_aux(rig, keep_names: set[str] | None = None) -> None:
    """Remove auxiliary curve/proxy/collider objects created by Rigifier modules for `rig`."""
    keep = keep_names or set()
    for ob in list(bpy.data.objects):
        if is_owned_by(ob, rig) and ob.name not in keep:
            data = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Curve):
                    bpy.data.curves.remove(data)
                elif isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)


def set_module_ik_visibility(rig, mod_k: str, to_ik: bool) -> None:
    """Ensure the bone collection for the active mode (IK or FK) is visible."""
    cols = rig.data.collections
    name = "Parts IK" if to_ik else "Parts FK"
    if name in cols:
        cols[name].is_visible = True
