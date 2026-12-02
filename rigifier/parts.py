"""Extra custom bone modules on top of any rig (humanoid or custom creature):
N-joint limbs, Spline-IK tentacles/tails, Cloth & Hair simulation chains/sheets,
aim bones, and rigid sockets.

Every module lives in the rig's plan (`rig["rf_parts"]`, JSON) and is built by
`rigifier.modules`, so it survives re-rigging, joint edits, resizing, and type conversion.
"""

from __future__ import annotations

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import detect, modules
from .modules import presets as presets_mod
from .modules import (
    BuildContext,
    KINDS,
    MOD_KIND,
    MOD_TAG,
    PLAN,
    PREFIX,
    SIM_PRESETS,
    VALID_KINDS,
    bone_names,
    build_deform,
    cleanup_aux,
    convert_module,
    default_spawn_joints,
    find_module,
    is_module_ik,
    load,
    mirror_module,
    mod_key,
    normalize,
    primary_control,
    resample_joints,
    resample_module,
    save,
    snap_module,
    sync_from_bones,
)
from .skeleton import ROLE, helper


# --- tracing a part from its tip ---------------------------------------------------------------


def _seg_dist(p, segs):
    best = np.inf
    for h, t in segs:
        d = t - h
        f = np.clip((p - h) @ d / max(d @ d, 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(p - (h + f * d))))
    return best


def trace(V, T, tip, height, body_segments):
    """Centre line from a tip on the surface into the body: points from tip to base, and radii."""
    bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    hit = bvh.find_nearest(Vector(tip))
    if hit[0] is None:
        return [], []
    p0 = np.array(hit[0])
    A = V[T]
    flat = A.reshape(-1, 3)
    _, tri = np.unique(np.round(flat / (1e-5 * height)).astype(np.int64), axis=0, return_inverse=True)
    tri = tri.reshape(-1, 3)
    cen = A.mean(1)
    near = np.linalg.norm(V - p0, axis=1) < 0.05 * height
    if near.sum() > 3:
        d = detect._unit(V[near].mean(0) - p0)
    else:
        d = detect._unit(-np.asarray(hit[1]))
    step = 0.01 * height
    c, pts, radii = p0.copy(), [p0], []
    for k in range(300):
        q = c + d * step
        reach = max(6 * (float(np.median(radii)) if radii else 0.04 * height), 4 * step)
        m = np.linalg.norm(cen - q, axis=1) < reach
        if m.sum() < 4:
            break
        loops = detect._slice_loops(A[m], tri[m], (A[m] - q) @ d, 1e-9)
        if not loops:
            break
        cc, r = min(loops, key=lambda lp: np.linalg.norm(lp[0] - q))
        if np.linalg.norm(cc - q) > 3 * max(r, step):
            break
        if k > 2 and r > 2.2 * float(np.median(radii[-5:])):
            break  # the slice widened: the part has joined the body
        if k > 1 and body_segments and _seg_dist(cc, body_segments) < 0.5 * r:
            break  # reached the inside of the body
        d = detect._unit(0.6 * d + 0.4 * detect._unit(cc - c))
        c = cc
        pts.append(cc)
        radii.append(r)
    return pts, radii


def _body_segments(rig):
    mw = rig.matrix_world
    segs, owners = [], []
    for b in rig.data.bones:
        if b.use_deform and b.get(ROLE) != "root" and not helper(b.get(ROLE, "")):
            segs.append((np.array(mw @ b.head_local), np.array(mw @ b.tail_local)))
            owners.append(b.name)
    return segs, owners


def make_part(V, T, tip, height, rig, centre_x, name="", kind="tentacle", segments=0,
              grid_cols=3, mirror=True, end_effector="none"):
    """Trace one module (and its mirror twin when symmetric) from `tip` in world space."""
    if kind not in VALID_KINDS:
        kind = "tentacle"
    segs, owners = _body_segments(rig)
    pts, radii = trace(V, T, tip, height, segs)
    if len(pts) < 3:
        return []
    line = pts[::-1]  # base first
    length = sum(np.linalg.norm(line[i + 1] - line[i]) for i in range(len(line) - 1))
    r = float(np.median(radii)) if radii else 0.02 * height
    if kind in ("socket", "aim"):
        n = 1
    elif segments and int(segments) > 0:
        min_seg = 2 if kind == "limb" else 1
        n = int(np.clip(int(segments), min_seg, 24))
    else:
        lo = 2 if kind == "limb" else 1
        n = int(np.clip(round(length / max(2.2 * r, 1e-6)), lo, 12))
    joints = detect._split(line, np.linspace(0, 1, n + 1))
    base_pt = joints[0]
    dists = [_seg_dist(base_pt, [s]) for s in segs]
    parent = owners[int(np.argmin(dists))] if owners else "root"
    if not name:
        name = _guess_name(parent, joints, kind)
    off = joints[-1][0] - centre_x
    sided = abs(off) > 0.02 * height
    raw = {
        "name": name,
        "kind": kind,
        "joints": [[float(c) for c in j] for j in joints],
        "parent": parent,
        "side": ("L" if off > 0 else "R") if sided else "",
        "radius": r,
    }
    if kind == "limb":
        raw["end_effector"] = end_effector
    if kind == "cloth":
        raw["sim"] = {"grid_cols": max(2, int(grid_cols)), "width": max(0.18 * height, 4.0 * r)}
    part = normalize(raw)
    out = [part]
    if sided and mirror:  # look for a twin on the other side
        mirrored = np.array([2 * centre_x - tip[0], tip[1], tip[2]])
        bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
        hit = bvh.find_nearest(Vector(mirrored))
        twin_len = 0.0
        if hit[0] is not None and (Vector(mirrored) - hit[0]).length < 0.03 * height:
            tp, _ = trace(V, T, mirrored, height, segs)
            twin_len = sum(np.linalg.norm(tp[i + 1] - tp[i]) for i in range(len(tp) - 1))
        if abs(twin_len - length) < 0.35 * length:
            out.append(mirror_module(part, centre_x))
    return out


def spawn_part(rig, origin, height, centre_x, kind="limb", name="", segments=0,
               grid_cols=3, parent="", mirror=False, end_effector="none"):
    """Spawn a custom module directly at `origin` (world space), without mesh tracing.
    Returns module dicts with joints in world space (caller converts to rig space)."""
    if kind not in VALID_KINDS:
        kind = "limb"
    origin_v = Vector(origin)
    segs, owners = _body_segments(rig)
    if not parent:
        if owners:
            dists = [_seg_dist(np.array(origin_v), [s]) for s in segs]
            parent = owners[int(np.argmin(dists))]
        elif "pelvis" in rig.data.bones:
            parent = "pelvis"
        elif "body" in rig.data.bones:
            parent = "body"
        else:
            parent = "root"
    off = origin_v.x - centre_x
    sided = abs(off) > 0.02 * height
    side = ("L" if off > 0 else "R") if sided else ""
    if segments and int(segments) > 0:
        n = int(segments)
    else:
        n = {"limb": 3, "tentacle": 6, "hair": 5, "cloth": 4, "aim": 1, "socket": 1}[kind]
    joints = default_spawn_joints(kind, origin_v, height, n, side)
    r = 0.025 * height
    if not name:
        name = _guess_name(parent, joints, kind)
    raw = {
        "name": name,
        "kind": kind,
        "joints": joints,
        "parent": parent,
        "side": side,
        "radius": r,
    }
    if kind == "limb":
        raw["end_effector"] = end_effector
    if kind == "cloth":
        raw["sim"] = {"grid_cols": max(2, int(grid_cols)), "width": max(0.22 * height, 4.0 * r)}
    part = normalize(raw)
    out = [part]
    if sided and mirror:
        out.append(mirror_module(part, centre_x))
    return out


def _guess_name(parent, joints, kind="tentacle"):
    if kind == "limb":
        return "limb"
    if kind == "hair":
        return "hair"
    if kind == "cloth":
        return "cape"
    if kind == "aim":
        return "aim"
    if kind == "socket":
        return "socket"
    base = parent.split(".")[0]
    up = joints[-1][2] - joints[0][2]
    back = joints[-1][1] - joints[0][1]
    if base in ("pelvis", "spine_01") and back > abs(up) * 0.5:
        return "tail"
    if base in ("head", "neck"):
        return "ear" if up > 0 else "jaw_part"
    if base in ("spine_02", "spine_03", "clavicle"):
        return "wing" if back > 0 else "arm_extra"
    return "tentacle"


def build_controls(ctx: BuildContext, mods: list[dict]):
    return modules.build_controls(ctx, mods)


def setup_pose(ctx: BuildContext, mods: list[dict]):
    return modules.setup_pose(ctx, mods)
