"""Extra parts on top of the body: tails, ears, horns, antennae, extra limbs, anything chain-shaped.

A part is a chain of joints kept in the rig's plan (`rig["rf_parts"]`, JSON), so it survives
re-rigging and joint edits. One click adds one: with the 3D cursor on the part's tip, Rigifier
walks from the tip into the body through slices of the mesh, like it finds fingers, and stops where
the part widens into the body. A part with a mirror twin (ears, horns) is added on both sides.
"""

from __future__ import annotations

import json
import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import detect
from .skeleton import ROLE, helper

PLAN = "rf_parts"
PREFIX = "part:"


def load(rig):
    return json.loads(rig.get(PLAN, "[]"))


def save(rig, parts):
    rig[PLAN] = json.dumps(parts)


def bone_names(part):
    """Deform bone names of a part, root first: tail_01, tail_02 ... with .L/.R for sided parts."""
    suffix = f".{part['side']}" if part.get("side") else ""
    return [f"{part['name']}_{i:02d}{suffix}" for i in range(1, len(part["joints"]))]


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


def make_part(V, T, tip, height, rig, centre_x, name=""):
    """One part (or a mirrored pair) traced from `tip`. Returns a list of part dicts."""
    mw = rig.matrix_world
    segs, owners = [], []
    for b in rig.data.bones:
        if b.use_deform and b.get(ROLE) != "root" and not helper(b.get(ROLE, "")):
            segs.append((np.array(mw @ b.head_local), np.array(mw @ b.tail_local)))
            owners.append(b.name)
    pts, radii = trace(V, T, tip, height, segs)
    if len(pts) < 3:
        return []
    line = pts[::-1]  # base first
    length = sum(np.linalg.norm(line[i + 1] - line[i]) for i in range(len(line) - 1))
    r = float(np.median(radii)) if radii else 0.02 * height
    n = int(np.clip(round(length / max(2.2 * r, 1e-6)), 1, 12))
    joints = detect._split(line, np.linspace(0, 1, n + 1))
    base = joints[0]
    dists = [_seg_dist(base, [s]) for s in segs]
    parent = owners[int(np.argmin(dists))] if owners else "root"
    if not name:
        name = _guess_name(parent, joints)
    off = joints[-1][0] - centre_x
    sided = abs(off) > 0.02 * height
    part = {"name": name, "joints": [[float(c) for c in j] for j in joints], "parent": parent,
            "side": ("L" if off > 0 else "R") if sided else "", "radius": r}
    out = [part]
    if sided:  # look for a twin on the other side
        mirrored = np.array([2 * centre_x - tip[0], tip[1], tip[2]])
        bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
        hit = bvh.find_nearest(Vector(mirrored))
        twin_len = 0.0
        if hit[0] is not None and (Vector(mirrored) - hit[0]).length < 0.03 * height:
            # Any surface sits near the mirrored tip; only a part of about the same length is a twin.
            tp, _ = trace(V, T, mirrored, height, segs)
            twin_len = sum(np.linalg.norm(tp[i + 1] - tp[i]) for i in range(len(tp) - 1))
        if abs(twin_len - length) < 0.35 * length:
            twin = dict(part)
            twin["side"] = "R" if part["side"] == "L" else "L"
            twin["joints"] = [[2 * centre_x - j[0], j[1], j[2]] for j in part["joints"]]
            pp = parent
            if pp.endswith((".L", ".R")):
                pp = pp[:-1] + ("R" if pp[-1] == "L" else "L")
            twin["parent"] = pp
            out.append(twin)
    return out


def _guess_name(parent, joints):
    base = parent.split(".")[0]
    up = joints[-1][2] - joints[0][2]
    back = joints[-1][1] - joints[0][1]
    if base in ("pelvis", "spine_01") and back > abs(up) * 0.5:
        return "tail"
    if base in ("head", "neck"):
        return "ear" if up > 0 else "jaw_part"
    if base in ("spine_02", "spine_03", "clavicle"):
        return "wing" if back > 0 else "arm_extra"
    return "part"


# --- building ----------------------------------------------------------------------------------


def build_deform(arm, parts, height):
    """In edit mode: deform bones for every part in the plan."""
    eb = arm.edit_bones
    for part in parts:
        names = bone_names(part)
        js = [Vector(j) for j in part["joints"]]
        prev = eb.get(part["parent"]) or eb.get("root")
        for i, name in enumerate(names):
            b = eb.new(name)
            b.head, b.tail = js[i], js[i + 1]
            d = (b.tail - b.head).normalized()
            z = Vector((0, -1, 0)) if abs(d.z) > 0.8 else Vector((0, 0, 1))
            b.align_roll(z)
            b["rf_z"] = tuple(z)
            b.use_deform = True
            b[ROLE] = PREFIX + name
            b.parent = prev
            b.use_connect = i > 0
            prev = b


def sync_from_bones(rig, parts):
    """Read joints the user moved in Adjust Joints back into the plan."""
    bones = rig.data.bones
    for part in parts:
        names = bone_names(part)
        if all(n in bones for n in names):
            js = [list(bones[names[0]].head_local)] + [list(bones[n].tail_local) for n in names]
            part["joints"] = [[float(c) for c in j] for j in js]
    return parts


def build_controls(eb, made, new):
    """In edit mode: per segment a curl helper and an FK control, chained root to tip."""
    for b in sorted((b for b in eb if str(b.get(ROLE, "")).startswith(PREFIX)), key=lambda b: b.name):
        new(f"mch_curl_{b.name}", b, f"c_{b.parent.name}" if b.use_connect else b.parent.name)
        new(f"c_{b.name}", b, f"mch_curl_{b.name}")


def setup_pose(rig, parts, pb, bones, copy, look, put, rad, driver):
    """Deform bones copy their controls; the first control of each part carries a Curl slider."""
    for part in parts:
        names = bone_names(part)
        first = f"c_{names[0]}"
        if first not in pb:
            continue
        pb[first]["curl"] = 0.0
        pb[first].id_properties_ui("curl").update(min=-math.pi, max=math.pi, soft_min=-math.pi,
                                                  soft_max=math.pi, subtype="ANGLE",
                                                  description="Curl the whole part")
        for name in names:
            copy(name, f"c_{name}")
            # Size from the part's own thickness: the skin nearest an ear bone is half the head.
            size = 1.6 * part["radius"] if part.get("radius") else rad(name, 1.3, 0.006)
            look(f"c_{name}", "ring", size)
            put(f"c_{name}", "Parts")
            mch = pb[f"mch_curl_{name}"]
            mch.rotation_mode = "XYZ"
            driver(mch.driver_add("rotation_euler", 0), f"curl / {len(names)}",
                   {"curl": f'pose.bones["{first}"]["curl"]'})
            put(f"mch_curl_{name}", "Mechanism")
