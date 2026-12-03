"""Extra custom bone modules on top of any rig (humanoid or custom creature):
N-joint limbs, Spline-IK tentacles/tails, Cloth & Hair simulation chains/sheets,
aim bones, and rigid sockets.

Every module lives in the rig's plan (`rig["rf_parts"]`, JSON) and is built by
`rigifier.modules`, so it survives re-rigging, joint edits, resizing, and type conversion.
"""

from __future__ import annotations

import math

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


def _mesh_components(n_verts, T):
    """Connected component ID per vertex via union-find on triangle edges."""
    parent = np.arange(n_verts, dtype=np.int64)
    if len(T) == 0:
        return parent

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in T:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        m = min(ra, rb, rc)
        parent[ra] = parent[rb] = parent[rc] = m
    for i in range(n_verts):
        parent[i] = find(i)
    return parent


def trace_cloth(V, T, tip, height, segs, owners, grid_cols=3, segments=0):
    """Trace a real 2D cloth sheet/cape/skirt directly onto the garment mesh at `tip`.

    Isolates the garment island (or local garment patch when welded to the body), measures its
    real top pin edge, bottom hem, and local width along its drape, and projects a `grid_cols x
    (n_seg + 1)` grid of joints onto the mesh surface. Returns `(columns, width, radius, parent)`
    or `None` if no cloth surface is found near `tip`.
    """
    tip = np.asarray(tip, dtype=np.float64)
    if len(V) < 8 or len(T) < 4:
        return None
    bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    hit = bvh.find_nearest(Vector(tip))
    if hit[0] is None or (Vector(tip) - hit[0]).length > 0.08 * height:
        return None
    hit_pt = np.array(hit[0], dtype=np.float64)
    seed_v = int(np.argmin(np.linalg.norm(V - hit_pt, axis=1)))

    comp = _mesh_components(len(V), T)
    island = (comp == comp[seed_v])
    # Estimate body centerline XY from the spine/pelvis segments near hit_pt Z
    body_pts = np.array([0.5 * (s[0] + s[1]) for s in segs], dtype=np.float64) if segs else np.zeros((1, 3))
    cx_b = float(np.median(body_pts[:, 0]))
    cy_b = float(np.median(body_pts[:, 1]))
    # If the garment is its own mesh island (most capes, cloaks, skirts), use it directly; if
    # welded onto the whole character body, restrict to the same-hemisphere drape hanging near `hit_pt`.
    if island.mean() < 0.45 and int(island.sum()) >= 12:
        P = V[island]
    else:
        rad_xy = max(0.30 * height, 0.05)
        h_dir = hit_pt[:2] - np.array([cx_b, cy_b])
        h_norm = float(np.linalg.norm(h_dir))
        same_side = (((V[:, :2] - np.array([cx_b, cy_b])) @ (h_dir / h_norm)) >= 0.0) if h_norm > 0.01 * height else np.ones(len(V), bool)
        patch = (
            same_side
            & (np.hypot(V[:, 0] - hit_pt[0], V[:, 1] - hit_pt[1]) < rad_xy)
            & (V[:, 2] >= hit_pt[2] - 0.15 * height)
            & (V[:, 2] <= hit_pt[2] + 0.65 * height)
        )
        P = V[patch] if int(patch.sum()) >= 12 else V[island]
    if len(P) < 8:
        return None

    z_top = float(np.percentile(P[:, 2], 97))
    z_bot = float(np.percentile(P[:, 2], 3))
    drape_h = z_top - z_bot
    if drape_h < 0.04 * height:
        return None

    ncols = max(2, min(int(grid_cols), 8))
    nseg = int(np.clip(int(segments), 2, 12)) if (segments and int(segments) > 0) else int(
        np.clip(round(drape_h / max(0.08 * height, 1e-4)), 3, 6)
    )
    z_levels = np.linspace(z_top, z_bot, nseg + 1)
    band = max(0.10 * drape_h, 0.015 * height)

    # Build a BVH over just the garment triangles so every projected column point lies right on the cloth
    garment_set = set(np.flatnonzero(island).tolist()) if island.mean() < 0.45 else None
    if garment_set is not None:
        g_tri = [t.tolist() for t in T if int(t[0]) in garment_set]
        gbvh = BVHTree.FromPolygons(V.tolist(), g_tri, all_triangles=True) if g_tri else bvh
    else:
        gbvh = bvh

    # Detect wrap-around garments (skirts, 360-deg cloaks) by azimuth coverage around the body axis.
    # Flat sheets spread columns across X; wrap-around garments spread columns by azimuth theta so
    # columns hug the outside surface and never cut across the body.
    rel_xy = P[:, :2] - np.array([cx_b, cy_b])
    radii_xy = np.linalg.norm(rel_xy, axis=1)
    thetas = np.arctan2(rel_xy[:, 1], rel_xy[:, 0])
    # Measure circular angular span using the largest empty angular gap
    th_sorted = np.sort(thetas)
    gaps = np.diff(np.append(th_sorted, th_sorted[0] + 2.0 * math.pi))
    max_gap_idx = int(np.argmax(gaps))
    theta_span = 2.0 * math.pi - float(gaps[max_gap_idx])
    is_wrap = (theta_span > math.radians(140.0)) and (float(np.median(radii_xy)) > 0.04 * height)

    columns = []
    if is_wrap:
        # Start right after the largest angular gap (or full circle when closed skirt)
        if float(gaps[max_gap_idx]) < math.radians(30.0):
            # Closed 360-deg skirt: place columns evenly around the full circle centered on hit_pt azimuth
            th0 = math.atan2(float(hit_pt[1] - cy_b), float(hit_pt[0] - cx_b))
            col_thetas = [th0 + (2.0 * math.pi * ci) / float(ncols) for ci in range(ncols)]
            width = max(float(2.0 * math.pi * np.median(radii_xy)) / float(ncols) * (ncols - 1), 0.08 * height)
        else:
            th_start = float(th_sorted[(max_gap_idx + 1) % len(th_sorted)])
            col_thetas = [th_start + (theta_span * ci) / float(max(ncols - 1, 1)) for ci in range(ncols)]
            width = max(float(theta_span * np.median(radii_xy)), 0.08 * height)
        for th in col_thetas:
            ux, uy = math.cos(th), math.sin(th)
            col_pts = []
            for zl in z_levels:
                sl = P[np.abs(P[:, 2] - zl) <= band]
                if len(sl) < 4:
                    sl = P[np.argsort(np.abs(P[:, 2] - zl))[:max(4, min(12, len(P)))]]
                sl_r = np.linalg.norm(sl[:, :2] - np.array([cx_b, cy_b]), axis=1)
                r_row = float(np.percentile(sl_r, 80)) if len(sl_r) else float(np.median(radii_xy))
                cand = Vector((cx_b + ux * r_row, cy_b + uy * r_row, zl))
                nh = gbvh.find_nearest(cand)
                if nh[0] is not None and (nh[0] - cand).length < 0.15 * height:
                    col_pts.append([float(nh[0].x), float(nh[0].y), float(zl)])
                else:
                    col_pts.append([float(cand.x), float(cand.y), float(zl)])
            columns.append(col_pts)
    else:
        # Flat hanging sheet (back cape, tabard, front apron): spread across X and project onto surface Y
        row_x_lo, row_x_hi, row_y = [], [], []
        all_x_lo = float(np.percentile(P[:, 0], 10))
        all_x_hi = float(np.percentile(P[:, 0], 90))
        all_y_med = float(np.median(P[:, 1]))
        for zl in z_levels:
            sl = P[np.abs(P[:, 2] - zl) <= band]
            if len(sl) < 4:
                sl = P[np.argsort(np.abs(P[:, 2] - zl))[:max(4, min(12, len(P)))]]
            x0 = float(np.percentile(sl[:, 0], 10))
            x1 = float(np.percentile(sl[:, 0], 90))
            if x1 - x0 < 0.03 * height:
                x0, x1 = all_x_lo, all_x_hi
            row_x_lo.append(x0)
            row_x_hi.append(x1)
            row_y.append(float(np.median(sl[:, 1])) if len(sl) else all_y_med)

        width = max(float(np.median([hi - lo for lo, hi in zip(row_x_lo, row_x_hi)])), 0.05 * height)
        for ci in range(ncols):
            u = ci / float(ncols - 1) if ncols > 1 else 0.5
            col_pts = []
            for ri, zl in enumerate(z_levels):
                x = row_x_lo[ri] + u * (row_x_hi[ri] - row_x_lo[ri])
                cand = Vector((x, row_y[ri], zl))
                nh = gbvh.find_nearest(cand)
                if nh[0] is not None and (nh[0] - cand).length < 0.15 * height:
                    col_pts.append([float(x), float(nh[0].y), float(zl)])
                else:
                    col_pts.append([float(x), float(row_y[ri]), float(zl)])
            columns.append(col_pts)

    # Parent to the nearest body deform bone at the top-center pin point
    top_mid = np.asarray(columns[ncols // 2][0], dtype=np.float64)
    dists = [_seg_dist(top_mid, [s]) for s in segs]
    parent = owners[int(np.argmin(dists))] if owners else "root"
    r = max(0.015 * height, min(0.035 * height, 0.12 * width))
    return columns, width, r, parent


def make_part(V, T, tip, height, rig, centre_x, name="", kind="tentacle", segments=0,
              grid_cols=3, mirror=True, end_effector="none"):
    """Trace one module (and its mirror twin when symmetric) from `tip` in world space."""
    if kind not in VALID_KINDS:
        kind = "tentacle"
    segs, owners = _body_segments(rig)
    if kind == "cloth":
        traced = trace_cloth(V, T, tip, height, segs, owners, grid_cols=grid_cols, segments=segments)
        if traced is not None:
            columns, width, r, parent = traced
            mid_col = columns[len(columns) // 2]
            off = mid_col[-1][0] - centre_x
            sided = abs(off) > 0.06 * height
            if not name:
                name = _guess_name(parent, [np.asarray(p) for p in mid_col], kind)
            raw = {
                "name": name,
                "kind": "cloth",
                "joints": mid_col,
                "columns": columns,
                "parent": parent,
                "side": ("L" if off > 0 else "R") if sided else "",
                "radius": r,
                "sim": {"preset": "light_cloth", "grid_cols": len(columns), "width": width,
                        "pin_count": 1, "use_colliders": True},
            }
            part = normalize(raw)
            out = [part]
            if sided and mirror:
                out.append(mirror_module(part, centre_x))
            return out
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
