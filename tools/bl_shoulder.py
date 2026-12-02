"""Shoulder close-ups for tools/dev.py `shoulder`: pose both arms through the moves that stress the
shoulder (raised, reaching, IK pulls, the upper arm rolled), render the left shoulder from the
front, back and above, and measure what the shoulder did.

Rows of shoulder.png, top to bottom, are SHOULDER_POSES; columns are front, back, above.
"""

import json
import math
import os

import bpy
import numpy as np
from mathutils import Quaternion, Vector

import bl

SHOULDER_POSES = ("rest", "arms_up", "reach", "side_45", "side_120", "ik_up", "ik_forward", "ik_across",
                  "roll_in_60", "roll_out_60")
VIEWS = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)), "above": Vector((0, -0.25, 1)).normalized()}


def _aim_fk(rig, s, want):
    """Turn the FK upper arm (shortest way, no roll) so it points along rig-space `want`."""
    p = rig.pose.bones[f"c_upperarm_fk.{s}"]
    bpy.context.view_layer.update()
    m = p.matrix.copy()
    q = m.col[1].xyz.normalized().rotation_difference(Vector(want).normalized())
    t = m.translation.copy()
    m = q.to_matrix().to_4x4() @ m
    m.translation = t
    p.matrix = m


def _ik_to(rig, s, point):
    p = rig.pose.bones[f"c_hand_ik.{s}"]
    p["ik"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    m = p.matrix.copy()
    m.translation = point
    p.matrix = m


def set_pose(rig, kind):
    """Pose both arms (mirrored). Test poses from measure.py are used as they stand there."""
    import measure
    if kind in ("rest", "arms_up", "reach"):
        measure.apply_pose(rig, kind)
        if "mch_clavicle_auto.L" in rig.pose.bones:  # the automatic shoulder lifts it, not a hand turn
            for s in "LR":
                rig.pose.bones[f"c_clavicle.{s}"].rotation_quaternion = Quaternion()
            rig.update_tag()
            bpy.context.view_layer.update()
        return
    measure.apply_pose(rig, "rest")
    bones = rig.data.bones
    for s, sign in (("L", 1), ("R", -1)):
        sh = bones[f"upperarm.{s}"].head_local
        reach = bones[f"upperarm.{s}"].length + bones[f"forearm.{s}"].length
        if kind.startswith("side_"):  # raised in the body's side plane, 0 hanging, 90 level
            a = math.radians(int(kind[5:]))
            _aim_fk(rig, s, (sign * math.sin(a), 0, -math.cos(a)))
        elif kind.startswith("roll_"):  # about the upper arm's own axis, from its rest pose
            ang = math.radians(60) * (1 if kind.startswith("roll_out") else -1) * sign
            rig.pose.bones[f"c_upperarm_fk.{s}"].rotation_quaternion = Quaternion((0, 1, 0), ang)
        else:
            d = {"ik_up": (0.25 * sign, -0.05, 1.0), "ik_forward": (0.1 * sign, -1.0, 0.0),
                 "ik_across": (-0.55 * sign, -0.75, -0.35)}[kind]
            _ik_to(rig, s, sh + Vector(d).normalized() * reach * 0.9)
        rig.update_tag()
        bpy.context.view_layer.update()


def _points(meshes):
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for m in meshes:
        e = m.evaluated_get(dg)
        co = np.empty(len(e.data.vertices) * 3)
        e.data.vertices.foreach_get("co", co)
        mw = np.array(m.matrix_world)
        out.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
    return out


def _edges(m):
    e = np.empty(len(m.data.edges) * 2, int)
    m.data.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def measure_shoulder(rig, meshes, rest_pts, kind, h):
    """What the left shoulder did: clavicle tail and elbow moves (share of height), skin stretch
    around the shoulder, and for the rolls how much of the roll the cap took."""
    pb, bones = rig.pose.bones, rig.data.bones
    mw = rig.matrix_world
    s = "L"
    out = {}
    ct0, ct = mw @ bones[f"clavicle.{s}"].tail_local, mw @ pb[f"clavicle.{s}"].tail
    el0, el = mw @ bones[f"upperarm.{s}"].tail_local, mw @ pb[f"upperarm.{s}"].tail
    q = (pb[f"clavicle.{s}"].matrix.to_3x3() @ bones[f"clavicle.{s}"].matrix_local.to_3x3().inverted())
    out["clavicle_deg"] = math.degrees(q.to_quaternion().angle)
    out["shoulder_rise"] = (ct.z - ct0.z) / h
    out["shoulder_forward"] = -(ct.y - ct0.y) / h
    out["elbow_rise"] = (el.z - el0.z) / h
    out["elbow_forward"] = -(el.y - el0.y) / h
    sh0 = np.array(mw @ bones[f"upperarm.{s}"].head_local)
    pts = _points(meshes)
    ratios = []
    for m, P0, P in zip(meshes, rest_pts, pts):
        if len(P0) != len(P) or not len(m.data.edges):
            continue
        E = _edges(m)
        near = (np.linalg.norm(P0[E[:, 0]] - sh0, axis=1) < 0.12 * h) & (P0[E[:, 0], 0] > 0)
        E = E[near]
        l0 = np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1)
        ok = l0 > 1e-6
        ratios.append(np.linalg.norm(P[E[ok, 0]] - P[E[ok, 1]], axis=1) / l0[ok])
    if ratios:
        r = np.concatenate(ratios)
        out["stretch_max"] = float(r.max())
        out["stretch_p99"] = float(np.percentile(r, 99))
        out["squash_p1"] = float(np.percentile(r, 1))
        out["over_2x_permille"] = float((r > 2.0).mean() * 1000)
    if kind.startswith("roll_"):
        # The cap: skin around the first fifth to third of the upper arm. Its turn about the arm's
        # axis, as a share of the arm's own roll (1 = the whole cap rolls with the arm).
        J, Eb = np.array(mw @ bones[f"upperarm.{s}"].head_local), np.array(mw @ bones[f"upperarm.{s}"].tail_local)
        d = Eb - J
        L = np.linalg.norm(d)
        u = d / L
        q = (pb[f"upperarm.{s}"].matrix.to_3x3() @ bones[f"upperarm.{s}"].matrix_local.to_3x3().inverted()).to_quaternion()
        roll = q.angle * (1 if Vector(q.axis).dot(Vector(u)) >= 0 else -1)
        shares = {}
        for name, (lo, hi) in (("cap", (0.05, 0.25)), ("mid", (0.4, 0.6)), ("low", (0.75, 0.95))):
            angs = []
            for P0, P in zip(rest_pts, pts):
                if len(P0) != len(P):
                    continue
                x = (P0 - J) @ u / L
                rad = P0 - J - np.outer((P0 - J) @ u, u)
                rr = np.linalg.norm(rad, axis=1)
                sel = (x > lo) & (x < hi) & (rr < 0.6 * L) & (rr > 1e-6)
                if not sel.any():
                    continue
                a = rad[sel] / rr[sel, None]
                b = P[sel] - J - np.outer((P[sel] - J) @ u, u)
                b /= np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]
                angs.append(np.arctan2(np.cross(a, b) @ u, np.einsum("ij,ij->i", a, b)))
            if angs:
                shares[name] = float(np.median(np.concatenate(angs)) / roll) if abs(roll) > 1e-6 else 0.0
        out["roll_share"] = shares
    return {k: (round(v, 4) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()})
            for k, v in out.items()}


def sheet(rig, meshes, out, tmp, poses=SHOULDER_POSES):
    h = float(rig["rf_height"])
    for m in meshes:
        m.color = (0.75, 0.72, 0.68, 1)
    set_pose(rig, "rest")
    rest_pts = _points(meshes)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    rows, numbers = [], {}
    for kind in poses:
        set_pose(rig, kind)
        numbers[kind] = measure_shoulder(rig, meshes, rest_pts, kind, h)
        c = rig.matrix_world @ rig.pose.bones["upperarm.L"].head
        imgs = []
        for view, d in VIEWS.items():
            cam.data.type = "ORTHO"
            cam.location = c + d * 5
            cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
            cam.data.ortho_scale = 0.42 * h
            cam.data.clip_end = 100
            scene.render.resolution_x = scene.render.resolution_y = 340
            p = os.path.join(tmp, f"sh_{kind}_{view}.png")
            bl._render(p)
            imgs.append(bl._load(p))
        rows.append(bl._row(imgs))
    w = max(r.shape[1] for r in rows)
    pad = [np.concatenate([r, np.ones((r.shape[0], w - r.shape[1], 4), np.float32)], 1) for r in rows]
    gap = np.ones((6, w, 4), np.float32)
    # Rows stack top to bottom in pose order (image arrays run bottom-up).
    stack = []
    for r in reversed(pad):
        stack += [r, gap]
    bl._save(np.concatenate(stack, 0), os.path.join(out, "shoulder.png"))
    set_pose(rig, "rest")
    return numbers


FOLLOW_POSES = ("arms_up", "reach", "side_120")
FOLLOW_VIEWS = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0))}


def _tears(rig, meshes, rest_pts, h):
    """Edges past 3x and longer than 0.4% of height (the suite's raw tear), and the bones holding
    their points: {count, bones: {bone: summed weight}}."""
    pts = _points(meshes)
    n, held = 0, {}
    for m, P0, P in zip(meshes, rest_pts, pts):
        if len(P0) != len(P) or not len(m.data.edges):
            continue
        E = _edges(m)
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        q = L / np.maximum(np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1), 1e-9)
        torn = (q > 3) & (L > 0.004 * h)
        n += int(torn.sum())
        names = {g.index: g.name for g in m.vertex_groups}
        for v in np.unique(E[torn]):
            for g in m.data.vertices[int(v)].groups:
                held[names[g.group]] = held.get(names[g.group], 0.0) + g.weight
    return {"tears": n, "bones": {k: round(v, 2) for k, v in sorted(held.items(), key=lambda kv: -kv[1])[:6]}}


def follow_tiles(rig, meshes, out, follows):
    """One tile per follow share, pose and view (left shoulder, large), with the tears of each:
    tiles/<follow>_<pose>_<view>.png; tools/shoulder_compare.py --follow lays them out."""
    h = float(rig["rf_height"])
    for m in meshes:
        m.color = (0.75, 0.72, 0.68, 1)
    tiles = os.path.join(out, "tiles")
    os.makedirs(tiles, exist_ok=True)
    set_pose(rig, "rest")
    rest_pts = _points(meshes)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    numbers = {}
    for f in follows:
        for kind in FOLLOW_POSES:
            set_pose(rig, kind)
            for s in "LR":
                rig.pose.bones[f"c_clavicle.{s}"]["follow"] = float(f)
            rig.update_tag()
            bpy.context.view_layer.update()
            n = measure_shoulder(rig, meshes, rest_pts, kind, h)
            n.update(_tears(rig, meshes, rest_pts, h))
            numbers[f"{f}_{kind}"] = n
            c = rig.matrix_world @ rig.pose.bones["upperarm.L"].head
            for view, d in FOLLOW_VIEWS.items():
                cam.data.type = "ORTHO"
                cam.location = c + d * 5 + Vector((-0.06 * h, 0, 0.02 * h))
                cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
                cam.data.ortho_scale = 0.36 * h
                cam.data.clip_end = 100
                scene.render.resolution_x = scene.render.resolution_y = 520
                bl._render(os.path.join(tiles, f"{f}_{kind}_{view}.png"))
    for s in "LR":
        rig.pose.bones[f"c_clavicle.{s}"]["follow"] = 0.4
    set_pose(rig, "rest")
    return numbers


# --- reference pairs ---------------------------------------------------------------------------
# Poses matched to drawn references of the same character (D:/dev-space/rigifier/out/refs/<name>/):
# per arm (sign +1 left), the upper arm's and forearm's rig-space directions; the camera's view
# (toward the camera); the image's width / height; and the framing: (top, bottom) as
# ("hands" | "head", offset in heights) and ("hips", offset).
REF_POSES = {
    # Fully overhead as the reference: upper arms straight up and parallel, beside the ears.
    "arms_up_front": ({"upper": lambda g: (g * 0.06, 0.02, 1.0), "fore": lambda g: (g * 0.02, 0.02, 1.0)},
                      (0, -1, 0), 1024 / 1536, ("hands", 0.03), ("hips", -0.14)),
    "arms_up_back": ({"upper": lambda g: (g * 0.06, 0.02, 1.0), "fore": lambda g: (g * 0.02, 0.02, 1.0)},
                     (0, 1, 0), 1024 / 1536, ("hands", 0.03), ("hips", -0.14)),
    "side_raise_front": ({"upper": lambda g: (g * 0.94, 0.0, 0.34), "fore": lambda g: (g * 0.87, 0.0, 0.5)},
                         (0, -1, 0), 1536 / 1024, ("hands", 0.06), ("hips", -0.06)),
    "reach_forward": ({"upper": lambda g: (g * 0.12, -1.0, 0.02), "fore": lambda g: (-g * 0.22, -1.0, 0.0)},
                      (-0.6, -0.8, 0.05), 1312 / 1199, ("head", 0.03), ("hips", -0.15)),
    "hands_behind_head": ({"upper": lambda g: (g * 0.6, 0.3, 0.75), "fore": lambda g: (-g * 0.9, 0.35, -0.2)},
                          (0, -1, 0), 1448 / 1086, ("head", 0.03), ("hips", -0.06)),
    # The right arm only: across the chest, its hand on the left shoulder.
    "arm_across_chest": ({"R": True, "upper": lambda g: (-g * 0.35, -0.8, -0.45),
                          "fore": lambda g: (-g * 0.75, 0.15, 0.65)},
                         (0.25, -1, 0.05), 1312 / 1199, ("head", 0.03), ("hips", -0.2)),
}


def _aim(rig, ctl, want):
    """Turn a control (shortest way) so its bone points along rig-space `want`."""
    p = rig.pose.bones[ctl]
    bpy.context.view_layer.update()
    m = p.matrix.copy()
    q = m.col[1].xyz.normalized().rotation_difference(Vector(want).normalized())
    t = m.translation.copy()
    m = q.to_matrix().to_4x4() @ m
    m.translation = t
    p.matrix = m
    bpy.context.view_layer.update()


def set_ref_pose(rig, name):
    import measure
    measure.apply_pose(rig, "rest")
    spec = REF_POSES[name][0]
    for s, g in (("L", 1), ("R", -1)):
        if spec.get("R") and s == "L":
            continue
        _aim(rig, f"c_upperarm_fk.{s}", spec["upper"](g))
        _aim(rig, f"c_forearm_fk.{s}", spec["fore"](g))
    rig.update_tag()
    bpy.context.view_layer.update()


def shoulder_widths(rig, meshes, rest_pts, pts, s):
    """The body's silhouette across the shoulder, square to the upper arm, at the joint and a quarter of
    the way down, seen from the front and the side: posed width / rest width. The skin measured is the
    same points in both (those a slab across the arm held at rest, within 1.5 arm radii of its axis)."""
    mw = rig.matrix_world
    b, pb = rig.data.bones[f"upperarm.{s}"], rig.pose.bones[f"upperarm.{s}"]
    J0, E0 = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
    J1, E1 = np.array(mw @ pb.head), np.array(mw @ pb.tail)
    L = float(np.linalg.norm(E0 - J0))
    d0, d1 = (E0 - J0) / L, (E1 - J1) / max(float(np.linalg.norm(E1 - J1)), 1e-12)
    P0, P1 = np.concatenate(rest_pts), np.concatenate(pts)
    x = (P0 - J0) @ d0 / L
    rho = np.linalg.norm(P0 - J0 - np.outer(x * L, d0), axis=1)
    mid = (x > 0.3) & (x < 0.7) & (rho < 0.5 * L)
    R = float(np.percentile(rho[mid], 75)) if mid.sum() > 3 else 0.2 * L
    out = {}
    for name, x0 in (("joint", 0.0), ("quarter", 0.25)):
        sel = (np.abs(x - x0) < 0.05) & (rho < 1.5 * R)
        if sel.sum() < 3:
            continue
        for view, v in (("front", np.array((0, 1.0, 0))), ("side", np.array((1.0, 0, 0)))):
            if abs(d0 @ v) > 0.9 or abs(d1 @ v) > 0.9:
                continue  # the arm points at the camera: no width across it from there
            w0 = np.cross(d0, v); w0 /= np.linalg.norm(w0)
            w1 = np.cross(d1, v); w1 /= np.linalg.norm(w1)
            a, c = P0[sel] @ w0, P1[sel] @ w1
            out[f"{name}_{view}"] = round(float((c.max() - c.min()) / max(a.max() - a.min(), 1e-12)), 3)
    return out


def head_free(meshes):
    """Mask over every mesh point (in _points order): True where the head bone (and the eyes) hold
    under half of the point, so the jaw, the face and hair riding the head never count."""
    out = []
    for m in meshes:
        idx = {g.index for g in m.vertex_groups if g.name == "head" or g.name.startswith("eye.")}
        share = np.zeros(len(m.data.vertices))
        tot = np.zeros(len(m.data.vertices))
        for v in m.data.vertices:
            for g in v.groups:
                tot[v.index] += g.weight
                if g.group in idx:
                    share[v.index] += g.weight
        out.append(share < 0.5 * np.maximum(tot, 1e-12))
    return np.concatenate(out)


def shoulder_line(rig, P, s, keep=None):
    """The shoulder line seen from the front: the top edge of the body between the neck's surface and
    the upper arm's inner edge (posed), fitted with a straight line; its slope in degrees (positive:
    rising from the neck out toward the arm). P: every mesh point, posed as the rig stands now;
    keep: the points that may count (head_free)."""
    mw = rig.matrix_world
    pb = rig.pose.bones
    h = float(rig["rf_height"])
    g = 1.0 if s == "L" else -1.0
    nh, nt = np.array(mw @ pb["neck"].head), np.array(mw @ pb["neck"].tail)
    J = np.array(mw @ pb[f"upperarm.{s}"].head)
    body = (np.abs(P[:, 1] - nh[1]) < 0.15 * h) & (P[:, 2] < nt[2] + 0.15 * h)
    if keep is not None and len(keep) == len(P):  # a mesh with a subdivision modifier has more points posed
        body &= keep
    # Step outward from the neck's axis in strips 0.6% of the height wide, reading the top edge.
    step = 0.006 * h
    xs, zs = [], []
    x = 0.0
    while x < abs(J[0] - nh[0]) + 0.05 * h:
        m = body & (np.abs(g * (P[:, 0] - nh[0]) - x) < 0.5 * step)
        xs.append(x)
        zs.append(float(P[m, 2].max()) if m.any() else np.nan)
        x += step
    z = np.array(zs)
    # The neck's side: the first strip where the edge has dropped from the neck's height. The arm's
    # inner edge: past that, the first strip where it jumps up again by over 3% of the height.
    ok = ~np.isnan(z)
    if ok.sum() < 6:
        return None
    first = np.flatnonzero(ok)[0]
    drop = [i for i in range(first + 1, len(z)) if ok[i] and z[i] < z[first] - 0.02 * h]
    if not drop:
        return None
    i0 = drop[0]
    up = [i for i in range(i0 + 1, len(z)) if ok[i] and ok[i - 1] and z[i] > z[i - 1] + 0.03 * h]
    i1 = up[0] - 1 if up else len(z) - 1
    idx = [i for i in range(i0, i1 + 1) if ok[i]]
    if len(idx) < 3:
        return None
    k = np.polyfit(np.array(xs)[idx], z[idx], 1)[0]
    return round(float(np.degrees(np.arctan(k))), 1)


def refcmp(rig, meshes, out, poses=None):
    """Render each reference pose at its reference's view and framing: refcmp/<pose>.png and the
    shoulder widths (refcmp.json); tools/refcmp_sheet.py sets each beside its reference."""
    h = float(rig["rf_height"])
    for m in meshes:
        m.color = (0.75, 0.75, 0.75, 1)
    for o in bpy.data.objects:
        if o.type == "MESH" and o not in meshes:
            o.hide_render = True
    set_pose(rig, "rest")
    rest_pts = _points(meshes)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    mw = rig.matrix_world
    numbers = {}
    for name in poses or REF_POSES:
        _, view, aspect, top, bottom = REF_POSES[name]
        set_ref_pose(rig, name)
        pts = _points(meshes)
        numbers[name] = {s: shoulder_widths(rig, meshes, rest_pts, pts, s) for s in "LR"}
        if name.startswith("arms_up") or name == "side_raise_front":
            keep = head_free(meshes)
            P = np.concatenate(pts)
            for s in "LR":
                numbers[name][s]["line_deg"] = shoulder_line(rig, P, s, keep)
            set_pose(rig, "rest")
            Pr = np.concatenate(rest_pts)
            for s in "LR":
                numbers[name][s]["line_deg_rest"] = shoulder_line(rig, Pr, s, keep)
            set_ref_pose(rig, name)
        P = np.concatenate(pts)
        hips = float((mw @ rig.pose.bones["pelvis"].head).z)
        ztop = (float(P[:, 2].max()) if top[0] == "hands" else float((mw @ rig.pose.bones["head"].tail).z)) + top[1] * h
        zbot = hips + bottom[1] * h
        d = Vector(view).normalized()
        centre = Vector((float(mw.translation.x), float((mw @ rig.pose.bones["pelvis"].head).y), (ztop + zbot) / 2))
        cam.data.type = "ORTHO"
        cam.location = centre + d * 6
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        span = ztop - zbot
        cam.data.ortho_scale = span * max(aspect, 1.0)
        cam.data.clip_end = 100
        H = 900
        scene.render.resolution_y = H
        scene.render.resolution_x = int(H * aspect)
        bl._render(os.path.join(out, f"{name}.png"))
    set_pose(rig, "rest")
    return numbers


SECTORS = ("top", "outside", "front", "back", "armpit", "inside")


def cap_loss(rig, meshes, pose, out, s="L"):
    """Where the shoulder's cap sinks in a reference pose: each point near the joint, posed, against
    the same point carried rigidly by the upper arm (as if the cap were part of the arm), as the
    loss of its distance from the joint in arm radii (positive: sunk in). Prints the loss by sector
    of the cap (where the point lies around the joint at rest) and renders the rest and posed
    shoulder coloured by it (blue none, red half an arm radius or more): cap_loss.png."""
    mw = rig.matrix_world
    b = rig.data.bones[f"upperarm.{s}"]
    set_pose(rig, "rest")
    P0 = np.concatenate(_points(meshes))
    set_ref_pose(rig, pose)
    P1 = np.concatenate(_points(meshes))
    pb = rig.pose.bones[f"upperarm.{s}"]
    M0 = np.array(mw @ b.matrix_local)
    M1 = np.array(mw @ pb.matrix)
    carry = M1 @ np.linalg.inv(M0)
    Pr = P0 @ carry[:3, :3].T + carry[:3, 3]
    J0, J1 = M0[:3, 3], M1[:3, 3]
    d0 = M0[:3, 1] / np.linalg.norm(M0[:3, 1])
    L = b.length * float(mw.to_scale()[0])
    x = (P0 - J0) @ d0 / L
    rho = np.linalg.norm(P0 - J0 - np.outer(x * L, d0), axis=1)
    mid = (x > 0.3) & (x < 0.7) & (rho < 0.5 * L)
    R = float(np.percentile(rho[mid], 75)) if mid.sum() > 3 else 0.2 * L
    near = np.linalg.norm(P0 - J0, axis=1) < 2.0 * R
    loss = (np.linalg.norm(Pr - J1, axis=1) - np.linalg.norm(P1 - J1, axis=1)) / R
    loss[~near] = 0.0
    # Sectors around the joint at rest, in the rig's axes and the arm's: along the arm's axis away
    # from the body is the arm itself, so each near point is sorted by its direction from the joint.
    g = 1.0 if s == "L" else -1.0
    v = (P0 - J0) / np.maximum(np.linalg.norm(P0 - J0, axis=1), 1e-12)[:, None]
    dirs = {"top": (0, 0, 1), "outside": (g, 0, 0), "front": (0, -1, 0), "back": (0, 1, 0),
            "armpit": (0, 0, -1), "inside": (-g, 0, 0)}
    best = np.argmax(np.stack([v @ np.array(dv, float) for dv in dirs.values()], 1), 1)
    stats = {}
    for i, name in enumerate(dirs):
        m = near & (best == i)
        if m.sum():
            stats[name] = {"points": int(m.sum()), "mean": round(float(loss[m].mean()), 3),
                           "p90": round(float(np.percentile(loss[m], 90)), 3)}
    # Colour by loss and render rest and posed, from the front-outside and the back-outside.
    off = 0
    for m in meshes:
        n = len(m.data.vertices)
        lv = np.clip(loss[off:off + n] / 0.5, 0, 1)
        off += n
        me = m.data
        attr = me.color_attributes.get("loss") or me.color_attributes.new("loss", "FLOAT_COLOR", "POINT")
        cols = np.stack([0.25 + 0.75 * lv, 0.3 * (1 - lv) + 0.2, 0.9 * (1 - lv) + 0.1, np.ones_like(lv)], 1)
        attr.data.foreach_set("color", cols.ravel())
        me.color_attributes.active_color = attr
    scene = bpy.context.scene
    scene.display.shading.color_type = "VERTEX"
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    h = float(rig["rf_height"])
    imgs = []
    for posed in (False, True):
        if posed:
            set_ref_pose(rig, pose)
        else:
            set_pose(rig, "rest")
        c = mw @ rig.pose.bones[f"upperarm.{s}"].head
        for k, dv in enumerate(((0.5 * g, -1, 0.2), (0.5 * g, 1, 0.2))):
            dv = Vector(dv).normalized()
            cam.data.type = "ORTHO"
            cam.location = c + dv * 5
            cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
            cam.data.ortho_scale = 0.3 * h
            scene.render.resolution_x = scene.render.resolution_y = 480
            p = os.path.join(out, f"_loss_{int(posed)}{k}.png")
            scene.render.engine = "BLENDER_WORKBENCH"
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            imgs.append(bl._load(p))
    bl._save(np.concatenate([bl._row(imgs[2:]), bl._row(imgs[:2])], 0), os.path.join(out, "cap_loss.png"))
    scene.display.shading.color_type = "OBJECT"
    set_pose(rig, "rest")
    return stats


def shoulder(a):
    """Rig (or reuse out/rigged.blend) and render the shoulder sheet with its numbers."""
    out = a["out"]
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    blend = os.path.join(out, "rigged.blend")
    from rigifier import pipeline
    if os.path.exists(blend) and not a.get("rerig"):
        bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False)
        rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
        meshes = pipeline.skinned_meshes(rig)
    else:
        if a.get("fixture"):
            bpy.ops.wm.open_mainfile(filepath=a["fixture"], load_ui=False)
            meshes = bl._candidates()
        else:
            meshes, _ = bl._suite_character(a)
        rig, _ = pipeline.rig_character(bpy.context, meshes)
        meshes = pipeline.skinned_meshes(rig)
        for o in meshes:  # engines skin linearly
            for md in o.modifiers:
                if md.type == "ARMATURE":
                    md.use_deform_preserve_volume = False
        bpy.ops.wm.save_as_mainfile(filepath=blend)
    if a.get("cap_loss"):
        stats = {s: cap_loss(rig, list(meshes), a["cap_loss"], out, s) for s in "LR"}
        json.dump(stats, open(os.path.join(out, "cap_loss.json"), "w"), indent=1)
        bl.log("cap_loss", json.dumps(stats))
        return
    if a.get("refcmp"):
        os.makedirs(os.path.join(out, "refcmp"), exist_ok=True)
        numbers = refcmp(rig, list(meshes), os.path.join(out, "refcmp"))
        json.dump(numbers, open(os.path.join(out, "refcmp", "refcmp.json"), "w"), indent=1)
        for k, v in numbers.items():
            bl.log("refcmp", k, json.dumps(v))
        return
    if a.get("follows"):
        numbers = follow_tiles(rig, list(meshes), out, a["follows"])
        json.dump(numbers, open(os.path.join(out, "follow.json"), "w"), indent=1)
        return
    numbers = sheet(rig, list(meshes), out, tmp)
    json.dump(numbers, open(os.path.join(out, "shoulder.json"), "w"), indent=1)
    for k, v in numbers.items():
        bl.log("shoulder", k, json.dumps(v))
