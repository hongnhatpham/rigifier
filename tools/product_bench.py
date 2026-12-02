"""Strict Round 3 product benchmark for Rigifier:
  Suite A: 6 real artist humanoids (strict angle & relative-to-height checks + rest/posed bartender check)
  Suite B: Face Lite (Rest/Blink/Jaw) & Finger Macros (Fist with thumb / Spread / additive) close-ups
  Suite C: Real artist character (q_knight_male) + real-mesh Cloth Cape, Hair Plume, Tentacle, Servo Limb
           + zero depsgraph cycles + module convert/bend_back/end_effector/resize/mirror
           + Humanoid+Modules 3-engine export + rename/save/reload/Bake/cleanup
  Suite D: Real CC0 artist creatures (Quaternius Wolf, Quaternius Spider, Khronos Fox)
           one-click mesh auto-fit + pose + Generic 3-engine export re-import (< 0.1 mm)
  Suite E: Real UI top-down dense-creature picker on the real Quaternius Spider (+ Show-All toggle)
  Suite F: True vanilla addon-free reload test (--factory-startup --disable-autoexec, zero Rigifier imported)

Run:
    python tools/product_bench.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("RIGIFIER_TESTDATA", r"D:\dev-space\_downloads\rigifier-testdata")
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
OUT = os.path.join(REPO, "out", "product_bench")


# --- Inner Blender runner (headless suites A-D) -------------------------------------------------

HEADLESS_RUNNER = r'''
import json, math, os, sys, time, traceback
import bpy, bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector

a = json.loads(sys.argv[sys.argv.index("--") + 1])
REPO, DATA, OUT = a["repo"], a["data"], a["out"]
for p in (REPO, os.path.join(REPO, "tools"), os.path.join(REPO, "evals", "rig")):
    if p not in sys.path:
        sys.path.insert(0, p)

import bl
import measure
from rigifier import controls, export, motion, parts, pipeline, snap
from rigifier.modules import base as mod_base


def _mm(u, v):
    return round((Vector(u) - Vector(v)).length * 1000.0, 3)


def _max_drift_mm(d):
    vals = []
    for v in d.values():
        vals.append((float(v[0]) if isinstance(v, (list, tuple)) else float(v)) * 1000.0)
    return round(max(vals), 4) if vals else 0.0


def _local_quat(rig, bname):
    """Bone's current pose rotation relative to its parent's pose rotation (normalized to rest)."""
    pb = rig.pose.bones[bname]
    db = rig.data.bones[bname]
    if pb.parent is not None:
        m_pose = pb.parent.matrix.to_3x3().inverted() @ pb.matrix.to_3x3()
        m_rest = db.parent.matrix_local.to_3x3().inverted() @ db.matrix_local.to_3x3()
    else:
        m_pose = pb.matrix.to_3x3()
        m_rest = db.matrix_local.to_3x3()
    return (m_rest.inverted() @ m_pose).to_quaternion()


def _bone_turn_deg(rig, bname, ref_q=None):
    """Per-joint bend angle in degrees relative to rest (or relative to `ref_q`)."""
    q = _local_quat(rig, bname)
    dq = q if ref_q is None else (ref_q.inverted() @ q)
    dq.normalize()
    w = max(-1.0, min(1.0, abs(float(dq.w))))
    return round(math.degrees(2.0 * math.acos(w)), 2)


def _simple_drivers(rig):
    if not rig.animation_data:
        return True, 0
    drs = list(rig.animation_data.drivers)
    ok = all(fc.driver.type != "SCRIPTED" or fc.driver.is_simple_expression for fc in drs)
    return ok, len(drs)


def _load_char(spec):
    src = spec["source"]
    if spec.get("artist"):
        meshes, _, _ = measure.load_artist(src)
    else:
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get() and len(o.data.polygons)]
    return meshes


def _load_creature_glb(path, flip_180=False):
    """Import a real artist creature GLB, strip its artist rig and glTF bone-shape Icosphere."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    if not meshes:
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "Icosphere" and len(o.data.polygons)]
    for ar in arms:
        ar.data.pose_position = "REST"
        if ar.animation_data:
            ar.animation_data.action = None
    bpy.context.view_layer.update()
    for m in meshes:
        mw = m.matrix_world.copy()
        m.parent = None
        m.matrix_world = mw
        for md in list(m.modifiers):
            if md.type == "ARMATURE":
                m.modifiers.remove(md)
        m.vertex_groups.clear()
    for o in list(bpy.data.objects):
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()
    if flip_180:
        pts = bl._deformed_points(meshes)
        cy = 0.5 * float(pts[:, 1].min() + pts[:, 1].max())
        rot = Matrix.Translation((0.0, cy, 0.0)) @ Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Translation((0.0, -cy, 0.0))
        for m in meshes:
            m.matrix_world = rot @ m.matrix_world
        bpy.context.view_layer.update()
    return meshes


def _render_char(rig, meshes, path, view="three", res=560):
    pts = bl._deformed_points(meshes)
    h = float(rig.get("rf_height", max(float(pts[:, 2].max() - pts[:, 2].min()), 0.5)))
    lo = pts.min(0) - Vector((0.15, 0.15, 0.04)) * h
    hi = pts.max(0) + Vector((0.15, 0.15, 0.10)) * h
    bl._camera(view, lo, hi, res)
    bl._render(path)


def _stack_rows(top, bot):
    w = max(top.shape[1], bot.shape[1])
    def _padw(im):
        if im.shape[1] == w:
            return im
        p = np.ones((im.shape[0], w, 4), np.float32)
        p[:, :im.shape[1]] = im
        return p
    gap = np.ones((8, w, 4), np.float32)
    return np.concatenate([_padw(bot), gap, _padw(top)], axis=0)


def suite_a_real_humanoids():
    """Suite A: 6 diverse real characters rigged with 1 click.
    Precision bar: rest drift & snap/space jumps <= 0.055 permille of character height
    (strictly < 0.10 mm on a standard 1.8 m character)."""
    chars = [
        {"name": "male_stylized", "source": os.path.join(DATA, "fixtures", "male_stylized.blend"), "artist": False},
        {"name": "male_realistic", "source": os.path.join(DATA, "fixtures", "male_realistic.blend"), "artist": False},
        {"name": "goblin", "source": os.path.join(DATA, "fixtures", "goblin.blend"), "artist": False},
        {"name": "kk_rogue_hooded", "source": os.path.join(DATA, "artists", "kk_rogue_hooded", "model.glb"), "artist": True},
        {"name": "q_knight_male", "source": os.path.join(DATA, "artists", "q_knight_male", "model.glb"), "artist": True},
        {"name": "oga_bartender", "source": os.path.join(DATA, "new", "oga_bartender.blend"), "artist": True},
    ]
    tmp = os.path.join(OUT, "tmp_a")
    os.makedirs(tmp, exist_ok=True)
    results = {}
    imgs = []
    for spec in chars:
        name = spec["name"]
        if not os.path.exists(spec["source"]):
            results[name] = {"skipped": f"missing {spec['source']}"}
            continue
        t0 = time.time()
        meshes = _load_char(spec)
        rig, summary = pipeline.rig_character(bpy.context, meshes)
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        h = float(rig["rf_height"])
        drift_mm = _max_drift_mm(bl.rest_drift(rig))
        wstats = bl.weight_stats(meshes)
        anim = bl.animator_check(rig)
        simple_ok, ndrv = _simple_drivers(rig)
        pb = rig.pose.bones

        # Save male_stylized .blend for Suite F (true vanilla addon-free reload test!)
        if name == "male_stylized":
            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "addon_free_humanoid.blend"))

        # Strict angle-based feature checks (None when feature isn't present on that character)
        has_jaw = "c_jaw" in pb
        has_blink = "c_head" in pb and "blink" in pb["c_head"]
        has_hand_macro = "c_hand_pose.L" in pb and "fist" in pb["c_hand_pose.L"]

        fist_idx_deg = None
        fist_thumb_deg = None
        macro_ok = None
        if has_hand_macro:
            pb["c_hand_pose.L"]["fist"] = 1.0
            rig.update_tag()
            bpy.context.view_layer.update()
            fist_idx_deg = round(sum(_bone_turn_deg(rig, f"index_0{i}.L") for i in (1, 2, 3) if f"index_0{i}.L" in pb), 1)
            fist_thumb_deg = round(sum(_bone_turn_deg(rig, f"thumb_0{i}.L") for i in (1, 2, 3) if f"thumb_0{i}.L" in pb), 1)
            pb["c_hand_pose.L"]["fist"] = 0.0
            rig.update_tag()
            bpy.context.view_layer.update()
            macro_ok = (fist_idx_deg >= 150.0) and (fist_thumb_deg >= 45.0)

        blink_deg = None
        blink_ok = None
        if has_blink:
            pb["c_head"]["blink"] = 1.0
            rig.update_tag()
            bpy.context.view_layer.update()
            blink_deg = _bone_turn_deg(rig, "eyelid_upper.L")
            pb["c_head"]["blink"] = 0.0
            rig.update_tag()
            bpy.context.view_layer.update()
            blink_ok = blink_deg >= 18.0

        # Capture rest-pose bartender side-by-side to prove waist contour comes from source asset
        if name == "oga_bartender":
            p_rest = os.path.join(tmp, "bartender_rest.png")
            _render_char(rig, meshes, p_rest, view="three", res=520)

        # Dynamic action pose (using COG c_hips!)
        pb["c_hips"].location = (0.0, 0.0, -0.07 * h)
        pb["c_hand_ik.L"].location = (0.04 * h, -0.14 * h, 0.20 * h)
        pb["c_hand_ik.R"].location = (-0.04 * h, -0.10 * h, -0.05 * h)
        pb["c_foot_ik.L"].location = (0.0, -0.10 * h, 0.0)
        pb["c_foot_ik.R"].location = (0.0, 0.08 * h, 0.0)
        if has_hand_macro:
            pb["c_hand_pose.L"]["fist"] = 0.9
        rig.update_tag()
        bpy.context.view_layer.update()
        shot_p = os.path.join(tmp, f"{name}.png")
        _render_char(rig, meshes, shot_p, view="three", res=520)
        imgs.append(bl._load(shot_p))
        if name == "oga_bartender":
            bl._save(bl._row([bl._load(os.path.join(tmp, "bartender_rest.png")), bl._load(shot_p)]),
                     os.path.join(OUT, "bartender_rest_vs_posed.png"))

        max_snap_mm = round(max([anim.get("space_jump", 0.0)] + list(anim.get("snap", {}).values())), 3)
        # Relative-to-height precision bar: <= 0.055 permille of height (< 0.1 mm on a 1.8 m human)
        drift_rel_pm = round(drift_mm / (h * 1000.0) * 1000.0, 4)  # permille of height
        snap_rel_pm = round(max_snap_mm / (h * 1000.0) * 1000.0, 4)
        ok = (
            wstats["unweighted"] == 0
            and wstats["max_influences"] <= 4
            and drift_rel_pm <= 0.055
            and snap_rel_pm <= 0.055
            and simple_ok
            and anim.get("simple_drivers", True)
            and (macro_ok is not False)
            and (blink_ok is not False)
        )
        results[name] = {
            "ok": ok,
            "seconds": round(time.time() - t0, 2),
            "height": round(h, 2),
            "bones": sum(1 for b in rig.data.bones if b.use_deform),
            "drift_mm": drift_mm,
            "drift_permille_h": drift_rel_pm,
            "max_snap_space_mm": max_snap_mm,
            "snap_permille_h": snap_rel_pm,
            "weights": wstats,
            "simple_drivers": simple_ok,
            "drivers": ndrv,
            "has_jaw": has_jaw,
            "has_blink": has_blink,
            "blink_deg": blink_deg,
            "blink_ok": blink_ok,
            "has_hand_macro": has_hand_macro,
            "fist_index_deg": fist_idx_deg,
            "fist_thumb_deg": fist_thumb_deg,
            "macro_ok": macro_ok,
        }
        print("[bench] A", name, json.dumps(results[name]), flush=True)

    if imgs:
        top = bl._row(imgs[:3])
        sheet = _stack_rows(top, bl._row(imgs[3:])) if len(imgs) > 3 else top
        bl._save(sheet, os.path.join(OUT, "real_assets_sheet.png"))
    return results


def suite_b_face_and_hand_macros():
    """Suite B: Strict angle & visual proof of Face Lite (Rest/Blink/Jaw front+3/4)
    & Finger Macros (Fist with thumb + Spread + additive curl)."""
    tmp = os.path.join(OUT, "tmp_b")
    os.makedirs(tmp, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(DATA, "fixtures", "male_stylized.blend"), load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rig, _ = pipeline.rig_character(bpy.context, meshes)
    pb = rig.pose.bones
    h = float(rig["rf_height"])

    head_c = rig.matrix_world @ rig.data.bones["head"].head_local
    h_lo = np.array([head_c.x - 0.14 * h, head_c.y - 0.15 * h, head_c.z - 0.04 * h])
    h_hi = np.array([head_c.x + 0.14 * h, head_c.y + 0.14 * h, head_c.z + 0.17 * h])

    hand_c = rig.matrix_world @ rig.data.bones["hand.L"].tail_local
    ha_lo = np.array([hand_c.x - 0.09 * h, hand_c.y - 0.09 * h, hand_c.z - 0.09 * h])
    ha_hi = np.array([hand_c.x + 0.09 * h, hand_c.y + 0.09 * h, hand_c.z + 0.09 * h])

    def shot_face(tag, view="front"):
        bl._camera(view, h_lo, h_hi, 480)
        p = os.path.join(tmp, f"face_{tag}.png")
        bl._render(p)
        return bl._load(p)

    def shot_hand(tag, view="three"):
        bl._camera(view, ha_lo, ha_hi, 480)
        p = os.path.join(tmp, f"hand_{tag}.png")
        bl._render(p)
        return bl._load(p)

    imgs = []
    imgs.append(shot_face("rest"))

    # Blink 1.0
    pb["c_head"]["blink"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    blink_deg = _bone_turn_deg(rig, "eyelid_upper.L")
    imgs.append(shot_face("blink"))
    pb["c_head"]["blink"] = 0.0

    # Jaw open 26 deg (front + 3/4 to inspect cheek smoothness!)
    pb["c_jaw"].rotation_mode = "XYZ"
    pb["c_jaw"].rotation_euler = (math.radians(26.0), 0.0, 0.0)
    rig.update_tag()
    bpy.context.view_layer.update()
    jaw_deg = _bone_turn_deg(rig, "jaw")
    imgs.append(shot_face("jaw_front", "front"))
    imgs.append(shot_face("jaw_three", "three"))
    pb["c_jaw"].rotation_euler = (0.0, 0.0, 0.0)

    # Hand Fist 1.0 (verify both finger & thumb curl angles + additive finger bend on top!)
    pb["c_hand_pose.L"]["fist"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    fist_index_deg = round(sum(_bone_turn_deg(rig, f"index_0{i}.L") for i in (1, 2, 3)), 1)
    fist_thumb_deg = round(sum(_bone_turn_deg(rig, f"thumb_0{i}.L") for i in (1, 2, 3)), 1)
    imgs.append(shot_hand("fist"))
    # Additive bend on top of fist
    q_fist = _local_quat(rig, "index_01.L").copy()
    pb["c_index_01.L"].rotation_mode = "XYZ"
    pb["c_index_01.L"].rotation_euler = (math.radians(25.0), 0.0, 0.0)
    bpy.context.view_layer.update()
    additive_deg = _bone_turn_deg(rig, "index_01.L", q_fist)
    pb["c_index_01.L"].rotation_euler = (0.0, 0.0, 0.0)
    pb["c_hand_pose.L"]["fist"] = 0.0

    # Spread 1.0
    pb["c_hand_pose.L"]["spread"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    spread_deg = round(_bone_turn_deg(rig, "index_01.L") + _bone_turn_deg(rig, "pinky_01.L"), 1)
    imgs.append(shot_hand("spread"))

    bl._save(bl._row(imgs), os.path.join(OUT, "face_and_hand_macros.png"))

    body = max(meshes, key=lambda o: len(o.data.vertices))
    neck_z = (rig.matrix_world @ rig.data.bones["neck"].head_local).z
    face_gids = {body.vertex_groups[n].index for n in ("jaw", "eyelid_upper.L", "eyelid_lower.L", "eyelid_upper.R", "eyelid_lower.R")
                 if n in body.vertex_groups}
    bleed_verts = sum(
        1 for v in body.data.vertices
        if (body.matrix_world @ v.co).z < neck_z
        and any(g.group in face_gids and g.weight > 0.01 for g in v.groups)
    )

    ok = (
        blink_deg >= 18.0
        and jaw_deg >= 22.0
        and 150.0 <= fist_index_deg <= 205.0
        and fist_thumb_deg >= 45.0
        and additive_deg >= 20.0
        and spread_deg >= 20.0
        and bleed_verts == 0
    )
    res = {
        "ok": ok,
        "blink_deg": blink_deg,
        "jaw_deg": jaw_deg,
        "fist_index_deg": fist_index_deg,
        "fist_thumb_deg": fist_thumb_deg,
        "additive_on_fist_deg": additive_deg,
        "spread_idx_pinky_deg": spread_deg,
        "face_weight_bleed_below_neck": bleed_verts,
    }
    print("[bench] B face_hand", json.dumps(res), flush=True)
    return res


def _add_tube_mesh(name, pts, r0, r1, rig, rings=10):
    bm = bmesh.new()
    prev = None
    prev_d = None
    u = Vector((1, 0, 0))
    for i, p in enumerate(pts):
        p = Vector(p)
        t = i / max(1, len(pts) - 1)
        r = r0 * (1 - t) + r1 * t
        d = (Vector(pts[min(i + 1, len(pts) - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
        if prev_d is None:
            ref = Vector((1, 0, 0)) if abs(d.x) < 0.85 else Vector((0, 0, 1))
            u = (ref - d * ref.dot(d)).normalized()
            v = d.cross(u).normalized()
        else:
            u = (prev_d.rotation_difference(d) @ u).normalized()
            v = d.cross(u).normalized()
        prev_d = d
        ring = [bm.verts.new(p + (u * math.cos(ang) + v * math.sin(ang)) * r)
                for ang in np.linspace(0, 2 * math.pi, rings, endpoint=False)]
        if prev is not None:
            for j in range(rings):
                bm.faces.new((prev[j], prev[(j + 1) % rings], ring[(j + 1) % rings], ring[j]))
        else:
            bm.faces.new(ring[::-1])
        prev = ring
    bm.faces.new(prev)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = rig
    ob.modifiers.new("Armature", "ARMATURE").object = rig
    return ob


def suite_c_real_asset_modules_ops_export_reload():
    """Suite C: Real artist knight (q_knight_male) + real-mesh Cloth Cape, Hair Plume,
    Spline-IK Banner Tail, and articulated Servo Limb ->
    1) Zero depsgraph cycles, realistic bounded cape swing [30..450 mm], no body penetration
    2) Module ops: convert_part, set_part_bend_back, set_part_end_effector, resize_part, mirror edit
    3) Humanoid + Custom Modules 3-engine export round-trip (< 0.1 mm pose error, custom bones preserved)
    4) Rig rename -> save -> reload -> Bake-to-FK -> cleanup_aux (0 leaked RF_* aux)."""
    tmp = os.path.join(OUT, "tmp_c")
    os.makedirs(tmp, exist_ok=True)
    src = os.path.join(DATA, "artists", "q_knight_male", "model.glb")
    meshes, _, _ = measure.load_artist(src)
    rig, _ = pipeline.rig_character(bpy.context, meshes)
    h = float(rig["rf_height"])
    pts = bl._deformed_points(meshes)
    lo, hi = pts.min(0), pts.max(0)

    # 1. Fitted 2D Cloth Cape mesh matching exact cloth module columns (draping cleanly off knight's shoulders!)
    spine3 = rig.matrix_world @ rig.data.bones["spine_03"].tail_local
    cape_top_y = float(hi[1] * 0.72 + 0.03 * h)
    cape_root = Vector((0.0, cape_top_y, spine3.z))
    cape_w = 0.24 * h
    cape_len = 0.42 * h
    bm = bmesh.new()
    rows_c, cols_c = 9, 9
    grid = []
    for ri in range(rows_c):
        t = ri / (rows_c - 1)
        row = []
        for ci in range(cols_c):
            u = (ci / (cols_c - 1) - 0.5) * cape_w * (1.0 + 0.25 * t)
            row.append(bm.verts.new(cape_root + Vector((u, 0.04 * h * t, -cape_len * t))))
        grid.append(row)
    for ri in range(rows_c - 1):
        for ci in range(cols_c - 1):
            bm.faces.new((grid[ri][ci], grid[ri][ci + 1], grid[ri + 1][ci + 1], grid[ri + 1][ci]))
    me = bpy.data.meshes.new("knight_cape")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    cape_ob = bpy.data.objects.new("knight_cape", me)
    bpy.context.scene.collection.objects.link(cape_ob)
    cape_ob.parent = rig
    cape_ob.modifiers.new("Armature", "ARMATURE").object = rig
    meshes.append(cape_ob)

    # 2. Helmet hair plume mesh (real tube matching hair sim joints)
    head_top = rig.matrix_world @ rig.data.bones["head"].tail_local
    plume_pts = [head_top + Vector((0.0, 0.02 * h + 0.05 * h * i, 0.02 * h - 0.035 * h * i)) for i in range(5)]
    meshes.append(_add_tube_mesh("helmet_plume", plume_pts, 0.028 * h, 0.010 * h, rig))

    # 3. Belt banner/tail mesh (real tube matching tentacle joints)
    pelv = rig.matrix_world @ rig.data.bones["pelvis"].head_local
    tail_pts = [Vector((0.0, cape_top_y + 0.03 * h + 0.06 * h * i, pelv.z - 0.02 * h * i)) for i in range(6)]
    meshes.append(_add_tube_mesh("belt_banner", tail_pts, 0.025 * h, 0.012 * h, rig))

    # Build modules with exact geometry matching those meshes + an articulated servo limb (L/R)
    cape_cols = [
        [[cape_root.x + (ci / 2.0 - 0.5) * cape_w, cape_root.y + 0.04 * h * (ri / 4.0), cape_root.z - cape_len * (ri / 4.0)]
         for ri in range(5)]
        for ci in range(3)
    ]
    plan = [
        parts.normalize({"name": "cape", "kind": "cloth", "side": "", "parent": "spine_03", "radius": 0.025 * h,
                         "columns": cape_cols,
                         "sim": {"preset": "heavy_cloth", "grid_cols": 3, "width": cape_w, "pin_count": 1, "use_colliders": True}}),
        parts.normalize({"name": "plume", "kind": "hair", "side": "", "parent": "head", "radius": 0.02 * h,
                         "joints": [list(p) for p in plume_pts]}),
        parts.normalize({"name": "banner", "kind": "tentacle", "side": "", "parent": "pelvis", "handles": 3,
                         "radius": 0.02 * h, "joints": [list(p) for p in tail_pts]}),
    ]
    parts.save(rig, plan)
    pipeline.rebuild_parts(bpy.context, rig)
    # Add mirrored 3-joint servo limb via pipeline.add_part
    pipeline.add_part(bpy.context, rig, Vector((0.20 * h, cape_top_y, spine3.z)), name="servo_arm",
                      kind="limb", segments=3, spawn=True, mirror=True, parent="spine_03", end_effector="none")

    # Test ALL module lifecycle actions: resize, convert, bend_back, end_effector, mirror edit!
    ops_ok = {}
    pipeline.resize_part(bpy.context, rig, "servo_arm", 4)
    ops_ok["resize_4"] = (len(parts.find_module(rig, "servo_arm.L")["joints"]) - 1 == 4
                          and len(parts.find_module(rig, "servo_arm.R")["joints"]) - 1 == 4)
    pipeline.set_part_bend_back(bpy.context, rig, "servo_arm", True)
    ops_ok["bend_back"] = bool(parts.find_module(rig, "servo_arm.L").get("bend_back"))
    pipeline.set_part_end_effector(bpy.context, rig, "servo_arm", "foot")
    ops_ok["ee_foot"] = ("servo_arm_foot.L" in rig.data.bones and "servo_arm_toe.R" in rig.data.bones)
    pipeline.set_part_end_effector(bpy.context, rig, "servo_arm", "hand")
    ops_ok["ee_hand"] = ("servo_arm_hand.L" in rig.data.bones and "servo_arm_foot.L" not in rig.data.bones)
    pipeline.convert_part(bpy.context, rig, "servo_arm", "tentacle")
    ops_ok["convert_tentacle"] = (parts.find_module(rig, "servo_arm.L")["kind"] == "tentacle")
    pipeline.convert_part(bpy.context, rig, "servo_arm", "limb")
    ops_ok["convert_back_limb"] = (parts.find_module(rig, "servo_arm.L")["kind"] == "limb")
    # Adjust Joints mirror edit test
    pipeline.edit_joints(bpy.context, rig)
    eb = rig.data.edit_bones
    eb["servo_arm_02.L"].head.x += 0.03 * h
    eb["servo_arm_02.R"].head.x -= 0.03 * h
    pipeline.apply_joints(bpy.context, rig)
    ops_ok["mirror_edit_drift_ok"] = _max_drift_mm(bl.rest_drift(rig)) < 0.1

    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    drift_before = _max_drift_mm(bl.rest_drift(rig))
    simple_ok, ndrv = _simple_drivers(rig)

    # Animate realistic walk (-0.28 * h over 20 frames) + arm raise + banner curl
    pb = rig.pose.bones
    walk_dy = -0.28 * h
    pb["c_root"].location = (0.0, 0.0, 0.0)
    pb["c_root"].keyframe_insert("location", frame=1)
    pb["c_root"].location = (0.0, walk_dy, 0.0)
    pb["c_root"].keyframe_insert("location", frame=20)
    pb["c_hand_ik.L"].location = (0.0, -0.10 * h, 0.22 * h)
    pb["c_hand_ik.L"].keyframe_insert("location", frame=1)
    pb["c_hand_ik.L"].keyframe_insert("location", frame=20)
    bctl = parts.primary_control(rig, "banner")
    pb[bctl]["curl"] = 0.6
    pb[bctl].keyframe_insert('["curl"]', frame=1)
    pb[bctl].keyframe_insert('["curl"]', frame=20)
    rig.update_tag()

    # Bake deterministic sim caches over frames 1..20 so viewport & 3-engine exports match to 0.0 mm
    for o in bpy.data.objects:
        if o.type == "MESH" and o.get("rf_sim_proxy") == 1:
            for md in o.modifiers:
                if md.type == "CLOTH" and md.point_cache:
                    md.point_cache.frame_start = 1
                    md.point_cache.frame_end = 20
                    bpy.context.scene.frame_set(1)
                    with bpy.context.temp_override(scene=bpy.context.scene, active_object=o, point_cache=md.point_cache):
                        bpy.ops.ptcache.bake(bake=True)

    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    cape_tip_rest = (rig.matrix_world @ pb["cape_c02_04"].tail).copy()
    bpy.context.scene.frame_set(20)
    bpy.context.view_layer.update()
    cape_tip_now = (rig.matrix_world @ pb["cape_c02_04"].tail).copy()
    spine_now = (rig.matrix_world @ pb["spine_02"].head).copy()
    cape_swing_mm = _mm(cape_tip_now, cape_tip_rest + Vector((0.0, walk_dy, 0.0)))
    cape_no_body_penetration = bool(cape_tip_now.y > spine_now.y)

    # Render posed knight with live cape, helmet plume, banner, and servo arms!
    viz = bl._bone_viz(rig, posed=True)
    imgs = []
    for v in ("three", "side"):
        p = os.path.join(tmp, f"knight_{v}.png")
        _render_char(rig, meshes, p, view=v, res=600)
        imgs.append(bl._load(p))
    bl._save(bl._row(imgs), os.path.join(OUT, "real_asset_modules.png"))
    bpy.data.objects.remove(viz, do_unlink=True)

    # Humanoid + Custom Modules 3-engine export round-trip check!
    from rigifier.skeleton import ROLE, engine_name
    hum_mod_exports = {}
    for eng in ("UNITY", "UNREAL", "GODOT"):
        folded = (tuple(k for k, _ in export.FOLDS) + ("thigh_swing",)) if eng in ("UNITY", "GODOT") else ()
        want = {}
        for f in (1, 10, 20):
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            want[f] = {engine_name(b[ROLE], eng): np.array(rig.matrix_world @ rig.pose.bones[b.name].head)
                       for b in rig.data.bones if b.use_deform and not b[ROLE].startswith(folded)}
        bpy.context.scene.frame_set(1)
        ep = os.path.join(OUT, f"knight_modules_{eng.lower()}{export.EXT[eng]}")
        export.export(bpy.context, rig, eng, ep, animations=True, profile="HUMANOID")
        chk = bl._reimport(ep, want)
        custom_kept = all(
            engine_name(b[ROLE], eng) not in (chk.get("missing_bones") or [])
            for b in rig.data.bones if b.use_deform and str(b.get(ROLE, "")).startswith(parts.PREFIX)
        )
        hum_mod_exports[eng] = {
            "ok": chk.get("pose_error_mm", 99) < 0.1 and not chk.get("missing_bones") and custom_kept,
            "pose_error_mm": chk.get("pose_error_mm"),
            "missing_bones": chk.get("missing_bones"),
            "custom_bones_kept": custom_kept,
            "bones": chk.get("bones"),
        }

    # Rename rig -> Save .blend -> Reload .blend -> Bake-to-FK -> Cleanup!
    rig.name = "KnightHero_Renamed"
    blend_path = os.path.join(OUT, "knight_renamed.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.wm.open_mainfile(filepath=blend_path, load_ui=False)

    rig2 = bpy.data.objects.get("KnightHero_Renamed")
    plan2 = parts.load(rig2) if rig2 else []
    proxies2 = mod_base.find_sim_proxies(rig2) if rig2 else []
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 20
    baked_n = pipeline.bake_part_sim(bpy.context, rig2, "cape", 1, 20)
    rig2.animation_data.action = None
    bl._clear_pose(rig2)
    bctl2 = parts.primary_control(rig2, "banner")
    if bctl2 and bctl2 in rig2.pose.bones and "curl" in rig2.pose.bones[bctl2]:
        rig2.pose.bones[bctl2]["curl"] = 0.0
    rig2.update_tag()
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    drift_after = _max_drift_mm(bl.rest_drift(rig2))
    pipeline._remove_rig(rig2, [])
    leaked_aux = [o.name for o in bpy.data.objects if o.name.startswith(("RF_SIM_", "RF_COLLIDER_", "RF_SPLINE_"))]

    ok = (
        drift_before < 0.1
        and drift_after < 0.1
        and simple_ok
        and all(ops_ok.values())
        and (30.0 <= cape_swing_mm <= 450.0)
        and cape_no_body_penetration
        and all(v["ok"] for v in hum_mod_exports.values())
        and len(plan2) == 5
        and len(proxies2) >= 2
        and baked_n == 1
        and len(leaked_aux) == 0
    )
    res = {
        "ok": ok,
        "drift_before_mm": drift_before,
        "drift_after_reload_mm": drift_after,
        "simple_drivers": simple_ok,
        "drivers": ndrv,
        "module_ops": ops_ok,
        "cape_swing_mm": cape_swing_mm,
        "cape_no_body_penetration": cape_no_body_penetration,
        "humanoid_plus_modules_exports": hum_mod_exports,
        "modules_after_reload": len(plan2),
        "proxies_after_rename_reload": len(proxies2),
        "baked_after_rename": baked_n,
        "leaked_aux_after_remove": leaked_aux,
    }
    print("[bench] C real_asset_modules", json.dumps(res), flush=True)
    return res


def suite_d_real_artist_creatures():
    """Suite D: Real CC0 artist creatures (Quaternius Wolf, Quaternius Spider, Khronos Fox) ->
    1-click mesh auto-fit, creature Re-rig guard, posing, visual renders, and Generic 3-engine export."""
    tmp = os.path.join(OUT, "tmp_d")
    os.makedirs(tmp, exist_ok=True)
    creatures = [
        {"name": "quaternius_wolf", "path": os.path.join(DATA, "creatures", "quaternius_wolf.glb"),
         "preset": "quadruped", "flip": False, "export": True},
        {"name": "quaternius_spider", "path": os.path.join(DATA, "creatures", "quaternius_spider.glb"),
         "preset": "arachnid", "flip": False, "export": True},
        {"name": "khronos_fox", "path": os.path.join(DATA, "creatures", "khronos_fox.glb"),
         "preset": "quadruped", "flip": False, "export": False},
    ]
    results = {}
    joint_imgs = []
    posed_imgs = []

    for spec in creatures:
        name = spec["name"]
        if not os.path.exists(spec["path"]):
            results[name] = {"skipped": f"missing {spec['path']}"}
            continue
        meshes = _load_creature_glb(spec["path"], flip_180=spec["flip"])
        rig, _ = pipeline.new_custom_rig(bpy.context, meshes, preset=spec["preset"])
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        h = float(rig["rf_height"])

        # Guard check: Re-rig Humanoid must refuse creature rigs cleanly
        guard_ok = False
        try:
            pipeline.rig_character(bpy.context, meshes)
        except RuntimeError as e:
            guard_ok = "creature" in str(e).lower()

        drift_mm = _max_drift_mm(bl.rest_drift(rig))
        drift_rel_pm = round(drift_mm / (h * 1000.0) * 1000.0, 4)
        wstats = bl.weight_stats(meshes)
        simple_ok, ndrv = _simple_drivers(rig)

        # Render auto-fitted rest joints
        viz = bl._bone_viz(rig, posed=False)
        pj = os.path.join(tmp, f"{name}_joints.png")
        _render_char(rig, meshes, pj, view="three", res=560)
        joint_imgs.append(bl._load(pj))
        bpy.data.objects.remove(viz, do_unlink=True)

        # Pose creature dynamically!
        pb = rig.pose.bones
        if spec["preset"] == "quadruped":
            pb["c_front_leg_ik.L"].location = (0.0, -0.14 * h, 0.10 * h)
            pb["c_front_leg_ik.L"].keyframe_insert("location", frame=1)
            pb["c_front_leg_ik.L"].location = (0.0, 0.08 * h, 0.0)
            pb["c_front_leg_ik.L"].keyframe_insert("location", frame=20)
            pb["c_hind_leg_ik.R"]["roll"] = 0.35
            pb["c_hind_leg_ik.R"].keyframe_insert('["roll"]', frame=1)
            pb["c_hind_leg_ik.R"]["roll"] = 0.0
            pb["c_hind_leg_ik.R"].keyframe_insert('["roll"]', frame=20)
            tctl = parts.primary_control(rig, "tail")
            pb[tctl]["curl"] = 0.7
            pb[tctl].keyframe_insert('["curl"]', frame=1)
            pb[tctl]["curl"] = -0.4
            pb[tctl].keyframe_insert('["curl"]', frame=20)
        else:  # arachnid
            pb["c_leg1_ik.L"].location = (0.0, -0.12 * h, 0.16 * h)
            pb["c_leg1_ik.L"].keyframe_insert("location", frame=1)
            pb["c_leg1_ik.L"].location = (0.0, 0.0, 0.0)
            pb["c_leg1_ik.L"].keyframe_insert("location", frame=20)
            pb["c_leg2_ik.R"].location = (0.0, -0.08 * h, 0.12 * h)
            pb["c_leg2_ik.R"].keyframe_insert("location", frame=1)
            pb["c_leg2_ik.R"].location = (0.0, 0.0, 0.0)
            pb["c_leg2_ik.R"].keyframe_insert("location", frame=20)
            actl = parts.primary_control(rig, "abdomen")
            pb[actl]["curl"] = 0.35
            pb[actl].keyframe_insert('["curl"]', frame=1)
            pb[actl]["curl"] = -0.2
            pb[actl].keyframe_insert('["curl"]', frame=20)

        rig.update_tag()
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        pp = os.path.join(tmp, f"{name}_posed.png")
        _render_char(rig, meshes, pp, view="three", res=560)
        posed_imgs.append(bl._load(pp))

        # Generic 3-engine export re-import check on Wolf and Spider!
        exports = {}
        if spec["export"]:
            want = {}
            for f in (1, 10, 20):
                bpy.context.scene.frame_set(f)
                bpy.context.view_layer.update()
                want[f] = {export.generic_bone_name(b.name): np.array(rig.matrix_world @ rig.pose.bones[b.name].head)
                           for b in rig.data.bones if b.use_deform}
            bpy.context.scene.frame_set(1)
            for eng in ("UNITY", "UNREAL", "GODOT"):
                ep = os.path.join(OUT, f"{name}_{eng.lower()}{export.EXT[eng]}")
                lines = export.export(bpy.context, rig, eng, ep, animations=True, profile="AUTO")
                chk = bl._reimport(ep, want)
                perr = chk.get("pose_error_mm", 99)
                perr_rel = round(perr / (h * 1000.0) * 1000.0, 4)
                exports[eng] = {
                    "ok": perr_rel <= 0.055 and not chk.get("missing_bones"),
                    "pose_error_mm": perr,
                    "pose_error_permille_h": perr_rel,
                    "missing_bones": chk.get("missing_bones"),
                    "bones": chk.get("bones"),
                    "no_humanoid_tip": not any("Humanoid" in ln or "SkeletonProfileHumanoid" in ln for ln in lines),
                }

        ok = (
            guard_ok
            and wstats["unweighted"] == 0
            and wstats["max_influences"] <= 4
            and drift_rel_pm <= 0.055
            and simple_ok
            and all(v["ok"] and v["no_humanoid_tip"] for v in exports.values())
        )
        results[name] = {
            "ok": ok,
            "preset": spec["preset"],
            "height": round(h, 2),
            "bones": sum(1 for b in rig.data.bones if b.use_deform),
            "drift_mm": drift_mm,
            "drift_permille_h": drift_rel_pm,
            "weights": wstats,
            "simple_drivers": simple_ok,
            "drivers": ndrv,
            "creature_rerig_guard": guard_ok,
            "exports": exports,
        }
        print("[bench] D", name, json.dumps(results[name]), flush=True)

    if joint_imgs and posed_imgs:
        bl._save(_stack_rows(bl._row(joint_imgs), bl._row(posed_imgs)), os.path.join(OUT, "real_creatures_sheet.png"))
    return results


def main():
    only = set(a.get("suites") or ("a", "b", "c", "d"))
    report = {}
    if "a" in only:
        report["suite_a_real_humanoids"] = suite_a_real_humanoids()
    if "b" in only:
        report["suite_b_face_and_hand_macros"] = suite_b_face_and_hand_macros()
    if "c" in only:
        report["suite_c_real_asset_modules"] = suite_c_real_asset_modules_ops_export_reload()
    if "d" in only:
        report["suite_d_real_artist_creatures"] = suite_d_real_artist_creatures()
    json.dump(report, open(os.path.join(OUT, "report_headless.json"), "w"), indent=2)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
'''


# --- Inner Blender runner (Suite E: Real UI top-down picker on REAL Quaternius Spider) ----------

PICKER_CREATURE_RUNNER = r'''
import json, os, sys, time, traceback
import bpy

ZIP, OUT, SPIDER_GLB = sys.argv[sys.argv.index("--") + 1:][:3]
state = {"step": 0, "t0": time.time(), "ok": True, "pos": None, "all_pos": None, "info": {}}


def view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return win, area, next(r for r in area.regions if r.type == "WINDOW")
    return None, None, None


def addon(name):
    return next(m for k, m in sys.modules.items() if k.endswith("rigifier." + name))


def rig():
    return next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rigifier" in o)


def shot(name):
    win, _, _ = view3d()
    with bpy.context.temp_override(window=win, screen=win.screen):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name))


def view():
    win, area, region = view3d()
    with bpy.context.temp_override(window=win, area=area, region=region):
        return addon("picker_view").View(bpy.context, rig())


STEPS = []


def step_fn(f):
    STEPS.append(f)
    return f


@step_fn
def setup(ctx):
    bpy.ops.extensions.package_install_files(filepath=ZIP, repo="user_default", enable_on_install=True)
    ui = addon("ui")
    for c in (ui.VIEW3D_PT_rigifier_picker, ui.VIEW3D_PT_rigifier):
        bpy.utils.unregister_class(c)
    for c in (ui.VIEW3D_PT_rigifier, ui.VIEW3D_PT_rigifier_picker):
        c.bl_category = "Item"
        c.bl_options = set()
        bpy.utils.register_class(c)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    # Import real Quaternius Spider GLB & strip artist armature + Icosphere
    bpy.ops.import_scene.gltf(filepath=SPIDER_GLB)
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            o.data.pose_position = "REST"
            if o.animation_data:
                o.animation_data.action = None
    bpy.context.view_layer.update()
    for m in meshes:
        mw = m.matrix_world.copy()
        m.parent = None
        m.matrix_world = mw
        for md in list(m.modifiers):
            if md.type == "ARMATURE":
                m.modifiers.remove(md)
        m.vertex_groups.clear()
    for o in list(bpy.data.objects):
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    space = ctx["area"].spaces.active
    space.show_region_ui = True
    space.shading.type = "SOLID"
    with bpy.context.temp_override(**ctx):
        bpy.ops.rigifier.new_custom_rig(preset="arachnid")
        bpy.ops.view3d.view_axis(type="FRONT")
        bpy.ops.view3d.view_all()


@step_fn
def enter_pose(ctx):
    win, _, region = view3d()
    win.event_simulate(type="LEFTMOUSE", value="PRESS", x=region.x + 20, y=region.y + 20)
    win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=region.x + 20, y=region.y + 20)
    with bpy.context.temp_override(**ctx):
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.select_all(action="DESELECT")


@step_fn
def inspect_and_hover(ctx):
    r = rig()
    v = view()
    dots = [p for p in v.parts[1:] if p.dot is not None]
    total_ctls = len(addon("picker").controls_of(r))
    leg_ys = [round(p.dot[2], 1) for p in dots if any(n.startswith("c_leg") and n.endswith("_ik.L") for n in p.dot[0].names)]
    y_spread = round(max(leg_ys) - min(leg_ys), 1) if len(leg_ys) >= 2 else 0.0
    state["info"]["total_controls"] = total_ctls
    state["info"]["visible_dots_default"] = len(dots)
    state["info"]["is_top_view"] = bool(getattr(v.map, "is_top", False))
    state["info"]["left_leg_ik_y_spread_px"] = y_spread
    # Verify automatic top-down projection spreads the 4 spider legs vertically (no bottom pile-up!)
    state["ok"] &= (state["info"]["is_top_view"] and y_spread >= 40.0 and len(dots) < total_ctls)

    target = next((p for p in dots if any("leg1_ik.L" in n for n in p.dot[0].names)), dots[0])
    _, _, region = view3d()
    _, dx, dy = target.dot
    state["info"]["clicked_dot"] = target.dot[0].names
    state["pos"] = (region.x + int(dx), region.y + int(dy))

    all_btn = next((p for p in v.parts[1:] if p.op == "rigifier.picker_show_all"), None)
    if all_btn is not None:
        bx, by, bw, bh = all_btn.box
        state["all_pos"] = (region.x + int(bx + bw / 2), region.y + int(by + bh / 2))
    state["ok"] &= (all_btn is not None)

    win, _, _ = view3d()
    win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=state["pos"][0], y=state["pos"][1])


@step_fn
def click_dot(ctx):
    win, _, _ = view3d()
    x, y = state["pos"]
    win.event_simulate(type="LEFTMOUSE", value="PRESS", x=x, y=y)
    win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=x, y=y)


@step_fn
def shot_and_hover_all(ctx):
    sel = set(addon("picker").selected_controls(rig()))
    state["info"]["selected_after_click"] = sorted(sel)
    state["ok"] &= bool(sel & set(state["info"]["clicked_dot"]))
    shot("picker_arachnid.png")
    if state["all_pos"] is not None:
        win, _, _ = view3d()
        win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=state["all_pos"][0], y=state["all_pos"][1])


@step_fn
def click_all(ctx):
    if state["all_pos"] is not None:
        win, _, _ = view3d()
        x, y = state["all_pos"]
        win.event_simulate(type="LEFTMOUSE", value="PRESS", x=x, y=y)
        win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=x, y=y)


@step_fn
def verify_all(ctx):
    v = view()
    dots_all = [p for p in v.parts[1:] if p.dot is not None]
    state["info"]["show_all_active"] = bool(bpy.context.window_manager.rigifier_picker.show_all)
    state["info"]["visible_dots_show_all"] = len(dots_all)
    state["ok"] &= (state["info"]["show_all_active"] and len(dots_all) > state["info"]["visible_dots_default"])
    state["info"]["ok"] = state["ok"]
    json.dump(state["info"], open(os.path.join(OUT, "report_picker_arachnid.json"), "w"), indent=2)
    print("[bench] E picker_arachnid", json.dumps(state["info"]), flush=True)


def tick():
    s = state["step"]
    state["step"] += 1
    if time.time() - state["t0"] > 120:
        print("[bench] E FAILED timeout", flush=True)
        bpy.ops.wm.quit_blender()
        return None
    if s >= len(STEPS):
        bpy.ops.wm.quit_blender()
        return None
    win, area, region = view3d()
    try:
        STEPS[s]({"window": win, "area": area, "region": region})
    except Exception as e:
        traceback.print_exc()
        print("[bench] E FAILED", e, flush=True)
        bpy.ops.wm.quit_blender()
        return None
    return 0.45 if s > 1 else 1.2


bpy.app.timers.register(tick, first_interval=1.5, persistent=True)
'''


# --- Suite F: True Vanilla Addon-Free Reload Runner (ZERO Rigifier imported!) -------------------

ADDON_FREE_RUNNER = r'''
import json, math, os, sys
import bpy

BLEND, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
# Verify Rigifier is genuinely NOT loaded anywhere in this Blender session!
rigifier_loaded = any("rigifier" in k for k in sys.modules)
bpy.ops.wm.open_mainfile(filepath=BLEND, load_ui=False)
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rigifier" in o)
pb = rig.pose.bones
db = rig.data.bones

def turn_deg(bname):
    p, d = pb[bname], db[bname]
    if p.parent is not None:
        mp = p.parent.matrix.to_3x3().inverted() @ p.matrix.to_3x3()
        mr = d.parent.matrix_local.to_3x3().inverted() @ d.matrix_local.to_3x3()
    else:
        mp, mr = p.matrix.to_3x3(), d.matrix_local.to_3x3()
    q = (mr.inverted() @ mp).to_quaternion()
    q.normalize()
    w = max(-1.0, min(1.0, abs(float(q.w))))
    return round(math.degrees(2.0 * math.acos(w)), 2)

# Verify every driver is simple and evaluates with --disable-autoexec and no add-on
drs = list(rig.animation_data.drivers) if rig.animation_data else []
all_simple = all(fc.driver.type != "SCRIPTED" or fc.driver.is_simple_expression for fc in drs)
all_valid = all(fc.driver.is_valid for fc in drs)

# Drive fist, blink, foot roll, and IK/FK blend without Rigifier installed!
pb["c_hand_pose.L"]["fist"] = 1.0
pb["c_head"]["blink"] = 1.0
pb["c_foot_ik.L"]["roll"] = 0.5
rig.update_tag()
bpy.context.view_layer.update()

fist_deg = round(sum(turn_deg(f"index_0{i}.L") for i in (1, 2, 3)), 1)
thumb_deg = round(sum(turn_deg(f"thumb_0{i}.L") for i in (1, 2, 3)), 1)
blink_deg = turn_deg("eyelid_upper.L")
ankle_move_mm = round((pb["foot.L"].head - db["foot.L"].head_local).length * 1000.0, 2)

# Reset and check zero rest drift
pb["c_hand_pose.L"]["fist"] = 0.0
pb["c_head"]["blink"] = 0.0
pb["c_foot_ik.L"]["roll"] = 0.0
rig.update_tag()
bpy.context.view_layer.update()
rest_err_mm = round(max(
    max((pb[b.name].head - b.head_local).length, (pb[b.name].tail - b.tail_local).length)
    for b in db if b.use_deform
) * 1000.0, 4)

info = {
    "ok": (
        not rigifier_loaded
        and all_simple
        and all_valid
        and fist_deg >= 150.0
        and thumb_deg >= 45.0
        and blink_deg >= 18.0
        and ankle_move_mm >= 10.0
        and rest_err_mm < 0.1
    ),
    "rigifier_loaded": rigifier_loaded,
    "drivers": len(drs),
    "all_simple": all_simple,
    "all_valid": all_valid,
    "fist_index_deg": fist_deg,
    "fist_thumb_deg": thumb_deg,
    "blink_deg": blink_deg,
    "foot_roll_ankle_mm": ankle_move_mm,
    "rest_drift_mm": rest_err_mm,
}
json.dump(info, open(os.path.join(OUT, "report_addon_free.json"), "w"), indent=2)
print("[bench] F addon_free", json.dumps(info), flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="a,b,c,d,e,f", help="Comma-separated suites to run (a,b,c,d,e,f)")
    args = ap.parse_args()
    want_suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}

    os.makedirs(OUT, exist_ok=True)
    # 1. Build extension zip when Suite E runs
    zips = sorted(glob.glob(os.path.join(REPO, "dist", "*.zip")))
    if "e" in want_suites or not zips:
        os.makedirs(os.path.join(REPO, "dist"), exist_ok=True)
        bp = subprocess.run(
            [BLENDER, "--factory-startup", "--command", "extension", "build",
             "--source-dir", os.path.join(REPO, "rigifier"),
             "--output-dir", os.path.join(REPO, "dist")],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if bp.returncode:
            print("Extension build failed:\n", bp.stdout, bp.stderr)
            sys.exit(1)
        zips = sorted(glob.glob(os.path.join(REPO, "dist", "*.zip")))

    # 2. Run headless suites A-D with --debug-depsgraph-build
    cycles = []
    if want_suites & {"a", "b", "c", "d"}:
        s_head = os.path.join(OUT, "_run_headless.py")
        open(s_head, "w", encoding="utf-8").write(HEADLESS_RUNNER)
        p1 = subprocess.run(
            [BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--debug-depsgraph-build",
             "--python", s_head, "--",
             json.dumps({"repo": REPO, "data": DATA, "out": OUT, "suites": sorted(want_suites & {"a", "b", "c", "d"})})],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        os.remove(s_head)
        cycles = [ln for ln in (p1.stdout + "\n" + p1.stderr).splitlines() if "Dependency cycle" in ln]
        for ln in p1.stdout.splitlines():
            if ln.startswith("[bench]") or "Traceback" in ln or "Error" in ln:
                print(ln)
        if p1.returncode:
            print("Headless suite failed:\n", (p1.stdout + p1.stderr)[-3000:])
            sys.exit(p1.returncode)

    # 3. Run Suite E (Real UI top-down picker on real Quaternius Spider)
    if "e" in want_suites:
        spider_glb = os.path.join(DATA, "creatures", "quaternius_spider.glb")
        s_ui = os.path.join(OUT, "_run_picker_arachnid.py")
        open(s_ui, "w", encoding="utf-8").write(PICKER_CREATURE_RUNNER)
        prof = os.path.join(OUT, "profile_e")
        shutil.rmtree(prof, ignore_errors=True)
        env = dict(os.environ, BLENDER_USER_RESOURCES=prof)
        p2 = subprocess.run(
            [BLENDER, "--factory-startup", "--disable-autoexec", "--enable-event-simulate",
             "--python", s_ui, "--", zips[-1], OUT, spider_glb],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        os.remove(s_ui)
        shutil.rmtree(prof, ignore_errors=True)
        for ln in (p2.stdout + "\n" + p2.stderr).splitlines():
            if ln.startswith("[bench]") or "Traceback" in ln or "Error" in ln:
                print(ln)

    # 4. Run Suite F (True vanilla addon-free reload test — NO Rigifier on sys.path or installed!)
    if "f" in want_suites:
        af_blend = os.path.join(OUT, "addon_free_humanoid.blend")
        s_af = os.path.join(OUT, "_run_addon_free.py")
        open(s_af, "w", encoding="utf-8").write(ADDON_FREE_RUNNER)
        prof_f = os.path.join(OUT, "profile_f")
        shutil.rmtree(prof_f, ignore_errors=True)
        env_f = dict(os.environ, BLENDER_USER_RESOURCES=prof_f)
        p3 = subprocess.run(
            [BLENDER, "-b", "--factory-startup", "--disable-autoexec",
             "--python", s_af, "--", af_blend, OUT],
            env=env_f, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        os.remove(s_af)
        shutil.rmtree(prof_f, ignore_errors=True)
        for ln in (p3.stdout + "\n" + p3.stderr).splitlines():
            if ln.startswith("[bench]") or "Traceback" in ln or "Error" in ln:
                print(ln)

    # 5. Aggregate final product_bench.json
    p_head = os.path.join(OUT, "report_headless.json")
    rep = json.load(open(p_head, encoding="utf-8")) if os.path.exists(p_head) else {}
    rep["depsgraph_cycles"] = len(cycles)
    rep["depsgraph_cycle_lines"] = cycles[:10]
    p_e = os.path.join(OUT, "report_picker_arachnid.json")
    if "e" in want_suites and os.path.exists(p_e):
        rep["suite_e_picker_arachnid"] = json.load(open(p_e, encoding="utf-8"))
    p_f = os.path.join(OUT, "report_addon_free.json")
    if "f" in want_suites and os.path.exists(p_f):
        rep["suite_f_addon_free_reload"] = json.load(open(p_f, encoding="utf-8"))

    a_ok = all(v.get("ok", False) for v in rep.get("suite_a_real_humanoids", {}).values() if "skipped" not in v) if "a" in want_suites else True
    b_ok = rep.get("suite_b_face_and_hand_macros", {}).get("ok", False) if "b" in want_suites else True
    c_ok = (rep.get("suite_c_real_asset_modules", {}).get("ok", False) and len(cycles) == 0) if "c" in want_suites else True
    d_ok = all(v.get("ok", False) for v in rep.get("suite_d_real_artist_creatures", {}).values() if "skipped" not in v) if "d" in want_suites else True
    e_ok = rep.get("suite_e_picker_arachnid", {}).get("ok", False) if "e" in want_suites else True
    f_ok = rep.get("suite_f_addon_free_reload", {}).get("ok", False) if "f" in want_suites else True
    rep["all_ok"] = bool(a_ok and b_ok and c_ok and d_ok and e_ok and f_ok)
    json.dump(rep, open(os.path.join(OUT, "product_bench.json"), "w"), indent=2)
    print("\n=== PRODUCT BENCH SUMMARY ===")
    print(json.dumps({
        "all_ok": rep["all_ok"],
        "depsgraph_cycles": len(cycles),
        "A_real_humanoids": a_ok,
        "B_face_and_hand_macros": b_ok,
        "C_real_asset_modules_ops_export": c_ok,
        "D_real_artist_creatures": d_ok,
        "E_picker_arachnid_topdown": e_ok,
        "F_vanilla_addon_free_reload": f_ok,
    }, indent=2))
    sys.exit(0 if rep["all_ok"] else 1)


if __name__ == "__main__":
    main()
