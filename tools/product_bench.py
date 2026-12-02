"""Comprehensive product benchmark for Rigifier (real assets, Face Lite, Finger Macros,
zero-cycle Cloth/Hair Sim + save/reload/rename, mesh-auto-fit creature + Generic 3-engine export,
and real-UI dense-creature picker).

Run:
    python tools/product_bench.py
"""

from __future__ import annotations

import glob
import json
import math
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
from rigifier.modules import base as mod_base, sim as sim_mod


def _mm(u, v):
    return round((Vector(u) - Vector(v)).length * 1000.0, 3)


def _max_drift(d):
    """Worst rest drift in millimetres (bl.rest_drift reports metres)."""
    vals = []
    for v in d.values():
        vals.append((float(v[0]) if isinstance(v, (list, tuple)) else float(v)) * 1000.0)
    return round(max(vals), 4) if vals else 0.0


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


def _render_char(rig, meshes, path, view="three", res=560):
    pts = bl._deformed_points(meshes)
    h = float(rig.get("rf_height", max(float(pts[:, 2].max() - pts[:, 2].min()), 0.5)))
    lo = pts.min(0) - Vector((0.15, 0.15, 0.04)) * h
    hi = pts.max(0) + Vector((0.15, 0.15, 0.10)) * h
    bl._camera(view, lo, hi, res)
    bl._render(path)


def suite_a_real_humanoids():
    """Suite A: 6 diverse real characters rigged with 1 click."""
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
        drift = bl.rest_drift(rig)
        wstats = bl.weight_stats(meshes)
        anim = bl.animator_check(rig)
        simple_ok, ndrv = _simple_drivers(rig)
        pb = rig.pose.bones

        # Check Face Lite & Finger Macros behavior where present
        has_jaw = "c_jaw" in pb
        has_blink = "c_head" in pb and "blink" in pb["c_head"]
        has_hand_macro = "c_hand_pose.L" in pb and "fist" in pb["c_hand_pose.L"]
        macro_ok = True
        if has_hand_macro:
            i0 = pb["index_02.L"].tail.copy()
            pb["c_hand_pose.L"]["fist"] = 1.0
            rig.update_tag()
            bpy.context.view_layer.update()
            fist_move = _mm(i0, pb["index_02.L"].tail)
            pb["c_hand_pose.L"]["fist"] = 0.0
            rig.update_tag()
            bpy.context.view_layer.update()
            macro_ok = fist_move > 5.0
        blink_ok = True
        if has_blink:
            e0 = pb["eyelid_upper.L"].tail.copy()
            pb["c_head"]["blink"] = 1.0
            rig.update_tag()
            bpy.context.view_layer.update()
            blink_move = _mm(e0, pb["eyelid_upper.L"].tail)
            pb["c_head"]["blink"] = 0.0
            rig.update_tag()
            bpy.context.view_layer.update()
            blink_ok = blink_move > 0.5

        # Pose character dynamically (action crouch + arms raised/posed) for visual inspection
        h = float(rig["rf_height"])
        pb["c_hips"].location = (0.0, 0.0, -0.07 * h)
        pb["c_hand_ik.L"].location = (0.04 * h, -0.14 * h, 0.20 * h)
        pb["c_hand_ik.R"].location = (-0.04 * h, -0.10 * h, -0.05 * h)
        pb["c_foot_ik.L"].location = (0.0, -0.10 * h, 0.0)
        pb["c_foot_ik.R"].location = (0.0, 0.08 * h, 0.0)
        if has_hand_macro:
            pb["c_hand_pose.L"]["fist"] = 0.85
        rig.update_tag()
        bpy.context.view_layer.update()
        shot_p = os.path.join(tmp, f"{name}.png")
        _render_char(rig, meshes, shot_p, view="three", res=520)
        imgs.append(bl._load(shot_p))

        max_snap_space = round(max([anim.get("space_jump", 0.0)] + list(anim.get("snap", {}).values())), 3)
        h_scale = max(h / 1.8, 1.0)
        ok = (
            wstats["unweighted"] == 0
            and wstats["max_influences"] <= 4
            and _max_drift(drift) / h_scale < 0.1
            and simple_ok
            and anim.get("simple_drivers", True)
            and max_snap_space / h_scale < 0.1
            and macro_ok
            and blink_ok
        )
        results[name] = {
            "ok": ok,
            "seconds": round(time.time() - t0, 2),
            "height": round(h, 2),
            "bones": sum(1 for b in rig.data.bones if b.use_deform),
            "drift_mm": _max_drift(drift),
            "weights": wstats,
            "max_snap_space_mm": max_snap_space,
            "simple_drivers": simple_ok,
            "drivers": ndrv,
            "has_jaw": has_jaw,
            "has_blink": has_blink,
            "has_hand_macro": has_hand_macro,
            "macro_ok": macro_ok,
            "blink_ok": blink_ok,
        }
        print("[bench] A", name, json.dumps(results[name]), flush=True)

    if imgs:
        top = bl._row(imgs[:3])
        if len(imgs) > 3:
            bot = bl._row(imgs[3:])
            w = max(top.shape[1], bot.shape[1])
            def _padw(im):
                if im.shape[1] == w:
                    return im
                p = np.ones((im.shape[0], w, 4), np.float32)
                p[:, :im.shape[1]] = im
                return p
            gap = np.ones((8, w, 4), np.float32)
            sheet = np.concatenate([_padw(bot), gap, _padw(top)], axis=0)
        else:
            sheet = top
        bl._save(sheet, os.path.join(OUT, "real_assets_sheet.png"))
    return results


def suite_b_face_and_hand_macros():
    """Suite B: Close-up visual proof of Face Lite (Rest/Blink/Jaw) & Finger Macros (Fist/Spread + additive)."""
    tmp = os.path.join(OUT, "tmp_b")
    os.makedirs(tmp, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(DATA, "fixtures", "male_stylized.blend"), load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    rig, _ = pipeline.rig_character(bpy.context, meshes)
    pb = rig.pose.bones
    h = float(rig["rf_height"])

    # Head closeup bounds
    head_c = rig.matrix_world @ rig.data.bones["head"].head_local
    h_lo = np.array([head_c.x - 0.14 * h, head_c.y - 0.15 * h, head_c.z - 0.04 * h])
    h_hi = np.array([head_c.x + 0.14 * h, head_c.y + 0.14 * h, head_c.z + 0.17 * h])

    # Left hand closeup bounds
    hand_c = rig.matrix_world @ rig.data.bones["hand.L"].tail_local
    ha_lo = np.array([hand_c.x - 0.09 * h, hand_c.y - 0.09 * h, hand_c.z - 0.09 * h])
    ha_hi = np.array([hand_c.x + 0.09 * h, hand_c.y + 0.09 * h, hand_c.z + 0.09 * h])

    def shot_face(tag):
        bl._camera("front", h_lo, h_hi, 480)
        p = os.path.join(tmp, f"face_{tag}.png")
        bl._render(p)
        return bl._load(p)

    def shot_hand(tag):
        bl._camera("three", ha_lo, ha_hi, 480)
        p = os.path.join(tmp, f"hand_{tag}.png")
        bl._render(p)
        return bl._load(p)

    imgs = []
    # 1. Face rest
    imgs.append(shot_face("rest"))

    # 2. Blink 1.0
    pb["c_head"]["blink"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    imgs.append(shot_face("blink"))
    pb["c_head"]["blink"] = 0.0

    # 3. Jaw open
    pb["c_jaw"].rotation_mode = "XYZ"
    pb["c_jaw"].rotation_euler = (math.radians(26.0), 0.0, 0.0)
    rig.update_tag()
    bpy.context.view_layer.update()
    jaw_moved_mm = _mm(rig.data.bones["jaw"].tail_local, pb["jaw"].tail)
    imgs.append(shot_face("jaw"))
    pb["c_jaw"].rotation_euler = (0.0, 0.0, 0.0)

    # 4. Hand Fist 1.0 + verify additive finger bend on top
    pb["c_hand_pose.L"]["fist"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    fist_tip = pb["index_03.L"].tail.copy()
    imgs.append(shot_hand("fist"))
    # Additive check: rotating c_index_01.L further moves tip on top of fist
    pb["c_index_01.L"].rotation_mode = "XYZ"
    pb["c_index_01.L"].rotation_euler = (math.radians(25.0), 0.0, 0.0)
    bpy.context.view_layer.update()
    additive_mm = _mm(fist_tip, pb["index_03.L"].tail)
    pb["c_index_01.L"].rotation_euler = (0.0, 0.0, 0.0)
    pb["c_hand_pose.L"]["fist"] = 0.0

    # 5. Hand Spread 1.0
    pb["c_hand_pose.L"]["spread"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    spread_tip = pb["index_03.L"].tail.copy()
    pb["c_hand_pose.L"]["spread"] = 0.0
    rig.update_tag()
    bpy.context.view_layer.update()
    spread_mm = _mm(spread_tip, pb["index_03.L"].tail)
    pb["c_hand_pose.L"]["spread"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    imgs.append(shot_hand("spread"))

    bl._save(bl._row(imgs), os.path.join(OUT, "face_and_hand_macros.png"))

    # Check Face Lite weight isolation: zero jaw/eyelid weight on chest/neck/pelvis verts
    body = max(meshes, key=lambda o: len(o.data.vertices))
    neck_z = (rig.matrix_world @ rig.data.bones["neck"].head_local).z
    bleed_verts = 0
    face_gids = {body.vertex_groups[n].index for n in ("jaw", "eyelid_upper.L", "eyelid_lower.L", "eyelid_upper.R", "eyelid_lower.R")
                 if n in body.vertex_groups}
    for v in body.data.vertices:
        vz = (body.matrix_world @ v.co).z
        if vz < neck_z:
            if any(g.group in face_gids and g.weight > 0.01 for g in v.groups):
                bleed_verts += 1

    res = {
        "ok": jaw_moved_mm > 5.0 and additive_mm > 3.0 and spread_mm > 3.0 and bleed_verts == 0,
        "jaw_moved_mm": jaw_moved_mm,
        "additive_index_on_fist_mm": additive_mm,
        "spread_mm": spread_mm,
        "face_weight_bleed_below_neck": bleed_verts,
    }
    print("[bench] B face_hand", json.dumps(res), flush=True)
    return res


def suite_c_real_asset_modules_save_reload():
    """Suite C: Real hooded rogue + Hair Sim + Cloth Cape + Tentacle + Limb ->
    Depsgraph cycle check + dynamic swing + Rig Rename + Save/Reload + Bake-to-FK + Cleanup."""
    tmp = os.path.join(OUT, "tmp_c")
    os.makedirs(tmp, exist_ok=True)
    src = os.path.join(DATA, "artists", "kk_rogue_hooded", "model.glb")
    meshes, _, _ = measure.load_artist(src)
    rig, _ = pipeline.rig_character(bpy.context, meshes)
    h = float(rig["rf_height"])
    pts = bl._deformed_points(meshes)
    lo, hi = pts.min(0), pts.max(0)

    # Add smooth cape sheet mesh behind the rogue's shoulders
    spine3 = rig.matrix_world @ rig.data.bones["spine_03"].tail_local
    cape_root = Vector((0.0, hi[1] * 0.72 + 0.04 * h, spine3.z))
    bm = bmesh.new()
    rows_c, cols_c = 9, 9
    grid = []
    for ri in range(rows_c):
        t = ri / (rows_c - 1)
        row = []
        for ci in range(cols_c):
            u = (ci / (cols_c - 1) - 0.5) * (0.24 + 0.12 * t) * h
            row.append(bm.verts.new(cape_root + Vector((u, 0.06 * h * t, -0.58 * h * t))))
        grid.append(row)
    for ri in range(rows_c - 1):
        for ci in range(cols_c - 1):
            bm.faces.new((grid[ri][ci], grid[ri][ci + 1], grid[ri + 1][ci + 1], grid[ri + 1][ci]))
    me = bpy.data.meshes.new("rogue_cape")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    cape_ob = bpy.data.objects.new("rogue_cape", me)
    bpy.context.scene.collection.objects.link(cape_ob)
    cape_ob.parent = rig
    cape_ob.modifiers.new("Armature", "ARMATURE").object = rig
    meshes.append(cape_ob)

    # Add 4 composable modules: Cloth Cape, Hair Sim tassel, Spline-IK tail, 3-joint Limb
    head_top = rig.matrix_world @ rig.data.bones["head"].tail_local
    pipeline.add_part(bpy.context, rig, cape_root, name="cape", kind="cloth",
                      segments=4, grid_cols=3, spawn=True, mirror=False, parent="spine_03")
    pipeline.add_part(bpy.context, rig, head_top + Vector((0.0, 0.08 * h, -0.02 * h)), name="hood_tassel", kind="hair",
                      segments=4, spawn=True, mirror=False, parent="head")
    pipeline.add_part(bpy.context, rig, Vector((0.0, hi[1] * 0.8 + 0.10 * h, lo[2] + 0.48 * h)), name="belt_tail",
                      kind="tentacle", segments=6, spawn=True, mirror=False, parent="pelvis")
    pipeline.add_part(bpy.context, rig, Vector((0.22 * h, 0.04 * h, spine3.z)), name="mech_arm",
                      kind="limb", segments=3, spawn=True, mirror=True, parent="spine_03", end_effector="hand")

    # Verify Creature guard: re-rig humanoid works on humanoid, fails cleanly on creature (tested in D)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    drift_before = bl.rest_drift(rig)
    simple_ok, ndrv = _simple_drivers(rig)

    # Animate rogue walking forward so cloth cape & hair tassel swing
    pb = rig.pose.bones
    pb["c_root"].location = (0.0, 0.0, 0.0)
    pb["c_root"].keyframe_insert("location", frame=1)
    pb["c_root"].location = (0.0, -0.75 * h, 0.0)
    pb["c_root"].keyframe_insert("location", frame=20)
    pb["c_hand_ik.L"].location = (0.0, -0.15 * h, 0.25 * h)
    pb["c_hand_ik.L"].keyframe_insert("location", frame=1)
    pb["c_hand_ik.L"].keyframe_insert("location", frame=20)
    rig.update_tag()

    cape_tip_rest = (rig.matrix_world @ pb["cape_c02_04"].tail).copy()
    for f in range(1, 21):
        bpy.context.scene.frame_set(f)
    bpy.context.view_layer.update()
    cape_tip_now = (rig.matrix_world @ pb["cape_c02_04"].tail).copy()
    cape_swing_mm = _mm(cape_tip_now, cape_tip_rest + Vector((0.0, -0.75 * h, 0.0)))

    # Render posed hooded rogue with live cloth cape + modules!
    viz = bl._bone_viz(rig, posed=True)
    imgs = []
    for v in ("three", "side"):
        p = os.path.join(tmp, f"rogue_{v}.png")
        _render_char(rig, meshes, p, view=v, res=600)
        imgs.append(bl._load(p))
    bl._save(bl._row(imgs), os.path.join(OUT, "real_asset_modules.png"))
    bpy.data.objects.remove(viz, do_unlink=True)

    # Rename rig -> Save .blend -> Reload .blend!
    rig.name = "RogueHero_Renamed"
    blend_path = os.path.join(OUT, "rogue_renamed.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.wm.open_mainfile(filepath=blend_path, load_ui=False)

    rig2 = bpy.data.objects.get("RogueHero_Renamed")
    plan2 = parts.load(rig2) if rig2 else []
    proxies2 = mod_base.find_sim_proxies(rig2) if rig2 else []
    # Bake cape sim to FK after rename + reload
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 20
    baked_n = pipeline.bake_part_sim(bpy.context, rig2, "cape", 1, 20)
    # Clear animation and check rest drift after reload
    rig2.animation_data.action = None
    bl._clear_pose(rig2)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    drift_after = bl.rest_drift(rig2)
    # Remove rig and check zero leaked RF_* aux objects!
    pipeline._remove_rig(rig2, [])
    leaked_aux = [o.name for o in bpy.data.objects if o.name.startswith(("RF_SIM_", "RF_COLLIDER_", "RF_SPLINE_"))]

    res = {
        "ok": (
            _max_drift(drift_before) < 0.1
            and _max_drift(drift_after) < 0.1
            and simple_ok
            and cape_swing_mm > 20.0
            and len(plan2) == 5  # cape, hood_tassel, belt_tail, mech_arm.L, mech_arm.R
            and len(proxies2) >= 2
            and baked_n == 1
            and len(leaked_aux) == 0
        ),
        "drift_before_mm": drift_before,
        "drift_after_reload_mm": drift_after,
        "simple_drivers": simple_ok,
        "drivers": ndrv,
        "cape_swing_mm": cape_swing_mm,
        "modules_after_reload": len(plan2),
        "proxies_after_rename_reload": len(proxies2),
        "baked_after_rename": baked_n,
        "leaked_aux_after_remove": leaked_aux,
    }
    print("[bench] C save_reload", json.dumps(res), flush=True)
    return res


def _quadruped_mesh():
    """A custom non-default quadruped mesh (wider stance, lifted belly, arched neck, long tail)
    to prove one-click mesh-auto-fit of the Quadruped preset + Generic 3-engine export."""
    bm = bmesh.new()
    # Torso centered around z=0.95, y in [-0.55, 0.55]
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0,
                               matrix=Matrix.Translation((0.0, 0.0, 0.95)) @ Matrix.Diagonal((0.30, 0.62, 0.24, 1.0)))

    def tube(pts, r0, r1, rings=10):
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

    # Wide front & hind legs (non-default x=0.34, y=-0.46 / +0.48, feet on z=0.0)
    for s in (1, -1):
        tube([(s * 0.24, -0.44, 0.92), (s * 0.34, -0.40, 0.52), (s * 0.34, -0.46, 0.22), (s * 0.34, -0.50, 0.0)], 0.085, 0.05)
        tube([(s * 0.24, 0.44, 0.94), (s * 0.34, 0.38, 0.56), (s * 0.34, 0.52, 0.26), (s * 0.34, 0.44, 0.0)], 0.095, 0.05)
    # Neck + Head
    tube([(0.0, -0.52, 1.02), (0.0, -0.72, 1.24), (0.0, -0.88, 1.38)], 0.13, 0.11)
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0,
                               matrix=Matrix.Translation((0.0, -0.96, 1.38)) @ Matrix.Diagonal((0.14, 0.20, 0.13, 1.0)))
    # Tail
    tube([(0.0, 0.58, 0.98), (0.0, 0.85, 1.04), (0.0, 1.12, 0.96), (0.0, 1.32, 0.82)], 0.065, 0.022)

    me = bpy.data.meshes.new("quadruped_beast")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("quadruped_beast", me)
    bpy.context.scene.collection.objects.link(ob)
    return [ob]


def suite_d_quadruped_autofit_and_export():
    """Suite D: One-click mesh-auto-fit Quadruped preset + Re-rig Humanoid guard + Generic 3-engine export."""
    tmp = os.path.join(OUT, "tmp_d")
    os.makedirs(tmp, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes = _quadruped_mesh()
    rig, _ = pipeline.new_custom_rig(bpy.context, meshes, preset="quadruped")
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    # Verify Re-rig Humanoid guard raises cleanly on creature rig
    guard_ok = False
    try:
        pipeline.rig_character(bpy.context, meshes)
    except RuntimeError as e:
        guard_ok = "creature" in str(e).lower()

    drift = bl.rest_drift(rig)
    wstats = bl.weight_stats(meshes)
    simple_ok, ndrv = _simple_drivers(rig)

    # Check front & hind foot placement accuracy against actual mesh paw centers!
    if "front_leg_foot.L" not in rig.data.bones:
        raise RuntimeError(f"Missing front_leg_foot.L; guard_ok={guard_ok}; rf_parts={rig.get('rf_parts')}; bones={[b.name for b in rig.data.bones if b.use_deform]}")
    front_foot_x = abs(rig.data.bones["front_leg_foot.L"].head_local.x)
    hind_foot_x = abs(rig.data.bones["hind_leg_foot.L"].head_local.x)
    front_foot_err_mm = round(abs(front_foot_x - 0.34) * 1000.0, 1)
    hind_foot_err_mm = round(abs(hind_foot_x - 0.34) * 1000.0, 1)

    # Render joints (auto-fitted!) and posed stride side-by-side
    viz = bl._bone_viz(rig, posed=False)
    p_rest = os.path.join(tmp, "quad_joints.png")
    _render_char(rig, meshes, p_rest, view="three", res=620)
    bpy.data.objects.remove(viz, do_unlink=True)

    # Animate stride + tail curl + foot roll
    pb = rig.pose.bones
    pb["c_front_leg_ik.L"].location = (0.0, -0.18, 0.14)
    pb["c_front_leg_ik.L"].keyframe_insert("location", frame=1)
    pb["c_front_leg_ik.L"].location = (0.0, 0.12, 0.0)
    pb["c_front_leg_ik.L"].keyframe_insert("location", frame=20)
    pb["c_hind_leg_ik.R"]["roll"] = 0.4
    pb["c_hind_leg_ik.R"].keyframe_insert('["roll"]', frame=1)
    pb["c_hind_leg_ik.R"]["roll"] = 0.0
    pb["c_hind_leg_ik.R"].keyframe_insert('["roll"]', frame=20)
    tctl = parts.primary_control(rig, "tail")
    pb[tctl]["curl"] = 0.9
    pb[tctl].keyframe_insert('["curl"]', frame=1)
    pb[tctl]["curl"] = -0.5
    pb[tctl].keyframe_insert('["curl"]', frame=20)
    rig.update_tag()
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    p_pose = os.path.join(tmp, "quad_posed.png")
    _render_char(rig, meshes, p_pose, view="three", res=620)
    bl._save(bl._row([bl._load(p_rest), bl._load(p_pose)]), os.path.join(OUT, "quadruped_autofit.png"))

    # Export Generic across Unity, Unreal, Godot & re-import checking frame-by-frame pose error
    want = {}
    for f in (1, 10, 20):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        want[f] = {export.generic_bone_name(b.name): np.array(rig.matrix_world @ rig.pose.bones[b.name].head)
                   for b in rig.data.bones if b.use_deform}
    bpy.context.scene.frame_set(1)
    exports = {}
    for eng in ("UNITY", "UNREAL", "GODOT"):
        ext = ".glb" if eng == "GODOT" else ".fbx"
        ep = os.path.join(OUT, f"quadruped_{eng.lower()}{ext}")
        lines = export.export(bpy.context, rig, eng, ep, animations=True, profile="AUTO")
        chk = bl._reimport(ep, want)
        exports[eng] = {
            "ok": chk.get("pose_error_mm", 99) < 0.1 and not chk.get("missing_bones"),
            "pose_error_mm": chk.get("pose_error_mm"),
            "missing_bones": chk.get("missing_bones"),
            "bones": chk.get("bones"),
            "no_humanoid_tip": not any("Humanoid" in ln or "SkeletonProfileHumanoid" in ln for ln in lines),
        }

    res = {
        "ok": (
            guard_ok
            and wstats["unweighted"] == 0
            and wstats["max_influences"] <= 4
            and _max_drift(drift) < 0.1
            and simple_ok
            and front_foot_err_mm < 50.0
            and hind_foot_err_mm < 50.0
            and all(v["ok"] and v["no_humanoid_tip"] for v in exports.values())
        ),
        "creature_rerig_guard": guard_ok,
        "bones": sum(1 for b in rig.data.bones if b.use_deform),
        "drift_mm": drift,
        "weights": wstats,
        "simple_drivers": simple_ok,
        "front_foot_err_mm": front_foot_err_mm,
        "hind_foot_err_mm": hind_foot_err_mm,
        "exports": exports,
    }
    print("[bench] D quadruped", json.dumps(res), flush=True)
    return res


def main():
    only = set(a.get("suites") or ("a", "b", "c", "d"))
    report = {}
    if "a" in only:
        report["suite_a_real_humanoids"] = suite_a_real_humanoids()
    if "b" in only:
        report["suite_b_face_and_hand_macros"] = suite_b_face_and_hand_macros()
    if "c" in only:
        report["suite_c_real_asset_modules_save_reload"] = suite_c_real_asset_modules_save_reload()
    if "d" in only:
        report["suite_d_quadruped_autofit_and_export"] = suite_d_quadruped_autofit_and_export()
    json.dump(report, open(os.path.join(OUT, "report_headless.json"), "w"), indent=2)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
'''


# --- Inner Blender runner (Suite E: Real UI dense-creature picker) ------------------------------

PICKER_CREATURE_RUNNER = r'''
import json, os, sys, time, traceback
import bpy

ZIP, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
state = {"step": 0, "t0": time.time(), "ok": True, "pos": None, "info": {}}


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


def move_and_click(pos):
    win, _, _ = view3d()
    win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=pos[0], y=pos[1])
    win.event_simulate(type="LEFTMOUSE", value="PRESS", x=pos[0], y=pos[1])
    win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=pos[0], y=pos[1])


STEPS = []


def step_fn(f):
    STEPS.append(f)
    return f


@step_fn
def setup(ctx):
    import bmesh, math
    from mathutils import Matrix, Vector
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
    # Build a clean spider mesh so the picker shows the spider silhouette and meshes deform cleanly
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0,
                               matrix=Matrix.Translation((0.0, 0.0, 0.42)) @ Matrix.Diagonal((0.20, 0.24, 0.14, 1.0)))
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0,
                               matrix=Matrix.Translation((0.0, 0.46, 0.48)) @ Matrix.Diagonal((0.28, 0.34, 0.22, 1.0)))
    me = bpy.data.meshes.new("spider_body")
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new("spider_body", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    space = ctx["area"].spaces.active
    space.show_region_ui = True
    space.shading.type = "SOLID"
    with bpy.context.temp_override(**ctx):
        bpy.ops.rigifier.new_custom_rig(preset="arachnid")
        bpy.ops.view3d.view_axis(type="FRONT")
        bpy.ops.view3d.view_all()


@step_fn
def enter_pose(ctx):
    # Dismiss any startup splash / focus the 3D window before hovering & clicking picker dots
    win, _, region = view3d()
    win.event_simulate(type="LEFTMOUSE", value="PRESS", x=region.x + 20, y=region.y + 20)
    win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=region.x + 20, y=region.y + 20)
    with bpy.context.temp_override(**ctx):
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.select_all(action="DESELECT")


@step_fn
def inspect_and_click(ctx):
    r = rig()
    v = view()
    dots = [p for p in v.parts[1:] if p.dot is not None]
    total_ctls = len(addon("picker").controls_of(r))
    state["info"]["total_controls"] = total_ctls
    state["info"]["visible_dots"] = len(dots)
    # Verify dense-creature filtering keeps visible dots crisp & uncluttered!
    state["ok"] &= (total_ctls > 40 and len(dots) < total_ctls and len(dots) >= 8)
    target = next((p for p in dots if any("leg1_ik.L" in n for n in p.dot[0].names)), dots[0])
    _, _, region = view3d()
    _, dx, dy = target.dot
    state["info"]["clicked_dot"] = target.dot[0].names
    state["pos"] = (region.x + int(dx), region.y + int(dy))
    win, _, _ = view3d()
    win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=state["pos"][0], y=state["pos"][1])


@step_fn
def do_click(ctx):
    win, _, _ = view3d()
    x, y = state["pos"]
    win.event_simulate(type="LEFTMOUSE", value="PRESS", x=x, y=y)
    win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=x, y=y)


@step_fn
def verify_and_shot(ctx):
    sel = set(addon("picker").selected_controls(rig()))
    state["info"]["selected_after_click"] = sorted(sel)
    state["ok"] &= bool(sel & set(state["info"]["clicked_dot"]))
    state["info"]["ok"] = state["ok"]
    shot("picker_arachnid.png")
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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="a,b,c,d,e", help="Comma-separated suites to run (a,b,c,d,e)")
    args = ap.parse_args()
    want_suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}

    os.makedirs(OUT, exist_ok=True)
    # 1. Build extension zip so Suite E installs latest code cleanly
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

    # 2. Run headless suites A-D with --debug-depsgraph-build to catch ANY dependency cycle!
    cycles = []
    if want_suites & {"a", "b", "c", "d"}:
        s_head = os.path.join(OUT, "_run_headless.py")
        open(s_head, "w", encoding="utf-8").write(HEADLESS_RUNNER)
        p1 = subprocess.run(
            [BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--debug-depsgraph-build",
             "--python", s_head, "--", json.dumps({"repo": REPO, "data": DATA, "out": OUT, "suites": sorted(want_suites & {"a", "b", "c", "d"})})],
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

    # 3. Run Suite E (Real UI dense-creature Arachnid picker)
    if "e" in want_suites:
        s_ui = os.path.join(OUT, "_run_picker_arachnid.py")
        open(s_ui, "w", encoding="utf-8").write(PICKER_CREATURE_RUNNER)
        prof = os.path.join(OUT, "profile_e")
        shutil.rmtree(prof, ignore_errors=True)
        env = dict(os.environ, BLENDER_USER_RESOURCES=prof)
        p2 = subprocess.run(
            [BLENDER, "--factory-startup", "--disable-autoexec", "--enable-event-simulate",
             "--python", s_ui, "--", zips[-1], OUT],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        os.remove(s_ui)
        shutil.rmtree(prof, ignore_errors=True)
        for ln in (p2.stdout + "\n" + p2.stderr).splitlines():
            if ln.startswith("[bench]") or "Traceback" in ln or "Error" in ln:
                print(ln)

    # 4. Aggregate final product_bench.json
    p_head = os.path.join(OUT, "report_headless.json")
    rep = json.load(open(p_head, encoding="utf-8")) if os.path.exists(p_head) else {}
    rep["depsgraph_cycles"] = len(cycles)
    rep["depsgraph_cycle_lines"] = cycles[:10]
    p_e = os.path.join(OUT, "report_picker_arachnid.json")
    if "e" in want_suites and os.path.exists(p_e):
        rep["suite_e_picker_arachnid"] = json.load(open(p_e, encoding="utf-8"))

    # Overall pass summary
    a_ok = all(v.get("ok", False) for v in rep.get("suite_a_real_humanoids", {}).values() if "skipped" not in v) if "a" in want_suites else True
    b_ok = rep.get("suite_b_face_and_hand_macros", {}).get("ok", False) if "b" in want_suites else True
    c_ok = (rep.get("suite_c_real_asset_modules_save_reload", {}).get("ok", False) and len(cycles) == 0) if "c" in want_suites else True
    d_ok = rep.get("suite_d_quadruped_autofit_and_export", {}).get("ok", False) if "d" in want_suites else True
    e_ok = rep.get("suite_e_picker_arachnid", {}).get("ok", False) if "e" in want_suites else True
    rep["all_ok"] = bool(a_ok and b_ok and c_ok and d_ok and e_ok)
    json.dump(rep, open(os.path.join(OUT, "product_bench.json"), "w"), indent=2)
    print("\n=== PRODUCT BENCH SUMMARY ===")
    print(json.dumps({
        "all_ok": rep["all_ok"],
        "depsgraph_cycles": len(cycles),
        "A_real_humanoids": a_ok,
        "B_face_and_hand_macros": b_ok,
        "C_real_asset_modules_save_reload": c_ok,
        "D_quadruped_autofit_and_export": d_ok,
        "E_picker_arachnid": e_ok,
    }, indent=2))
    sys.exit(0 if rep["all_ok"] else 1)


if __name__ == "__main__":
    main()
