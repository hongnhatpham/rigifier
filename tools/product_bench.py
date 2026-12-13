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
        meshes, _, _ = measure.load_artist(src, keep_props=spec.get("props"))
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
        {"name": "kk_rogue_hooded", "source": os.path.join(DATA, "artists", "kk_rogue_hooded", "model.glb"), "artist": True, "props": ["1H_Crossbow", "Rogue_Cape"]},
        {"name": "q_knight_male", "source": os.path.join(DATA, "artists", "q_knight_male", "model.glb"), "artist": True},
        {"name": "oga_bartender", "source": os.path.join(DATA, "new", "oga_bartender.blend"), "artist": True},
    ]
    tmp = os.path.join(OUT, "tmp_a")
    os.makedirs(tmp, exist_ok=True)
    results = {}
    imgs = []
    multipose_rows = []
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

        # Real mesh-based macro measurements across EVERY character that has hands or eyelids
        body_m = max(meshes, key=lambda o: len(o.data.vertices))

        def _body_pts_a():
            dg = bpy.context.evaluated_depsgraph_get()
            ev = body_m.evaluated_get(dg)
            me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            mw = np.array(ev.matrix_world)
            pts = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
            ev.to_mesh_clear()
            return pts

        pts_a_rest = _body_pts_a()
        has_jaw = "c_jaw" in pb
        has_blink = "c_head" in pb and "blink" in pb["c_head"]
        has_hand_macro = "c_hand_pose.L" in pb and "fist" in pb["c_hand_pose.L"]

        fist_idx_deg = None
        fist_thumb_deg = None
        fist_mesh_closure_pct = None
        macro_ok = None
        if has_hand_macro:
            palm_r = np.array(rig.matrix_world @ rig.data.bones["hand.L"].tail_local)
            tip_r = np.array(rig.matrix_world @ rig.data.bones["index_03.L"].tail_local)
            idx_v = int(np.argmin(np.linalg.norm(pts_a_rest - tip_r, axis=1)))
            palm_v = int(np.argmin(np.linalg.norm(pts_a_rest - palm_r, axis=1)))
            d_rest = max(float(np.linalg.norm(pts_a_rest[idx_v] - pts_a_rest[palm_v])), 1e-6)
            pb["c_hand_pose.L"]["fist"] = 1.0
            rig.update_tag()
            bpy.context.view_layer.update()
            fist_idx_deg = round(sum(_bone_turn_deg(rig, f"index_0{i}.L") for i in (1, 2, 3) if f"index_0{i}.L" in pb), 1)
            fist_thumb_deg = round(sum(_bone_turn_deg(rig, f"thumb_0{i}.L") for i in (1, 2, 3) if f"thumb_0{i}.L" in pb), 1)
            pts_a_fist = _body_pts_a()
            d_fist = float(np.linalg.norm(pts_a_fist[idx_v] - pts_a_fist[palm_v]))
            fist_mesh_closure_pct = round((1.0 - d_fist / d_rest) * 100.0, 1)
            pb["c_hand_pose.L"]["fist"] = 0.0
            rig.update_tag()
            bpy.context.view_layer.update()
            macro_ok = (fist_mesh_closure_pct >= 30.0) and (fist_idx_deg >= 200.0) and (fist_thumb_deg >= 50.0)

        blink_deg = None
        blink_mesh_gap_close_pct = None
        blink_ok = None
        if has_blink:
            eye_m, up_vs, lo_vs = None, [], []
            for om in meshes:
                up_vg = om.vertex_groups.get("eyelid_upper.L")
                lo_vg = om.vertex_groups.get("eyelid_lower.L")
                uv = [v.index for v in om.data.vertices if up_vg and any(g.group == up_vg.index and g.weight > 0.25 for g in v.groups)]
                lv = [v.index for v in om.data.vertices if lo_vg and any(g.group == lo_vg.index and g.weight > 0.25 for g in v.groups)]
                if uv and lv:
                    eye_m, up_vs, lo_vs = om, uv, lv
                    break
                if uv and eye_m is None:
                    eye_m, up_vs, lo_vs = om, uv, lv
            def _pts_of_m(om):
                dg = bpy.context.evaluated_depsgraph_get()
                ev = om.evaluated_get(dg)
                me = ev.to_mesh()
                co = np.empty(len(me.vertices) * 3)
                me.vertices.foreach_get("co", co)
                mw = np.array(ev.matrix_world)
                pts = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
                ev.to_mesh_clear()
                return pts
            pts_eye_rest = _pts_of_m(eye_m) if eye_m is not None else None
            pb["c_head"]["blink"] = 1.0
            rig.update_tag()
            bpy.context.view_layer.update()
            blink_deg = _bone_turn_deg(rig, "eyelid_upper.L")
            if eye_m is not None and up_vs and lo_vs:
                pts_a_blk = _pts_of_m(eye_m)
                gap_rest = max(float(pts_eye_rest[up_vs, 2].mean() - pts_eye_rest[lo_vs, 2].mean()), 1e-6)
                gap_blk = float(pts_a_blk[up_vs, 2].mean() - pts_a_blk[lo_vs, 2].mean())
                blink_mesh_gap_close_pct = round((1.0 - max(gap_blk, 0.0) / gap_rest) * 100.0, 1)
            elif eye_m is not None and up_vs and "eye.L" in rig.data.bones:
                # Single-upper-lid low-poly stylized heads (e.g. KayKit hooded rogue): measure upper
                # lid closure toward the lower hemisphere of the eyeball.
                pts_a_blk = _pts_of_m(eye_m)
                eb = rig.data.bones["eye.L"]
                ec = np.array(rig.matrix_world @ eb.head_local)
                eye_r = float(np.linalg.norm(np.array(rig.matrix_world @ eb.tail_local) - ec)) / 1.2
                lo_z = ec[2] - 0.35 * eye_r
                gap_rest = max(float(pts_eye_rest[up_vs, 2].mean() - lo_z), 1e-6)
                gap_blk = float(pts_a_blk[up_vs, 2].mean() - lo_z)
                blink_mesh_gap_close_pct = round((1.0 - max(gap_blk, 0.0) / gap_rest) * 100.0, 1)
            pb["c_head"]["blink"] = 0.0
            rig.update_tag()
            bpy.context.view_layer.update()
            blink_ok = (blink_deg >= 18.0 and blink_mesh_gap_close_pct >= 15.0) if blink_mesh_gap_close_pct is not None else None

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
        imgs.append(bl._label(bl._load(shot_p), name.replace("_", " ")))
        if name == "oga_bartender":
            bl._save(bl._row([bl._label(bl._load(os.path.join(tmp, "bartender_rest.png")), "BARTENDER REST"),
                              bl._label(bl._load(shot_p), "BARTENDER POSED")]),
                     os.path.join(OUT, "bartender_rest_vs_posed.png"))

        # Multi-pose visual proof (Arms-Up, Squat, Twist) + real evals/rig pose judge (tears, gaps, lag, stretch, smear)
        pose_stretch = None
        pose_eval_ok = True
        pose_eval_failures = {}
        if name in ("male_stylized", "male_realistic", "goblin", "kk_rogue_hooded", "q_knight_male", "oga_bartender"):
            import make_cases as _mc
            import run as _eval_run
            mp_imgs = []
            short_nm = {"male_stylized": "STYLIZED", "male_realistic": "REALISTIC", "goblin": "GOBLIN",
                        "kk_rogue_hooded": "ROGUE", "q_knight_male": "KNIGHT", "oga_bartender": "BARTENDER"}[name]
            # Reset dynamic action pose + hand macros back to true rest BEFORE measuring deformation!
            if has_hand_macro:
                pb["c_hand_pose.L"]["fist"] = 0.0
                pb["c_hand_pose.L"]["spread"] = 0.0
            measure.apply_pose(rig, "rest")
            rig.update_tag()
            bpy.context.view_layer.update()
            # Disable preserve_volume during eval measurement (game engines use linear skinning)
            prev_pv = []
            for om in meshes:
                for md in om.modifiers:
                    if md.type == "ARMATURE":
                        prev_pv.append((md, md.use_deform_preserve_volume))
                        md.use_deform_preserve_volume = False
            eval_poses = ("arms_up", "reach", "squat", "twist")
            deform_res = measure.deform(rig, meshes, h, poses=eval_poses)
            fake_m = {"height": h, "stretch": deform_res}
            worst_pm, worst_st, total_tears, total_big_tears = 0.0, 1.0, 0, 0
            for ptag in eval_poses:
                st_p = deform_res.get(ptag, {})
                worst_pm = max(worst_pm, float(st_p.get("stretched_permille", 0.0)))
                worst_st = max(worst_st, float(st_p.get("worst", 1.0)))
                total_tears += int(st_p.get("tears", 0))
                total_big_tears += int(st_p.get("big_tears", 0))
                p_ok, p_det = _eval_run.judge({"check": "pose", "pose": ptag, **_mc.POSE_LINES}, fake_m)
                if not p_ok:
                    pose_eval_ok = False
                    pose_eval_failures[ptag] = p_det
            for md, pv in prev_pv:
                md.use_deform_preserve_volume = pv
            for ptag in ("arms_up", "squat", "twist"):
                measure.apply_pose(rig, ptag)
                mp_p = os.path.join(tmp, f"{name}_{ptag}.png")
                _render_char(rig, meshes, mp_p, view="three", res=420)
                mp_imgs.append(bl._label(bl._load(mp_p), f"{short_nm} {ptag.replace('_', ' ')}"))
            pose_stretch = {
                "max_stretched_permille": round(worst_pm, 2),
                "worst_stretch": round(worst_st, 2),
                "total_tears": total_tears,
                "total_big_tears": total_big_tears,
                "eval_pose_ok": pose_eval_ok,
                "eval_pose_failures": pose_eval_failures,
            }
            if mp_imgs:
                multipose_rows.append(bl._row(mp_imgs))
            # Open-shell gown clearance check: verify front skirt helpers actively lift with the
            # thighs in sit/twist AND the actual deformed front-skirt mesh covers the lifted knee
            # (since measure.Pierce excludes open shells).
            skirt_clear_ok = None
            if "skirt_front_01" in pb and "thigh.L" in pb:
                skirt_clear_ok = True
                skirt_metrics = {}
                sf1_vg = body_m.vertex_groups.get("skirt_front_01")
                sf2_vg = body_m.vertex_groups.get("skirt_front_02")
                sf_vs = [
                    v.index for v in body_m.data.vertices
                    if any((sf1_vg and g.group == sf1_vg.index and g.weight > 0.25)
                           or (sf2_vg and g.group == sf2_vg.index and g.weight > 0.25) for g in v.groups)
                ]
                for ptag in ("sit", "twist"):
                    measure.apply_pose(rig, ptag)
                    bpy.context.view_layer.update()
                    sf1_deg = _bone_turn_deg(rig, "skirt_front_01")
                    knee_p = np.array(rig.matrix_world @ pb["thigh.L"].tail)
                    sf1_tail = np.array(rig.matrix_world @ pb["skirt_front_01"].tail)
                    pts_sk = _body_pts_a()
                    mesh_front_clear = True
                    clear_pct_h = None
                    if sf_vs:
                        sk_y_min = float(pts_sk[sf_vs, 1].min())
                        knee_y = float(knee_p[1])
                        mesh_front_clear = bool(sk_y_min <= knee_y + 0.015 * h)
                        clear_pct_h = round((knee_y - sk_y_min) / max(h, 1e-4) * 100.0, 2)
                    skirt_metrics[ptag] = {
                        "sf1_deg": float(sf1_deg),
                        "mesh_front_clear": mesh_front_clear,
                        "front_margin_pct_h": clear_pct_h,
                    }
                    if sf1_deg < 45.0 or sf1_tail[1] > knee_p[1] + 0.01 * h or not mesh_front_clear:
                        skirt_clear_ok = False
                pose_stretch["skirt_clear_ok"] = skirt_clear_ok
                pose_stretch["skirt_clearance"] = skirt_metrics
            measure.apply_pose(rig, "rest")
            rig.update_tag()
            bpy.context.view_layer.update()

        max_snap_mm = round(max([anim.get("space_jump", 0.0)] + list(anim.get("snap", {}).values())), 3)
        # Relative-to-height precision bar: <= 0.055 permille of height (< 0.1 mm on a 1.8 m human)
        drift_rel_pm = round(drift_mm / (h * 1000.0) * 1000.0, 4)  # permille of height
        snap_rel_pm = round(max_snap_mm / (h * 1000.0) * 1000.0, 4)
        stretch_ok = (pose_stretch is None or (pose_stretch["eval_pose_ok"]
                                               and pose_stretch["max_stretched_permille"] <= 2.5
                                               and pose_stretch.get("skirt_clear_ok") is not False))
        ok = (
            wstats["unweighted"] == 0
            and wstats["max_influences"] <= 4
            and drift_rel_pm <= 0.055
            and snap_rel_pm <= 0.055
            and simple_ok
            and anim.get("simple_drivers", True)
            and (macro_ok is not False)
            and (blink_ok is not False)
            and stretch_ok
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
            "pose_stretch": pose_stretch,
            "simple_drivers": simple_ok,
            "drivers": ndrv,
            "has_jaw": has_jaw,
            "has_blink": has_blink,
            "blink_deg": blink_deg,
            "blink_mesh_gap_close_pct": blink_mesh_gap_close_pct,
            "blink_ok": blink_ok,
            "has_hand_macro": has_hand_macro,
            "fist_index_deg": fist_idx_deg,
            "fist_thumb_deg": fist_thumb_deg,
            "fist_mesh_closure_pct": fist_mesh_closure_pct,
            "macro_ok": macro_ok,
        }
        print("[bench] A", name, json.dumps(results[name]), flush=True)

    if imgs:
        top = bl._row(imgs[:3])
        sheet = _stack_rows(top, bl._row(imgs[3:])) if len(imgs) > 3 else top
        bl._save(sheet, os.path.join(OUT, "real_assets_sheet.png"))
    if multipose_rows:
        mp = multipose_rows[0]
        for row_im in multipose_rows[1:]:
            mp = _stack_rows(mp, row_im)
        bl._save(mp, os.path.join(OUT, "multi_pose_real_assets.png"))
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

    def shot_hand(tag, view="front"):
        # Orient left hand palm-forward slightly so thumb wrap and splayed fingers are clearly visible
        bl._camera(view, ha_lo, ha_hi, 480)
        p = os.path.join(tmp, f"hand_{tag}.png")
        bl._render(p)
        return bl._load(p)

    # Helper to measure evaluated mesh points on the main body mesh
    body = max(meshes, key=lambda o: len(o.data.vertices))
    def _body_pts():
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        mw = np.array(ev.matrix_world)
        pts = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        ev.to_mesh_clear()
        return pts

    pts_rest = _body_pts()
    # Identify mesh vertices on index tip, pinky tip, and palm center at rest
    idx_tip_r = np.array(rig.matrix_world @ rig.data.bones["index_03.L"].tail_local)
    pnk_tip_r = np.array(rig.matrix_world @ rig.data.bones["pinky_03.L"].tail_local)
    palm_r = np.array(rig.matrix_world @ rig.data.bones["hand.L"].tail_local)
    idx_vid = int(np.argmin(np.linalg.norm(pts_rest - idx_tip_r, axis=1)))
    pnk_vid = int(np.argmin(np.linalg.norm(pts_rest - pnk_tip_r, axis=1)))
    palm_vid = int(np.argmin(np.linalg.norm(pts_rest - palm_r, axis=1)))
    rest_tip_palm = float(np.linalg.norm(pts_rest[idx_vid] - pts_rest[palm_vid]))
    rest_idx_pnk = float(np.linalg.norm(pts_rest[idx_vid] - pts_rest[pnk_vid]))

    # Cheek/jaw edges at rest for mesh edge-stretch check under 26 deg jaw open
    jaw_h = np.array(rig.matrix_world @ rig.data.bones["jaw"].head_local)
    jaw_t = np.array(rig.matrix_world @ rig.data.bones["jaw"].tail_local)
    jaw_l = max(float(np.linalg.norm(jaw_t - jaw_h)), 1e-4)
    cheek_edges = []
    for ed in body.data.edges:
        v0, v1 = ed.vertices[0], ed.vertices[1]
        p0, p1 = pts_rest[v0], pts_rest[v1]
        mid = 0.5 * (p0 + p1)
        if (abs(mid[0] - jaw_h[0]) > 0.20 * jaw_l and abs(mid[0] - jaw_h[0]) < 1.1 * jaw_l
                and mid[2] > jaw_t[2] - 0.3 * jaw_l and mid[2] < jaw_h[2] + 0.5 * jaw_l
                and mid[1] < jaw_h[1] + 0.2 * jaw_l):
            ln = float(np.linalg.norm(p1 - p0))
            if ln > 1e-5:
                cheek_edges.append((v0, v1, ln))

    imgs = []
    imgs.append(bl._label(shot_face("rest"), "REST"))

    # Blink 1.0 + real eyelid mesh gap closing % + individual Wink L check
    up_vg = body.vertex_groups.get("eyelid_upper.L")
    lo_vg = body.vertex_groups.get("eyelid_lower.L")
    up_vs = [v.index for v in body.data.vertices if up_vg and any(g.group == up_vg.index and g.weight > 0.25 for g in v.groups)]
    lo_vs = [v.index for v in body.data.vertices if lo_vg and any(g.group == lo_vg.index and g.weight > 0.25 for g in v.groups)]
    pb["c_head"]["blink"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    blink_deg = _bone_turn_deg(rig, "eyelid_upper.L")
    pts_blink = _body_pts()
    gap_rest = max(float(pts_rest[up_vs, 2].mean() - pts_rest[lo_vs, 2].mean()), 1e-6) if (up_vs and lo_vs) else 1.0
    gap_blink = float(pts_blink[up_vs, 2].mean() - pts_blink[lo_vs, 2].mean()) if (up_vs and lo_vs) else 0.0
    blink_mesh_gap_close_pct = round((1.0 - max(gap_blink, 0.0) / gap_rest) * 100.0, 1)
    imgs.append(bl._label(shot_face("blink"), "BLINK"))
    pb["c_head"]["blink"] = 0.0
    pb["c_head"]["blink_L"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    wink_l_deg = _bone_turn_deg(rig, "eyelid_upper.L")
    wink_r_deg = _bone_turn_deg(rig, "eyelid_upper.R")
    pb["c_head"]["blink_L"] = 0.0

    # Jaw open 26 deg (front + 3/4 + measure cheek mesh edge stretch!)
    pb["c_jaw"].rotation_mode = "XYZ"
    pb["c_jaw"].rotation_euler = (math.radians(26.0), 0.0, 0.0)
    rig.update_tag()
    bpy.context.view_layer.update()
    jaw_deg = _bone_turn_deg(rig, "jaw")
    pts_jaw = _body_pts()
    jaw_cheek_max_stretch = round(max(
        (float(np.linalg.norm(pts_jaw[v1] - pts_jaw[v0])) / ln for v0, v1, ln in cheek_edges),
        default=1.0,
    ), 3)
    imgs.append(bl._label(shot_face("jaw_front", "front"), "JAW FRONT"))
    imgs.append(bl._label(shot_face("jaw_three", "three"), "JAW 3/4"))
    pb["c_jaw"].rotation_euler = (0.0, 0.0, 0.0)

    # Hand Fist 1.0 (measure real multi-finger fingertip closure, strict palm non-clipping, and clamped over-drive!)
    pb["c_hand_pose.L"]["fist"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    fist_index_deg = round(sum(_bone_turn_deg(rig, f"index_0{i}.L") for i in (1, 2, 3)), 1)
    fist_thumb_deg = round(sum(_bone_turn_deg(rig, f"thumb_0{i}.L") for i in (1, 2, 3)), 1)
    pts_fist = _body_pts()
    fist_tip_palm = float(np.linalg.norm(pts_fist[idx_vid] - pts_fist[palm_vid]))
    fist_closure_pct = round((1.0 - fist_tip_palm / max(rest_tip_palm, 1e-6)) * 100.0, 1)
    # Strict multi-finger palm non-clipping: verify ALL 4 fingertips stay on palm side (<= 5 mm past palm center plane)
    hand_b = rig.data.bones["hand.L"]
    palm_back_dir = np.array((rig.matrix_world.to_3x3() @ hand_b.matrix_local.to_3x3().col[2]).normalized())
    worst_tip_back_mm = -999.0
    for fn in ("index", "middle", "ring", "pinky"):
        if f"{fn}_03.L" in rig.data.bones:
            tr = np.array(rig.matrix_world @ rig.data.bones[f"{fn}_03.L"].tail_local)
            tv = int(np.argmin(np.linalg.norm(pts_rest - tr, axis=1)))
            signed_mm = float((pts_fist[tv] - pts_fist[palm_vid]) @ palm_back_dir) * 1000.0
            worst_tip_back_mm = max(worst_tip_back_mm, signed_mm)
    worst_tip_back_mm = round(worst_tip_back_mm, 2)
    fist_no_palm_clip = (worst_tip_back_mm <= 5.0)
    imgs.append(bl._label(shot_hand("fist", "front"), "FIST"))
    # Stacked over-drive clamp check: fist=1.0 + index_curl=0.5 must clamp cleanly (no 363 deg over-curl!)
    pb["c_hand_pose.L"]["index_curl"] = 0.5
    rig.update_tag()
    bpy.context.view_layer.update()
    fist_clamped_deg = round(sum(_bone_turn_deg(rig, f"index_0{i}.L") for i in (1, 2, 3)), 1)
    pb["c_hand_pose.L"]["index_curl"] = 0.0
    # Additive bend on top of fist
    q_fist = _local_quat(rig, "index_01.L").copy()
    pb["c_index_01.L"].rotation_mode = "XYZ"
    pb["c_index_01.L"].rotation_euler = (math.radians(25.0), 0.0, 0.0)
    bpy.context.view_layer.update()
    additive_deg = _bone_turn_deg(rig, "index_01.L", q_fist)
    pb["c_index_01.L"].rotation_euler = (0.0, 0.0, 0.0)
    # Negative fist=-0.5 must NOT hyperextend middle/distal finger joints backwards!
    pb["c_hand_pose.L"]["fist"] = -0.5
    rig.update_tag()
    bpy.context.view_layer.update()
    neg_fist_mid_deg = _bone_turn_deg(rig, "index_02.L")
    pb["c_hand_pose.L"]["fist"] = 0.0
    # Manual over-rotation on an individual finger control must be clamped by LIMIT_ROTATION
    pb["c_index_02.L"].rotation_mode = "XYZ"
    pb["c_index_02.L"].rotation_euler = (math.radians(-150.0), 0.0, 0.0)
    rig.update_tag()
    bpy.context.view_layer.update()
    manual_limit_deg = _bone_turn_deg(rig, "index_02.L")
    pb["c_index_02.L"].rotation_euler = (0.0, 0.0, 0.0)

    # Spread 1.0 (measure index+pinky+thumb angles AND actual mesh splay; shoot from side so splayed fingers face camera!)
    pb["c_hand_pose.L"]["spread"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    spread_deg = round(_bone_turn_deg(rig, "index_01.L") + _bone_turn_deg(rig, "pinky_01.L"), 1)
    spread_thumb_deg = _bone_turn_deg(rig, "thumb_01.L")
    pts_spread = _body_pts()
    spread_idx_pnk = float(np.linalg.norm(pts_spread[idx_vid] - pts_spread[pnk_vid]))
    spread_splay_pct = round((spread_idx_pnk / max(rest_idx_pnk, 1e-6) - 1.0) * 100.0, 1)
    imgs.append(bl._label(shot_hand("spread", "side"), "SPREAD"))

    bl._save(bl._row(imgs), os.path.join(OUT, "face_and_hand_macros.png"))

    neck_z = (rig.matrix_world @ rig.data.bones["neck"].head_local).z
    face_gids = {body.vertex_groups[n].index for n in ("jaw", "eyelid_upper.L", "eyelid_lower.L", "eyelid_upper.R", "eyelid_lower.R")
                 if n in body.vertex_groups}
    bleed_verts = sum(
        1 for v in body.data.vertices
        if (body.matrix_world @ v.co).z < neck_z
        and any(g.group in face_gids and g.weight > 0.01 for g in v.groups)
    )

    # Repin crease-tracking proof: move knee.L up by 3% of height, run apply_joints, and verify
    # the thigh/shin weight transition actually shifts along the leg to track the new joint pivot
    # (proves repin transports blend zones instead of freezing old weights).
    def _knee_crease_z():
        tg = body.vertex_groups["thigh.L"].index
        sg = body.vertex_groups["shin.L"].index
        zs = []
        for v in body.data.vertices:
            wt = ws = 0.0
            for g in v.groups:
                if g.group == tg:
                    wt = g.weight
                elif g.group == sg:
                    ws = g.weight
            if wt + ws > 0.5 and 0.25 <= ws / (wt + ws) <= 0.75:
                zs.append((body.matrix_world @ v.co).z)
        return float(np.mean(zs)) if zs else 0.0

    pb["c_hand_pose.L"]["spread"] = 0.0
    rig.update_tag()
    bpy.context.view_layer.update()
    z_cr0 = _knee_crease_z()
    j_kn0 = (rig.matrix_world @ rig.data.bones["shin.L"].head_local).z
    dz_k = 0.03 * h
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb_b = rig.data.edit_bones
    eb_b["thigh.L"].tail.z += dz_k
    eb_b["shin.L"].head.z += dz_k
    bpy.ops.object.mode_set(mode="OBJECT")
    pipeline.apply_joints(bpy.context, rig)
    z_cr1 = _knee_crease_z()
    j_kn1 = (rig.matrix_world @ rig.data.bones["shin.L"].head_local).z
    repin_joint_dz_mm = round((j_kn1 - j_kn0) * 1000.0, 1)
    repin_crease_dz_mm = round((z_cr1 - z_cr0) * 1000.0, 1)
    repin_crease_track_pct = round(100.0 * (z_cr1 - z_cr0) / max(j_kn1 - j_kn0, 1e-6), 1)

    ok = (
        blink_deg >= 35.0
        and blink_mesh_gap_close_pct >= 75.0
        and wink_l_deg >= 35.0
        and wink_r_deg < 0.5
        and jaw_deg >= 22.0
        and jaw_cheek_max_stretch <= 2.0
        and 270.0 <= fist_index_deg <= 315.0
        and fist_clamped_deg <= 315.0
        and fist_thumb_deg >= 70.0
        and fist_closure_pct >= 68.0
        and fist_no_palm_clip
        and additive_deg >= 20.0
        and neg_fist_mid_deg <= 12.0
        and manual_limit_deg <= 125.0
        and spread_deg >= 30.0
        and spread_thumb_deg >= 15.0
        and spread_splay_pct >= 20.0
        and bleed_verts == 0
        and repin_crease_track_pct >= 80.0
    )
    res = {
        "ok": ok,
        "blink_deg": blink_deg,
        "blink_mesh_gap_close_pct": blink_mesh_gap_close_pct,
        "wink_L_deg": wink_l_deg,
        "wink_R_stays_open_deg": wink_r_deg,
        "jaw_deg": jaw_deg,
        "jaw_cheek_max_edge_stretch": jaw_cheek_max_stretch,
        "fist_index_deg": fist_index_deg,
        "fist_clamped_overdrive_deg": fist_clamped_deg,
        "fist_thumb_deg": fist_thumb_deg,
        "fist_mesh_tip_closure_pct": fist_closure_pct,
        "fist_worst_tip_back_mm": worst_tip_back_mm,
        "fist_no_palm_clip": fist_no_palm_clip,
        "additive_on_fist_deg": additive_deg,
        "neg_fist_mid_back_deg": neg_fist_mid_deg,
        "manual_limit_clamped_deg": manual_limit_deg,
        "spread_idx_pinky_deg": spread_deg,
        "spread_thumb_deg": spread_thumb_deg,
        "spread_mesh_splay_pct": spread_splay_pct,
        "face_weight_bleed_below_neck": bleed_verts,
        "repin_knee_joint_dz_mm": repin_joint_dz_mm,
        "repin_knee_crease_dz_mm": repin_crease_dz_mm,
        "repin_crease_track_pct": repin_crease_track_pct,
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

    # 1. Fitted 2D Cloth Cape mesh starting cleanly behind the knight's armor back
    spine3 = rig.matrix_world @ rig.data.bones["spine_03"].tail_local
    body_meshes_only = list(meshes)
    cape_top_y = float(hi[1] * 0.85 + 0.05 * h)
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

    # 3. Belt banner/tail mesh attached directly to the knight's hip/side belt (clear of the back cape)
    pelv = rig.matrix_world @ rig.data.bones["pelvis"].head_local
    tail_pts = [Vector((-0.11 * h - 0.02 * h * i, pelv.y + 0.03 * h + 0.05 * h * i, pelv.z - 0.02 * h * i)) for i in range(6)]
    meshes.append(_add_tube_mesh("belt_banner", tail_pts, 0.022 * h, 0.010 * h, rig))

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
    # Add mirrored 3-joint servo limb via pipeline.add_part attached directly onto the knight's back armor
    pipeline.add_part(bpy.context, rig, Vector((0.09 * h, cape_top_y, spine3.z)), name="servo_arm",
                      kind="limb", segments=3, spawn=True, mirror=True, parent="spine_03", end_effector="none")

    # Test ALL module lifecycle actions: full 2..12 resize range, convert, bend_back, end_effector, mirror edit!
    ops_ok = {}
    pipeline.resize_part(bpy.context, rig, "servo_arm", 2)
    ops_ok["resize_2"] = (len(parts.find_module(rig, "servo_arm.L")["joints"]) - 1 == 2
                          and len(parts.find_module(rig, "servo_arm.R")["joints"]) - 1 == 2)
    pipeline.resize_part(bpy.context, rig, "servo_arm", 12)
    ops_ok["resize_12"] = (len(parts.find_module(rig, "servo_arm.L")["joints"]) - 1 == 12
                           and len(parts.find_module(rig, "servo_arm.R")["joints"]) - 1 == 12)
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

    # Attach clean segmented tube meshes to both mirrored servo arms so EVERY custom module deforms real geometry!
    for s_side in ("L", "R"):
        s_mod = parts.find_module(rig, f"servo_arm.{s_side}")
        if s_mod and len(s_mod.get("joints", [])) >= 2:
            meshes.append(_add_tube_mesh(f"servo_arm_{s_side}", [Vector(j) for j in s_mod["joints"]],
                                         0.022 * h, 0.012 * h, rig))
    pipeline.reskin(bpy.context, rig)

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
    cape_swing_mm = _mm(cape_tip_now, cape_tip_rest + Vector((0.0, walk_dy, 0.0)))
    # Full multi-frame cape-mesh BVHTree non-penetration check against knight's deformed body mesh!
    from mathutils.bvhtree import BVHTree
    penetrating_cape_verts = 0
    for fchk in (5, 10, 15, 20):
        bpy.context.scene.frame_set(fchk)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        body_verts, body_tris = [], []
        v_off = 0
        for bm_ob in body_meshes_only:
            ev = bm_ob.evaluated_get(dg)
            bme = ev.to_mesh()
            bme.calc_loop_triangles()
            mw = ev.matrix_world
            body_verts.extend([mw @ v.co for v in bme.vertices])
            body_tris.extend([(t.vertices[0] + v_off, t.vertices[1] + v_off, t.vertices[2] + v_off) for t in bme.loop_triangles])
            v_off += len(bme.vertices)
            ev.to_mesh_clear()
        body_bvh = BVHTree.FromPolygons(body_verts, body_tris, all_triangles=True)
        ev_c = cape_ob.evaluated_get(dg)
        cme = ev_c.to_mesh()
        cmw = ev_c.matrix_world
        cape_pts = [cmw @ v.co for v in cme.vertices]
        ev_c.to_mesh_clear()
        for cp in cape_pts:
            loc, nrm, _, dist = body_bvh.find_nearest(cp)
            if loc is not None and dist < 0.08 * h and (cp - loc).dot(nrm) < -0.002 * h:
                penetrating_cape_verts += 1
    bpy.context.scene.frame_set(20)
    bpy.context.view_layer.update()
    cape_no_body_penetration = (penetrating_cape_verts == 0)

    # Save knight+modules blend BEFORE rename/delete for Suite F (addon-free reload on modules rig!)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "addon_free_knight_modules.blend"))

    # Render posed knight cleanly (all 4 custom modules carry real skinned meshes: cape, plume, banner, servo arms)
    imgs = []
    for v, lbl in (("three", "KNIGHT MODULES 3/4"), ("side", "KNIGHT MODULES SIDE")):
        p = os.path.join(tmp, f"knight_{v}.png")
        _render_char(rig, meshes, p, view=v, res=600)
        imgs.append(bl._label(bl._load(p), lbl))
    bl._save(bl._row(imgs), os.path.join(OUT, "real_asset_modules.png"))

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

    # Real artist meshes driven by custom modules (100% real user 1-click Trace workflows!):
    # 1) Goblin sculpted ears (Trace-at-Cursor, spawn=False) + newly detected 4-fingered hands!
    bpy.ops.wm.open_mainfile(filepath=os.path.join(DATA, "fixtures", "goblin.blend"), load_ui=False)
    gmeshes = [o for o in bpy.data.objects if o.type == "MESH"]
    grig, _ = pipeline.rig_character(bpy.context, gmeshes)
    gh = float(grig["rf_height"])
    gpts_rest = bl._deformed_points(gmeshes)
    hz = (grig.matrix_world @ grig.data.bones["head"].head_local).z
    cand = gpts_rest[gpts_rest[:, 2] > hz]
    ear_tip = tuple(cand[np.argmax(cand[:, 0])])
    ear_vid = int(np.argmin(np.linalg.norm(gpts_rest - np.array(ear_tip), axis=1)))
    pipeline.add_part(bpy.context, grig, ear_tip, name="ear", kind="tentacle", spawn=False, mirror=True)
    # Verify Apply Joints after Add Part uses lockstep repin (rf_jpos stays synced across part ops)
    bpy.context.view_layer.objects.active = grig
    bpy.ops.object.mode_set(mode="EDIT")
    eb_g = grig.data.edit_bones
    eb_g["thigh.L"].tail.z += 0.02 * gh
    eb_g["shin.L"].head.z += 0.02 * gh
    bpy.ops.object.mode_set(mode="OBJECT")
    g_rep_lines = pipeline.apply_joints(bpy.context, grig)
    add_part_then_repin_ok = (
        any("lockstep pullback" in ln for ln in g_rep_lines)
        and bl.weight_stats(gmeshes)["unweighted"] == 0
        and _max_drift_mm(bl.rest_drift(grig)) < 0.1
    )
    gplan = parts.load(grig)
    goblin_has_fingers = ("c_hand_pose.L" in grig.pose.bones and "index_01.L" in grig.data.bones)
    trace_real_ears_ok = (len(gplan) == 2 and goblin_has_fingers and _max_drift_mm(bl.rest_drift(grig)) < 0.1
                          and bl.weight_stats(gmeshes)["unweighted"] == 0)
    # Render zoomed goblin head/ears REST vs CURLED so ear curl is unmistakably visible!
    g_hc = grig.matrix_world @ grig.data.bones["head"].head_local
    g_lo = np.array([g_hc.x - 0.36 * gh, g_hc.y - 0.24 * gh, g_hc.z - 0.08 * gh])
    g_hi = np.array([g_hc.x + 0.36 * gh, g_hc.y + 0.24 * gh, g_hc.z + 0.36 * gh])
    bl._camera("front", g_lo, g_hi, 480)
    gp_rest = os.path.join(tmp, "goblin_ears_rest.png")
    bl._render(gp_rest)

    g_ear_l = parts.primary_control(grig, "ear.L")
    g_ear_r = parts.primary_control(grig, "ear.R")
    if g_ear_l in grig.pose.bones and "curl" in grig.pose.bones[g_ear_l]:
        grig.pose.bones[g_ear_l]["curl"] = 0.85
    if g_ear_r in grig.pose.bones and "curl" in grig.pose.bones[g_ear_r]:
        grig.pose.bones[g_ear_r]["curl"] = 0.85
    if goblin_has_fingers:
        grig.pose.bones["c_hand_pose.L"]["fist"] = 1.0
        grig.pose.bones["c_hand_pose.R"]["spread"] = 1.0
    grig.update_tag()
    bpy.context.view_layer.update()
    gpts_posed = bl._deformed_points(gmeshes)
    goblin_ear_tip_move_mm = round(float(np.linalg.norm(gpts_posed[ear_vid] - gpts_rest[ear_vid])) * 1000.0, 2)
    bl._camera("front", g_lo, g_hi, 480)
    gp_curled = os.path.join(tmp, "goblin_ears_curled.png")
    bl._render(gp_curled)

    # 2) Real artist cloak/cape mesh (kk_rogue_hooded) via REAL 1-click Trace Cloth Sheet (spawn=False)!
    rsrc = os.path.join(DATA, "artists", "kk_rogue_hooded", "model.glb")
    rmeshes, _, _ = measure.load_artist(rsrc)
    rrig, _ = pipeline.rig_character(bpy.context, rmeshes)
    rh = float(rrig["rf_height"])
    rsp3 = rrig.matrix_world @ rrig.data.bones["spine_03"].tail_local
    rpts = bl._deformed_points(rmeshes)
    # Put the 3D cursor on the back of the rogue's actual cloak mesh (`Rogue_Cape`) and invoke real Trace Cloth!
    mid_back = rpts[(np.abs(rpts[:, 0]) < 0.15 * rh) & (rpts[:, 2] < 0.55 * rh) & (rpts[:, 2] > 0.02 * rh)]
    cloak_tip = tuple(mid_back[np.argmax(mid_back[:, 1])]) if len(mid_back) else (0.0, float(rsp3.y + 0.18 * rh), 0.30 * rh)
    # Identify the real artist cloak mesh object (the one closest to cloak_tip) vs body meshes for BVH collision check
    cloak_ob = min(rmeshes, key=lambda o: min((float((o.matrix_world @ v.co - Vector(cloak_tip)).length) for v in o.data.vertices), default=1e9))
    rbody_meshes = [o for o in rmeshes if o != cloak_ob]
    pipeline.add_part(bpy.context, rrig, cloak_tip, name="cloak", kind="cloth", grid_cols=3, spawn=False, mirror=False)
    rplan = parts.load(rrig)
    cloak_mod = parts.find_module(rrig, "cloak")
    trace_real_cloth_ok = (cloak_mod is not None and cloak_mod.get("kind") == "cloth" and len(cloak_mod.get("columns", [])) == 3)
    rcape_tip_rest = Vector(cloak_mod["columns"][1][-1]) if trace_real_cloth_ok else Vector(cloak_tip)
    suf_c = f".{cloak_mod['side']}" if (trace_real_cloth_ok and cloak_mod.get("side")) else ""
    cloak_tip_bone = f"cloak_c02_{len(cloak_mod['columns'][1]) - 1:02d}{suf_c}" if trace_real_cloth_ok else "cloak_c02_04"

    rrig.pose.bones["c_root"].location = (0.0, 0.0, 0.0)
    rrig.pose.bones["c_root"].keyframe_insert("location", frame=1)
    rrig.pose.bones["c_root"].location = (0.0, -0.35 * rh, 0.0)
    rrig.pose.bones["c_root"].keyframe_insert("location", frame=20)
    rrig.update_tag()
    # Check 4-frame BVHTree non-penetration on the REAL artist rogue cloak too!
    rogue_cloak_pen = 0
    for f in range(1, 21):
        bpy.context.scene.frame_set(f)
        if f in (5, 10, 15, 20) and rbody_meshes:
            bpy.context.view_layer.update()
            dg_r = bpy.context.evaluated_depsgraph_get()
            rbv, rbt, rv_off = [], [], 0
            for bm_ob in rbody_meshes:
                ev = bm_ob.evaluated_get(dg_r)
                bme = ev.to_mesh()
                bme.calc_loop_triangles()
                mw = ev.matrix_world
                rbv.extend([mw @ v.co for v in bme.vertices])
                rbt.extend([(t.vertices[0] + rv_off, t.vertices[1] + rv_off, t.vertices[2] + rv_off) for t in bme.loop_triangles])
                rv_off += len(bme.vertices)
                ev.to_mesh_clear()
            rbvh = BVHTree.FromPolygons(rbv, rbt, all_triangles=True)
            ev_rc = cloak_ob.evaluated_get(dg_r)
            rcme = ev_rc.to_mesh()
            rcmw = ev_rc.matrix_world
            # Check lower hanging cloak vertices (below top pinned collar) against body mesh
            z_collar = float(cloak_mod["columns"][1][0][2]) - 0.08 * rh if trace_real_cloth_ok else rsp3.z - 0.08 * rh
            for v in rcme.vertices:
                cp = rcmw @ v.co
                if cp.z < z_collar:
                    loc, nrm, _, dist = rbvh.find_nearest(cp)
                    if loc is not None and dist < 0.06 * rh and (cp - loc).dot(nrm) < -0.004 * rh:
                        rogue_cloak_pen += 1
            ev_rc.to_mesh_clear()
    bpy.context.scene.frame_set(20)
    bpy.context.view_layer.update()
    rcape_tip_now = (rrig.matrix_world @ rrig.pose.bones[cloak_tip_bone].tail).copy()
    real_artist_cape_swing_mm = _mm(rcape_tip_now, rcape_tip_rest + Vector((0.0, -0.35 * rh, 0.0)))
    rp_three = os.path.join(tmp, "rogue_real_cape_three.png")
    rp_side = os.path.join(tmp, "rogue_real_cape_side.png")
    _render_char(rrig, rmeshes, rp_three, view="three", res=480)
    _render_char(rrig, rmeshes, rp_side, view="side", res=480)
    bl._save(bl._row([
        bl._label(bl._load(gp_rest), "GOBLIN EARS REST"),
        bl._label(bl._load(gp_curled), "GOBLIN EARS CURLED"),
        bl._label(bl._load(rp_three), "ROGUE TRACED CLOAK 3/4"),
        bl._label(bl._load(rp_side), "ROGUE TRACED CLOAK SIDE"),
    ]), os.path.join(OUT, "real_artist_cape_and_ears.png"))

    ok = (
        drift_before < 0.1
        and drift_after < 0.1
        and simple_ok
        and all(ops_ok.values())
        and (30.0 <= cape_swing_mm <= 450.0)
        and cape_no_body_penetration
        and trace_real_ears_ok
        and add_part_then_repin_ok
        and goblin_ear_tip_move_mm >= 15.0
        and trace_real_cloth_ok
        and real_artist_cape_swing_mm >= 15.0
        and rogue_cloak_pen == 0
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
        "cape_penetrating_verts_4frames": penetrating_cape_verts,
        "cape_no_body_penetration": cape_no_body_penetration,
        "trace_real_goblin_ears_ok": trace_real_ears_ok,
        "add_part_then_repin_ok": add_part_then_repin_ok,
        "goblin_ear_tip_move_mm": goblin_ear_tip_move_mm,
        "goblin_detected_fingers": goblin_has_fingers,
        "trace_real_rogue_cloth_ok": trace_real_cloth_ok,
        "real_artist_rogue_cape_swing_mm": real_artist_cape_swing_mm,
        "real_artist_rogue_cloak_pen_4frames": rogue_cloak_pen,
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
         "preset": "quadruped", "flip": False, "export": True},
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

        # Render auto-fitted rest joints + capture rest edge lengths for creature stretch check
        if name == "quaternius_wolf":
            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "addon_free_wolf.blend"))
        c_short = {"quaternius_wolf": "WOLF", "quaternius_spider": "SPIDER", "khronos_fox": "FOX"}[name]
        viz = bl._bone_viz(rig, posed=False)
        pj = os.path.join(tmp, f"{name}_joints.png")
        _render_char(rig, meshes, pj, view="three", res=560)
        joint_imgs.append(bl._label(bl._load(pj), f"{c_short} REST FIT"))
        bpy.data.objects.remove(viz, do_unlink=True)

        def _edge_lengths(obs):
            dg = bpy.context.evaluated_depsgraph_get()
            lens = []
            for ob in obs:
                ev = ob.evaluated_get(dg)
                me = ev.to_mesh()
                co = np.empty(len(me.vertices) * 3)
                me.vertices.foreach_get("co", co)
                mw = np.array(ev.matrix_world)
                pts = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
                if len(me.edges):
                    ed = np.empty(len(me.edges) * 2, np.int64)
                    me.edges.foreach_get("vertices", ed)
                    ed = ed.reshape(-1, 2)
                    lens.append(np.linalg.norm(pts[ed[:, 1]] - pts[ed[:, 0]], axis=1))
                ev.to_mesh_clear()
            return np.concatenate(lens) if lens else np.ones(1)

        rest_elens = np.maximum(_edge_lengths(meshes), 1e-6)

        # Pose creature dynamically (natural quadruped trot/stride with relaxed lifted paw / spider rearing!)
        def _move_world(bone_name, delta_xyz):
            p = pb[bone_name]
            m = p.matrix.copy()
            m.translation = m.translation + Vector(delta_xyz)
            p.matrix = m

        pb = rig.pose.bones
        if spec["preset"] == "quadruped":
            _move_world("c_front_leg_ik.L", (0.0, -0.20 * h, 0.22 * h))
            # Natural downward paw drop when lifting the foreleg so the wrist never kinks flat
            pb["c_front_leg_ik.L"].rotation_mode = "XYZ"
            pb["c_front_leg_ik.L"].rotation_euler = (math.radians(35.0), 0.0, 0.0)
            pb["c_front_leg_ik.L"].keyframe_insert("location", frame=1)
            pb["c_front_leg_ik.L"].keyframe_insert("rotation_euler", frame=1)
            pb["c_front_leg_ik.L"].location = (0.0, 0.0, 0.0)
            pb["c_front_leg_ik.L"].rotation_euler = (0.0, 0.0, 0.0)
            pb["c_front_leg_ik.L"].keyframe_insert("location", frame=20)
            pb["c_front_leg_ik.L"].keyframe_insert("rotation_euler", frame=20)
            _move_world("c_hind_leg_ik.R", (0.0, 0.14 * h, 0.08 * h))
            pb["c_hind_leg_ik.R"]["roll"] = 0.40
            pb["c_hind_leg_ik.R"].keyframe_insert("location", frame=1)
            pb["c_hind_leg_ik.R"].keyframe_insert('["roll"]', frame=1)
            pb["c_hind_leg_ik.R"].location = (0.0, 0.0, 0.0)
            pb["c_hind_leg_ik.R"]["roll"] = 0.0
            pb["c_hind_leg_ik.R"].keyframe_insert("location", frame=20)
            pb["c_hind_leg_ik.R"].keyframe_insert('["roll"]', frame=20)
            tctl = parts.primary_control(rig, "tail")
            pb[tctl]["curl"] = 0.85
            pb[tctl].keyframe_insert('["curl"]', frame=1)
            pb[tctl]["curl"] = -0.45
            pb[tctl].keyframe_insert('["curl"]', frame=20)
            nctl = parts.primary_control(rig, "neck")
            if nctl and nctl in pb and "curl" in pb[nctl]:
                pb[nctl]["curl"] = 0.30
                pb[nctl].keyframe_insert('["curl"]', frame=1)
                pb[nctl]["curl"] = 0.0
                pb[nctl].keyframe_insert('["curl"]', frame=20)
        else:  # arachnid: rearing / walking pose across all 4 leg pairs + abdomen curl
            for leg_bn, dxyz in (
                ("c_leg1_ik.L", (0.0, -0.10 * h, 0.20 * h)),
                ("c_leg1_ik.R", (0.0, -0.09 * h, 0.18 * h)),
                ("c_leg2_ik.L", (0.04 * h, -0.05 * h, 0.09 * h)),
                ("c_leg2_ik.R", (-0.04 * h, -0.06 * h, 0.11 * h)),
                ("c_leg3_ik.L", (0.0, 0.05 * h, 0.07 * h)),
                ("c_leg4_ik.R", (0.0, 0.06 * h, 0.05 * h)),
            ):
                if leg_bn in pb:
                    _move_world(leg_bn, dxyz)
                    pb[leg_bn].keyframe_insert("location", frame=1)
                    pb[leg_bn].location = (0.0, 0.0, 0.0)
                    pb[leg_bn].keyframe_insert("location", frame=20)
            actl = parts.primary_control(rig, "abdomen")
            pb[actl]["curl"] = 0.40
            pb[actl].keyframe_insert('["curl"]', frame=1)
            pb[actl]["curl"] = -0.2
            pb[actl].keyframe_insert('["curl"]', frame=20)

        rig.update_tag()
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        posed_elens = _edge_lengths(meshes)
        stretch_ratio = posed_elens / rest_elens
        creature_stretch = {
            "stretched_permille": round(float((stretch_ratio > 2.5).mean() * 1000.0), 2),
            "tears_over_3x": int((stretch_ratio > 3.0).sum()),
            "worst_stretch": round(float(stretch_ratio.max()), 2),
        }
        pp = os.path.join(tmp, f"{name}_posed.png")
        _render_char(rig, meshes, pp, view="three", res=560)
        posed_imgs.append(bl._label(bl._load(pp), f"{c_short} POSED"))

        # Generic 3-engine export re-import check on Wolf, Spider, and Fox!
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
            # Also export Khronos Fox in a centimetre scene (scale_length=0.01) so Suite G
            # proves _gltf_in_metres lands a cm-authored asset at real ~0.79 m metres in Godot!
            if name == "khronos_fox":
                old_sl = bpy.context.scene.unit_settings.scale_length
                bpy.context.scene.unit_settings.scale_length = 0.01
                try:
                    export.export(bpy.context, rig, "GODOT", os.path.join(OUT, "khronos_fox_cm_godot.glb"),
                                  animations=True, profile="AUTO")
                finally:
                    bpy.context.scene.unit_settings.scale_length = old_sl

        # Verify lockstep repin works on real creatures (preserving weights on Apply Joints)
        creature_repin_ok = True
        if name == "quaternius_wolf":
            if rig.animation_data:
                rig.animation_data.action = None
            for p_b in rig.pose.bones:
                p_b.matrix_basis.identity()
            bpy.context.view_layer.objects.active = rig
            bpy.ops.object.mode_set(mode="EDIT")
            eb_w = rig.data.edit_bones
            cand_b = next(
                (b for b in eb_w if b.use_deform and b.parent is not None and b.parent.use_deform
                 and b.parent.name not in ("root", "body") and "leg" in b.name.lower()),
                None,
            )
            if cand_b is not None:
                cand_b.head.z += 0.02 * h
                cand_b.parent.tail.z += 0.02 * h
            bpy.ops.object.mode_set(mode="OBJECT")
            pose_settings = {(p.name, k): p[k] for p in rig.pose.bones for k in ("roll", "bank", "curl")
                             if p.name.startswith("c_") and p.get(k, 0.)}
            rep_lines = pipeline.apply_joints(bpy.context, rig)
            pose_kept = all(rig.pose.bones[name].get(k) == v for (name, k), v in pose_settings.items())
            # Clearing the action and matrix_basis leaves the keyed paw roll and tail/neck curl active.
            for control_name, k in pose_settings:
                rig.pose.bones[control_name][k] = 0.
            rig.update_tag()
            w_after = bl.weight_stats(meshes)
            d_after = bl.rest_drift(rig)
            d_after_mm = round(max(d_after["fk"][0], d_after["ik"][0]) * 1000.0, 3)
            creature_repin_ok = (
                cand_b is not None
                and pose_kept
                and any("lockstep pullback" in ln for ln in rep_lines)
                and w_after["unweighted"] == 0
                and w_after["max_influences"] <= 4
                and (d_after_mm / (h * 1000.0) * 1000.0) <= 0.055
            )

        ok = (
            guard_ok
            and creature_repin_ok
            and wstats["unweighted"] == 0
            and wstats["max_influences"] <= 4
            and drift_rel_pm <= 0.055
            and simple_ok
            and creature_stretch["tears_over_3x"] == 0
            and creature_stretch["stretched_permille"] <= 2.0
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
            "pose_stretch": creature_stretch,
            "simple_drivers": simple_ok,
            "drivers": ndrv,
            "creature_rerig_guard": guard_ok,
            "creature_repin_ok": creature_repin_ok,
            "exports": exports,
        }
        print("[bench] D", name, json.dumps(results[name]), flush=True)

    if joint_imgs and posed_imgs:
        bl._save(_stack_rows(bl._row(joint_imgs), bl._row(posed_imgs)), os.path.join(OUT, "real_creatures_sheet.png"))

    # Also test all remaining creature presets (winged, octopus, custom) end-to-end so all 5 presets
    # in rigifier/modules/presets.py have automated auto-fit, pose, export, and visual verification.
    def _make_capsule_mesh(name, segs_pts, radii, n_ring=12, n_sub=4):
        bm = bmesh.new()
        for pts, rad in zip(segs_pts, radii):
            pts = [Vector(p) for p in pts]
            rings = []
            for k in range(len(pts) - 1):
                a, b = pts[k], pts[k + 1]
                for s in range(n_sub if k < len(pts) - 2 else n_sub + 1):
                    t = s / float(n_sub)
                    c = a.lerp(b, t)
                    d = (b - a).normalized()
                    up = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))
                    u = d.cross(up).normalized()
                    v = d.cross(u).normalized()
                    r = rad * (1.0 - 0.35 * ((k + t) / max(len(pts) - 1, 1)))
                    ring = [bm.verts.new(c + (u * math.cos(2 * math.pi * i / n_ring) + v * math.sin(2 * math.pi * i / n_ring)) * r)
                            for i in range(n_ring)]
                    rings.append(ring)
            for r0, r1 in zip(rings[:-1], rings[1:]):
                for i in range(n_ring):
                    bm.faces.new((r0[i], r0[(i + 1) % n_ring], r1[(i + 1) % n_ring], r1[i]))
            if rings:
                bm.faces.new(list(reversed(rings[0])))
                bm.faces.new(rings[-1])
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def _edge_lens_p(obs):
        dg = bpy.context.evaluated_depsgraph_get()
        lens = []
        for ob in obs:
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            mw = np.array(ev.matrix_world)
            pts = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
            if len(me.edges):
                ed = np.empty(len(me.edges) * 2, np.int64)
                me.edges.foreach_get("vertices", ed)
                ed = ed.reshape(-1, 2)
                lens.append(np.linalg.norm(pts[ed[:, 1]] - pts[ed[:, 0]], axis=1))
            ev.to_mesh_clear()
        return np.concatenate(lens) if lens else np.ones(1)

    p_joint_imgs, p_posed_imgs = [], []
    # 1) Winged (Dragon) preset
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = 1.6
    from rigifier.modules import presets as _presets
    _, w_mods = _presets._winged(0.0, 0.0, 0.0, S, S)
    segs_w = [[(0.0, 0.30 * S, 0.56 * S), (0.0, -0.32 * S, 0.72 * S)]]
    rads_w = [0.16 * S]
    for m in w_mods:
        if m["kind"] in ("limb", "tentacle"):
            segs_w.append(m["joints"])
            rads_w.append(max(float(m.get("radius", 0.04 * S)) * 1.4, 0.04 * S))
    dragon_ob = _make_capsule_mesh("DragonBody", segs_w, rads_w)
    # Add a cloth back cape/membrane mesh aligned to the winged cape joints
    bm_c = bmesh.new()
    rows_c = []
    for r in range(6):
        t = r / 5.0
        yc = (-0.12 + 0.46 * t) * S
        zc = (0.68 - 0.42 * t) * S
        rows_c.append([bm_c.verts.new((-0.18 * S + 0.36 * S * (c_i / 4.0), yc, zc)) for c_i in range(5)])
    for r0, r1 in zip(rows_c[:-1], rows_c[1:]):
        for c_i in range(4):
            bm_c.faces.new((r0[c_i], r0[c_i + 1], r1[c_i + 1], r1[c_i]))
    me_c = bpy.data.meshes.new("DragonCape")
    bm_c.to_mesh(me_c); bm_c.free()
    cape_ob = bpy.data.objects.new("DragonCape", me_c)
    bpy.context.scene.collection.objects.link(cape_ob)
    w_meshes = [dragon_ob, cape_ob]
    w_rig, _ = pipeline.new_custom_rig(bpy.context, w_meshes, preset="winged")
    bpy.context.scene.frame_set(1); bpy.context.view_layer.update()
    w_h = float(w_rig["rf_height"])
    w_drift = _max_drift_mm(bl.rest_drift(w_rig))
    w_drift_pm = round(w_drift / (w_h * 1000.0) * 1000.0, 4)
    w_ws = bl.weight_stats(w_meshes)
    w_sim_ok, w_ndrv = _simple_drivers(w_rig)
    viz = bl._bone_viz(w_rig, posed=False)
    pj = os.path.join(tmp, "preset_winged_joints.png")
    _render_char(w_rig, w_meshes, pj, view="three", res=500)
    p_joint_imgs.append(bl._label(bl._load(pj), "WINGED REST FIT"))
    bpy.data.objects.remove(viz, do_unlink=True)
    w_rest_e = np.maximum(_edge_lens_p(w_meshes), 1e-6)
    wpb = w_rig.pose.bones
    for wn in ("c_wing_ik.L", "c_wing_ik.R"):
        if wn in wpb:
            m_w = wpb[wn].matrix.copy(); m_w.translation.z += 0.25 * w_h; wpb[wn].matrix = m_w
            wpb[wn].keyframe_insert("location", frame=1)
            wpb[wn].location = (0, 0, 0); wpb[wn].keyframe_insert("location", frame=20)
    if "c_hind_leg_ik.L" in wpb:
        wpb["c_hind_leg_ik.L"]["roll"] = 0.35
    tctl_w = parts.primary_control(w_rig, "tail")
    if tctl_w and tctl_w in wpb:
        wpb[tctl_w]["curl"] = 0.6
        wpb[tctl_w].keyframe_insert('["curl"]', frame=1)
        wpb[tctl_w]["curl"] = -0.3; wpb[tctl_w].keyframe_insert('["curl"]', frame=20)
    w_rig.update_tag()
    for o_sim in bpy.data.objects:
        if o_sim.type == "MESH" and o_sim.get("rf_sim_proxy") == 1:
            for md in o_sim.modifiers:
                if md.type == "CLOTH" and md.point_cache:
                    md.point_cache.frame_start = 1
                    md.point_cache.frame_end = 20
                    bpy.context.scene.frame_set(1)
                    with bpy.context.temp_override(scene=bpy.context.scene, active_object=o_sim, point_cache=md.point_cache):
                        bpy.ops.ptcache.bake(bake=True)
    bpy.context.scene.frame_set(1); bpy.context.view_layer.update()
    w_sr = _edge_lens_p(w_meshes) / w_rest_e
    w_st = {"stretched_permille": round(float((w_sr > 2.5).mean() * 1000.0), 2), "tears_over_3x": int((w_sr > 3.0).sum()), "worst_stretch": round(float(w_sr.max()), 2)}
    pp = os.path.join(tmp, "preset_winged_posed.png")
    _render_char(w_rig, w_meshes, pp, view="three", res=500)
    p_posed_imgs.append(bl._label(bl._load(pp), "WINGED POSED"))
    w_want = {}
    for f in (1, 10, 20):
        bpy.context.scene.frame_set(f); bpy.context.view_layer.update()
        w_want[f] = {export.generic_bone_name(b.name): np.array(w_rig.matrix_world @ w_rig.pose.bones[b.name].head)
                     for b in w_rig.data.bones if b.use_deform}
    bpy.context.scene.frame_set(1)
    w_ep = os.path.join(OUT, "winged_dragon_godot.glb")
    w_lines = export.export(bpy.context, w_rig, "GODOT", w_ep, animations=True, profile="AUTO")
    w_chk = bl._reimport(w_ep, w_want)
    w_perr = w_chk.get("pose_error_mm", 99)
    w_ok = (w_ws["unweighted"] == 0 and w_ws["max_influences"] <= 4 and w_drift_pm <= 0.055 and w_sim_ok
            and w_st["tears_over_3x"] == 0 and (w_perr / (w_h * 1000.0) * 1000.0) <= 0.055
            and not w_chk.get("missing_bones") and not any("Humanoid" in ln for ln in w_lines))
    results["preset_winged"] = {
        "ok": w_ok, "preset": "winged", "height": round(w_h, 2),
        "bones": sum(1 for b in w_rig.data.bones if b.use_deform),
        "drift_mm": w_drift, "drift_permille_h": w_drift_pm, "weights": w_ws,
        "pose_stretch": w_st, "simple_drivers": w_sim_ok, "drivers": w_ndrv,
        "godot_export_pose_error_mm": w_perr,
    }
    print("[bench] D preset_winged", json.dumps(results["preset_winged"]), flush=True)

    # 2) Octopus preset (6 radial 8-segment Spline-IK tentacles + aim eyes)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _, o_mods = _presets._octopus(0.0, 0.0, 0.0, 1.5, 1.5)
    segs_o = [[(0.0, 0.0, 0.30 * 1.5), (0.0, 0.0, 0.72 * 1.5)]]
    rads_o = [0.24 * 1.5]
    for m in o_mods:
        if m["kind"] == "tentacle":
            segs_o.append(m["joints"])
            rads_o.append(0.065 * 1.5)
    octo_ob = _make_capsule_mesh("OctopusMesh", segs_o, rads_o)
    o_meshes = [octo_ob]
    o_rig, _ = pipeline.new_custom_rig(bpy.context, o_meshes, preset="octopus")
    bpy.context.scene.frame_set(1); bpy.context.view_layer.update()
    o_h = float(o_rig["rf_height"])
    o_drift = _max_drift_mm(bl.rest_drift(o_rig))
    o_drift_pm = round(o_drift / (o_h * 1000.0) * 1000.0, 4)
    o_ws = bl.weight_stats(o_meshes)
    o_sim_ok, o_ndrv = _simple_drivers(o_rig)
    viz = bl._bone_viz(o_rig, posed=False)
    pj = os.path.join(tmp, "preset_octopus_joints.png")
    _render_char(o_rig, o_meshes, pj, view="three", res=500)
    p_joint_imgs.append(bl._label(bl._load(pj), "OCTOPUS REST FIT"))
    bpy.data.objects.remove(viz, do_unlink=True)
    o_rest_e = np.maximum(_edge_lens_p(o_meshes), 1e-6)
    opb = o_rig.pose.bones
    for k in range(1, 7):
        tc = parts.primary_control(o_rig, f"tentacle_{k:02d}")
        if tc and tc in opb and "curl" in opb[tc]:
            opb[tc]["curl"] = 0.75 if (k % 2 == 1) else -0.45
            opb[tc].keyframe_insert('["curl"]', frame=1)
            opb[tc]["curl"] = -0.35 if (k % 2 == 1) else 0.55
            opb[tc].keyframe_insert('["curl"]', frame=20)
    o_rig.update_tag(); bpy.context.scene.frame_set(1); bpy.context.view_layer.update()
    o_sr = _edge_lens_p(o_meshes) / o_rest_e
    o_st = {"stretched_permille": round(float((o_sr > 2.5).mean() * 1000.0), 2), "tears_over_3x": int((o_sr > 3.0).sum()), "worst_stretch": round(float(o_sr.max()), 2)}
    pp = os.path.join(tmp, "preset_octopus_posed.png")
    _render_char(o_rig, o_meshes, pp, view="three", res=500)
    p_posed_imgs.append(bl._label(bl._load(pp), "OCTOPUS POSED"))
    o_want = {}
    for f in (1, 10, 20):
        bpy.context.scene.frame_set(f); bpy.context.view_layer.update()
        o_want[f] = {export.generic_bone_name(b.name): np.array(o_rig.matrix_world @ o_rig.pose.bones[b.name].head)
                     for b in o_rig.data.bones if b.use_deform}
    bpy.context.scene.frame_set(1)
    o_ep = os.path.join(OUT, "octopus_preset_godot.glb")
    o_lines = export.export(bpy.context, o_rig, "GODOT", o_ep, animations=True, profile="AUTO")
    o_chk = bl._reimport(o_ep, o_want)
    o_perr = o_chk.get("pose_error_mm", 99)
    o_ok = (o_ws["unweighted"] == 0 and o_ws["max_influences"] <= 4 and o_drift_pm <= 0.055 and o_sim_ok
            and o_st["tears_over_3x"] == 0 and (o_perr / (o_h * 1000.0) * 1000.0) <= 0.055
            and not o_chk.get("missing_bones") and not any("Humanoid" in ln for ln in o_lines))
    results["preset_octopus"] = {
        "ok": o_ok, "preset": "octopus", "height": round(o_h, 2),
        "bones": sum(1 for b in o_rig.data.bones if b.use_deform),
        "drift_mm": o_drift, "drift_permille_h": o_drift_pm, "weights": o_ws,
        "pose_stretch": o_st, "simple_drivers": o_sim_ok, "drivers": o_ndrv,
        "godot_export_pose_error_mm": o_perr,
    }
    print("[bench] D preset_octopus", json.dumps(results["preset_octopus"]), flush=True)

    # 3) Custom blank preset + user-added Limb & Tentacle modules
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cust_ob = _make_capsule_mesh("CustomMech", [
        [(0.0, 0.0, 0.25), (0.0, 0.0, 1.15)],
        [(0.18, 0.0, 0.90), (0.45, -0.08, 0.72), (0.68, -0.02, 0.50)],
        [(0.0, 0.14, 0.45), (0.0, 0.42, 0.40), (0.0, 0.70, 0.28), (0.0, 0.95, 0.18)],
    ], [0.22, 0.075, 0.055])
    c_meshes = [cust_ob]
    c_rig, _ = pipeline.new_custom_rig(bpy.context, c_meshes, preset="custom")
    parts.save(c_rig, [
        parts.normalize({"name": "arm", "kind": "limb", "side": "L", "parent": "body", "end_effector": "hand",
                         "joints": [[0.18, 0.0, 0.90], [0.45, -0.08, 0.72], [0.68, -0.02, 0.50]]}),
        parts.normalize({"name": "tail", "kind": "tentacle", "side": "", "parent": "body", "handles": 2,
                         "joints": [[0.0, 0.14, 0.45], [0.0, 0.42, 0.40], [0.0, 0.70, 0.28], [0.0, 0.95, 0.18]]}),
    ])
    pipeline.rebuild_parts(bpy.context, c_rig)
    bpy.context.scene.frame_set(1); bpy.context.view_layer.update()
    c_h = float(c_rig["rf_height"])
    c_drift = _max_drift_mm(bl.rest_drift(c_rig))
    c_drift_pm = round(c_drift / (c_h * 1000.0) * 1000.0, 4)
    c_ws = bl.weight_stats(c_meshes)
    c_sim_ok, c_ndrv = _simple_drivers(c_rig)
    viz = bl._bone_viz(c_rig, posed=False)
    pj = os.path.join(tmp, "preset_custom_joints.png")
    _render_char(c_rig, c_meshes, pj, view="three", res=500)
    p_joint_imgs.append(bl._label(bl._load(pj), "CUSTOM REST FIT"))
    bpy.data.objects.remove(viz, do_unlink=True)
    cpb = c_rig.pose.bones
    if "c_arm_ik.L" in cpb:
        mc = cpb["c_arm_ik.L"].matrix.copy(); mc.translation.z += 0.20 * c_h; cpb["c_arm_ik.L"].matrix = mc
    tc_c = parts.primary_control(c_rig, "tail")
    if tc_c and tc_c in cpb and "curl" in cpb[tc_c]:
        cpb[tc_c]["curl"] = 0.75
    c_rig.update_tag(); bpy.context.view_layer.update()
    pp = os.path.join(tmp, "preset_custom_posed.png")
    _render_char(c_rig, c_meshes, pp, view="three", res=500)
    p_posed_imgs.append(bl._label(bl._load(pp), "CUSTOM POSED"))
    c_ok = (c_ws["unweighted"] == 0 and c_ws["max_influences"] <= 4 and c_drift_pm <= 0.055 and c_sim_ok)
    results["preset_custom"] = {
        "ok": c_ok, "preset": "custom", "height": round(c_h, 2),
        "bones": sum(1 for b in c_rig.data.bones if b.use_deform),
        "drift_mm": c_drift, "drift_permille_h": c_drift_pm, "weights": c_ws,
        "simple_drivers": c_sim_ok, "drivers": c_ndrv,
    }
    print("[bench] D preset_custom", json.dumps(results["preset_custom"]), flush=True)
    if p_joint_imgs and p_posed_imgs:
        bl._save(_stack_rows(bl._row(p_joint_imgs), bl._row(p_posed_imgs)), os.path.join(OUT, "all_presets_sheet.png"))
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

OUT = sys.argv[sys.argv.index("--") + 1]
# Verify Rigifier is genuinely NOT loaded anywhere in this Blender session!
rigifier_loaded = any("rigifier" in k for k in sys.modules)


def turn_deg(rig, bname):
    p, d = rig.pose.bones[bname], rig.data.bones[bname]
    if p.parent is not None:
        mp = p.parent.matrix.to_3x3().inverted() @ p.matrix.to_3x3()
        mr = d.parent.matrix_local.to_3x3().inverted() @ d.matrix_local.to_3x3()
    else:
        mp, mr = p.matrix.to_3x3(), d.matrix_local.to_3x3()
    q = (mr.inverted() @ mp).to_quaternion()
    q.normalize()
    w = max(-1.0, min(1.0, abs(float(q.w))))
    return round(math.degrees(2.0 * math.acos(w)), 2)


def check_drivers(rig):
    drs = list(rig.animation_data.drivers) if rig.animation_data else []
    return len(drs), all(fc.driver.type != "SCRIPTED" or fc.driver.is_simple_expression for fc in drs), all(fc.driver.is_valid for fc in drs)


def rest_err_mm(rig):
    pb, db = rig.pose.bones, rig.data.bones
    return round(max(
        max((pb[b.name].head - b.head_local).length, (pb[b.name].tail - b.tail_local).length)
        for b in db if b.use_deform
    ) * 1000.0, 4)


report = {"rigifier_loaded": rigifier_loaded}

# 1. Humanoid (male_stylized, 116 drivers: fist, thumb, blink, foot roll)
bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, "addon_free_humanoid.blend"), load_ui=False)
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rigifier" in o)
nd, sim, val = check_drivers(rig)
pb, db = rig.pose.bones, rig.data.bones
pb["c_hand_pose.L"]["fist"] = 1.0
pb["c_head"]["blink"] = 1.0
pb["c_foot_ik.L"]["roll"] = 0.5
rig.update_tag()
bpy.context.view_layer.update()
fist_deg = round(sum(turn_deg(rig, f"index_0{i}.L") for i in (1, 2, 3)), 1)
thumb_deg = round(sum(turn_deg(rig, f"thumb_0{i}.L") for i in (1, 2, 3)), 1)
blink_deg = turn_deg(rig, "eyelid_upper.L")
ankle_mm = round((pb["foot.L"].head - db["foot.L"].head_local).length * 1000.0, 2)
pb["c_hand_pose.L"]["fist"] = 0.0
pb["c_head"]["blink"] = 0.0
pb["c_foot_ik.L"]["roll"] = 0.0
rig.update_tag()
bpy.context.view_layer.update()
r_err = rest_err_mm(rig)
report["humanoid"] = {
    "ok": (not rigifier_loaded and sim and val and 270.0 <= fist_deg <= 315.0 and thumb_deg >= 70.0 and blink_deg >= 35.0 and ankle_mm >= 10.0 and r_err < 0.1),
    "drivers": nd, "all_simple": sim, "all_valid": val,
    "fist_index_deg": fist_deg, "fist_thumb_deg": thumb_deg, "blink_deg": blink_deg,
    "foot_roll_ankle_mm": ankle_mm, "rest_drift_mm": r_err,
}

# 2. Humanoid + Custom Modules (knight with Cloth cape, Hair plume, Spline-IK banner, Servo arms)
km_path = os.path.join(OUT, "addon_free_knight_modules.blend")
if os.path.exists(km_path):
    bpy.ops.wm.open_mainfile(filepath=km_path, load_ui=False)
    kr = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rigifier" in o)
    nd2, sim2, val2 = check_drivers(kr)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    c1 = kr.pose.bones["cape_c02_04"].tail.copy()
    bpy.context.scene.frame_set(20)
    bpy.context.view_layer.update()
    c20 = kr.pose.bones["cape_c02_04"].tail.copy()
    cape_move_mm = round((c20 - c1).length * 1000.0, 2)
    bctl = next(b.name for b in kr.pose.bones if "banner" in b.name and "curl" in b)
    kr.pose.bones[bctl]["curl"] = 1.0
    kr.update_tag()
    bpy.context.view_layer.update()
    banner_deg = turn_deg(kr, "banner_03")
    report["knight_modules"] = {
        "ok": (not rigifier_loaded and sim2 and val2 and cape_move_mm > 50.0 and banner_deg > 5.0),
        "drivers": nd2, "all_simple": sim2, "all_valid": val2,
        "cape_animated_mm": cape_move_mm, "banner_curl_seg_deg": banner_deg,
    }

# 3. Real Artist Creature (Quaternius Wolf, 173 drivers: foot roll + tail curl + leg IK)
wf_path = os.path.join(OUT, "addon_free_wolf.blend")
if os.path.exists(wf_path):
    bpy.ops.wm.open_mainfile(filepath=wf_path, load_ui=False)
    wr = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rigifier" in o)
    nd3, sim3, val3 = check_drivers(wr)
    wpb, wdb = wr.pose.bones, wr.data.bones
    wpb["c_hind_leg_ik.R"]["roll"] = 0.45
    tctl = next(b.name for b in wpb if "tail" in b.name and "curl" in b)
    wpb[tctl]["curl"] = 0.8
    wr.update_tag()
    bpy.context.view_layer.update()
    w_ankle_mm = round((wpb["hind_leg_foot.R"].head - wdb["hind_leg_foot.R"].head_local).length * 1000.0, 2)
    w_tail_deg = turn_deg(wr, "tail_04")
    wpb["c_hind_leg_ik.R"]["roll"] = 0.0
    wpb[tctl]["curl"] = 0.0
    wr.update_tag()
    bpy.context.view_layer.update()
    w_err = rest_err_mm(wr)
    report["creature_wolf"] = {
        "ok": (not rigifier_loaded and sim3 and val3 and w_ankle_mm >= 10.0 and w_tail_deg >= 5.0 and w_err < 0.1),
        "drivers": nd3, "all_simple": sim3, "all_valid": val3,
        "hind_foot_roll_mm": w_ankle_mm, "tail_curl_seg_deg": w_tail_deg, "rest_drift_mm": w_err,
    }

report["ok"] = all(v.get("ok", False) for k, v in report.items() if isinstance(v, dict))
json.dump(report, open(os.path.join(OUT, "report_addon_free.json"), "w"), indent=2)
print("[bench] F addon_free", json.dumps(report), flush=True)
'''


def run_suite_g_godot_engine():
    """Suite G: Real headless Godot 4 engine import verification on exported GLB files."""
    godot_exe = shutil.which("godot") or shutil.which("godot4")
    if not godot_exe:
        return {"error": "godot executable not found on PATH", "ok": False}
    script = os.path.join(REPO, "tools", "godot_verify.gd")
    targets = [
        ("male_stylized_humanoid", os.path.join(REPO, "out", "male_stylized", "export", "character_godot.glb"),
         {"min_humanoid_match": 56, "expect_height_m": (1.5, 2.1)}),
        ("knight_modules", os.path.join(OUT, "knight_modules_godot.glb"),
         {"min_bones": 50, "expect_height_m": (1.8, 2.6)}),
        ("quaternius_wolf", os.path.join(OUT, "quaternius_wolf_godot.glb"),
         {"min_bones": 40}),
        ("quaternius_spider", os.path.join(OUT, "quaternius_spider_godot.glb"),
         {"min_bones": 50}),
        ("khronos_fox_native", os.path.join(OUT, "khronos_fox_godot.glb"),
         {"min_bones": 40}),
        ("khronos_fox_cm_to_metres", os.path.join(OUT, "khronos_fox_cm_godot.glb"),
         {"min_bones": 40, "expect_height_m": (0.75, 0.85), "expect_skel_local_h_m": (0.68, 0.74),
          "expect_skel_world_h_m": (0.68, 0.74), "expect_unit_scale": True, "expect_disp_m": (0.28, 0.33)}),
        ("winged_dragon_preset", os.path.join(OUT, "winged_dragon_godot.glb"),
         {"min_bones": 35}),
        ("octopus_preset", os.path.join(OUT, "octopus_preset_godot.glb"),
         {"min_bones": 50}),
    ]
    out = {}
    all_good = True
    for label, path, req in targets:
        if not os.path.exists(path):
            out[label] = {"skipped": f"missing {path}"}
            continue
        p = subprocess.run(
            [godot_exe, "--headless", "--script", script, "--", path],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        parsed = None
        for ln in (p.stdout + "\n" + p.stderr).splitlines():
            if ln.startswith("GODOT_JSON:"):
                parsed = json.loads(ln[len("GODOT_JSON:"):])
                break
        if parsed is None:
            out[label] = {"ok": False, "error": f"godot exit {p.returncode}", "tail": (p.stdout + p.stderr)[-300:]}
            all_good = False
            continue
        ok = bool(parsed.get("ok"))
        if "min_humanoid_match" in req:
            ok &= parsed.get("humanoid_profile_matched", 0) >= req["min_humanoid_match"]
        if "min_bones" in req:
            ok &= parsed.get("bones", 0) >= req["min_bones"]
        if "expect_height_m" in req:
            lo_h, hi_h = req["expect_height_m"]
            h_m = parsed.get("aabb_size_m", [0, 0, 0])[1]
            ok &= (lo_h <= h_m <= hi_h)
        if "expect_skel_local_h_m" in req:
            lo_sl, hi_sl = req["expect_skel_local_h_m"]
            sl_m = parsed.get("skeleton_local_height_m", 0.0)
            ok &= (lo_sl <= sl_m <= hi_sl)
        if "expect_skel_world_h_m" in req:
            lo_s, hi_s = req["expect_skel_world_h_m"]
            sh_m = parsed.get("skeleton_world_height_m", 0.0)
            ok &= (lo_s <= sh_m <= hi_s)
        if req.get("expect_unit_scale"):
            sc = parsed.get("skeleton_scale", [0, 0, 0])
            ok &= all(abs(float(v) - 1.0) <= 1e-3 for v in sc)
        if "expect_disp_m" in req:
            lo_d, hi_d = req["expect_disp_m"]
            dm = parsed.get("max_bone_displacement_m", 0.0)
            ok &= (lo_d <= dm <= hi_d)
        parsed["ok"] = ok
        out[label] = parsed
        all_good &= ok
        print("[bench] G godot", label, json.dumps(parsed), flush=True)
    return {"ok": all_good, "files": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="a,b,c,d,e,f,g", help="Comma-separated suites to run (a,b,c,d,e,f,g)")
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
        s_af = os.path.join(OUT, "_run_addon_free.py")
        open(s_af, "w", encoding="utf-8").write(ADDON_FREE_RUNNER)
        prof_f = os.path.join(OUT, "profile_f")
        shutil.rmtree(prof_f, ignore_errors=True)
        env_f = dict(os.environ, BLENDER_USER_RESOURCES=prof_f)
        p3 = subprocess.run(
            [BLENDER, "-b", "--factory-startup", "--disable-autoexec",
             "--python", s_af, "--", OUT],
            env=env_f, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
        )
        os.remove(s_af)
        shutil.rmtree(prof_f, ignore_errors=True)
        for ln in (p3.stdout + "\n" + p3.stderr).splitlines():
            if ln.startswith("[bench]") or "Traceback" in ln or "Error" in ln:
                print(ln)

    # 5. Run Suite G (Real headless Godot 4 engine GLB import verification)
    g_rep = run_suite_g_godot_engine() if "g" in want_suites else None

    # 6. Aggregate final product_bench.json with git_head and evals/rig code_hash stamp
    import datetime
    sys.path.insert(0, os.path.join(REPO, "evals", "rig"))
    import run as erun
    p_head = os.path.join(OUT, "report_headless.json")
    rep = json.load(open(p_head, encoding="utf-8")) if os.path.exists(p_head) else {}
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "rigifier", "tools"], cwd=REPO, text=True).strip())
    rep = {
        "git_head": git_head,
        "git_dirty": git_dirty,
        "code_hash": erun.code_hash(),
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **rep,
    }
    rep["depsgraph_cycles"] = len(cycles)
    rep["depsgraph_cycle_lines"] = cycles[:10]
    p_e = os.path.join(OUT, "report_picker_arachnid.json")
    if "e" in want_suites and os.path.exists(p_e):
        rep["suite_e_picker_arachnid"] = json.load(open(p_e, encoding="utf-8"))
    p_f = os.path.join(OUT, "report_addon_free.json")
    if "f" in want_suites and os.path.exists(p_f):
        rep["suite_f_addon_free_reload"] = json.load(open(p_f, encoding="utf-8"))
    if g_rep is not None:
        rep["suite_g_godot_engine_import"] = g_rep

    a_ok = all(v.get("ok", False) for v in rep.get("suite_a_real_humanoids", {}).values() if "skipped" not in v) if "a" in want_suites else True
    b_ok = rep.get("suite_b_face_and_hand_macros", {}).get("ok", False) if "b" in want_suites else True
    c_ok = (rep.get("suite_c_real_asset_modules", {}).get("ok", False) and len(cycles) == 0) if "c" in want_suites else True
    d_ok = all(v.get("ok", False) for v in rep.get("suite_d_real_artist_creatures", {}).values() if "skipped" not in v) if "d" in want_suites else True
    e_ok = rep.get("suite_e_picker_arachnid", {}).get("ok", False) if "e" in want_suites else True
    f_ok = rep.get("suite_f_addon_free_reload", {}).get("ok", False) if "f" in want_suites else True
    g_ok = rep.get("suite_g_godot_engine_import", {}).get("ok", False) if "g" in want_suites else True
    rep["all_ok"] = bool(a_ok and b_ok and c_ok and d_ok and e_ok and f_ok and g_ok)
    json.dump(rep, open(os.path.join(OUT, "product_bench.json"), "w"), indent=2)
    # Clean up temporary per-suite render frames and Blender .blend1 backups
    for td in ("tmp_a", "tmp_b", "tmp_c", "tmp_d"):
        shutil.rmtree(os.path.join(OUT, td), ignore_errors=True)
    for b1 in glob.glob(os.path.join(OUT, "*.blend1")):
        try:
            os.remove(b1)
        except OSError:
            pass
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
        "G_godot_engine_import": g_ok,
    }, indent=2))
    sys.exit(0 if rep["all_ok"] else 1)


if __name__ == "__main__":
    main()
