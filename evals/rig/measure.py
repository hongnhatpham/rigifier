"""Measure one character for the rig suite, inside Blender: rig it with one click and report
everything the cases judge. Run by run.py; writes result.json (and rigged.blend) to OUT.

    blender -b --factory-startup --disable-autoexec --python evals/rig/measure.py -- '{"source": ..., "out": ...}'

source is a fixture .blend (rf_answer in the scene holds true joints for posed variants), or an
artist's rigged model (.glb, or .blend with "artist": true): its own joints and weights are kept
as the answer, its rig is stripped, and the bare meshes are rigged like any other character.
"""

import json
import os
import re
import sys
import time
import traceback

import bpy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
import bl  # noqa: E402  the dev harness: drift, animator check, export round trip
from rigifier import detect, motion, pipeline  # noqa: E402

POSES = ("arms_up", "reach", "squat", "twist")
JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


# Artist rigs: where each family keeps the joints that have one right answer. Neck and head
# placement are conventions, not answers, so they are left out.
def _family(names):
    def has(n):
        return n in names
    if any("mixamorig" in n for n in names):
        p = next(n for n in names if n.endswith("Hips"))[:-4]
        return {f"{j}.{s}": f"{p}{side}{b}" for s, side in (("L", "Left"), ("R", "Right"))
                for j, b in (("shoulder", "Arm"), ("elbow", "ForeArm"), ("wrist", "Hand"), ("hip", "UpLeg"),
                             ("knee", "Leg"), ("ankle", "Foot"))}
    if has("UpperArmL"):  # Quaternius: the foot hangs off the root at the floor, so no ankle answer
        out = {}
        for s in "LR":
            out.update({f"shoulder.{s}": f"UpperArm{s}", f"elbow.{s}": f"LowerArm{s}", f"hip.{s}": f"UpperLeg{s}",
                        f"knee.{s}": f"LowerLeg{s}", f"wrist.{s}": f"Fist{s}" if has(f"Fist{s}") else f"@child:LowerArm{s}"})
        return out
    if has("upperarml"):  # KayKit
        return {f"{j}.{s}": f"{b}{s.lower()}" for s in "LR" for j, b in
                (("shoulder", "upperarm"), ("elbow", "lowerarm"), ("wrist", "wrist"), ("hip", "upperleg"),
                 ("knee", "lowerleg"), ("ankle", "foot"))}
    if has("arm-left"):  # Kenney minis: no elbows or knees
        return {"shoulder.L": "arm-left", "shoulder.R": "arm-right", "hip.L": "leg-left", "hip.R": "leg-right"}
    if has("DEF-Upperarm1.L"):  # Blender Studio (CloudRig)
        return {f"{j}.{s}": f"DEF-{b}.{s}" for s in "LR" for j, b in
                (("shoulder", "Upperarm1"), ("elbow", "Forearm1"), ("wrist", "Hand"), ("hip", "Thigh1"),
                 ("knee", "Shin1"), ("ankle", "Foot"))}
    if has("Skeleton_arm_joint_L__4_"):  # CesiumMan
        return {"shoulder.L": "Skeleton_arm_joint_L__4_", "elbow.L": "Skeleton_arm_joint_L__3_",
                "wrist.L": "Skeleton_arm_joint_L__2_", "shoulder.R": "Skeleton_arm_joint_R",
                "elbow.R": "Skeleton_arm_joint_R__2_", "wrist.R": "Skeleton_arm_joint_R__3_",
                **{f"{j}.{s}": f"leg_joint_{s}_{i}" for s in "LR" for j, i in (("hip", 1), ("knee", 2), ("ankle", 3))}}
    if has("arm_joint_L_1"):  # RiggedFigure
        return {f"{j}.{s}": f"{b}_joint_{s}_{i}" for s in "LR" for j, b, i in
                (("shoulder", "arm", 1), ("elbow", "arm", 2), ("wrist", "arm", 3), ("hip", "leg", 1),
                 ("knee", "leg", 2), ("ankle", "leg", 3))}
    return None


def artist_joints(arm):
    fam = _family({b.name for b in arm.data.bones})
    if fam is None:
        return None
    mw = arm.matrix_world
    out = {}
    for key, name in fam.items():
        if name.startswith("@child:"):
            b = arm.data.bones.get(name[7:])
            b = b.children[0] if b is not None and b.children else None
        else:
            b = arm.data.bones.get(name)
        if b is not None:
            out[key] = list(mw @ b.head_local)
    return out


def load_artist(src, keep_props=None):
    """Import an artist's character, keep its joints and weights, strip its rig. keep_props names
    the props to keep, for kits that attach every weapon at once."""
    if src.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=src)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    skinned = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object in arms
                                                                        for m in o.modifiers)]
    art = max(arms, key=lambda a: sum(1 for m in skinned for md in m.modifiers if md.type == "ARMATURE" and md.object == a))
    art.data.pose_position = "REST"
    if art.animation_data:
        art.animation_data.action = None
    bpy.context.view_layer.update()
    # Props riding on bones (a sword, a shield) stay, as loose pieces a user would bring too.
    props = [o for o in bpy.data.objects if o.type == "MESH" and o not in skinned and o.parent == art
             and o.visible_get() and (keep_props is None or o.name in keep_props)]
    keep = skinned + props
    # Bake the rest pose into each skinned mesh: a glTF mesh can be bound in another pose than the
    # rig's rest (a character resting in a T pose, bound crouching), and the rest pose is the shape
    # a user sees, so it is what gets rigged and what the answer's joints fit.
    dg = bpy.context.evaluated_depsgraph_get()
    for o in skinned:
        rest = np.empty(len(o.data.vertices) * 3)
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        if len(me.vertices) == len(o.data.vertices):
            me.vertices.foreach_get("co", rest)
            raw = np.empty(len(o.data.vertices) * 3)
            o.data.vertices.foreach_get("co", raw)
            moved = np.abs(rest - raw).max() if len(raw) else 0.0
        else:
            moved = 0.0  # other modifiers change the count: leave it (only seen on studio .blend rigs)
        ev.to_mesh_clear()
        if moved > 1e-4 and not o.data.shape_keys:
            others = [md for md in o.modifiers if md.type != "ARMATURE" and md.show_viewport]
            for md in others:
                md.show_viewport = False
            dg = bpy.context.evaluated_depsgraph_get()
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            me.vertices.foreach_get("co", rest)
            ev.to_mesh_clear()
            o.data.vertices.foreach_set("co", rest)
            o.data.update()
            for md in others:
                md.show_viewport = True
    answer = artist_joints(art)
    bones, Wart = bl._artist_weights(skinned, art)
    aseg = [(np.array(art.matrix_world @ art.data.bones[n].head_local),
             np.array(art.matrix_world @ art.data.bones[n].tail_local)) for n in bones]
    hops = bl._hops(art, bones)
    for o in keep:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        for md in list(o.modifiers):
            if md.type == "ARMATURE":
                o.modifiers.remove(md)
        o.vertex_groups.clear()
        if o.data.shape_keys and o.data.shape_keys.animation_data:
            o.data.shape_keys.animation_data_clear()
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    return keep, answer, (bones, Wart, aseg, hops)


def stretch(rig, meshes, height):
    """Per test pose: edges stretched past 2.5x (per mille), the worst stretch, and tears: edges
    stretched past 3x that end up long enough to see (0.4% and 1% of height), with where the
    longest one starts at rest (as a share of height) and the bones that move its ends."""
    ctx = bpy.context
    keys, poses = motion.start(ctx, rig)
    hidden = []
    for m in meshes:
        for md in m.modifiers:
            if md.type in ("SUBSURF", "MULTIRES") and md.show_viewport:
                md.show_viewport = False
                hidden.append(md)

    def mesh_edges():
        """Vertices (world), edges, each vertex's mesh, and for edges shared by two faces the two
        faces' normals (to see the skin fold)."""
        dg = ctx.evaluated_depsgraph_get()
        P, E, owner, N1, N2 = [], [], [], [], []
        off = 0
        for i, m in enumerate(meshes):
            me = m.evaluated_get(dg).to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ np.array(m.matrix_world)[:3, :3].T + np.array(m.matrix_world)[:3, 3]
            e = np.empty(len(me.edges) * 2, np.int64)
            me.edges.foreach_get("vertices", e)
            fn = np.empty(len(me.polygons) * 3)
            me.polygons.foreach_get("normal", fn)
            fn = fn.reshape(-1, 3)
            le = np.empty(len(me.loops), np.int64)
            me.loops.foreach_get("edge_index", le)
            tot = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("loop_total", tot)
            lp = np.repeat(np.arange(len(me.polygons)), tot)
            order = np.argsort(le, kind="stable")
            le, lp = le[order], lp[order]
            first = np.searchsorted(le, np.arange(len(me.edges)))
            count = np.bincount(le, minlength=len(me.edges))
            two = np.flatnonzero(count == 2)
            N1.append(fn[lp[first[two]]])
            N2.append(fn[lp[first[two] + 1]])
            P.append(co)
            E.append(e.reshape(-1, 2) + off)
            owner.append(np.full(len(co), i))
            off += len(co)
            m.evaluated_get(dg).to_mesh_clear()
        return (np.concatenate(P), np.concatenate(E), np.concatenate(owner),
                np.concatenate(N1) if N1 else np.zeros((0, 3)), np.concatenate(N2) if N2 else np.zeros((0, 3)))

    def fold(n1, n2):
        return np.degrees(np.arccos(np.clip((n1 * n2).sum(1), -1.0, 1.0)))

    ctx.scene.frame_set(keys[0])
    ctx.view_layer.update()
    P0, E, owner, A1, A2 = mesh_edges()
    L0 = np.maximum(np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1), 1e-9)
    F0 = fold(A1, A2)
    res = {}
    for f, kind in zip(keys, poses):
        if kind == "rest":
            continue
        ctx.scene.frame_set(f)
        ctx.view_layer.update()
        P, E2, _, B1, B2 = mesh_edges()
        if len(P) != len(P0):
            res[kind] = {"error": "vertex count changed while posing"}
            continue
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        r = L / L0
        torn = r > 3.0
        out = {"stretched_permille": round(float((r > 2.5).mean() * 1000), 2), "worst": round(float(r.max()), 1),
               "tears": int((torn & (L > 0.004 * height)).sum()), "big_tears": int((torn & (L > 0.01 * height)).sum())}
        # Crumpled skin: edges whose fold sharpens by more than 40 degrees from rest.
        grow = fold(B1, B2) - F0 if len(F0) == len(B1) else np.zeros(0)
        out["folds_permille"] = round(float((grow > 40).mean() * 1000), 2) if len(grow) else 0.0
        if out["tears"]:
            i = int(np.argmax(np.where(torn, L, 0)))
            a, b = E[i]
            m = meshes[owner[a]]
            names = {g.index: g.name for g in m.vertex_groups}
            base = sum(len(x.data.vertices) for x in meshes[:owner[a]])

            def top(v):
                vv = m.data.vertices[v - base] if v - base < len(m.data.vertices) else None
                return sorted(((round(g.weight, 2), names[g.group]) for g in vv.groups), reverse=True)[:3] if vv else []

            out["longest_tear"] = {"at": [round(c / height, 3) for c in P0[a]], "length": round(float(L[i] / height), 4),
                                   "ratio": round(float(r[i]), 1), "mesh": m.name, "bones": [top(a), top(b)]}
        res[kind] = out
    for md in hidden:
        md.show_viewport = True
    motion.stop(ctx, rig)
    return res


def joint_errors(meshes, answer):
    """Detected joints against the answer, as a share of height."""
    V, T = detect.gather(meshes, bpy.context.evaluated_depsgraph_get())
    J, info = detect.detect(V, T)
    H = info["height"]
    errs = {k: round(float(np.linalg.norm(np.array(J[k]) - np.array(p))) / H, 4) for k, p in answer.items() if k in J}
    missing = sorted(k for k in answer if k not in J)
    return {"mean": round(float(np.mean(list(errs.values()))), 4) if errs else None,
            "max": max(errs.items(), key=lambda kv: kv[1]) if errs else None, "errors": errs, "missing": missing}


def answer_from_variant():
    """Posed variants store where the source rig's deform bones sat (by role); keep the joints."""
    ans = bpy.context.scene.get("rf_answer")
    if not ans:
        return None
    of = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip", "shin": "knee", "foot": "ankle"}
    out = {}
    for role, p in json.loads(ans).items():
        base, _, side = role.partition(".")
        if base in of and side:
            out[f"{of[base]}.{side}"] = p
    return out


def weight_agreement(rig, meshes, artist):
    """Our weights against the artist's, per vertex, each of our bones standing for the artist bone
    nearest its middle: how often the main bone agrees, the weight that differs, and bleed (weight
    on bones two or more steps from the artist's main bone)."""
    bones, Wart, aseg, hops = artist
    ours = [b.name for b in rig.data.bones if b.use_deform and b.get("rf_role") != "root"]
    rmw = rig.matrix_world

    def seg_dist(p, h, t):
        d = t - h
        return np.linalg.norm(p - (h + np.clip((p - h) @ d / max(d @ d, 1e-12), 0, 1) * d))

    to_art = {}
    for n in ours:
        b = rig.data.bones[n]
        mid = np.array(rmw @ ((b.head_local + b.tail_local) / 2))
        to_art[n] = int(np.argmin([seg_dist(mid, h, t) for h, t in aseg]))
    err, match, bleed, nv = 0.0, 0, 0, 0
    for m in meshes:
        if m.name not in Wart:
            continue
        W = np.zeros((len(m.data.vertices), len(bones)))
        gi = {g.index: g.name for g in m.vertex_groups}
        for v in m.data.vertices:
            for g in v.groups:
                nm = gi[g.group]
                if nm in to_art:
                    W[v.index, to_art[nm]] += g.weight
        s = W.sum(1, keepdims=True)
        W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
        A = Wart[m.name]
        ok = A.sum(1) > 0
        err += 0.5 * np.abs(W[ok] - A[ok]).sum()
        match += int((W[ok].argmax(1) == A[ok].argmax(1)).sum())
        far = hops[A[ok].argmax(1)] >= 2
        bleed += int(((W[ok] >= 0.05) & far).any(1).sum())
        nv += int(ok.sum())
    return {"dominant_match": round(match / max(nv, 1), 3), "weight_error": round(err / max(nv, 1), 3),
            "bleed": round(bleed / max(nv, 1), 4), "vertices": nv}


def main():
    a = json.loads(sys.argv[sys.argv.index("--") + 1])
    out = a["out"]
    os.makedirs(out, exist_ok=True)
    res = {"source": a["source"]}
    artist = None
    try:
        if a.get("artist"):
            meshes, answer, artist = load_artist(a["source"], a.get("props"))
        else:
            bpy.ops.wm.open_mainfile(filepath=a["source"], load_ui=False)
            meshes = [o for o in bpy.data.objects if o.type == "MESH"]
            answer = answer_from_variant()
        if answer:
            try:
                res["joints"] = joint_errors(meshes, answer)
            except Exception as e:  # noqa: BLE001
                res["joints"] = {"error": f"{type(e).__name__}: {e}"}
        # One click: nothing selected, so Rig Character takes every visible mesh.
        for o in bpy.context.view_layer.objects:
            if o is not None:  # removed objects leave empty entries here
                o.select_set(False)
        bpy.context.view_layer.objects.active = None
        import rigifier
        rigifier.register()  # the real Rig Character button, as a user presses it
        t0 = time.time()
        got = bpy.ops.rigifier.rig()
        rig = next((o for o in bpy.data.objects if pipeline.is_rig(o)), None)
        if "FINISHED" not in got or rig is None:
            raise RuntimeError("Rig Character did not make a rig (its report is in the log)")
        summary = rig.get("rf_summary", "").split("\n")
        res["seconds"] = round(time.time() - t0, 1)
        res["summary"] = summary
        meshes = pipeline.skinned_meshes(rig)
        height = float(rig["rf_height"])
        res["weights"] = bl.weight_stats(meshes)
        res["drift"] = bl.rest_drift(rig)
        res["stretch"] = stretch(rig, meshes, height)
        res["animator"] = bl.animator_check(rig)
        if artist:
            res["artist_weights"] = weight_agreement(rig, meshes, artist)
        blend = os.path.join(out, "rigged.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        if a.get("export", True):
            bl.do_export({"blend": blend, "out": out, "engines": ["UNITY", "UNREAL", "GODOT"], "motion": True})
            exp = json.load(open(os.path.join(out, "export.json")))
            res["export"] = {e: v["check"].get("pose_error_mm") for e, v in exp.items()}
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["trace"] = traceback.format_exc()[-2000:]
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)


main()
