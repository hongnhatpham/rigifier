"""Inside Blender: posed copies of artist-rigged suite characters (make_cases.POSED), so the visible
suite holds arms-down and A-pose bodies like the ones game minis and base meshes ship in.

Each copy is posed with the artist's own weights: each arm (the deform bones past the shoulder)
turns about its shoulder joint, in the plane of the arm and the vertical, until the upper arm points
the set angle below level, and every point moves by its share of weight on those bones (linear blend
skinning, what the armature modifier does for that turn; production rigs drive their deform bones
through constraints, so turning one bone would move nothing). The posed mesh is the copy's rest mesh,
the rig is removed, and the posed artist joints are kept as the answer in scene["rf_answer"] by
role, as the fixture variants keep theirs.

    python tools/dev.py posed [NAME ...]        (writes RIGIFIER_TESTDATA/posed/NAME.blend and NAME.png)

A dev fixture can be posed the same way by Rigifier's own rig of it (make_cases.POSED_FIXTURES, from
`tools/dev.py rig BASE`): the variants' arms-down pose bends the forearms in, which crossed the
wide-hipped female's hands in front of her; its copy goes to RIGIFIER_TESTDATA/fixtures/.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (REPO, os.path.join(REPO, "tools"), HERE):
    sys.path.insert(0, p)
import make_cases  # noqa: E402
import measure  # noqa: E402

ROLE_OF = {"shoulder": "upperarm", "elbow": "forearm", "wrist": "hand", "hip": "thigh", "knee": "shin",
           "ankle": "foot"}
# Rigs with no joint answer whose arms still pose (the Quaternius mechs): the bones that say where
# the arm is, for posing only.
ARMS_ONLY = {"UpperArm.L": {"shoulder.L": "UpperArm.L", "elbow.L": "LowerArm.L",
                            "shoulder.R": "UpperArm.R", "elbow.R": "LowerArm.R"}}


def load(src, keep_props):
    """The artist's character at rest, its rig, and the meshes to keep."""
    if src.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=src)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    skinned = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object in arms
                                                                        for m in o.modifiers)]
    art = max(arms, key=lambda a: sum(1 for m in skinned for md in m.modifiers if md.type == "ARMATURE" and md.object == a))
    if art.animation_data:
        art.animation_data.action = None
    art.data.pose_position = "REST"
    bpy.context.view_layer.update()
    props = [o for o in bpy.data.objects if o.type == "MESH" and o not in skinned and o.parent == art
             and o.visible_get() and (keep_props is None or o.name in keep_props)]
    return art, skinned, props


def weights(m, deform):
    """The mesh's weights on the rig's deform bones, normalized per point: {bone: (n,) array}."""
    gi = {g.index: g.name for g in m.vertex_groups if g.name in deform}
    W = {n: np.zeros(len(m.data.vertices)) for n in gi.values()}
    for v in m.data.vertices:
        for g in v.groups:
            n = gi.get(g.group)
            if n is not None and g.weight > 0:
                W[n][v.index] = g.weight
    tot = sum(W.values()) if W else np.zeros(len(m.data.vertices))
    return {n: np.divide(w, tot, out=np.zeros_like(w), where=tot > 0) for n, w in W.items()}


def world(m):
    co = np.empty(len(m.data.vertices) * 3)
    m.data.vertices.foreach_get("co", co)
    mw = np.array(m.matrix_world)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def arm_bones(art, fam, s, S, d, out_dir, reach, height):
    """The bones of one arm: the shoulder bone and everything under it in the rig's own tree, and
    the deform bones lying along the arm (a rig whose deform bones hang off mechanism bones, Rigify's
    fingers): past the shoulder joint S along d, out to its side (out_dir, away from the other
    shoulder), within `reach` of it and near the arm's line (a clavicle starts inside; a hip or a leg is off the line)."""
    top = art.data.bones[fam[f"shoulder.{s}"]]
    out = {top.name} | {c.name for c in top.children_recursive}
    mw = art.matrix_world
    tol = 0.01 * height
    for b in art.data.bones:
        if not b.use_deform:
            continue
        ends = [np.array(mw @ b.head_local), np.array(mw @ b.tail_local)]
        if all(-tol <= (p - S) @ d <= reach and (p - S) @ out_dir >= -tol
               and np.linalg.norm((p - S) - ((p - S) @ d) * d) <= 0.3 * reach for p in ends):
            out.add(b.name)
    return out


def main():
    a = json.loads(sys.argv[sys.argv.index("--") + 1])
    os.makedirs(a["out"], exist_ok=True)
    for name in a["names"]:
        fixture = name in make_cases.POSED_FIXTURES
        if fixture:  # a dev fixture, posed by Rigifier's own rig of it (tools/dev.py rig BASE)
            base, below = make_cases.POSED_FIXTURES[name]
            art, skinned, props = load(os.path.join(a["rigged"], base, "rigged.blend"), None)
            known = {f"{measure.JOINT_OF_ROLE[r]}.{s}": b.name for b in art.data.bones if b.use_deform
                     for r, _, s in [b.get("rf_role", "").partition(".")] if r in measure.JOINT_OF_ROLE and s}
        else:
            base, below = make_cases.POSED[name]
            src, _, _, keep_props = make_cases.CHARACTERS[base]
            art, skinned, props = load(os.path.join(a["data"], src), keep_props)
            known = measure._family({b.name for b in art.data.bones})
        bones = {b.name for b in art.data.bones}
        fam = known or next(v for k, v in ARMS_ONLY.items() if k in bones)
        mw = art.matrix_world

        def joint(key):
            n = fam.get(key)
            if n is None:
                return None
            if n.startswith("@child:"):
                b = art.data.bones.get(n[7:])
                b = b.children[0] if b is not None and b.children else None
            else:
                b = art.data.bones.get(n)
            return None if b is None else np.array(mw @ b.head_local)

        deform = {b.name for b in art.data.bones if b.use_deform} or bones
        P = {m: world(m) for m in skinned}
        W = {m: weights(m, deform) for m in skinned}
        height = float(max(p[:, 2].max() for p in P.values()) - min(p[:, 2].min() for p in P.values()))
        turn, was, chain_of = {}, {}, {}
        for s in "LR":
            S = joint(f"shoulder.{s}")
            out_dir = S - joint(f"shoulder.{'R' if s == 'L' else 'L'}")
            out_dir[2] = 0.0
            out_dir /= np.linalg.norm(out_dir)
            E = joint(f"elbow.{s}")
            if E is None:  # no elbow (Kenney minis): toward the middle of the arm's own skin
                own = {c.name for c in art.data.bones[fam[f"shoulder.{s}"]].children_recursive} | {fam[f"shoulder.{s}"]}
                pts = np.concatenate([P[m][sum((W[m].get(n, 0) for n in own), np.zeros(len(P[m]))) >= 0.5]
                                      for m in skinned])
                E = pts.mean(0)
            d = (E - S) / np.linalg.norm(E - S)
            a0 = math.degrees(math.asin(max(-1.0, min(1.0, -d[2]))))
            axis = np.cross(d, (0, 0, -1.0))
            R = np.array(Matrix.Rotation(math.radians(below - a0), 3, Vector(axis / np.linalg.norm(axis))))
            turn[s] = (S, R)
            was[s] = round(a0, 1)
            chain_of[s] = arm_bones(art, fam, s, S, d, out_dir, 3.2 * float(np.linalg.norm(E - S)), height)
        # Every point moves by its weight on each arm's bones.
        for m in skinned:
            p = P[m].copy()
            for s, (S, R) in turn.items():
                w = sum((W[m].get(n, 0) for n in chain_of[s]), np.zeros(len(p)))
                p += w[:, None] * (((P[m] - S) @ R.T + S) - P[m])
            if m.data.shape_keys:
                m.shape_key_clear()
            local = (p - np.array(m.matrix_world)[:3, 3]) @ np.linalg.inv(np.array(m.matrix_world)[:3, :3]).T
            m.data = m.data.copy()
            m.data.vertices.foreach_set("co", local.ravel())
            m.data.update()
        # The answer: arm joints turn with their arm.
        answer = {}
        for key in fam:
            p = joint(key)
            if p is None:
                continue
            j, s = key.split(".")
            if j in ("elbow", "wrist"):
                S, R = turn[s]
                p = (p - S) @ R.T + S
            answer[f"{ROLE_OF[j]}.{s}"] = [float(c) for c in p]
        # Props on an arm bone turn with it; then the rig and everything not kept goes.
        where = {}
        for o in skinned + props:
            M = o.matrix_world.copy()
            for s, (S, R) in turn.items():
                if o.parent_type == "BONE" and o.parent_bone in chain_of[s]:
                    T = Matrix.Translation(Vector(S)) @ Matrix(R.tolist()).to_4x4() @ Matrix.Translation(Vector(-S))
                    M = T @ M
            where[o] = M
        for o in skinned + props:
            o.parent = None
            o.matrix_world = where[o]
            for md in list(o.modifiers):
                if md.type == "ARMATURE":
                    o.modifiers.remove(md)
            o.vertex_groups.clear()  # the artist's weights would hand the rigger the answer
        keep = set(skinned + props)
        for o in list(bpy.data.objects):
            if o not in keep:
                bpy.data.objects.remove(o, do_unlink=True)
        for coll in (bpy.data.armatures, bpy.data.actions):
            for item in list(coll):
                coll.remove(item)
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        bpy.context.scene.pop("rf_answer", None)
        if known:
            bpy.context.scene["rf_answer"] = json.dumps(answer)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(a["fixtures"] if fixture else a["out"], name + ".blend"),
                                    compress=True)
        if a.get("shots", True):
            shot(os.path.join(a["out"], name + ".png"))
        print(f"[posed] {name}: arms from {was} to {below} degrees below level "
              f"({len(chain_of['L'])} bones each side), "
              f"{sum(len(o.data.vertices) for o in bpy.data.objects if o.type == 'MESH')} points", flush=True)


def shot(path):
    """Front and side views of the copy, side by side."""
    import bl
    objs = [o for o in bpy.data.objects if o.type == "MESH"]
    pts = np.array([o.matrix_world @ Vector(c) for o in objs for c in o.bound_box])
    lo, hi = pts.min(0), pts.max(0)
    for o in objs:
        o.color = (0.75, 0.72, 0.68, 1)
    views = []
    for v in ("front", "side"):
        bl._camera(v, lo, hi, 700)
        f = path[:-4] + f"_{v}.png"
        bl._render(f)
        views.append(bl._load(f))
        os.remove(f)
    bl._save(bl._row(views), path)
    bpy.data.objects.remove(bpy.context.scene.camera, do_unlink=True)


if __name__ == "__main__":
    main()
