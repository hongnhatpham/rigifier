"""Skin weights that hold up on real-world meshes.

Blender's bone heat gives smooth weights but fails on seams, holes, loose pieces, layered clothes
and small scales. This wraps it:

1. weld every object into one solve mesh, so texture seams stop splitting the surface;
2. split it into pieces and test which ones have bones inside: those are the body;
3. solve the body with bone heat at a safe size (in an A pose when arms hang or legs press
   together), fit its blends to practice poses (fit.py), and re-solve any piece that fails on a
   watertight voxel copy; clothes modelled around it (trousers, shoes) take the weights of the skin
   under them;
4. give every other piece (eyes, clothes, props) the weights of the body surface nearest to it,
   and make small ones follow a single bone so they stay rigid;
5. keep at most `max_influences` weights a vertex (4 for game engines), and never leave a vertex
   without one.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import fit
from .skeleton import ROLE, helper

# Build animates faces appearing (at the first frame it shows none): the rest shape is all of them.
HIDE_WHILE_SOLVING = {"SUBSURF", "MULTIRES", "ARMATURE", "BUILD"}
METHOD = "heat"  # "heat": Blender's bone heat; "voxel": distance through the body (voxel_skin)
SMOOTH = 4  # weight smoothing passes over a body of typical density (edges ~0.8% of its height)
EDGE = 0.0077  # that typical edge length, as a share of height
LIGHT = 30000  # bodies with more points are solved on a decimated copy this size
WEIGHT_STEPS = 4096  # A power of two keeps normalized vertex groups exact in Blender's floats.
JUMP = 0.5  # weight change across one edge of a loose piece past which it is eased
LAYER_JUMP = 0.25  # and of a garment (eased with two rings round it)
TRACE = None  # a list to record (step, arrays) in after each skinning step (tools/dev.py repeat)


def _trace(step, *arrays):
    if TRACE is not None:
        TRACE.append((step, [np.array(a) for a in arrays]))


class SkinReport:
    def __init__(self):
        self.lines: list[str] = []
        self.t0 = time.time()

    def add(self, msg):
        self.lines.append(msg)

    def done(self):
        self.add(f"skinned in {time.time() - self.t0:.1f} s")
        return self.lines


# --- mesh plumbing -----------------------------------------------------------------------------


def _evaluated(ob, depsgraph):
    """World-space vertices and triangles of ob before subdivision and armature."""
    hidden = []
    for m in ob.modifiers:
        if m.type in HIDE_WHILE_SOLVING and m.show_viewport:
            m.show_viewport = False
            hidden.append(m)
    try:
        depsgraph.update()
        ev = ob.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(ev.matrix_world)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        t = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        ev.to_mesh_clear()
    finally:
        for m in hidden:
            m.show_viewport = True
        depsgraph.update()
    return co, t.reshape(-1, 3)


def _original_verts(ob):
    n = len(ob.data.vertices)
    co = np.empty(n * 3, np.float64)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(ob.matrix_world)
    return co @ mw[:3, :3].T + mw[:3, 3]


def mesh_object(context, name, V, T):
    """A temporary mesh object from arrays, linked to the scene, identity transform."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    me.loops.add(len(T) * 3)
    me.loops.foreach_set("vertex_index", np.asarray(T, np.int32).ravel())
    me.polygons.add(len(T))
    me.polygons.foreach_set("loop_start", np.arange(0, len(T) * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me)
    context.scene.collection.objects.link(ob)
    return ob


def _remove(ob):
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if me and me.users == 0:
        bpy.data.meshes.remove(me)


def borders(n, T):
    """Mask of the n vertices on an open border: an edge only one triangle uses."""
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    m = np.zeros(n, bool)
    m[u[cnt == 1] // n] = True
    m[u[cnt == 1] % n] = True
    return m


def weld(V, T, tol, group=None, only=None):
    """Merge vertices closer than about tol (within the same `group`, if given; only those in the
    mask `only`, if given).

    Returns welded V, T, the old->new index map and a mask of triangles that stay valid. Rounded,
    not floored: a mirrored mesh's halves meet at x = 0, which flooring makes a cell border, so
    the seam's twin points (+0 and -0) would never merge and the seam would open."""
    key = np.round(V / tol).astype(np.int64)
    if group is not None:
        key = np.concatenate([np.asarray(group, np.int64)[:, None], key], 1)
    if only is not None:  # the rest keep a key of their own
        key = np.concatenate([np.where(only, -1, np.arange(len(V)))[:, None], key], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Vw = V[first]
    Tw = inv[T]
    ok = (Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 0] != Tw[:, 2])
    return Vw, Tw, inv, ok


def islands(context, V, T):
    """Connected piece label per vertex, using Geometry Nodes' native Mesh Island."""
    ob = mesh_object(context, "rf_islands", V, T)
    ng = bpy.data.node_groups.new("rf_islands", "GeometryNodeTree")
    try:
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gi = ng.nodes.new("NodeGroupInput")
        go = ng.nodes.new("NodeGroupOutput")
        isl = ng.nodes.new("GeometryNodeInputMeshIsland")
        store = ng.nodes.new("GeometryNodeStoreNamedAttribute")
        store.data_type = "INT"
        store.domain = "POINT"
        store.inputs["Name"].default_value = "rf_island"
        ng.links.new(gi.outputs[0], store.inputs["Geometry"])
        ng.links.new(isl.outputs["Island Index"], store.inputs["Value"])
        ng.links.new(store.outputs["Geometry"], go.inputs[0])
        ob.modifiers.new("islands", "NODES").node_group = ng
        dg = context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        att = ev.data.attributes["rf_island"]
        lab = np.empty(len(ev.data.vertices), np.int64)
        att.data.foreach_get("value", lab)
        if len(lab) != len(V):
            raise RuntimeError("island count mismatch")
        return lab
    except Exception:  # noqa: BLE001 - older Blender or renamed sockets: fall back to numpy
        return components(len(V), T)
    finally:
        _remove(ob)
        bpy.data.node_groups.remove(ng)


def components(n, T):
    """Connected piece label per vertex (min-label propagation with pointer jumping)."""
    lab = np.arange(n)
    if len(T) == 0:
        return lab
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    e = e[np.argsort(e[:, 0], kind="stable")]
    src, starts = np.unique(e[:, 0], return_index=True)
    while True:
        new = lab.copy()
        new[src] = np.minimum(new[src], np.minimum.reduceat(lab[e[:, 1]], starts))
        while True:
            jumped = new[new]
            if (jumped == new).all():
                break
            new = jumped
        if (new == lab).all():
            return lab
        lab = new


# --- weights -----------------------------------------------------------------------------------


FAR = np.array([1e9, 1e9, 1e9])
FACE_LITE = ("jaw", "eyelid_upper", "eyelid_lower")


def _face_lite_role(role) -> bool:
    return str(role).partition(".")[0] in FACE_LITE


def _bone_segments(rig, names):
    """World (head, tail) per bone. The shoulder helper lies over the upper arm's first stretch; for
    the tests that look for the nearest bone or bones inside a piece it is not there (far off), or
    it would change which garment walls count as linings and which pieces hold one bone."""
    mw = rig.matrix_world
    segs = []
    for n in names:
        b = rig.data.bones[n]
        role = str(b.get(ROLE, ""))
        if role.startswith(("upperarm_swing", "upperarm_twist")) or _face_lite_role(role):
            segs.append((FAR, FAR + 1.0))
            continue
        segs.append((np.array(mw @ b.head_local), np.array(mw @ b.tail_local)))
    return segs


def nearest_bone(P, segs):
    best = np.full(len(P), np.inf)
    owner = np.zeros(len(P), int)
    for i, (h, t) in enumerate(segs):
        d = t - h
        f = np.clip(((P - h) @ d) / max(d @ d, 1e-12), 0, 1)
        dist = np.linalg.norm(P - (h + f[:, None] * d), axis=1)
        m = dist < best
        best[m] = dist[m]
        owner[m] = i
    return owner


LININGS = []  # faces of linings each heat() call found, for the report
WALL = 0.01  # how thick (share of height) a garment modelled with an inside wall may be
LINING = 0.001  # least share of the surface one stretch of a garment's lining covers
AROUND = 120  # widest gap (degrees) a lining leaves around its bone


def _nearest_on_bones(P, segs):
    """(index of the nearest bone, nearest point on it) for points P."""
    best = np.full(len(P), np.inf)
    near = np.zeros_like(P)
    owner = np.zeros(len(P), int)
    for i, (h, t) in enumerate(segs):
        d = t - h
        c = h + np.clip(((P - h) @ d) / max(d @ d, 1e-12), 0, 1)[:, None] * d
        dist = np.linalg.norm(P - c, axis=1)
        m = dist < best
        best[m], near[m], owner[m] = dist[m], c[m], i
    return owner, near


def _linings(V, T, segs, height):
    """Faces of a shell's inside wall (trousers or a tunic modelled with thickness, one piece with
    the body): each looks at its nearest bone, and just behind it lies the outer wall, looking
    away from that same bone. (Between two fingers or toes a side looks at the neighbour's bone,
    and the wall behind it belongs to its own: not a lining.) Returns a mask over T."""
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    C = V[T].mean(1)
    owner, near = _nearest_on_bones(C, segs)
    away = C - near
    lining = np.zeros(len(T), bool)
    cand = np.flatnonzero(np.einsum("ij,ij->i", fn, away) < 0)
    if len(cand) == 0:
        return lining
    bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    eps, reach = 1e-5 * height, WALL * height
    for f in cand:
        d = Vector(-unit[f])
        loc, _, g, _ = bvh.ray_cast(Vector(C[f]) + d * eps, d, reach)
        if loc is not None and g != f and owner[g] == owner[f] and fn[g] @ away[f] > 0:
            lining[f] = True
    if lining.any():
        # A garment's lining wraps around the bone it lines (a sleeve, a trouser leg, a boot top).
        # The inner side of an arm hanging against the ribs, the skin under a chin and a lighter
        # copy's folded-over edges lie to one side of theirs, eyelids are tiny, and leaving those
        # out of the solve broke bone heat.
        area = 0.5 * np.linalg.norm(fn, axis=1)
        idx = np.flatnonzero(lining)
        lab = components(len(V), T[idx])[T[idx][:, 0]]
        ids, inv = np.unique(lab, return_inverse=True)
        share = np.bincount(inv, weights=area[idx]) / area.sum()
        for k in range(len(ids)):
            m = idx[inv == k]
            j = int(np.bincount(owner[m]).argmax())
            h, t = segs[j]
            u = (t - h) / max(np.linalg.norm(t - h), 1e-12)
            e1 = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            rel = C[m] - h
            ang = np.sort(np.degrees(np.arctan2(rel @ np.cross(u, e1), rel @ e1)))
            gap = float(np.diff(np.r_[ang, ang[0] + 360.0]).max())
            if share[k] < LINING or gap > AROUND:
                lining[m] = False
    return lining


def _project_linings(W, V, T_all, lining, height):
    """Copy outer-wall weights onto interior double-walled lining vertices just behind them."""
    if not lining.any():
        return
    T = T_all[~lining]
    if not len(T):
        return
    own = np.zeros(len(V), bool)
    own[T.ravel()] = True
    loose = np.setdiff1d(np.unique(T_all[lining]), np.flatnonzero(own))
    if not len(loose):
        return
    N = normals(V, T_all)
    bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    eps, reach = 1e-5 * height, WALL * height
    rows, spots, faces, miss = [], [], [], []
    for i in loose:
        d = Vector(-N[i])
        loc, _, f, _ = bvh.ray_cast(Vector(V[i]) + d * eps, d, reach)
        if loc is None:
            miss.append(i)
        else:
            rows.append(i)
            spots.append(loc)
            faces.append(f)
    if rows:
        tri = T[np.array(faces)]
        bc = _barycentric(np.array(spots), V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]])
        W[rows] = bc[:, :1] * W[tri[:, 0]] + bc[:, 1:2] * W[tri[:, 1]] + bc[:, 2:] * W[tri[:, 2]]
    if miss:
        W[miss] = transfer(V, T, W, V[miss])


def heat(context, rig, V, T, names, height):
    """Bone heat weights for a temporary mesh (V, T). Rows are vertices, columns bones in `names`.

    Bone heat leaves out every bone behind a point's surface, and a surface facing a ray hides the
    bone from it: a shell's lining got only the weights seeping in from its hems (a goblin's
    trouser lining carried pelvis and shin and lagged the thigh it lines), and turned outward it
    hid the bones from the outer wall instead. Linings are left out of the solve and take the
    weights of the outer wall just behind them."""
    lining = _linings(V, T, _bone_segments(rig, names), height)
    LININGS.append(int(lining.sum()))
    if not lining.any():
        return _heat(context, rig, V, T, names, height)
    T_all, T = T, T[~lining]
    W = _heat(context, rig, V, T, names, height)
    _project_linings(W, V, T_all, lining, height)
    return W


def _heat(context, rig, V, T, names, height):
    """Bone heat on the points some triangle uses (the rest get no weight here). A point on no
    triangle that no bone can see leaves the solve without a solution, and Blender then fails it
    for every bone: with a lining's faces left out, one such point made bone heat fail on a
    goblin's whole body and on its voxel copy alike, and distances to the bones shattered it."""
    used = np.unique(T)
    if len(used) == len(V):
        return _heat_used(context, rig, V, T, names, height)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    W = np.zeros((len(V), len(names)), np.float64)
    W[used] = _heat_used(context, rig, V[used], remap[T], names, height)
    return W


def _heat_parts(context, rig, V, T, names, height):
    """Bone heat on each connected part of the mesh alone; a part that fails too keeps no weight.
    The last try before distances to the bones: a small closed shell that no bone can see from
    inside (left by a lining's faces taken out, or a bubble in a voxel copy) has no solution, and
    Blender then fails every bone of the whole solve. Whether a bone passed through such a shell
    turned on a goblin's knee 2 mm further back: bone heat failed on its body and on a voxel copy
    alike, and distances to the bones shattered it. Each part keeps its own solve, so a body built
    of separate pieces (a skeleton's bones) keeps each piece on the bone inside it."""
    from .detect import _components
    W = np.zeros((len(V), len(names)), np.float64)
    lab = _components(len(V), T)[T[:, 0]]
    cut = _legs_from_trunk(context, rig, V, T, names, height)  # once for the whole mesh, not per part
    try:
        for part in np.unique(lab):
            Tp = T[lab == part]
            used = np.unique(Tp)
            remap = np.full(len(V), -1, np.int64)
            remap[used] = np.arange(len(used))
            W[used] = _heat_on(context, cut or rig, V[used], remap[Tp], names, height)
    finally:
        _drop(cut)
    return W


def _seat(rig):
    """The pelvis pivots at the hip line but its skin extends to the seat below it."""
    h = rig.data.bones["pelvis"].head_local.copy()
    h.z = min(h.z, rig.get("rf_seat_z", h.z))
    return rig.matrix_world @ h


def _legs_from_trunk(context, rig, V, T, names, height):
    """A copy of the rig's bones for bone heat with each thigh starting where its leg leaves the
    trunk, or None when the thighs start there already.

    A hip joint lies inside the trunk, well above the crotch, and bone heat gives skin to the bone
    nearest in sight: a thigh bone drawn from the joint took the belly's front and the seat (both
    thighs two thirds of the skin between the hips, twice their share with the thigh starting at
    the crotch), a sat-down thigh tore the belt's front, and a hand resting by the groin took the
    thigh's weight. The joint still turns the leg; only the solve sees the shorter bone.

    Not on a coarse mesh: _hip_tops takes the thigh off its skin above the joint, and its few
    rings between crotch and joint need the thigh's whole share (a very low-poly body's sit
    stretched 7 per mille of its edges past 2.5x without it)."""
    if "pelvis" not in names or "pelvis" not in rig.data.bones:
        return None
    if float(np.linalg.norm(V[T[:, 0]] - V[T[:, 1]], axis=1).mean()) > 1.5 * EDGE * height:
        return None
    mw = rig.matrix_world
    heads = {n: np.array(mw @ rig.data.bones[n].head_local) for n in names}
    tails = {n: np.array(mw @ rig.data.bones[n].tail_local) for n in names}
    heads["pelvis"] = np.array(_seat(rig))
    base, cut = heads["pelvis"][2], False
    for s in ("L", "R"):
        n = f"thigh.{s}"
        if n not in heads:
            continue
        h, t = heads[n], tails[n]
        if h[2] - base > 0.01 * height and h[2] > t[2]:
            heads[n] = h + min((h[2] - base) / (h[2] - t[2]), 0.5) * (t - h)
            cut = True
    if not cut:
        return None
    return _armature(context, heads, tails,
                     {n for n in names if helper(rig.data.bones[n].get(ROLE, ""))
                      or _face_lite_role(rig.data.bones[n].get(ROLE, ""))})


def _heat_used(context, rig, V, T, names, height):
    cut = _legs_from_trunk(context, rig, V, T, names, height)
    try:
        return _heat_on(context, cut or rig, V, T, names, height)
    finally:
        _drop(cut)


def _drop(arm_ob):
    """Remove a temporary armature object and its data (None: nothing)."""
    if arm_ob is not None:
        arm = arm_ob.data
        bpy.data.objects.remove(arm_ob, do_unlink=True)
        bpy.data.armatures.remove(arm)


def _heat_on(context, rig, V, T, names, height):
    ob = mesh_object(context, "rf_solve", V, T)
    W = np.zeros((len(V), len(names)), np.float64)
    keep_deform = {b.name: b.use_deform for b in rig.data.bones}
    keep_mw = rig.matrix_world.copy()
    keep_pose = rig.data.pose_position
    try:
        for b in rig.data.bones:  # twist helpers and face-lite bones get their share from rules, not from heat
            role = b.get(ROLE, "")
            b.use_deform = b.name in names and not helper(role) and not _face_lite_role(role)
        rig.data.pose_position = "REST"
        # Bone heat loses precision on small models; solve as if the character were ~15 m tall.
        up = Matrix.Scale(15.0 / max(height, 1e-6), 4)
        ob.matrix_world = up
        rig.matrix_world = up @ keep_mw
        context.view_layer.update()
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        rig.select_set(True)
        context.view_layer.objects.active = rig
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        col = {n: i for i, n in enumerate(names)}
        gi = {g.index: col.get(g.name) for g in ob.vertex_groups}
        for v in ob.data.vertices:
            for g in v.groups:
                j = gi.get(g.group)
                if j is not None:
                    W[v.index, j] = g.weight
        _trace("bone heat in", V, T, np.array([rig.matrix_world @ b.head_local for b in rig.data.bones if b.use_deform]))
        _trace("bone heat out", W)
    finally:
        rig.matrix_world = keep_mw
        rig.data.pose_position = keep_pose
        for b in rig.data.bones:
            b.use_deform = keep_deform[b.name]
        _remove(ob)
        # Meshes already parented to the rig (a re-skin) would keep the scaled-up world matrix until
        # the next update, and weights carried over to their own points would land far off.
        context.view_layer.update()
    return W


def decimated(context, V, T, ratio):
    """A lighter copy of (V, T) that keeps its shape. Unlike a voxel copy, surfaces that touch (an
    arm hanging against the body) stay apart, so bone heat does not spread across them."""
    ob = mesh_object(context, "rf_light", V, T)
    try:
        mod = ob.modifiers.new("light", "DECIMATE")
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        dg = context.evaluated_depsgraph_get()
        me = ob.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        Vp = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", Vp)
        Tp = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", Tp)
        ob.evaluated_get(dg).to_mesh_clear()
    finally:
        _remove(ob)
    _trace("lighter copy", Vp, Tp)
    return Vp.reshape(-1, 3), Tp.reshape(-1, 3)


def voxel_copy(context, V, T, size):
    """A watertight remesh of (V, T): every hole, overlap and loose piece becomes one surface."""
    ob = mesh_object(context, "rf_voxel", V, T)
    try:
        mod = ob.modifiers.new("voxel", "REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = size
        mod.adaptivity = 0.0
        dg = context.evaluated_depsgraph_get()
        me = ob.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        nv = len(me.vertices)
        Vp = np.empty(nv * 3)
        me.vertices.foreach_get("co", Vp)
        Tp = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", Tp)
        ob.evaluated_get(dg).to_mesh_clear()
    finally:
        _remove(ob)
    return Vp.reshape(-1, 3), Tp.reshape(-1, 3)


def transfer(Vs, Ts, Ws, P):
    """Weights at points P from the nearest spot on the surface (Vs, Ts) carrying weights Ws."""
    bvh = BVHTree.FromPolygons(Vs.tolist(), Ts.tolist(), all_triangles=True)
    loc = np.zeros((len(P), 3))
    face = np.full(len(P), -1)
    for i, p in enumerate(P):
        hit = bvh.find_nearest(Vector(p))
        if hit[0] is not None:
            loc[i] = hit[0]
            face[i] = hit[2]
    out = np.zeros((len(P), Ws.shape[1]))
    ok = face >= 0
    tri = Ts[face[ok]]
    bc = _barycentric(loc[ok], Vs[tri[:, 0]], Vs[tri[:, 1]], Vs[tri[:, 2]])
    out[ok] = bc[:, :1] * Ws[tri[:, 0]] + bc[:, 1:2] * Ws[tri[:, 1]] + bc[:, 2:] * Ws[tri[:, 2]]
    return out


def normals(V, T):
    """Area-weighted vertex normals."""
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


_LIGHT_COPY = {}


@bpy.app.handlers.persistent
def clear_proxy(*_):
    _LIGHT_COPY.clear()


def _lighter(context, V, T):
    """Reuse only the last sculpt's geometry. Pins, poses and skin weights are solved afresh."""
    h = hashlib.blake2b(digest_size=16)
    for a in (V, T):
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a))
    key = LIGHT, h.digest()
    if key != _LIGHT_COPY.get("key"):
        clear_proxy()
        mesh = decimated(context, V, T, LIGHT / len(V))
        _LIGHT_COPY.update(key=key, mesh=mesh)
    return _LIGHT_COPY


def _samples(Vs, Ts, P, Tp, k=8):
    """Fade each of the nearest k samples to zero at the next neighbour, avoiding creases
    along the decimated triangles. Opposite-facing points (arm against chest) are skipped."""
    from mathutils.kdtree import KDTree
    kd = KDTree(len(Vs))
    for i, v in enumerate(Vs):
        kd.insert(v, i)
    kd.balance()
    Ns, Np = normals(Vs, Ts), normals(P, Tp)
    idx = np.zeros((len(P), k + 1), np.int32)
    dist = np.zeros((len(P), k + 1))
    for i, p in enumerate(P):
        hits = kd.find_n(p, k + 1)
        for c, (_, j, d) in enumerate(hits):
            idx[i, c], dist[i, c] = j, d
    w = (1.0 - dist[:, :k] / np.maximum(dist[:, k:], 1e-12)) ** 2
    # Fade by how much each neighbour faces the same way, rather than cutting at a right angle: in a
    # crease (the back of the armpit) the cut would flip between neighbouring points and leave noise.
    w *= np.clip(np.einsum("ij,ikj->ik", Np, Ns[idx[:, :k]]), 0.0, None)
    return idx[:, :k].copy(), w


def blend(proxy, Ws, P, Tp):
    """Apply weights from the light mesh to the original sculpt."""
    Vs, Ts = proxy["mesh"]
    if "samples" in proxy:
        idx, w = proxy["samples"]
    else:
        idx, w = _samples(Vs, Ts, P, Tp)
        if idx.nbytes + w.nbytes <= 64 * 1024**2:
            proxy["samples"] = idx, w
    out = np.zeros((len(P), Ws.shape[1]))
    for a in range(0, len(P), 20000):  # in chunks: k rows of weights per point add up fast
        b = slice(a, a + 20000)
        out[b] = np.einsum("ik,ikj->ij", w[b], Ws[idx[b]]) / np.maximum(w[b].sum(1, keepdims=True), 1e-12)
    lost = w.sum(1) <= 0
    if lost.any():  # nothing faced the same way: take the nearest surface after all
        out[lost] = transfer(Vs, Ts, Ws, P[lost])
    return out


def _barycentric(p, a, b, c):
    """Barycentric coordinates of points p in triangles (a, b, c), rows clamped inside."""
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    safe = np.abs(den) > 1e-20
    den = np.where(safe, den, 1.0)
    v = np.where(safe, (d11 * d20 - d01 * d21) / den, 0.0)
    w = np.where(safe, (d00 * d21 - d01 * d20) / den, 0.0)
    bc = np.clip(np.stack([1.0 - v - w, v, w], 1), 0, 1)
    return bc / np.maximum(bc.sum(1, keepdims=True), 1e-12)


def passes(V, T, height):
    """Smoothing passes that blend over the same share of the body at any mesh density: a pass
    reaches one edge further, and blending spreads with the square root of the passes. A coarse
    game mesh gets fewer than SMOOTH: there each edge spans a good part of a limb, and four passes
    carried the clavicle halfway down the upper arm."""
    edge = float(np.linalg.norm(V[T[:, 0]] - V[T[:, 1]], axis=1).mean()) / max(height, 1e-9)
    return int(min(max(1, round(SMOOTH * (EDGE / max(edge, 1e-9)) ** 2)), 80))


def smooth(W, T, iterations, factor=0.5):
    """Average each vertex's weights with its neighbours' a few times.

    Softens the hard lines bone heat leaves across hips, shoulders and knees."""
    if iterations <= 0 or len(T) == 0:
        return W
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    n = len(W)
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    has = deg > 0
    cols = np.flatnonzero(W.any(0))
    for _ in range(iterations):
        for j in cols:
            avg = np.bincount(e[:, 0], weights=W[e[:, 1], j], minlength=n)
            W[has, j] = (1 - factor) * W[has, j] + factor * avg[has] / deg[has]
    return W


def clean(W, k, floor=0.01):
    """Keep the k largest weights per vertex, drop tiny ones, normalise.

    Both cuts subtract what they cut (the next largest weight, then `floor` times the largest), so a bone fades
    out of a vertex's top k instead of dropping out with a step. A step of a few hundredths is
    enough to leave a ledge in the skin where a bone swings far, like the upper arm on the chest."""
    W = W.copy()
    soft = W
    if W.shape[1] > k:
        nxt = -np.partition(-W, k, axis=1)[:, k:k + 1]  # the largest weight that does not fit
        soft = np.maximum(W - nxt, 0.0)
        tied = (soft.sum(1) <= 0) & (W.sum(1) > 0)  # k + 1 equal weights: cut the plain way
        if tied.any():
            idx = np.argpartition(-W[tied], k, axis=1)[:, :k]
            keep = np.zeros_like(W[tied], bool)
            np.put_along_axis(keep, idx, True, axis=1)
            soft[tied] = np.where(keep, W[tied], 0.0)
    W = np.maximum(soft - floor * soft.max(1, keepdims=True).clip(max=1.0), 0.0)
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0)


CLEAN_RINGS = 3  # rings over which a crowded point's bones are ranked together with its neighbours'
CLEAN_FADE = 0.15  # a bone this close (share of the point's largest) above the cut fades out


def clean_together(W, T, k, floor=0.01):
    """clean(), with the bones a crowded point keeps chosen together with its neighbours.

    Where more than k bones meet (the back of the armpit: three spine bones, the clavicle, the
    shoulder helper and the arm), clean() cut each point to its own k largest, so neighbours kept
    different bones and the back-to-arm blend stepped over one edge (generated_tnc: from 0.13 to
    0.24 of the back's share, 37 tears raising the arms; 10 with this). Here a crowded point ranks
    the bones it holds by their weight smoothed over CLEAN_RINGS rings of its surface, so a patch
    drops the same bone, and a bone ranked near the cut fades out (by how far its smoothed weight is
    above the first one cut, over CLEAN_FADE of the point's largest) instead of stepping. Points
    with k bones or fewer are cut as clean() cuts them."""
    tot = W.sum(1, keepdims=True)
    Wn = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    crowded = (Wn > floor).sum(1) > k
    if W.shape[1] <= k or not crowded.any():
        return clean(Wn, k, floor)
    S = Wn.copy()
    e = _edges(T)
    _relax(S, T, _rings(T, crowded, CLEAN_RINGS, e), 2 * CLEAN_RINGS, e=e)
    rows = np.flatnonzero(crowded)
    held = Wn[rows] > 0
    Sr = np.where(held, S[rows], 0.0)
    cut = -np.partition(-Sr, k, axis=1)[:, k:k + 1]  # the largest smoothed weight that does not fit
    top = Sr.max(1, keepdims=True)
    f = np.clip((Sr - cut) / np.maximum(CLEAN_FADE * top, 1e-12), 0.0, 1.0)
    Wn[rows] = Wn[rows] * f
    return clean(Wn, k, floor)


def _inside(bvh, tri_piece, p, dirs):
    """Pieces that contain point p, by ray parity voted over several directions."""
    votes = {}
    for d in dirs:
        hits = {}
        origin = Vector(p)
        for _ in range(128):
            loc, _, idx, _ = bvh.ray_cast(origin, d)
            if loc is None:
                break
            pc = tri_piece[idx]
            hits[pc] = hits.get(pc, 0) + 1
            origin = loc + d * 1e-5
        for pc, n in hits.items():
            if n % 2 == 1:
                votes[pc] = votes.get(pc, 0) + 1
    return {pc for pc, n in votes.items() if n * 2 > len(dirs)}


COVERED = 0.75  # share of a piece's points lying over another piece for it to count as clothes
PARALLEL = 0.9  # how closely its surface must run along the one under it (median cosine of normals)
LAYER_SAMPLE = 1500  # points of each piece tested for that


def _under(V, idx, own, tri_piece, covers, segs, bvh, height):
    """For points idx of piece `own`: the triangle and spot of a piece in `covers` that the straight
    line to the nearest bone crosses first (-1 where it crosses none)."""
    P = V[idx]
    best = np.full(len(P), np.inf)
    near = np.zeros_like(P)
    for h, t in segs:
        d = t - h
        f = np.clip(((P - h) @ d) / max(d @ d, 1e-12), 0, 1)
        c = h + f[:, None] * d
        dist = np.linalg.norm(P - c, axis=1)
        m = dist < best
        best[m], near[m] = dist[m], c[m]
    eps = 1e-5 * height
    face = np.full(len(P), -1)
    spot = np.zeros_like(P)
    for i, (p, c, L) in enumerate(zip(P, near, best)):
        if L <= 2 * eps:
            continue
        d = Vector((c - p) / L)
        o, left = Vector(p) + d * eps, L - eps
        for _ in range(32):
            loc, _, f, dist = bvh.ray_cast(o, d, left)
            if loc is None:
                break
            if tri_piece[f] != own and tri_piece[f] in covers:
                face[i], spot[i] = f, loc
                break
            o, left = loc + d * eps, left - dist - eps
            if left <= 0:
                break
    return face, spot


def _layers(V, T, piece, tri_piece, held, segs, bvh, height):
    """Clothes modelled as their own piece around the body: trousers over the legs, shoes over the
    feet, a coat over the torso. They hold bones too, but bone heat feeds a point only from a bone
    it can see, and the skin under a layer hides every bone: the layer's weights spread in from its
    open ends (the pelvis at the waistband, the shin at the hem) and its middle lagged the thigh.

    A layer: from most of its points the straight line to the nearest bone crosses another piece
    with bones in it (not a lone eyeball: an eyelid must not ride it), and its surface runs along
    that one's (overlapping blockout primitives cross at an angle). Returns {piece: (points, faces,
    spots)}: where each point's line crosses the body (face -1 where it crosses none)."""
    holders = set(held)
    if len(holders) < 2:
        return {}
    sizes = {pc: int((piece == pc).sum()) for pc in holders}
    biggest = max(sizes, key=sizes.get)  # something has to be the body
    covers = {pc for pc, js in held.items() if len(js) >= 2}
    rng = np.random.default_rng(0)
    N = None
    out = {}
    for pc in sorted(holders - {biggest}):
        idx = np.flatnonzero(piece == pc)
        test = rng.choice(idx, LAYER_SAMPLE, replace=False) if len(idx) > LAYER_SAMPLE else idx
        face, spot = _under(V, test, pc, tri_piece, covers, segs, bvh, height)
        ok = face >= 0
        if ok.mean() < COVERED:
            continue
        if N is None:
            N = normals(V, T)
        A = V[T[face[ok]]]
        fn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        dots = np.einsum("ij,ij->i", N[test[ok]], fn)
        out_m = dots > 0.0
        if out_m.mean() < 0.40 or float(np.median(dots[out_m])) < PARALLEL:
            continue
        # The skin under it toward the bones it wraps: toward the nearest bone of all, an armour
        # shell's side by the armpit looked at the upper arm and took the arm's skin, and tore
        # raising the arm.
        face, spot = _under(V, idx, pc, tri_piece, covers, [segs[j] for j in sorted(held[pc])], bvh, height)
        out[pc] = (idx, face, spot)
    return out


def _follow(W, V, T, layers, Vb, Tb, Wb):
    """Give clothes (from _layers) the weights of the body under them: where the line to the bone
    crosses the body, of the spot it crosses (inner layers first: a coat over a shirt over the
    skin); elsewhere (a crotch seam, a hem past the skin) of the nearest body surface; blended
    where the two meet."""
    pts = np.concatenate([v[0] for v in layers.values()])
    face = np.concatenate([v[1] for v in layers.values()])
    spot = np.concatenate([v[2] for v in layers.values()])
    hit = face >= 0
    if (~hit).any():
        W[pts[~hit]] = transfer(Vb, Tb, Wb, V[pts[~hit]])
    if hit.any():
        p, tri = pts[hit], T[face[hit]]
        bc = _barycentric(spot[hit], V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]])
        for _ in range(4):  # each pass reaches one layer further in
            W[p] = bc[:, :1] * W[tri[:, 0]] + bc[:, 1:2] * W[tri[:, 1]] + bc[:, 2:] * W[tri[:, 2]]
        a = np.zeros(len(W), bool)
        b = np.zeros(len(W), bool)
        a[p] = True
        b[pts[~hit]] = True
        _relax(W, T, _rings(T, a, 2) & _rings(T, b, 2), 4)


# --- main --------------------------------------------------------------------------------------


_MESH_CACHE = {}


def analyse(context, rig, objects, names, height, rep, frozen_plan=None):
    """Step 1+2 of the unified skinner: build/weld the solve mesh and determine the discrete
    structural plan (pieces, bone-holding pieces, garment layers, body mask, coarse flag,
    detection region labels).

    When `frozen_plan` (saved on `rig["rf_skin_plan"]` from one-click) matches the current mesh,
    the discrete choices (`holders`, `layers`, `coarse`) stay frozen across small/moderate repins
    so moving a joint a few percent never flips a piece between body, clothing, and loose."""
    dg = context.evaluated_depsgraph_get()
    parts, Vs, Ts, offset = [], [], [], 0
    for ob in objects:
        V, T = _evaluated(ob, dg)
        if len(V) == 0 or len(T) == 0:
            continue
        if ob.matrix_world.determinant() < 0:
            T = T[:, ::-1]
        parts.append((ob, offset, len(V)))
        Vs.append(V)
        Ts.append(T + offset)
        offset += len(V)
    if not Vs:
        return None

    meshes = [ob for ob, _, _ in parts]
    geometry = hashlib.blake2b(digest_size=16)
    for V, T in zip(Vs, Ts):
        geometry.update(np.ascontiguousarray(V))
        geometry.update(np.ascontiguousarray(T))
    cache_key = (geometry.digest(), tuple((len(V), len(T)) for V, T in zip(Vs, Ts)), height)
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        Vall, Tall, tri_obj, Vw, Tw, inv, piece, tri_piece, pieces, bvh = cached
    else:
        Vall, Tall = np.concatenate(Vs), np.concatenate(Ts)
        tri_obj = np.concatenate([np.full(len(T), i) for i, T in enumerate(Ts)])
        Vw, Tw, inv, ok = weld(Vall, Tall, 1e-4 * height, only=borders(len(Vall), Tall))
        Tw, tri_obj = Tw[ok], tri_obj[ok]
        piece = islands(context, Vw, Tw)
        tri_piece = piece[Tw[:, 0]]
        pieces = np.unique(tri_piece)
        bvh = BVHTree.FromPolygons(Vw.tolist(), Tw.tolist(), all_triangles=True)
        if len(_MESH_CACHE) >= 2:
            _MESH_CACHE.clear()
        _MESH_CACHE[cache_key] = (Vall, Tall, tri_obj, Vw, Tw, inv, piece, tri_piece, pieces, bvh)
    rep.add(f"welded {len(Vall)} -> {len(Vw)} points")
    _trace("solve mesh", Vw, Tw, np.array([np.r_[h, t] for h, t in _bone_segments(rig, names)]))

    dirs = [Vector(d).normalized() for d in ((1, 0.013, 0.021), (-0.017, 1, 0.011), (0.019, -0.012, 1))]
    held = {}
    for j, (h, t) in enumerate(_bone_segments(rig, names)):
        for f in (0.25, 0.5, 0.75):
            for pc in _inside(bvh, tri_piece, h + f * (t - h), dirs):
                held.setdefault(pc, set()).add(j)

    use_frozen = (
        isinstance(frozen_plan, dict)
        and mesh_matches(meshes, frozen_plan.get("mesh_key"))
        and int(frozen_plan.get("n_pieces", -1)) == len(pieces)
    )
    if use_frozen:
        piece_set = set(int(x) for x in pieces)
        name_to_j = {n: j for j, n in enumerate(names)}
        saved_held = frozen_plan.get("held")
        if isinstance(saved_held, dict):
            held = {}
            for pc_s, bns in saved_held.items():
                pc_i = int(pc_s)
                if pc_i in piece_set:
                    js = {name_to_j[bn] for bn in bns if bn in name_to_j}
                    if js:
                        held[pc_i] = js
        holders = {int(x) for x in frozen_plan.get("holders", ()) if int(x) in piece_set}
        frozen_layer_ids = [int(x) for x in frozen_plan.get("layers", ()) if int(x) in piece_set]
        layers = {}
        if frozen_layer_ids:
            layers_now = _layers(Vw, Tw, piece, tri_piece, held, _bone_segments(rig, names), bvh, height)
            layers = {pc: layers_now[pc] for pc in frozen_layer_ids if pc in layers_now}
            if not layers and layers_now:
                layers = layers_now
    else:
        holders = set(held)
        layers = _layers(Vw, Tw, piece, tri_piece, held, _bone_segments(rig, names), bvh, height)

    fresh = _regions_fresh(rig, [pt[0] for pt in parts])
    systems = region_labels(Vw, Tw, rig, height) if fresh else []
    body = np.isin(piece, list(holders - set(layers))) if holders else np.ones(len(Vw), bool)
    bi = np.flatnonzero(body)
    remap = np.full(len(Vw), -1)
    remap[bi] = np.arange(len(bi))
    Tb = Tw[body[Tw[:, 0]]]
    Vb = Vw[bi]
    Tb_local = remap[Tb]
    body_systems = [(lab[bi], code, fade[bi]) for lab, code, fade in systems]
    coarse = (bool(frozen_plan["coarse"]) if use_frozen and "coarse" in frozen_plan
              else float(np.linalg.norm(Vb[Tb_local[:, 0]] - Vb[Tb_local[:, 1]], axis=1).mean()) > 1.5 * EDGE * height)
    if not use_frozen:
        import json as _json
        rig["rf_skin_plan"] = _json.dumps({
            "mesh_key": mesh_key(meshes),
            "n_pieces": int(len(pieces)),
            "holders": sorted(int(x) for x in holders),
            "layers": sorted(int(x) for x in layers),
            "held": {str(int(pc)): [names[j] for j in sorted(js)] for pc, js in held.items()},
            "coarse": bool(coarse),
        })
    rep.add(f"{len(pieces)} pieces, {len(holders) or len(pieces)} hold bones")
    _trace("pieces and layers", piece, sorted(holders), sorted(layers))
    return {
        "parts": parts, "Vall": Vall, "Tall": Tall, "tri_obj": tri_obj,
        "Vw": Vw, "Tw": Tw, "inv": inv, "piece": piece, "tri_piece": tri_piece,
        "pieces": pieces, "bvh": bvh, "held": held, "holders": holders,
        "layers": layers, "fresh": fresh, "systems": systems, "body": body,
        "bi": bi, "remap": remap, "Vb": Vb, "Tb_local": Tb_local,
        "body_systems": body_systems, "coarse": coarse,
        "use_frozen": bool(use_frozen),
        "frozen_plates": (set(int(x) for x in frozen_plan.get("plated_pcs", ()))
                          if isinstance(frozen_plan, dict) else set()),
    }


def arm_role(role):
    return str(role).partition(".")[0].split("_0")[0] in ARM_BONES + ("clavicle",)


def deform_columns(rig):
    """The bind and every subsequent edit must agree on which bones can carry skin."""
    names = [b.name for b in rig.data.bones if b.use_deform and b.get(ROLE) != "root"]
    if not names and "root" in rig.data.bones:
        names = ["root"]
    stubs = {n for n in names if rig.get("rf_no_arms") and arm_role(rig.data.bones[n].get(ROLE, n))}
    return [n for n in names if n not in stubs], stubs


@contextmanager
def model_space(context, rig, objects):
    """Solve both the first bind and joint edits in the main mesh's original frame."""
    if ("rf_model_x" not in rig or rig.parent or rig.constraints or
            not set(objects).issubset(rig.children_recursive)):
        yield
        return
    location = rig.location.copy()
    try:
        rig.location = (rig["rf_model_x"], 0., 0.)
        context.view_layer.update()
        yield
    finally:
        rig.location = location
        context.view_layer.update()


def skin(context, rig, objects, max_influences=4, only_near=None, frozen_plan=None, edit=None, modules=False):
    """Weight `objects` to `rig`'s deform bones and hook them up with an Armature modifier.

    only_near: bone names (a new part). Vertices those bones do not reach keep their old weights,
    so adding a tail does not undo hand-painted fixes elsewhere.
    frozen_plan: saved discrete plan (`rig["rf_skin_plan"]`) for repin so small/moderate joint
    adjustments keep piece/layer/coarse classifications frozen while re-solving smooth weights."""
    rep = SkinReport()
    LININGS.clear()  # per skin, whichever solve (bone heat, the voxel copy) finds them
    rig["rf_max_weights"] = int(max_influences)
    height = float(rig.get("rf_height", 1.8))
    is_humanoid = "pelvis" in rig.data.bones and "upperarm.L" in rig.data.bones
    names, skinless = deform_columns(rig)
    # Weights live in the mesh, so pieces sharing one (a mirrored copy made with Alt+D) would end
    # up with the weights of whichever was written last: give each its own. Only pieces rigged
    # together; a copy elsewhere in the file keeps sharing with the first of them.
    users = {}
    for ob in objects:
        users[ob.data] = users.get(ob.data, 0) + 1
    shared = 0
    for ob in objects:
        if users[ob.data] > 1:
            users[ob.data] -= 1
            ob.data = ob.data.copy()
            shared += 1
    if shared:
        rep.add(f"{shared} mesh(es) shared their data with another object; each now has its own")
    newly = [ob for ob in objects if ob.parent is None]
    left = _leave_other_rigs(objects, rig)
    if left:
        rep.add(f"{len(left)} mesh(es) left another armature: parent or Armature modifier (kept, switched off)")
    for ob in objects:
        _parent(ob, rig)

    from . import bind
    paint = edit.paint if edit else bind.module_paint(rig, objects, names) if modules else {}
    with model_space(context, rig, objects):
        plan = analyse(context, rig, objects, names, height, rep, frozen_plan=frozen_plan)
        if plan is not None:
            result = solve(context, rig, plan, names, height, is_humanoid, skinless, max_influences, only_near, rep,
                           paint, edit)
    if plan is None:
        for ob in newly:  # nothing was skinned: leave the meshes as they were
            mw = ob.matrix_world.copy()
            ob.parent = None
            ob.matrix_world = mw
        _undo_leave(left)  # their old parents and Armature modifiers too
        raise RuntimeError("Nothing to skin: the selected meshes have no faces.")
    if edit is None:
        if plan.get("hinged"):
            rig["rf_plate_bind"] = True
        else:
            rig.pop("rf_plate_bind", None)
        bind.remember(rig, [ob for ob, _, _ in plan["parts"]], names, paint)
    return result


def solve(context, rig, plan, names, height, is_humanoid, skinless, max_influences, only_near, rep,
          paint=None, edit=None):
    """Step 3-6 of the unified skinner: solve smooth bone weights, helper blends, practice-pose fit,
    garment following, rigid plates, tear easing, and write vertex groups."""
    parts = plan["parts"]
    tri_obj = plan["tri_obj"]
    Vw, Tw, inv = plan["Vw"], plan["Tw"], plan["inv"]
    piece, tri_piece = plan["piece"], plan["tri_piece"]
    bvh, held, holders = plan["bvh"], plan["held"], plan["holders"]
    layers, fresh, systems = plan["layers"], plan["fresh"], plan["systems"]
    body, bi = plan["body"], plan["bi"]
    Vb, Tb_local = plan["Vb"], plan["Tb_local"]
    body_systems = plan["body_systems"]
    coarse = plan["coarse"]

    # 3. Bone heat on the body; voxel copy for pieces it cannot solve.
    W = np.zeros((len(Vw), len(names)))
    if METHOD == "voxel":
        from . import voxel_skin
        mw = rig.matrix_world
        segs = []
        for n in names:  # eyes stay out: as rigid pieces they get their bone below
            b = rig.data.bones[n]
            role = b.get(ROLE, "")
            segs.append((None, None) if n.startswith("eye.") or helper(role) or _face_lite_role(role) else
                        (np.array(mw @ b.head_local), np.array(mw @ b.tail_local)))
        Wb = smooth(voxel_skin.bone_weights(Vb, Tb_local, Vb, segs, height), Tb_local,
                    passes(Vb, Tb_local, height))
        rep.add("weights from distance through the body")
        if is_humanoid:
            _swung(Wb, Vb, Tb_local, rig, names, rep)
    elif len(Vb) > LIGHT:
        proxy = _lighter(context, Vb, Tb_local)
        Vd, Td = proxy["mesh"]
        Wd = smooth(_body_heat(context, rig, Vd, Td, names, height, rep, Vb, body_systems), Td,
                    passes(Vd, Td, height))
        if is_humanoid:
            _shoulders(Wd, Vd, Td, names, height)
        if (Wd.sum(1) > 0).mean() < 0.97:
            rep.add(f"{len(Vb)} body points: bone heat failed on a lighter copy, using a voxel copy")
            Wb = None
        else:
            rep.add(f"{len(Vb)} body points: solved on a lighter copy of {len(Vd)}")
            if is_humanoid:
                _swung(Wd, Vd, Td, rig, names, rep)
                _trace("swung", Wd)
                Wd = _fitted(Wd, Vd, Td, rig, names, height, rep)
                _trace("fitted", Wd)
            Wb = blend(proxy, Wd, Vb, Tb_local)
            ratio = int(round(len(Vb) / len(Vd)))
            if is_humanoid:
                _shoulders(Wb, Vb, Tb_local, names, height, ratio, 2)
            Ed = _edges(Td)
            evened = _steps(Wb, Vb, Tb_local, float(np.linalg.norm(Vd[Ed[:, 0]] - Vd[Ed[:, 1]], axis=1).mean()),
                            max(1, ratio // 4))  # a step is narrow: a quarter of the passes did as well
            if evened:
                rep.add(f"{evened} points where the blend back left a step were evened out")
    else:
        Wb = smooth(_body_heat(context, rig, Vb, Tb_local, names, height, rep, Vb, body_systems),
                    Tb_local, passes(Vb, Tb_local, height))
        if is_humanoid:
            _shoulders(Wb, Vb, Tb_local, names, height)
            if (Wb.sum(1) > 0).mean() >= 0.97:
                _swung(Wb, Vb, Tb_local, rig, names, rep)
                Wb = _fitted(Wb, Vb, Tb_local, rig, names, height, rep)
    bad_pieces = []
    if Wb is not None:
        got = Wb.sum(1) > 0
        for pc in np.unique(piece[bi]):
            m = piece[bi] == pc
            if got[m].mean() < 0.97:
                bad_pieces.append(pc)
    if Wb is None or bad_pieces:
        if Wb is None:
            Wb = np.zeros((len(Vb), len(names)))
            need = np.ones(len(Vb), bool)
        else:
            need = np.isin(piece[bi], bad_pieces)
            rep.add(f"bone heat failed on {len(bad_pieces)} piece(s); re-solving on a voxel copy")
        Vp, Tp = voxel_copy(context, Vb, Tb_local, height / 220.0)
        Wp = smooth(heat(context, rig, Vp, Tp, names, height), Tp, passes(Vp, Tp, height))
        if (Wp.sum(1) > 0).mean() < 0.5:
            # Fine-voxel retry for holey / non-manifold / AI-generated meshes where coarse voxels
            # bridge across thin fingers or narrow gaps.
            Vp2, Tp2 = voxel_copy(context, Vb, Tb_local, height / 450.0)
            Wp2 = smooth(heat(context, rig, Vp2, Tp2, names, height), Tp2, passes(Vp2, Tp2, height))
            if (Wp2.sum(1) > 0).mean() >= 0.5:
                Vp, Tp, Wp = Vp2, Tp2, Wp2
        if (Wp.sum(1) > 0).mean() < 0.5:
            Wq = _heat_parts(context, rig, Vb, Tb_local, names, height)
            ok = need & (Wq.sum(1) > 0)
            rep.add(f"bone heat failed on the voxel copy too; {int(ok.sum())} of {int(need.sum())} points solved "
                    "part by part, the rest by distance to bones")
            Wb[need] = transfer(Vp, Tp, Wp, Vb[need])
            Wb[ok] = smooth(Wq, Tb_local, passes(Vb, Tb_local, height))[ok]
        else:
            Wb[need] = transfer(Vp, Tp, Wp, Vb[need])
    W[bi] = Wb
    _trace("body", W)
    # Eye bones only turn the eyeballs (rigid pieces of their own, below): bone heat gave them the
    # lids and cheeks too, which an eye turn dragged along. That share goes to the bone they ride.
    for j, n in enumerate(names):
        b = rig.data.bones[n]
        if str(b.get(ROLE, "")).startswith("eye.") and b.parent is not None and b.parent.name in names:
            W[:, names.index(b.parent.name)] += W[:, j]
            W[:, j] = 0.0
    # Coarse meshes: see the limb roots below. A trunk the legs are pushed into rides the pelvis
    # before clothes and loose pieces copy the body's weights (a belt piece kept the thighs' share).
    trunk = legs = None
    heated = W.copy()  # bone heat's weights on the body, before the trunk rides the pelvis
    if is_humanoid and coarse:
        hips, trunk, legs = _trunk_hips(W, Vw, piece, set(layers), bvh, tri_piece, rig, names)
        if hips:
            rep.add(f"{hips} points of a trunk the legs are pushed into ride the pelvis")
    _trace("trunk", W)

    if layers:
        _follow(W, Vw, Tw, layers, Vb, Tb_local, W[bi])
        rep.add(f"{len(layers)} piece(s) of clothes follow the body under them")
        # The body spot under a garment can jump between neighbouring points of it (a tank top's
        # armhole edge, 4 mm apart, took the arm's side and the chest's side of the armpit), and
        # raised, the edge spiked out: ease the jumps along the garment's own surface, as for loose
        # pieces below.
        worn_layer = np.isin(piece, list(layers))
        Tl = Tw[worn_layer[Tw[:, 0]]]
        e = _edges(Tl)
        e = e[np.abs(W[e[:, 0]] - W[e[:, 1]]).sum(1) > LAYER_JUMP]
        if len(e):
            jumps = np.zeros(len(Vw), bool)
            jumps[e.ravel()] = True
            _relax(W, Tl, _rings(Tl, jumps, 2), 2 * passes(Vw, Tl, height), 0.5)
    _trace("clothes", W)
    # A small piece around a single bone (an eyeball) moves rigidly with it.
    stiff = np.zeros(len(Vw), bool)  # points of pieces that move rigidly with one bone
    for pc, js in held.items():
        m = np.flatnonzero(piece == pc)
        if len(js) == 1 and np.linalg.norm(Vw[m].max(0) - Vw[m].min(0)) < 0.1 * height:
            W[m] = 0.0
            W[m, next(iter(js))] = 1.0
            stiff[m] = True

    # 4. Everything else takes the weights of the nearest body surface (clothes included).
    worn = body | np.isin(piece, list(layers))
    others = np.flatnonzero(~worn)
    rigid = 0
    bending = np.zeros(len(Vw), bool)
    if len(others):
        wi = np.flatnonzero(worn)
        local = np.full(len(Vw), -1)
        local[wi] = np.arange(len(wi))
        Tl = local[Tw[worn[Tw[:, 0]]]]
        W[others] = transfer(Vw[wi], Tl, W[wi], Vw[others])
        if trunk is not None:
            _past_trunk(W, Vw, others, piece, trunk, heated, Vb, Tb_local, bi, rig, names)
        for pc in np.unique(piece[others]):
            m = others[piece[others] == pc]
            ext = Vw[m].max(0) - Vw[m].min(0)
            if np.linalg.norm(ext) < 0.1 * height:
                j = int(np.argmax(W[m].sum(0)))
                W[m] = 0.0
                W[m, j] = 1.0
                stiff[m] = True
                rigid += 1
            else:
                bending[m] = True
        # The nearest body spot can jump between neighbouring points of a piece (a fold, a rolled
        # hem, a strap across a joint), and a limb turned far tore them apart: ease the jumps along
        # the piece's own surface.
        Tl = Tw[bending[Tw[:, 0]]]
        e = _edges(Tl)
        e = e[np.abs(W[e[:, 0]] - W[e[:, 1]]).sum(1) > JUMP]
        if len(e):
            jumps = np.zeros(len(Vw), bool)
            jumps[e.ravel()] = True
            _relax(W, Tl, jumps, passes(Vw, Tl, height), 0.25)
        rep.add(f"{len(np.unique(piece[others]))} loose piece(s) follow the body, {rigid} of them rigidly")
    _trace("loose pieces", W)

    # Props: an object made only of loose pieces with no mirror twin (a gun, a knife, a bat) moves
    # rigidly with the bone that carries most of it, a finger counting as its hand. Taking the
    # weights of the skin it touches, it would bend with every finger.
    from .detect import FINGERS, _props
    prop = _props(Vw, Tw)
    if prop is not None:
        col = {n: j for j, n in enumerate(names)}
        carrier = np.arange(len(names))
        for j, n in enumerate(names):
            base, _, sd = n.partition(".")
            if base.split("_0")[0] in FINGERS and f"hand.{sd}" in col:
                carrier[j] = col[f"hand.{sd}"]
        # A one-sided piece the user gave its own bones (Add Part: a single horn, a tentacle) bends.
        part_cols = {j for j, n in enumerate(names) if str(rig.data.bones[n].get(ROLE, "")).startswith("part:")}
        props = 0
        for i, (ob, off, count) in enumerate(parts):
            mine = tri_obj == i
            if not mine.any() or prop[mine].mean() < 0.9:
                continue
            m = np.unique(Tw[mine])
            if any(part_cols & held.get(pc, set()) for pc in np.unique(piece[m])):
                continue
            j = int(np.argmax(np.bincount(carrier, weights=W[m].sum(0), minlength=len(names))))
            W[m] = 0.0
            W[m, j] = 1.0
            stiff[m] = True
            props += 1
        if props:
            rep.add(f"{props} prop(s) move rigidly with the bone that carries them")

    if is_humanoid:
        if rig.get("rf_regions") and not fresh:
            rep.add("the meshes changed since rigging (or it was rigged by an older Rigifier); "
                    "re-rig to keep arms and body apart")
        else:
            _keep_apart(W, Vw, Tw, rig, names, height, rep, systems)
        _trace("props and apart", W)
        if coarse:
            armless = [pc for pc in layers if not any(names[j].partition(".")[0].split("_0")[0] in ARM_BONES for j in held[pc])]
            _limb_roots(W, Vw, rig, names, np.isin(piece, armless))
            _hip_tops(W, Vw, rig, names, piece)
        _crotch(W, Vw, Tw, names, height, piece)
        gown = _gown_blend(W, Vw, Tw, piece, rig, names, height, stiff)
        if gown.any():
            rep.add(f"{int(gown.sum())} points of a tubular gown blend smoothly across the legs")
        _trace("roots and crotch", W)
        arms = own_skin = None
        if coarse:
            plates = [pc for pc, js in held.items() if len(js) == 1]
            arms, own_skin = ~np.isin(piece, plates), {}
            for s in ("L", "R"):
                own = [j for j, n in enumerate(names) if n.endswith(f".{s}") and n.partition(".")[0].split("_0")[0] in ARM_BONES]
                own_skin[s] = (np.isin(piece, [pc for pc, js in held.items() if js & set(own)])
                               | (W[:, own].sum(1) >= 0.5 * W.sum(1)))
        skip_cores = stiff | gown if trunk is None else stiff | trunk | gown
        cores = _limb_cores(W, Vw, Tw, rig, names, piece, skip_cores, arms, own_skin)
        if cores:
            rep.add(f"{cores} points in the middle of a limb follow it")
        _twist_ramp(W, Vw, rig, names)
        _trace("cores and twist", W)
        armed = [pc for pc, js in held.items()
                 if any(names[j].partition(".")[0].split("_0")[0] in ARM_BONES for j in js)]
        slivers = _arm_slivers(W, Vw, piece, ~stiff & ~np.isin(piece, armed), rig, names)
        if slivers:
            rep.add(f"{slivers} points of loose pieces let go of an arm they barely touch")
        parted = _hands_off_legs(W, names, Tw, worn)
        if parted:
            rep.add(f"{parted} points let go of a hand or a leg they lay against")
        _trace("hands off legs", W)
        layer_v = np.isin(piece, list(layers)) if layers else np.zeros(len(Vw), bool)
        ease = bending | (body & coarse) | ((body | layer_v) & (len(Vw) <= 60000))
        ease &= ~stiff
        lining_mask = (_linings(Vw, Tw, _bone_segments(rig, names), height)
                       if (LININGS and LININGS[0] > 0 and len(Vw) <= 60000) else None)
        if ease.any():
            t0 = time.time()
            eased = fit.untear(Vw, Tw, W, rig, names, ease, ignore_collapse=lining_mask)
            if eased:
                rep.add(f"{eased} points eased where a check pose would tear an edge ({time.time() - t0:.1f} s)")
        _trace("untear", W)

        trimmed = _near_bones(W, piece, rig, names, stiff, set(layers))
        if trimmed:
            rep.add(f"{trimmed} points of pieces let go of bones far along the chain from the one they follow")
        segs = _bone_segments(rig, names)
        plated = _plates(W, piece, {pc: js for pc, js in held.items() if pc not in layers}, stiff,
                         set(np.unique(piece[bending & coarse]).tolist()), Vw, np.array([h for h, _ in segs]), segs)
        jointed = _joint_pieces(W, Vw, piece, rig, names, stiff, set(layers))
        if jointed.any():
            rep.add(f"{len(np.unique(piece[jointed]))} piece(s) at a joint ride one of its bones")
        plated = plated | jointed
        # A loose waist accessory (belt chain, pouch, buckle) on a non-coarse character reaching
        # above the pelvis waist belongs to the pelvis rather than swinging backward with a thigh.
        rigid_waist = stiff | plated
        if not coarse and rigid_waist.any() and "pelvis" in names:
            pelv_j = names.index("pelvis")
            pelv_top = float((rig.matrix_world @ rig.data.bones["pelvis"].tail_local).z)
            # Object-level vertical reach lets multi-link accessories (e.g. waist chains) inherit
            # the waist height of their parent mesh object while staying strictly above the hip.
            obj_hi = np.full(len(Vw), -1e9)
            for _ob, _off, _cnt in parts:
                wi = inv[_off:_off + _cnt]
                if len(wi):
                    obj_hi[wi] = np.maximum(obj_hi[wi], float(Vw[wi, 2].max()))
            for s in ("L", "R"):
                th_n = f"thigh.{s}"
                if th_n not in names:
                    continue
                th_j = names.index(th_n)
                hip_z = float((rig.matrix_world @ rig.data.bones[th_n].head_local).z)
                for pc in np.unique(piece[rigid_waist]):
                    if pc in held:
                        continue
                    pm = rigid_waist & (piece == pc)
                    if (int(W[pm][0].argmax()) == th_j
                            and float(Vw[pm, 2].min()) > hip_z
                            and float(obj_hi[pm].max()) > pelv_top):
                        W[pm] = 0.0
                        W[pm, pelv_j] = 1.0
        # Keep pieces that rode one bone rigidly in one-click rigid across repins too (e.g. mech
        # armor plates when joints shift 5-10% H), assigning each to its nearest current bone.
        frozen_plates = plan.get("frozen_plates") or set()
        if frozen_plates:
            for pc in frozen_plates:
                if pc in layers:
                    continue
                pm = (piece == pc) & ~stiff & ~plated
                if not pm.any():
                    continue
                dom = int(np.argmax(W[pm].sum(0)))
                W[pm] = 0.0
                W[pm, dom] = 1.0
                plated |= pm
        elif not plan.get("use_frozen") and isinstance(rig.get("rf_skin_plan"), str):
            import json as _json
            try:
                _sp = _json.loads(rig["rf_skin_plan"])
                _sp["plated_pcs"] = sorted(int(x) for x in np.unique(piece[plated])) if plated.any() else []
                _sp["stiff_pcs"] = sorted(int(x) for x in np.unique(piece[stiff])) if stiff.any() else []
                _sp["trunk_pcs"] = sorted(int(x) for x in np.unique(piece[trunk])) if (trunk is not None and trunk.any()) else []
                _sp["leg_pcs"] = sorted(int(x) for x in np.unique(piece[legs])) if (legs is not None and legs.any()) else []
                _sp["loose_pcs"] = sorted(int(x) for x in np.unique(piece[bending])) if bending.any() else []
                _sp["gown_pcs"] = sorted(int(x) for x in np.unique(piece[gown])) if gown.any() else []
                rig["rf_skin_plan"] = _json.dumps(_sp)
            except Exception:
                pass
        if plated.any():
            rides = [names[int(W[plated & (piece == pc)][0].argmax())] for pc in np.unique(piece[plated])]
            rep.add(f"{len(rides)} plate(s) ride one bone each: "
                    + ", ".join(f"{n} ({rides.count(n)})" if rides.count(n) > 1 else n for n in sorted(set(rides))))
        bound = _bind_contacts(W, Vw, Tw, piece, holders, height, plated, (trunk, legs))
        if bound:
            rep.add(f"{bound} points where pieces touch move together")
        riding = _bind_rigid(W, Vw, Tw, piece, height, (trunk, legs))
        if riding:
            rep.add(f"{riding} points of skin touching a rigid piece move with it")
        twins = _share_twins(W, Vw, piece, 1e-4 * height, names)
        if twins:
            rep.add(f"{twins} points sitting on each other share their weights")
        _trace("trim, plates, binding, twins", W)
        W_pre_cut = W.copy() if len(Vw) <= 60000 else None

        # 5. Clean, and give any vertex left without weights its nearest bone.
        # Upper-arm twist helper preserves organic deltoid caps; skip on coarse/blocky/mech meshes
        # where splitting a low-poly rigid arm tube mid-segment creases in forward swings.
        if not coarse:
            _upperarm_twist(W, Vw, rig, names, ~stiff, max_influences)
            if len(Vb) > LIGHT and max_influences == 4:
                _shoulder_budget(W, names, body & ~stiff & ~plated)
        _trace("upper arm twist", W)
        _face_lite_weights(W, Vw, rig, names, stiff, height, Tw)
        _trace("face lite", W)
    if not is_humanoid:
        _prune_creature_cross_bleed(W, rig, names)
        W_pre_cut = None
    _isolate_sim_bones(W, Vw, Tw, piece, held, rig, names, height)
    W = clean(W, max_influences)
    # Heal any tears reopened by post-untear cuts (`_upperarm_twist`, `clean(4)`) strictly
    # on non-stiff, non-plated vertices touched by those cuts (+ 4 rings).
    if is_humanoid and W_pre_cut is not None and (not coarse or not plated.any()):
        cut_chg = np.abs(W - W_pre_cut).sum(1) > 1e-3
        if plan.get("use_frozen") and bending.any():
            cut_chg = cut_chg | bending
        if cut_chg.any():
            final_ease = _rings(Tw, cut_chg, 4) & (bending | body | layer_v) & ~stiff & ~plated
            if final_ease.any():
                t0 = time.time()
                eased_post = fit.untear(Vw, Tw, W, rig, names, final_ease, ignore_collapse=lining_mask, tear=2.85)
                if eased_post:
                    W = clean(W, max_influences)
                    rep.add(f"{eased_post} points eased after cleanup ({time.time() - t0:.1f} s)")
        # Surgical fallback on non-coarse meshes: heal genuine visible >3.15x tears (>= 0.38% H)
        # that were blocked by a single adjacent collapsing sliver triangle.
        if not coarse:
            vis_ease = (bending | body | layer_v) & ~stiff & ~plated
            if vis_ease.any():
                t0 = time.time()
                eased_vis = fit.untear(Vw, Tw, W, rig, names, vis_ease, max_influences=max_influences,
                                       tear=3.15, allow_collapse=True, min_len=0.0038 * height)
                if eased_vis:
                    W = clean(W, max_influences)
                    rep.add(f"{eased_vis} points eased on stubborn visible tears ({time.time() - t0:.1f} s)")
    elif is_humanoid and len(Vw) > 60000 and (body & ~stiff).any():
        # Dense sculpts (>60k verts): run localized submesh untear AFTER _upperarm_twist & clean(4)
        # so tears reopened by those cuts in dense armpits/groins are healed within ~1-2 s.
        t0 = time.time()
        eased_dense = _untear_dense(Vw, Tw, W, rig, names, (body | bending | layer_v) & ~stiff,
                                    height=height, max_influences=max_influences)
        if eased_dense:
            W = clean(W, max_influences)
            rep.add(f"{eased_dense} points eased on dense submesh after cleanup ({time.time() - t0:.1f} s)")
    if is_humanoid and not coarse:
        _head_and_shoulder_bleed(W, Vw, rig, names, stiff, height, max_influences)
    empty = W.sum(1) == 0
    if empty.any():
        sim_set = {j for j, n in enumerate(names) if rig.data.bones[n].get("rf_mod_kind") in ("hair", "cloth")}
        non_sim = [j for j in range(len(names)) if j not in sim_set]
        if non_sim:
            segs_ns = _bone_segments(rig, [names[j] for j in non_sim])
            owner = [non_sim[k] for k in nearest_bone(Vw[empty], segs_ns)]
        else:
            owner = nearest_bone(Vw[empty], _bone_segments(rig, names))
        W[np.flatnonzero(empty), owner] = 1.0
        rep.add(f"{int(empty.sum())} points had no weight and took their nearest bone")
    mechanical = False
    if is_humanoid and coarse and rig.get("rf_hinges") and not only_near:
        from . import hinges, parts as modules
        if not modules.load(rig) and all(rig.data.bones[n].get(ROLE) for n in names):
            mechanical = hinges.bind(W, rig, names, Vw, piece, height, max_influences)
            if mechanical:
                plan["hinged"] = True
                rep.add("Panels attached to mechanical hinges")
    if is_humanoid and edit is None and not plan.get("use_frozen") and not only_near:
        from .controls import FOLLOW
        for side in ("L", "R"):
            ctl = rig.pose.bones.get("c_clavicle." + side)
            if ctl is not None and "follow" in ctl:
                arm = "upperarm." + side
                rigid_arm = arm in names and (W[plated, names.index(arm)] > .5).any()
                ctl["follow"] = 0. if coarse or rigid_arm or rig.get("rf_no_arms") else FOLLOW
        rig.update_tag()
    if is_humanoid and not mechanical:
        from . import folds, hinges, seams, surface
        eased = surface.finish(W, rig, names, plan, ~stiff & ~plated & ~gown, height, max_influences)
        if eased:
            rep.add(f"{eased} points eased in combined bends")
        if edit is not None:
            patch = np.zeros(len(Vw), bool)
            protected = np.zeros(len(Vw), bool)
            for ob, off, count in parts:
                rows = inv[off:off + count]
                base = edit.base[ob.name]
                if len(base) == count:
                    protected[rows[edit.paint[ob.name]]] = True
                if len(base) == count and len(Vw) <= 60000:
                    patch[rows[np.abs(W[rows] - base).sum(1) > 1e-4]] = True
                else:
                    patch[rows] = True
            if not patch.all():
                patch = _rings(Tw, patch, 3)
            folds.ease(Vw, Tw, W, rig, names, height, patch & ~protected & ~stiff & ~plated)
        if not only_near and len(Vw) <= 60000:
            seams.fasten(Vw, Tw, W, rig, names, piece, height, ~plated & ~gown, max_influences, parts, inv)
            hinges.shoulders(W, rig, names, Vw, piece)
        if gown.any():
            drape(W, Vw, Tw, piece, rig, names, height, gown, ~stiff & ~plated, max_influences)
        if rig.get("rf_sockets") and not only_near and not skinless:
            from . import parts as modules
            if (not modules.load(rig) and all(rig.data.bones[n].get(ROLE) for n in names)
                    and hinges.bind_sockets(W, rig, names, Vw, Tw, piece, height)):
                rep.add("Rigid assemblies attached at ball joints")
    _trace("clean", W)

    # 6. Write each object's vertex groups. Without modifiers that change the vertex count the
    # solve mesh holds the object's own vertices; otherwise take its nearest own surface.
    for i, (ob, off, count) in enumerate(parts):
        if len(ob.data.vertices) == count:
            Wo = W[inv[off:off + count]]
        else:
            own = _original_verts(ob)
            Wo = transfer(Vw, Tw[tri_obj == i], W, own)
            # A point between a parted hand and leg mixes them again: part it, on the body and its
            # clothes only, so a loose piece (a dagger, a buckle) keeps the mix the solve gave it.
            on_skin = transfer(Vw, Tw[tri_obj == i], worn[:, None].astype(float), own)[:, 0] > 0.5
            _hands_off_legs(Wo, names, None, on_skin)
            Wo = clean(Wo, max_influences)
        keep = paint.get(ob.name) if paint else None
        if only_near:
            cols = [j for j, nm in enumerate(names) if nm in only_near]
            outside = (Wo[:, cols].sum(1) <= 0) & _read(ob, names).any(1)
            keep = outside if keep is None else keep | outside
        for vg in list(ob.vertex_groups):  # weights an earlier rig gave bones that now carry none
            if vg.name in skinless and not vg.lock_weight:
                ob.vertex_groups.remove(vg)
        _write(ob, Wo, names, keep, max_influences, rig)
        _hook(ob, rig)
    return rep.done()


STEEP = 0.15  # weight change per edge of the lighter copy past which a full-density edge is a step


def _untear_dense(V, T, W, rig, names, mask, height=1.8, tear=2.9, max_influences=4):
    """Localized submesh `fit.untear` for dense (>60k) meshes: scans blend-zone edges with an L1
    weight jump > 0.04 in check poses, grows a neighborhood submesh around tearing edges, and eases
    only that submesh in place while respecting `max_influences`."""
    tm = mask[T].all(1)
    if not tm.any():
        return 0
    Tm = T[tm]
    e = _edges(Tm)
    top = W.max(1)
    e = e[(top[e[:, 0]] < 0.995) | (top[e[:, 1]] < 0.995)]
    if not len(e):
        return 0
    cols = np.flatnonzero(W[np.unique(e)].any(0))
    diff = np.zeros(len(e), np.float32)
    for c in np.ascontiguousarray(W[:, cols].T, dtype=np.float32):
        diff += np.abs(c[e[:, 0]] - c[e[:, 1]])
    cand = e[diff > 0.04]
    if not len(cand):
        return 0
    L0 = np.linalg.norm(V[cand[:, 0]] - V[cand[:, 1]], axis=1)
    ok = L0 > 0
    cand, L0 = cand[ok], L0[ok]
    if not len(cand):
        return 0
    sk = fit.Skeleton(rig)
    bcols = [sk.index[n] for n in names]
    poses = fit.checks(sk)
    S = np.array([sk.skinning(p)[bcols][:, :3, :] for p in poses])
    pts, loc = np.unique(cand, return_inverse=True)
    X = fit._carried(S, V[pts], W[pts])
    loc = loc.reshape(-1, 2)
    far = np.linalg.norm(X[:, loc[:, 0]] - X[:, loc[:, 1]], axis=2).max(0)
    bad = cand[far > tear * L0]
    if not len(bad):
        return 0
    seed = np.zeros(len(V), bool)
    seed[bad.ravel()] = True
    # Grow as wide a neighborhood as fits cleanly under 45k verts (dense sculpts need ~16-20 rings)
    tz = sub_v = None
    for nr in (18, 12, 6, 3):
        zone = _rings(Tm, seed, nr) & mask
        tz_c = Tm[zone[Tm].all(1)]
        if len(tz_c):
            sv_c = np.unique(tz_c)
            if len(sv_c) <= 45000:
                tz, sub_v = tz_c, sv_c
                break
    if tz is None or sub_v is None:
        return 0
    local = np.full(len(V), -1, np.int64)
    local[sub_v] = np.arange(len(sub_v))
    Ws = W[sub_v].copy()
    sub_mask = np.ones(len(sub_v), bool)
    eased = fit.untear(V[sub_v], local[tz], Ws, rig, names, sub_mask,
                       max_influences=max_influences, tear=tear)
    eased2 = 0
    for _ in range(2):
        e_i = fit.untear(V[sub_v], local[tz], Ws, rig, names, sub_mask,
                         max_influences=max_influences, tear=3.0, allow_collapse=True, min_len=0.0022 * height)
        eased2 += e_i
        if not e_i:
            break
    if eased or eased2:
        W[sub_v] = Ws
    return eased + eased2


def _steps(W, V, T, light_edge, passes):
    """Even out steps the blend back to full density leaves: edges whose weights change faster
    than STEEP of a full blend per edge of the lighter copy, plus a ring around. `blend` leaves out
    neighbours facing away, and behind a knee or in the groin of a dense body that left steps the
    fitted (sharper) blends turned into tears."""
    e = _edges(T)
    top = W.max(1)
    e = e[(top[e[:, 0]] < 0.999) | (top[e[:, 1]] < 0.999)]  # only where weights blend
    L = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-12)
    # A bone at a time, from a contiguous copy: all at once is gigabytes on a dense body, and
    # reading one column of W at a time misses the cache on every point.
    cols = np.flatnonzero(W[np.unique(e)].any(0))
    diff = np.zeros(len(e), np.float32)
    for c in np.ascontiguousarray(W[:, cols].T, dtype=np.float32):
        diff += np.abs(c[e[:, 0]] - c[e[:, 1]])
    step = diff / L > 2 * STEEP / max(light_edge, 1e-12)
    m = np.zeros(len(V), bool)
    m[e[step].ravel()] = True
    if m.any():
        _relax(W, T, _rings(T, m, 1), passes)
    return int(m.sum())


def _share_twins(W, P, piece, tol, names):
    """Points of one piece closer than tol take the average of their weights. A dense body has
    such points inside its surface (a head's, an ear's, a fold's), which the weld leaves apart (fusing
    them broke bone heat); with different weights a pose pulls them apart into long thin tears.
    Only points led by the same limb (each arm, each leg, the trunk) share: heels touching at rest
    averaged into half left foot, half right, and tore behind the heels in a kick; a hand resting
    on the crotch would pull the body skin under it along.
    Two grids, the second shifted by half a cell, so a pair split by a cell border still meets."""
    shared = np.zeros(len(P), bool)
    chain = {}
    for n in names:
        base, _, side = n.partition(".")
        base = base.split("_0")[0]
        kind = "arm" if base in ARM_BONES else "leg" if base in LEG_BONES else "trunk"
        chain[n] = "trunk" if kind == "trunk" else f"{kind}.{side}"
    labels = sorted(set(chain.values()))
    lead = np.array([labels.index(chain[n]) for n in names])[W.argmax(1)]
    _, pc = np.unique(piece * len(labels) + lead, return_inverse=True)
    for shift in (0.0, 0.5):
        cell = np.floor(P / tol + shift).astype(np.int64)
        cell -= cell.min(0)
        span = cell.max(0) + 1
        if float(np.prod(span.astype(float))) * (pc.max() + 1) > 2.0 ** 62:
            return int(shared.sum())  # too fine a grid to pack into one number
        key = ((pc.ravel() * span[0] + cell[:, 0]) * span[1] + cell[:, 1]) * span[2] + cell[:, 2]
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        many = np.flatnonzero(cnt[inv] > 1)
        if not len(many):
            continue
        g, k = np.unique(inv[many], return_inverse=True)
        acc = np.zeros((len(g), W.shape[1]))
        np.add.at(acc, k, W[many])
        W[many] = acc[k] / np.bincount(k)[k][:, None]
        shared[many] = True
    return int(shared.sum())


def _regions_fresh(rig, objects):
    """Whether the arm, body and leg marks detection left on the rig still fit these meshes."""
    regions = rig.get("rf_regions")
    if not regions:
        return False
    keys = list(regions.keys())
    return (mesh_matches(objects, rig.get("rf_regions_key"))
            and not (any(k.startswith("arm.") for k in keys) and not any(k.startswith("body") for k in keys)))


HANG = 50  # degrees below horizontal past which an upper arm counts as hanging
# Where the A-pose solve puts a hanging arm, in degrees below horizontal. 45 left the arms-down
# realistic body's armpit tearing in reach (40 small tears) and arms_up (111 big ones, 15 at 30);
# 20 made the blockout crumple more in reach.
A_POSE = 30
THIGHS = 8  # degrees between pressed thighs for that solve


def _a_pose(sk, rig):
    """Local rotations that bring hanging arms up to an A pose and pressed thighs apart; {} for a
    body that needs neither."""
    import math
    r, pose = sk.role, {}
    for s in ("L", "R"):
        u = r.get(f"upperarm.{s}")
        if u is None:
            continue
        d = sk.tail[u] - sk.head[u]
        d = d / max(np.linalg.norm(d), 1e-12)
        below = math.degrees(math.asin(np.clip(-d[2], -1.0, 1.0)))
        if below > HANG:
            pose[u] = fit._turn(sk, u, 2, below - A_POSE, fit._perp(fit._outward(sk, u) + fit.UP, d))
    regions = rig.get("rf_regions") or {}
    thighs = [r.get(f"thigh.{s}") for s in ("L", "R")]
    if "leg.L" in regions and "leg.R" in regions and None not in thighs:
        # How far each knee leans out from its hip, seen from the front (inward is negative).
        lean = []
        for i, t in enumerate(thighs):
            d = sk.tail[t] - sk.head[t]
            out = np.sign(sk.head[t][0] - sk.head[thighs[1 - i]][0]) or 1.0
            lean.append(math.degrees(math.atan2(d[0] * out, -d[2])))
        spread = (THIGHS - sum(lean)) / 2
        if spread > 0:
            for t in thighs:
                pose[t] = fit._turn(sk, t, 2, spread, fit._outward(sk, t))
    return pose


def _body_heat(context, rig, V, T, names, height, rep, full, systems):
    """Bone heat on the body's solve mesh (V, T). Arms hanging against the body or thighs pressed
    together touch the skin beside them, and neither bone heat nor a voxel copy can separate them
    there: the body is posed into an A pose with first weights (kept apart by detection's marks,
    `systems` from region_labels on the full body's points `full`), solved there, and the weights
    used on the rest pose point by point. Mixamo and AccuRig ask the user for that pose instead."""
    LININGS.clear()
    W = heat(context, rig, V, T, names, height)
    if LININGS and LININGS[0]:
        rep.add(f"{LININGS[0]} faces of a garment's inside wall take the weights of its outside")
    sk = fit.Skeleton(rig)
    pose = _a_pose(sk, rig)
    if not pose or (W.sum(1) > 0).mean() < 0.97:
        return W
    first = W.copy()
    if systems:
        if len(full) != len(V):  # labels of the full body: carry them over to the lighter copy
            from mathutils.kdtree import KDTree
            kd = KDTree(len(full))
            for i, p in enumerate(full):
                kd.insert(p, i)
            kd.balance()
            near = np.array([kd.find(p)[1] for p in V])
            systems = [(lab[near], code, fade[near]) for lab, code, fade in systems]
        _keep_apart(first, V, T, rig, names, height, None, systems)
    first = first / np.maximum(first.sum(1, keepdims=True), 1e-12)
    cols = [sk.index[n] for n in names]
    S = sk.skinning(pose)[cols]
    hom = np.c_[V, np.ones(len(V))]
    Vp = np.zeros_like(V)
    for j in np.flatnonzero(first.any(0)):
        Vp += first[:, j:j + 1] * (hom @ S[j, :3, :].T)
    heads = {n: S[j, :3, :] @ np.r_[sk.head[c], 1.0] for j, (n, c) in enumerate(zip(names, cols))}
    tails = {n: S[j, :3, :] @ np.r_[sk.tail[c], 1.0] for j, (n, c) in enumerate(zip(names, cols))}
    # The shoulder helper and face-lite bones get their skin from rules, never from bone heat.
    swings = {n for n in names if helper(rig.data.bones[n].get(ROLE, ""))
              or _face_lite_role(rig.data.bones[n].get(ROLE, ""))}
    # Posed on blended first weights, a few triangles where limbs press together can be squashed
    # flat, and one degenerate triangle stops bone heat for every bone (a stout body's thighs set
    # apart flattened 8 of 20000 and nothing got weights): solve without them.
    area = lambda P: np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)  # noqa: E731
    flat = area(Vp) <= 1e-3 * area(V)
    tmp = _armature(context, heads, tails, swings)
    if "rf_seat_z" in rig:
        tmp["rf_seat_z"] = _seat(rig).z
    try:
        Wp = heat(context, tmp, Vp, T[~flat], names, height)
    finally:
        arm = tmp.data
        bpy.data.objects.remove(tmp, do_unlink=True)
        bpy.data.armatures.remove(arm)
    got = Wp.sum(1) > 0
    if got.mean() < 0.97:
        rep.add("bone heat failed in an A pose; solved as modelled")
        return W
    Wp[~got] = W[~got]  # points only on squashed triangles
    rep.add(f"solved in an A pose ({', '.join(sorted(sk.names[i] for i in pose))} turned)")
    return Wp


def _armature(context, heads, tails, swings=()):
    """A temporary armature object with bones from world heads and tails (no parents); bones in
    `swings` keep the helper's role, so bone heat leaves them out."""
    arm = bpy.data.armatures.new("rf_posed")
    ob = bpy.data.objects.new("rf_posed", arm)
    context.scene.collection.objects.link(ob)
    active = context.view_layer.objects.active
    try:
        context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        for n, h in heads.items():
            eb = arm.edit_bones.new(n)
            eb.head, eb.tail = Vector(h), Vector(tails[n])
            if n in swings:
                eb[ROLE] = "upperarm_swing"
        bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:  # leave nothing behind in the user's scene
        context.view_layer.objects.active = active
        _drop(ob)
        raise
    context.view_layer.objects.active = active
    return ob


def _fitted(W, V, T, rig, names, height, rep):
    """W with its blend zones fitted to practice poses (fit.py); W unchanged if the fit fails."""
    try:
        return fit.fit(V, T, W, rig, names, height, rep.add)
    except Exception as ex:  # noqa: BLE001 - a fit that fails must not cost the rig
        rep.add(f"fitting blends to practice poses failed ({ex}); bone heat's blends kept")
        return W


ARMPIT = 0.04  # the band under the armpit (share of height) where keeping arm and body apart fades in
CROTCH = 0.04  # the same band under the crotch, for legs pressed together
LEG_BONES = ("thigh", "shin", "foot", "toe")
ARM_BONES = ("upperarm", "forearm", "forearm_twist", "upperarm_swing", "upperarm_twist", "hand", "thumb", "index", "middle", "ring", "pinky")


def mesh_key(objects):
    """The order, shape and topology that the saved surface marks refer to."""
    digest = hashlib.blake2b(digest_size=16)
    for ob in objects:
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        loops = np.empty(len(ob.data.loops), np.int32)
        ob.data.vertices.foreach_get("co", co)
        ob.data.loops.foreach_get("vertex_index", loops)
        digest.update(np.array([len(co), len(loops)], "<u8"))
        digest.update(co)
        digest.update(loops)
    return digest.hexdigest()


def mesh_matches(objects, key):
    if not isinstance(key, str):
        return False
    if ":" not in key:
        return key == mesh_key(objects)
    # Files from 0.6 store a vertex count and a sum of coordinates.
    total = 0.0
    count = 0
    for ob in sorted(objects, key=lambda o: o.name):
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        total += float(np.round(co.sum(), 3))
        count += len(ob.data.vertices)
    return key == f"{count}:{total:.3f}"


def region_labels(P, T, rig, height):
    """Label points from the marks detection left, grown along the mesh's own edges. Two systems,
    each (labels, {name: code}, fade): arm.L / arm.R / body below the armpits, and leg.L / leg.R below
    the crotch. fade rises from 0 at the armpit or crotch to 1 a band under it. Returns a list."""
    regions = rig.get("rf_regions")
    if not regions:
        return []
    from mathutils.kdtree import KDTree
    mw = np.array(rig.matrix_world)
    world = {k: np.array(v, np.float64).reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
             for k, v in regions.items() if len(v)}
    arms = {k: v for k, v in world.items() if k.startswith("arm.")}
    legs = {k: v for k, v in world.items() if k.startswith("leg.")}
    bodies = [v for k, v in world.items() if k.startswith("body")]
    systems = []
    if arms and bodies:
        systems.append((dict(arms, body=np.concatenate(bodies)), min(float(v[:, 2].max()) for v in arms.values()),
                        ARMPIT))
    if len(legs) == 2:
        systems.append((legs, min(float(v[:, 2].max()) for v in legs.values()), CROTCH))
    if not systems:
        return []
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    e = e[np.argsort(e[:, 0], kind="stable")]
    start = np.searchsorted(e[:, 0], np.arange(len(P) + 1))
    out = []
    for marks, top, band in systems:
        keys = sorted(marks)
        code = {k: i for i, k in enumerate(keys)}
        # Seeds: only vertices the slices cut through on a known surface (an arm's or a leg's own
        # curve, or the torso's). Nothing is guessed from distance, so a hand beyond the trace keeps
        # its arm's label.
        lab = np.full(len(P), -1)
        exact = 1e-3 * height
        for k in keys:
            for p in marks[k]:
                _, i, d = kd.find(p)
                if d is not None and d < exact:
                    lab[i] = code[k]
        if (lab >= 0).sum() == 0:
            continue
        # Grow the labels outward along the mesh's own edges, one ring at a time from the newest
        # vertices: touching surfaces share no edge, so a hand on a hip cannot pass its label over.
        front = np.flatnonzero(lab >= 0)
        while len(front):
            counts = start[front + 1] - start[front]
            idx = np.repeat(start[front], counts) + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
            src, dst = np.repeat(front, counts), e[idx, 1]
            fresh = lab[dst] < 0
            src, dst = src[fresh], dst[fresh]
            dst, first = np.unique(dst, return_index=True)
            lab[dst] = lab[src[first]]
            front = dst
        lab[P[:, 2] > top] = -1  # above where the arms leave the body, or the legs meet
        out.append((lab, code, np.clip((top - P[:, 2]) / (band * height), 0.0, 1.0)))
    return out


def _allowed(region, name):
    """Whether skin labelled `region` may keep bone `name`."""
    base, _, sd = name.partition(".")
    base = base.split("_0")[0]
    if base == "upperarm_swing":  # the shoulder helper spans the armpit: body and its own arm
        return not region.startswith("arm.") or sd == region[-1]
    if region.startswith("arm."):
        return (base in ARM_BONES and sd == region[-1]) or name == f"clavicle.{region[-1]}"
    if region.startswith("leg."):
        return not (base in LEG_BONES and sd and sd != region[-1])
    return base not in ARM_BONES  # the body


def _keep_apart(W, P, T, rig, names, height, rep, systems):
    """Where an arm hangs against the body, or legs press together, bone heat lets each pull the
    other's skin. Detection sliced them apart (rig["rf_regions"], labelled by region_labels into
    `systems`): arm skin keeps only its arm's bones, body skin loses the arm bones, and each leg's
    skin loses the other leg's bones."""
    cols = np.arange(len(names))
    fixed = 0
    for lab, code, fade in systems:
        original = W.copy()
        fade = fade[:, None]
        allowed = {i: np.array([_allowed(k, n) for n in names]) for k, i in code.items()}
        before = W.sum(1)
        for i, ok in allowed.items():
            W[np.ix_(lab == i, cols[~ok])] = 0.0
        after = W.sum(1)
        fixed += int((after < before - 1e-6).sum())
        # Skin the other side mostly pulled (thigh under a hanging hand) keeps only crumbs of its
        # own bones: refill it from its neighbours instead.
        weak = (lab >= 0) & (after < 0.25 * before)
        if weak.any():
            _fill(W, T, weak)
            for i, ok in allowed.items():
                W[np.ix_(lab == i, cols[~ok])] = 0.0
        for i, ok in allowed.items():
            empty = (lab == i) & (W.sum(1) == 0)
            if empty.any():  # nothing allowed reached it: take the nearest allowed bone
                segs = _bone_segments(rig, names)
                j = np.flatnonzero(ok)
                W[np.flatnonzero(empty), j[nearest_bone(P[empty], [segs[c] for c in j])]] = 1.0
        # Blend back toward the weights before near the armpit or crotch, so there is no step: the
        # crease itself must stay one skin, or all of its opening lands on a single ring of edges.
        W[:] = fade * W + (1.0 - fade) * original
    if fixed and rep is not None:
        rep.add(f"kept touching limbs' skin apart on {fixed} points")


HAND_BONES = ("hand", "thumb", "index", "middle", "ring", "pinky")
FOREARM_DOWN = ("forearm", "forearm_twist") + HAND_BONES


FAINT = 0.2  # a side holding less than this share of the two is only a trace there


def _isolate_sim_bones(W, V, T, piece, held, rig, names, height):
    """Keep cloth/hair simulation bones from stealing weights on unrelated solid body pieces,
    and weight thin open 2D cloth/hair sheets directly to the sim bone grid they sit on."""
    sim_cols = [j for j, n in enumerate(names) if rig.data.bones[n].get("rf_mod_kind") in ("hair", "cloth")]
    if not sim_cols:
        return
    sim_set = set(sim_cols)
    non_sim_cols = [j for j in range(len(names)) if j not in sim_set]
    sim_segs = _bone_segments(rig, [names[j] for j in sim_cols])
    body_segs = _bone_segments(rig, [names[j] for j in non_sim_cols]) if non_sim_cols else []

    def _dists(P, segs):
        out = np.empty((len(P), len(segs)), dtype=np.float64)
        for k, (h, t) in enumerate(segs):
            d = t - h
            ll = max(float(d @ d), 1e-12)
            f = np.clip(((P - h) @ d) / ll, 0.0, 1.0)
            out[:, k] = np.linalg.norm(P - (h + f[:, None] * d), axis=1)
        return out

    # Group sim columns by module key so we can tell if a solid body piece actually contains a
    # sim module or merely had its root bone tucked slightly inside the head/back.
    sim_by_mod = {}
    for j in sim_cols:
        mk = rig.data.bones[names[j]].get("rf_mod") or names[j]
        sim_by_mod.setdefault(mk, set()).add(j)

    for pc in np.unique(piece):
        rows = np.flatnonzero(piece == pc)
        h_pc = held.get(int(pc), set())
        non_sim_in = h_pc - sim_set
        if non_sim_in:
            # Solid body piece holding non-sim bones: strip any sim module that is NOT mostly
            # inside this piece (e.g. a ponytail/cape spawned behind a bald head or torso).
            drop = []
            for mk, cols_m in sim_by_mod.items():
                inside_cnt = len(h_pc & cols_m)
                if inside_cnt == 0 or (len(non_sim_in) >= 3 and inside_cnt < max(2, len(cols_m) // 2 + 1)):
                    drop.extend(cols_m)
            if drop:
                W[np.ix_(rows, drop)] = 0.0
                s = W[rows].sum(1, keepdims=True)
                ok = s[:, 0] > 1e-9
                W[rows[ok]] /= s[ok]
        elif not h_pc:
            # Open 2D sheet (cape/skirt/ribbon): if it sits directly on sim bones, skin it to them.
            ds = _dists(V[rows], sim_segs)
            min_s = ds.min(1)
            min_b = _dists(V[rows], body_segs).min(1) if body_segs else np.full(len(rows), np.inf)
            if float(np.median(min_s)) < 0.08 * height and float(np.median(min_s)) < float(np.median(min_b)):
                sigma = max(0.05 * height, float(np.median(min_s)) * 2.5, 1e-4)
                ws = np.exp(-0.5 * (ds / sigma) ** 2)
                ws /= np.maximum(ws.sum(1, keepdims=True), 1e-12)
                W[rows] = 0.0
                W[np.ix_(rows, sim_cols)] = ws
                tp = T[np.isin(T[:, 0], rows)]
                if len(tp):
                    _relax(W, tp, np.isin(np.arange(len(W)), rows), 3, 0.5)


def _hands_off_legs(W, names, T=None, skin=None):
    """A hand resting on a thigh or in front of the groin shares no joint with the leg, and the least
    leg weight on a fingertip holds it back when the arm lifts (a tear from the finger to the hip).
    Where the leg side is only a trace (under FAINT of the two) it lets go, point by point; a trace
    of the arm on leg or waist skin is left as it is, so it never takes a real leg weight away. Where both are real the side with
    less weight lets go, a connected patch of such points (edges from triangles T) as one, or a
    piece tears in two. Only on `skin` when given (the body and its clothes): a loose piece by the
    hand keeps the mix of the skin it follows, or it swings into the body with the hand. Forearm
    and hand against the leg bones, then hand and fingers against the pelvis and spine too.
    Keeping touching limbs apart (_keep_apart) does this where detection sliced them; this holds
    without its marks, and after the steps that share weights between points. Returns the number
    of points changed."""
    base = [n.partition(".")[0].split("_0")[0] for n in names]

    def cols(group):
        return np.array([b in group for b in base])

    changed = np.zeros(len(W), bool)
    lower = cols(FOREARM_DOWN)
    legs = cols(LEG_BONES)
    hands = cols(HAND_BONES)
    if hands.any():
        # Faint hand/finger bone-heat bleed (< 25% of hand+trunk/leg) onto a nearby leg, hip, waist,
        # clavicle, or apron drags out into sharp spikes when the arms lift overhead; hands never
        # share a joint with legs, pelvis, spine, or clavicles.
        trunk_legs = cols(LEG_BONES + ("pelvis", "spine", "clavicle"))
        if trunk_legs.any():
            h_sum = W[:, hands].sum(1)
            l_sum = W[:, trunk_legs].sum(1)
            m_bleed = (h_sum > 0) & (l_sum > 0.5 * W.sum(1)) & (h_sum < 0.25 * (h_sum + l_sum))
            if skin is not None:
                m_bleed &= skin
            if m_bleed.any():
                rows = W[m_bleed]
                total = rows.sum(1)
                rows[:, hands] = 0.0
                W[m_bleed] = rows * (total / np.maximum(rows.sum(1), 1e-12))[:, None]
                changed |= m_bleed
    # Upper arm and hand/fingers on the same side are separated by the forearm (2+ joints apart):
    # coarse/voxel bone heat bleeding hand weight onto the upper arm (or upper-arm weight onto the
    # hand) tears when the elbow bends and wrist twists. Drop the smaller non-adjacent share and
    # redistribute it across the vertex's remaining bones (preserving any existing forearm blend
    # at the elbow without injecting forearm weight onto shoulder vertices).
    col_idx = {n: j for j, n in enumerate(names)}
    for s in ("L", "R"):
        fa_j = col_idx.get(f"forearm.{s}")
        if fa_j is None:
            continue
        up_cols = np.array([n in (f"upperarm.{s}", f"upperarm_swing.{s}", f"upperarm_twist.{s}") for n in names])
        ha_cols = np.array([n.endswith(f".{s}") and n.partition(".")[0].split("_0")[0] in HAND_BONES for n in names])
        if not (up_cols.any() and ha_cols.any()):
            continue
        u_w = W[:, up_cols].sum(1)
        h_w = W[:, ha_cols].sum(1)
        cl_j = col_idx.get(f"clavicle.{s}")
        prox_w = u_w + (W[:, cl_j] if cl_j is not None else 0.0)
        skip_m = (u_w > 0.01) & (h_w > 0.01)
        if skin is not None:
            skip_m &= skin
        if skip_m.any():
            up_dom = skip_m & (prox_w >= h_w)
            ha_dom = skip_m & (h_w > prox_w)
            if up_dom.any():
                # At the elbow (where forearm already carries weight), split half of the dropped
                # hand weight to forearm and half proportionally across remaining bones; elsewhere
                # (shoulder/chest bleed), just drop hand weight and renormalize.
                rows = W[up_dom]
                tot = rows.sum(1)
                drop = rows[:, ha_cols].sum(1)
                rows[:, ha_cols] = 0.0
                has_fa = rows[:, fa_j] > 0.05
                rows[has_fa, fa_j] += 0.5 * drop[has_fa]
                W[up_dom] = rows * (tot / np.maximum(rows.sum(1), 1e-12))[:, None]
            if ha_dom.any():
                rows = W[ha_dom]
                tot = rows.sum(1)
                drop = rows[:, up_cols].sum(1)
                rows[:, up_cols] = 0.0
                has_fa = rows[:, fa_j] > 0.05
                rows[has_fa, fa_j] += 0.5 * drop[has_fa]
                W[ha_dom] = rows * (tot / np.maximum(rows.sum(1), 1e-12))[:, None]
            changed |= skip_m
    e_all = None if T is None else np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    for near, far in ((lower, cols(LEG_BONES)),
                      (cols(HAND_BONES), cols(LEG_BONES + ("pelvis", "spine")))):
        # The arm's side is weighed by the whole lower arm, so a hand's edge on forearm skin counts.
        a, b = W[:, lower].sum(1), W[:, far].sum(1)
        # A trace of the arm stays: it tears nothing.
        both = (W[:, near].sum(1) > 0) & (b > 0) & (a >= FAINT * (a + b))
        # Skin that is mostly neither's (the waist, held by the spine) is not theirs to part.
        both &= a + b >= 0.5 * W.sum(1)
        if skin is not None:
            both &= skin
        if not both.any():
            continue
        share = a[both] / (a[both] + b[both])
        arm = share >= 0.5
        real = np.zeros(len(W), bool)
        real[both] = (share >= FAINT) & (share <= 1.0 - FAINT)
        if T is not None and real.any():
            e = e_all[real[e_all].all(1)]
            patch = components(len(W), np.column_stack([e, e[:, 1]]))[real]
            _, patch = np.unique(patch, return_inverse=True)
            arm[real[both]] = (np.bincount(patch, a[real]) >= np.bincount(patch, b[real]))[patch]
        rows = W[both]
        total = rows.sum(1)
        rows[np.ix_(arm, far)] = 0.0
        rows[np.ix_(~arm, near)] = 0.0
        W[both] = rows * (total / np.maximum(rows.sum(1), 1e-12))[:, None]
        changed |= both
    return int(changed.sum())


def _fill(W, T, holes, passes=4):
    """Rewrite rows `holes` from the rows around them: ring by ring inward from the edge of the
    hole, then averaging passes so the fill blends in. Ring copying leaves streaks across a hole many
    rings deep (a dense mesh under a resting hand), so the passes grow with the depth."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    e = np.unique(e[holes[e[:, 0]]], axis=0)
    todo = holes.copy()

    def average(dst, src):
        u, k = np.unique(dst, return_inverse=True)
        acc = np.zeros((len(u), W.shape[1]))
        np.add.at(acc, k, W[src])
        return u, acc / np.bincount(k)[:, None]

    rings = 0
    while todo.any():
        ring = todo[e[:, 0]] & ~todo[e[:, 1]]
        if not ring.any():
            break
        u, avg = average(e[ring, 0], e[ring, 1])
        W[u] = avg
        todo[u] = False
        rings += 1
    if not len(e):
        return
    e = e[np.argsort(e[:, 0], kind="stable")]
    u, starts, cnt = np.unique(e[:, 0], return_index=True, return_counts=True)
    cols = np.flatnonzero(W[np.unique(e)].any(0))
    for _ in range(max(passes, min(4 * rings, 200))):
        avg = np.add.reduceat(W[e[:, 1]][:, cols], starts) / cnt[:, None]
        W[np.ix_(u, cols)] = 0.5 * W[np.ix_(u, cols)] + 0.5 * avg


LIMB_FADE = 0.35  # share of an upper arm past which its skin no longer follows the torso


def _limb_roots(W, P, rig, names, skip=None):
    """Skin that mostly follows an upper arm lets go of the torso's bones (clavicle, spine) by
    LIMB_FADE of the way down the arm. Bone heat and smoothing carry the shoulder's blend down a
    coarse arm's few rings, and raised, that skin lags its bone. (The same for thighs cost the hips
    their give in sit and kick: their skin keeps the pelvis's share.)

    Only skin nearer the arm's bones than any other: where bone heat is unsure (a goblin's waist
    beside a hanging arm: arm, pelvis and thigh about a fifth each) the arm may lead by a hair, and
    taking the torso's share made the waist follow the arm (83%) and tear when it rose."""
    col = {n: j for j, n in enumerate(names)}
    mw = rig.matrix_world
    segs = _bone_segments(rig, names)
    for root, chain in (("upperarm", ARM_BONES),):
        for s in ("L", "R"):
            j = col.get(f"{root}.{s}")
            if j is None:
                continue
            torso = np.array([n.partition(".")[0].split("_0")[0] not in chain for n in names])
            arm = np.array([not t and n.endswith(f".{s}") for n, t in zip(names, torso)])
            b = rig.data.bones[f"{root}.{s}"]
            h, t = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
            d = t - h
            u = ((P - h) @ d) / max(d @ d, 1e-12)
            m = (W.argmax(1) == j) & (u > 0) & (True if skip is None else ~skip)
            if m.any():
                rows = np.flatnonzero(m)
                m[rows[~arm[nearest_bone(P[rows], segs)]]] = False
            if not m.any():
                continue
            keep = np.clip(1.0 - u[m] / LIMB_FADE, 0.0, 1.0)[:, None]
            rows = W[m]
            moved = (rows[:, torso] * (1.0 - keep)).sum(1)
            rows[:, torso] *= keep
            rows[:, j] += moved
            W[m] = rows


def _edges(T):
    """Each triangle's edges, once per triangle and one way."""
    return np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])


def _relax(W, T, mask, passes, factor=0.5, e=None):
    """Average the rows in `mask` with their neighbours' `passes` times (the others stay put).
    e: _edges(T), when the caller has them. Works on the rows and bones involved only, which keeps
    it quick on a body of a million points."""
    e = _edges(T) if e is None else e
    e = np.concatenate([e, e[:, ::-1]])
    e = e[mask[e[:, 0]]]
    if not len(e) or passes <= 0:
        return
    e = e[np.argsort(e[:, 0], kind="stable")]
    u, starts, cnt = np.unique(e[:, 0], return_index=True, return_counts=True)
    rows = np.unique(e)
    cols = np.flatnonzero(W[rows].any(0))
    S = W[np.ix_(rows, cols)]
    a, b = np.searchsorted(rows, u), np.searchsorted(rows, e[:, 1])
    for _ in range(passes):
        avg = np.add.reduceat(S[b], starts) / cnt[:, None]
        S[a] = (1 - factor) * S[a] + factor * avg
    W[np.ix_(rows, cols)] = S


def _rings(T, mask, n, e=None):
    """mask grown by n rings of the mesh's edges (e: _edges(T), when the caller has them)."""
    e = _edges(T) if e is None else e
    m = mask.copy()
    for _ in range(n):
        g = m.copy()
        g[e[m[e[:, 0]], 1]] = True
        g[e[m[e[:, 1]], 0]] = True
        m = g
    return m


SHOULDER = 40  # extra smoothing passes over a shoulder's blend, at typical density (3 rings wider)


def _shoulders(W, V, T, names, height, passes=None, rings=None):
    """Widen the blend where each upper arm meets the torso, on meshes no coarser than typical.

    Raised overhead from an A pose an arm turns about 115 degrees, and bone heat's blend in the
    armpit is narrow: its back fold tore. The smoothing reaches the same share of the body at any
    density, unless passes and rings are given. (Coarse meshes need the opposite: see _limb_roots.)
    The shoulder helper counts as arm: a hanging arm's blend runs through it far down the back, and
    left out of the smoothing there it tore on the dense realistic body (47 small tears, 12 with)."""
    k = EDGE * height / max(float(np.linalg.norm(V[T[:, 0]] - V[T[:, 1]], axis=1).mean()), 1e-12)
    if k < 1 / 1.5:
        return
    if passes is None:
        passes, rings = min(int(round(SHOULDER * k * k)), 200), int(round(3 * k))
    col = {n: j for j, n in enumerate(names)}
    torso = np.array([n.partition(".")[0].split("_0")[0] not in LEG_BONES + ARM_BONES for n in names])
    e = _edges(T)
    for s in ("L", "R"):
        j = col.get(f"upperarm.{s}")
        if j is None:
            continue
        arm = W[:, j] + (W[:, col[f"upperarm_swing.{s}"]] if f"upperarm_swing.{s}" in col else 0.0)
        zone = (arm > 0.02) & (W[:, torso].sum(1) > 0.02)
        _relax(W, T, _rings(T, zone, rings, e), passes, e=e)


CROTCH_PASSES = 10  # smoothing passes over the crotch's blend between the thighs, at typical density


def _contacts(P, piece, mask, height):
    """Pairs of points in `mask` on different pieces that touch (within TOUCH of the height)."""
    from mathutils.kdtree import KDTree
    idx = np.flatnonzero(mask)
    if len(idx) < 2 or len(np.unique(piece[idx])) < 2:
        return np.zeros((0, 2), np.int64)
    kd = KDTree(len(idx))
    for k, i in enumerate(idx):
        kd.insert(P[i], k)
    kd.balance()
    r = TOUCH * height
    pairs = [(i, idx[k]) for i in idx for _, k, _ in kd.find_range(P[i], r)
             if idx[k] > i and piece[idx[k]] != piece[i]]
    return np.array(pairs, np.int64).reshape(-1, 2)


SKIRT_ROLES = ("skirt_front_01", "skirt_front_02", "skirt_back_01", "skirt_back_02",
               "skirt_side_01.L", "skirt_side_02.L", "skirt_side_01.R", "skirt_side_02.R")


def _gown_blend(W, V, T, piece, rig, names, height, stiff):
    """Reserve a tube around both legs for draping, or blend it directly on rigs without panels."""
    col = {n: j for j, n in enumerate(names)}
    need = ("pelvis", "thigh.L", "thigh.R", "shin.L", "shin.R")
    if not all(k in col for k in need):
        return np.zeros(len(V), bool)
    mw = rig.matrix_world
    p_pelv = col["pelvis"]
    p_tl, p_tr = col["thigh.L"], col["thigh.R"]
    p_sl, p_sr = col["shin.L"], col["shin.R"]
    hl = np.array(mw @ rig.data.bones["thigh.L"].head_local)
    hr = np.array(mw @ rig.data.bones["thigh.R"].head_local)
    kl = np.array(mw @ rig.data.bones["shin.L"].head_local)
    kr = np.array(mw @ rig.data.bones["shin.R"].head_local)
    al = np.array(mw @ rig.data.bones["shin.L"].tail_local)
    ar = np.array(mw @ rig.data.bones["shin.R"].tail_local)
    hip_z = 0.5 * (hl[2] + hr[2])
    knee_z = 0.5 * (kl[2] + kr[2])
    ankle_z = 0.5 * (al[2] + ar[2])
    leg_h = hip_z - ankle_z
    if leg_h < 0.15 * height:
        return np.zeros(len(V), bool)
    cx = 0.5 * (hl[0] + hr[0])
    cy = 0.5 * (hl[1] + hr[1])
    hip_hw = max(0.5 * abs(hl[0] - hr[0]), 0.03 * height)

    gown = np.zeros(len(V), bool)
    z_slices = np.linspace(ankle_z + 0.15 * leg_h, hip_z - 0.15 * leg_h, 7)
    tri_pc = piece[T[:, 0]]
    v_z = V[:, 2]
    for pc in np.unique(piece):
        pm = (piece == pc) & ~stiff
        if pm.sum() < 40:
            continue
        pz = v_z[pm]
        if pz.min() > ankle_z + 0.35 * leg_h or pz.max() < hip_z - 0.05 * leg_h:
            continue
        pt = T[tri_pc == pc]
        if not len(pt):
            continue
        tz = v_z[pt]
        tmin, tmax = tz.min(1), tz.max(1)
        hits = 0
        for zk in z_slices:
            cut = pt[(tmin <= zk) & (tmax >= zk)]
            if len(cut) < 6:
                continue
            uv, inv_u = np.unique(cut, return_inverse=True)
            # Single connected loop at this Z slice enclosing both legs across front (-Y) and back (+Y)
            lab = components(len(uv), inv_u.reshape(-1, 3))
            ids, cnts = np.unique(lab, return_counts=True)
            main = uv[lab == ids[int(np.argmax(cnts))]]
            pts_k = V[main]
            spans_lr = (pts_k[:, 0].max() > cx + 0.7 * hip_hw) and (pts_k[:, 0].min() < cx - 0.7 * hip_hw)
            near_mid = np.abs(pts_k[:, 0] - cx) < 0.65 * hip_hw
            front_back = near_mid.any() and (pts_k[near_mid, 1].min() < cy - 0.02 * height) and (pts_k[near_mid, 1].max() > cy + 0.02 * height)
            if spans_lr and front_back and (cnts.max() / max(len(uv), 1)) > 0.75:
                hits += 1
        if hits >= 4:
            # Exclude foot/shoe vertices weighted to feet/toes; blend the whole tubular skirt to its hem.
            foot_cols = [col[k] for k in ("foot.L", "foot.R", "toe.L", "toe.R") if k in col]
            not_foot = (W[:, foot_cols].sum(1) < 0.25) if foot_cols else np.ones(len(V), bool)
            gown |= pm & not_foot & (v_z <= hip_z + 0.03 * height) & (v_z >= ankle_z - 0.03 * leg_h)

    if not gown.any():
        return gown
    if all(r in col for r in SKIRT_ROLES):
        arms = [i for i, name in enumerate(names) if name.partition(".")[0].split("_0")[0] in ARM_BONES]
        ids = np.flatnonzero(gown)
        gown[ids[W[np.ix_(ids, arms)].sum(1) > .5]] = False
        return gown
    if int(gown.sum()) < 60:
        return np.zeros(len(V), bool)

    gi = np.flatnonzero(gown)
    Pg = V[gi]
    fade_top = _smooth((hip_z + 0.03 * height - Pg[:, 2]) / max(0.08 * height, 1e-6))
    front = _smooth((cy - Pg[:, 1]) / max(0.08 * height, 1e-6))
    half_span = (1.65 - 0.45 * front) * hip_hw
    u_lr = _smooth((Pg[:, 0] - (cx - half_span)) / np.maximum(2.0 * half_span, 1e-6))
    t_pelv = _smooth((Pg[:, 2] - knee_z) / max(hip_z - knee_z, 1e-6))
    t_shin = _smooth((knee_z - Pg[:, 2]) / max(0.75 * max(knee_z - ankle_z, 1e-6), 1e-6)) * 0.58
    t_thigh = np.maximum(1.0 - t_pelv - t_shin, 0.0)
    leg_cols = [p_pelv, p_tl, p_tr, p_sl, p_sr]
    mass = W[gi][:, leg_cols].sum(1)
    new_leg = np.zeros((len(gi), len(leg_cols)), dtype=np.float64)
    new_leg[:, 0] = t_pelv
    new_leg[:, 1] = t_thigh * u_lr
    new_leg[:, 2] = t_thigh * (1.0 - u_lr)
    new_leg[:, 3] = t_shin * u_lr
    new_leg[:, 4] = t_shin * (1.0 - u_lr)
    for k_c, col_j in enumerate(leg_cols):
        W[gi, col_j] = (1.0 - fade_top) * W[gi, col_j] + fade_top * (mass * new_leg[:, k_c])
    Tg = T[gown[T].any(1)]
    if len(Tg):
        _relax(W, Tg, gown, 6, 0.5)
    return gown


def drape(W, V, T, piece, rig, names, height, gown, movable, limit):
    """Fit a continuous hem to the current hips and knees after the ordinary limb solve."""
    from . import folds

    col = {n: i for i, n in enumerate(names)}
    if not all(r in col for r in SKIRT_ROLES):
        return

    def center(bone):
        return np.mean([rig.matrix_world @ rig.data.bones[bone + s].head_local for s in (".L", ".R")], axis=0)

    hip = center("thigh")
    depth = max(hip[2] - center("shin")[2], 1e-6)
    waist = movable & (V[:, 2] >= hip[2]) & (V[:, 2] <= hip[2] + .10 * height)
    legs = [col[n] for n in ("thigh.L", "thigh.R", "shin.L", "shin.R")]
    belt = waist | (gown & movable)
    attached = np.isin(piece, np.unique(piece[gown]))
    low_edge = np.full(piece.max() + 1, np.inf)
    np.minimum.at(low_edge, piece, V[:, 2])
    belt &= attached | (low_edge[piece] >= hip[2])
    W[belt, col["pelvis"]] += W[np.ix_(belt, legs)].sum(1)
    W[np.ix_(belt, legs)] = 0
    # Each ring blends two adjacent panels. The wider back covers a tucked heel.
    gi = np.flatnonzero(gown & movable)
    x, y, z = (V[gi] - hip).T
    peak = y**2 / (x**2 + y**2 + 1e-12 * height**2)
    peak = np.where(y > 0, 1 - (1 - peak)**1.5, peak)
    panels = np.column_stack((peak * (y < 0), peak * (y >= 0),
                              (1 - peak) * (x > 0), (1 - peak) * (x <= 0)))
    d = -z / depth
    pelvis = 1 - _smooth((d + .16) / .9)
    low = _smooth((d - .75) / .45)
    target = np.zeros((len(gi), len(names)))
    target[:, col["pelvis"]] = pelvis
    target[:, [col[k] for k in SKIRT_ROLES[::2]]] = panels * (1 - pelvis - low)[:, None]
    target[:, [col[k] for k in SKIRT_ROLES[1::2]]] = panels * low[:, None]
    W[gi] += _smooth((d + .06) / .21)[:, None] * (target - W[gi])
    patch = belt & attached
    W[patch] = clean(W[patch], limit, 0.)
    folds.ease(V, T, W, rig, names, height, patch, drape=True)
    W[patch] = clean(W[patch], limit, 0.)


def _crotch(W, V, T, names, height, piece=None):
    """Widen the blend between the two thighs at the crotch, on meshes no coarser than typical:
    where it is narrow, a seam down the middle (between legs pressed together, a trouser seam) has
    one thigh on one side and the other thigh on the other, and tears when one leg lifts.

    Layers lying on each other there (a shirt's hem on the trousers' waist) are smoothed as one
    surface where they touch: smoothed apart, each over its own piece, they drifted apart and a
    twisting waist opened gaps between them."""
    k = EDGE * height / max(float(np.linalg.norm(V[T[:, 0]] - V[T[:, 1]], axis=1).mean()), 1e-12)
    col = {n: j for j, n in enumerate(names)}
    if k < 1 / 1.5 or "thigh.L" not in col or "thigh.R" not in col:
        return
    zone = (W[:, col["thigh.L"]] > 0.02) & (W[:, col["thigh.R"]] > 0.02)
    e = _edges(T)
    mask = _rings(T, zone, max(int(round(k)), 1), e)
    touch = _contacts(V, piece, mask, height) if piece is not None else np.zeros((0, 2), np.int64)
    _relax(W, T, mask, min(int(round(CROTCH_PASSES * k * k)), 200), e=np.concatenate([e, touch]))
    if len(touch):
        pts, local = np.unique(touch, return_inverse=True)
        grp = _groups(len(pts), local.reshape(-1, 2))
        acc = np.zeros((grp.max() + 1, W.shape[1]))
        np.add.at(acc, grp, W[pts])
        W[pts] = acc[grp] / np.bincount(grp)[grp][:, None]


PLATE = 0.6  # least share of a piece's weight on one bone for it to ride that bone alone
TOUCH = 0.001  # points of two pieces closer than this share of height touch
FEW = 6  # touching pairs between two pieces that still count as meeting at a point, not lying along


def _plates(W, piece, hard, stiff, loose=(), P=None, joints=None, segs=None):
    """A piece around a single bone that is not a garment on the body (a robot's armour plate, a
    blockout's forearm), `hard` {piece: bones inside it}, and follows that bone for at least PLATE
    of its weight rides it alone: blended, a mech's thigh plate sheared across the hip and its
    shoulder shell swelled. So does a loose piece around no bone (`loose`, points P) beside a joint
    rather than around one (no joint, `joints` heads, inside its box): a thin plate on a mech's
    foot (foot 0.69, shin 0.31) tore squatting, where a shoe's collar round the ankle must bend; a
    skirt or a cape, spread over several bones, bends. Coarse meshes only: on a dense body a shoe's
    parts made rigid tore squatting. A piece around a joint (a hip block over the thighs' tops, a
    knee ball) is not a plate: `_joint_pieces` picks the bone it rides. Nor is a piece whose box
    holds the middle of a bone joined to its own (`segs`, the bones' heads and tails): it spans a
    joint whose other bone lies just outside it (a skeleton's leg piece of thigh
    and shin, its thin thigh bone just in front of it, rode the shin whole and its thigh lagged).
    Returns a mask of the points made rigid."""
    out = np.zeros(len(W), bool)
    if not hard and not loose:
        return out
    ids, inv = np.unique(piece, return_inverse=True)
    S = np.zeros((len(ids), W.shape[1]))
    np.add.at(S, inv, W)
    top = S.argmax(1)
    share = S[np.arange(len(ids)), top] / np.maximum(S.sum(1), 1e-12)

    def beside(k):  # no joint inside the loose piece's box
        m = inv == k
        lo, hi = P[m].min(0), P[m].max(0)
        return not ((joints >= lo) & (joints <= hi)).all(1).any()

    def within(k, j):  # no bone joined to its own reaches its middle inside the piece's box
        if segs is None or P is None:
            return True
        h, t = segs[j]
        m = inv == k
        lo, hi = P[m].min(0), P[m].max(0)
        tol = 1e-4 * float(np.linalg.norm(t - h))
        for k2, (h2, t2) in enumerate(segs):
            if k2 != j and (np.linalg.norm(h2 - t) < tol or np.linalg.norm(t2 - h) < tol):
                mid = 0.5 * (h2 + t2)
                if ((mid >= lo) & (mid <= hi)).all():
                    return False
        return True

    ride = np.array([share[k] >= PLATE and ((hard.get(pc) == {int(top[k])} and within(k, int(top[k])))
                                            or (pc in loose and beside(k)))
                     for k, pc in enumerate(ids)])
    rows = ride[inv] & ~stiff
    r = np.flatnonzero(rows)
    W[r] = 0.0
    W[r, top[inv[r]]] = 1.0
    stiff[r] = True
    return rows


def _near_bones(W, piece, rig, names, stiff, skip, share=0.5):
    """A piece other than the body (a backpack, an armour plate, a mech's foot) that mostly follows
    one bone (`share` of its weight or more) keeps weight only on bones reached from it through
    neighbours (parent, children, siblings) that carry a tenth of the piece or more, and on those
    neighbours. Bone heat also hands a piece bones further along the chain, which move apart from
    it: a backpack on the chest took some neck and head and tore when the head turned; a mech's
    foot plate a third of the thigh (through a shin with 7%) and tore squatting. A boot from shin
    to toes keeps them all. Not clothes (`skip`) or the biggest piece. Returns how many points
    changed."""
    col = {n: j for j, n in enumerate(names)}
    near = {}
    for j, n in enumerate(names):
        b = rig.data.bones[n]
        s = {j} | {col[c.name] for c in b.children if c.name in col}
        if b.parent is not None:
            s |= {col[c.name] for c in b.parent.children if c.name in col}
            if b.parent.name in col:
                s.add(col[b.parent.name])
        near[j] = s
    ids, inv, cnt = np.unique(piece, return_inverse=True, return_counts=True)
    big = int(np.argmax(cnt))
    changed = 0
    for k, pc in enumerate(ids):
        if k == big or pc in skip:
            continue
        m = np.flatnonzero((inv == k) & ~stiff)
        if len(m) < 3:
            continue
        S = W[m].sum(0)
        top = int(S.argmax())
        if S[top] < share * S.sum():
            continue
        keep, grown, grow = set(near[top]), {top}, [top]
        while grow:  # on through neighbours that carry a tenth of the piece
            for i in near[grow.pop()]:
                if i not in grown and S[i] >= 0.1 * S.sum():
                    grown.add(i)
                    keep |= near[i]
                    grow.append(i)
        far = np.ones(W.shape[1], bool)
        far[list(keep)] = False
        if not (W[m][:, far] > 0).any():
            continue
        sub = W[m]
        sub[:, far] = 0.0
        tot = sub.sum(1, keepdims=True)
        lone = tot[:, 0] <= 0
        sub[lone, top] = 1.0
        tot[lone] = 1.0
        W[m] = sub / tot
        changed += len(m)
    return changed


SLIVER = 0.05  # share of a loose piece's weight under which an arm bone lets go of it


def _unit_v(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _arm_slivers(W, P, piece, mask, rig, names):
    """A piece holding no arm bone (`mask`: a cape round the trunk, a scarf, a loose strap) that
    carries one arm at a few points only (its bones together under SLIVER of the piece's weight)
    lets go of that arm. Those points lie nearest the arm (a cape's top corner just under a
    skeleton mini's upper arm took 0.8 of it) and, raising the arm, tore away from the rest of the
    piece riding the trunk. Summed over the arm, not bone by bone: a poncho carrying 4% each of
    upper arm, forearm and hand moves with that arm. Not a bone the points wrap round (in six of
    eight directions about it, from just inside its head, where an armhole's ring sits): a
    garment's armhole follows the arm. A point left on the arm alone takes the weights of the
    piece's nearest point off the arm (a skirt point beside a hanging hand stays with the skirt,
    not the clavicle). Returns how many points changed."""
    stem = [n.partition(".")[0].split("_0")[0] for n in names]
    arm = np.array([t in ARM_BONES for t in stem])
    side = np.array([n.rpartition(".")[2] if "." in n else "" for n in names])
    mw = rig.matrix_world
    changed = 0
    for pc in np.unique(piece[mask]):
        m = np.flatnonzero(mask & (piece == pc))
        S = W[m].sum(0)
        drop = np.zeros(len(names), bool)
        for sd in np.unique(side[arm]):
            limb = arm & (side == sd)
            if 0 < S[limb].sum() < SLIVER * S.sum():
                drop |= limb & (S > 0)
        for j in np.flatnonzero(drop):
            b = rig.data.bones[names[j]]
            h, t = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
            ax = _unit_v(t - h)
            q = P[m[W[m, j] > 0.25]] - h  # where the arm carries them, not a smoothed fringe
            s = q @ ax
            q = q - np.outer(s, ax)
            r = np.linalg.norm(q, axis=1)
            reach = float(np.median(r)) if len(r) else 0.0  # the ring's own radius
            q = q[(s >= -reach) & (s <= float(np.linalg.norm(t - h)))]  # alongside the bone
            e1 = _unit_v(np.cross(ax, [0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0.0, 0.0]))
            ang = np.arctan2(q @ np.cross(ax, e1), q @ e1)
            if len(np.unique(np.floor((ang + np.pi) / (np.pi / 4)).astype(int) % 8)) >= 6:
                drop[j] = False
        if not drop.any():
            continue
        sub = W[m]
        hit = (sub[:, drop] > 0).any(1)
        sub[:, drop] = 0.0
        tot = sub.sum(1)
        lone = np.flatnonzero(hit & (tot <= 0))
        donor = np.flatnonzero(~hit & (tot > 0))
        if not len(donor):
            donor = np.flatnonzero(tot > 0)
        if len(lone) and len(donor):  # a point on the arm alone: its piece's nearest point off it
            from mathutils.kdtree import KDTree
            kd = KDTree(len(donor))
            for i, k in enumerate(donor):
                kd.insert(P[m[k]], i)
            kd.balance()
            near = donor[[kd.find(P[m[k]])[1] for k in lone]]
            sub[lone] = sub[near]
            tot[lone] = tot[near]
        ok = hit & (tot > 0)
        W[m[ok]] = sub[ok] / tot[ok, None]
        changed += int(ok.sum())
    return changed


LIMB_JOINTS = {("pelvis", "thigh"), ("thigh", "shin"), ("shin", "foot"), ("clavicle", "upperarm"),
               ("upperarm", "forearm"), ("forearm", "hand")}


JOINT_REACH = 0.6  # how far down the child bone (in its lengths) a big piece at a joint may reach
JOINT_UP = 0.5  # and how far up the parent's side
JOINT_STRADDLE = 0.3  # how far past the joint (child lengths) its lesser side may reach
JOINT_SPAN = (0.5, 0.25)  # reaching this far up the parent and down the child (child lengths), a piece spans the joint


def _joint_pieces(W, P, piece, rig, names, stiff, skip):
    """A piece split between a limb bone and its parent (each a quarter or more: a mech's hip block,
    a strut from the pelvis to the hip, a piston at the knee) whose middle lies near the joint
    (within 1.5 times its own reach: a mech's hip struts sit 1.3 times out) rides one of them
    alone: turning about the joint, near its own middle, moves it little, where blended it stretched
    between the two and tore. It rides the child bone, unless its middle lies well up the parent's
    side (over a quarter of the child bone above the joint: a pouch on a belt over the hip, half a
    thigh up, rides the pelvis; a mech's struts sit a tenth of a bone up at most). Pieces under
    half the child bone's length across, or bigger ones that stay around the joint (below), and
    not clothes (`skip`) or the biggest piece. Returns a mask of the points made rigid."""
    out = np.zeros(len(W), bool)
    col = {n: j for j, n in enumerate(names)}
    role = {j: str(rig.data.bones[n].get(ROLE, "")).partition(".")[0] for j, n in enumerate(names)}
    parent = {}
    for j, n in enumerate(names):
        p = rig.data.bones[n].parent
        if p is not None and p.name in col and (role[col[p.name]], role[j]) in LIMB_JOINTS:
            parent[j] = col[p.name]
    if not parent:
        return out
    mw = rig.matrix_world
    head = {j: np.array(mw @ rig.data.bones[names[j]].head_local) for j in parent}
    tail = {j: np.array(mw @ rig.data.bones[names[j]].tail_local) for j in parent}
    length = {j: float(np.linalg.norm(tail[j] - head[j])) for j in parent}
    # The shoulder helper counts as the upper arm: a hanging arm's pauldron copies the body's
    # chest/helper/arm blend, and split three ways it never had two bones carrying 80%.
    as_arm = [(j, col[f"upperarm.{names[j][-1]}"]) for j in range(len(names))
              if role[j] in ("upperarm_swing", "upperarm_twist") and f"upperarm.{names[j][-1]}" in col]
    ids, inv, cnt = np.unique(piece, return_inverse=True, return_counts=True)
    big = int(np.argmax(cnt))
    for k, pc in enumerate(ids):
        if k == big or pc in skip:
            continue
        m = (inv == k) & ~stiff
        if m.sum() < 3:
            continue
        S = W[m].sum(0)
        for h, u in as_arm:
            S[u] += S[h]
            S[h] = 0.0
        a, b = np.argsort(-S)[:2]
        tot = S.sum()
        if S[b] < 0.25 * tot or S[a] + S[b] < 0.8 * tot:
            continue
        child = a if parent.get(a) == b else b if parent.get(b) == a else None
        if child is None:
            continue
        lo, hi = P[m].min(0), P[m].max(0)
        mid = 0.5 * (lo + hi)
        reach = 0.5 * float(np.linalg.norm(hi - lo))
        if np.linalg.norm(head[child] - mid) > 1.5 * reach:
            continue
        # A bigger piece rides one bone too when it stays short of the child's middle (not a whole
        # leg piece bending at its knee) and either stays as near the joint up the parent's side (a
        # robot's shoulder pauldron, a quarter of its height across) or mostly follows one bone (a
        # mech's shin plate down onto its foot, 0.69 on the foot); not an elbow sleeve over half
        # the arm, split between its two bones.
        down = (P[m] - head[child]) @ (tail[child] - head[child]) / max(length[child], 1e-12) ** 2
        near = down.min() >= -JOINT_UP or S[a] >= PLATE * tot
        # Not one lying well across the joint on both sides (a skeleton's knee, 0.41 up the thigh
        # and 0.56 down the shin, rode the shin and the thigh's end lagged squatting): a pauldron
        # reaches 0.13 past the shoulder, a mech's shin plate 0.2 onto its foot.
        straddle = min(-float(down.min()), float(down.max())) > JOINT_STRADDLE
        # Nor, at any size, one reaching well up the parent and well down the child: a knee piece
        # spanning the joint (a held-out skeleton's, 0.61 of a shin up the thigh and 0.30 down the
        # shin, thigh 0.60: it rode the shin and the thigh above it lagged 0.098 of the height
        # sitting). Pieces that ride reach far on one side only: a mech's knee (0.15 up, 0.55 down),
        # its shin plate onto the foot (2.2 up, 0.2 down), a mini's elbow (2.0 up, 0.21 down).
        if -float(down.min()) > JOINT_SPAN[0] and float(down.max()) > JOINT_SPAN[1]:
            continue
        if reach > 0.5 * length[child] and (down.max() > JOINT_REACH or not near or straddle):
            continue
        along = float((mid - head[child]) @ (tail[child] - head[child])) / max(length[child], 1e-12) ** 2
        r = np.flatnonzero(m)
        W[r] = 0.0
        W[r, parent[child] if along < -0.25 else child] = 1.0
        stiff[r] = True
        out[r] = True
    return out


def _bind_contacts(W, P, T, piece, holders, height, plated=None, apart=(None, None)):
    """Points of two different pieces that touch at rest (a blockout's thighs, armour on a body, a
    layer of clothes) take the same weights, the average of theirs, so they move together instead
    of opening a gap. Only pieces with bones inside them: a loose layer (hair, a scarf) already takes
    the body's weights where it lies, and a single point of it bound to what it brushes would tear.
    Rigid pieces (eyeballs) keep theirs: an eyelid must not ride the eye; plates (`plated`) still
    bind, or two primitives of a blockout's waist parted in a twist. `apart`: masks of two sets of
    pieces never bound to each other (a trunk and the legs turning inside it). Returns how many
    points were bound."""
    from mathutils.kdtree import KDTree
    ids, inv, cnt = np.unique(piece, return_inverse=True, return_counts=True)
    if len(ids) < 2:
        return 0
    top = W.argmax(1)
    one = W.max(1) > 0.999
    rigid = np.ones(len(ids), bool)  # every point of the piece on one and the same bone
    np.logical_and.at(rigid, inv, one)
    first = np.full(len(ids), -1)
    first[inv[::-1]] = top[::-1]
    same = np.ones(len(ids), bool)
    np.logical_and.at(same, inv, top == first[inv])
    rigid &= same
    flex = (~rigid[inv] | (plated if plated is not None else False)) & np.isin(piece, list(holders))
    r = TOUCH * height
    small = np.flatnonzero(flex & (inv != np.argmax(cnt)))  # a contact always has a side off the biggest piece
    if not len(small):
        return 0
    lo, hi = P[small].min(0) - r, P[small].max(0) + r
    cand = np.flatnonzero(flex & (P >= lo).all(1) & (P <= hi).all(1))
    kd = KDTree(len(cand))
    for k, i in enumerate(cand):
        kd.insert(P[i], k)
    kd.balance()
    pairs = [(i, cand[k]) for i in small for _, k, _ in kd.find_range(P[i], r) if inv[cand[k]] != inv[i]]
    if not pairs:
        return 0
    pairs = np.array(pairs)
    if apart[0] is not None:
        t, g = apart
        pairs = pairs[~((t[pairs[:, 0]] & g[pairs[:, 1]]) | (g[pairs[:, 0]] & t[pairs[:, 1]]))]
        if not len(pairs):
            return 0
    # Only where two pieces meet at a point or two (primitives' corners): pieces lying along each
    # other (a layer of clothes) touch at many points and already match where they lie.
    a, b = np.minimum(inv[pairs[:, 0]], inv[pairs[:, 1]]), np.maximum(inv[pairs[:, 0]], inv[pairs[:, 1]])
    _, which, many = np.unique(a * len(ids) + b, return_inverse=True, return_counts=True)
    pairs = pairs[many[which.ravel()] <= FEW]
    if not len(pairs):
        return 0
    # Points touching each other in a chain share one average.
    pts, local = np.unique(pairs, return_inverse=True)
    grp = _groups(len(pts), local.reshape(-1, 2))
    acc = np.zeros((grp.max() + 1, W.shape[1]))
    np.add.at(acc, grp, W[pts])
    W[pts] = acc[grp] / np.bincount(grp)[grp][:, None]
    # Blend the change into the rings around, or each bound point would stand out of its piece.
    bound = np.zeros(len(W), bool)
    bound[pts] = True
    _relax(W, T, _rings(T, bound, 2) & ~bound, 6)
    return len(pts)


RIDE = 0.25  # least share of a rigid piece's bone that skin touching it must have to move with it


def _bind_rigid(W, P, T, piece, height, apart=(None, None)):
    """Skin touching a rigid piece (teeth in a mouth, a shoe's sole under its collar) that already
    leans on that piece's bone moves with it there: the jaw's skin, a quarter neck, opened a gap
    around the head's teeth when the head turned, and a collar half on the shin parted from the
    shoe. Skin not on that bone (an eyelid over the eye bone's eyeball) keeps its own weights.
    The change fades over the rings around. `apart`: as for _bind_contacts. Returns how many points
    were bound."""
    from mathutils.kdtree import KDTree
    ids, inv = np.unique(piece, return_inverse=True)
    if len(ids) < 2:
        return 0
    top = W.argmax(1)
    one = W.max(1) > 0.999
    rigid = np.ones(len(ids), bool)
    np.logical_and.at(rigid, inv, one)
    first = np.full(len(ids), -1)
    first[inv[::-1]] = top[::-1]
    same = np.ones(len(ids), bool)
    np.logical_and.at(same, inv, top == first[inv])
    rigid &= same
    hard = np.flatnonzero(rigid[inv])
    soft = ~rigid[inv]
    if not len(hard) or not soft.any():
        return 0
    r = TOUCH * height
    lo, hi = P[hard].min(0) - r, P[hard].max(0) + r
    cand = np.flatnonzero(soft & (P >= lo).all(1) & (P <= hi).all(1))
    if not len(cand):
        return 0
    kd = KDTree(len(hard))
    for k, i in enumerate(hard):
        kd.insert(P[i], k)
    kd.balance()
    bound = np.zeros(len(W), bool)
    for i in cand:
        hit = kd.find(P[i])
        if hit[0] is None or hit[2] > r:
            continue
        j = top[hard[hit[1]]]
        if apart[0] is not None and ((apart[0][i] and apart[1][hard[hit[1]]]) or (apart[1][i] and apart[0][hard[hit[1]]])):
            continue
        if W[i, j] >= RIDE * W[i].sum():
            W[i] = 0.0
            W[i, j] = 1.0
            bound[i] = True
    if bound.any():
        # Wider than _bind_contacts' fade: a shoe's collar half on the shin tore over two rings.
        _relax(W, T, _rings(T, bound, 4) & ~bound, 12)
    return int(bound.sum())


def _groups(n, E):
    """Connected group label for n items joined by pairs E."""
    parent = np.arange(n)
    while True:
        a, b = parent[E[:, 0]], parent[E[:, 1]]
        m = a != b
        if not m.any():
            return np.unique(parent, return_inverse=True)[1]
        E = E[m]
        np.minimum.at(parent, np.maximum(a[m], b[m]), np.minimum(a[m], b[m]))
        while True:
            jumped = parent[parent]
            if (jumped == parent).all():
                break
            parent = jumped


HIP_FADE = 0.3  # share of a thigh's length above where the leg leaves the trunk by which the torso's skin lets go of it


def _hip_tops(W, P, rig, names, piece):
    """Torso skin above where a leg leaves the trunk (the buttock, the belly's sides) lets go of the
    thigh by HIP_FADE of the thigh's length above it, so the blend sits at the leg's root: on a
    coarse mesh bone heat left the buttock following the thigh, and a sat-down thigh swung it
    forward. The leg leaves the trunk at the hip joint or, when the joint lies higher inside the
    trunk, at the seat (as _legs_from_trunk has it for dense meshes):
    measured from a joint found 5% of the height up, the thighs held 0.8 of the seat and belly
    between the two, and a low-poly woman's sit collapsed that skin. Only on a piece (label per
    point in `piece`) that runs on up the trunk: a leg piece pushed up into a trunk piece turns
    about the joint whole, and faded from lower down its top tore (a game mini, 40 tears over
    the leg poses)."""
    col = {n: j for j, n in enumerate(names)}
    mw = rig.matrix_world
    torso = np.array([n.partition(".")[0].split("_0")[0] not in LEG_BONES + ARM_BONES for n in names])
    if not torso.any():
        return
    base = _seat(rig).z if "pelvis" in rig.data.bones else None
    top = np.full(int(piece.max()) + 1, -np.inf)
    np.maximum.at(top, piece, P[:, 2])
    for s in ("L", "R"):
        j = col.get(f"thigh.{s}")
        if j is None:
            continue
        b = rig.data.bones[f"thigh.{s}"]
        h, t = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
        d = t - h
        u = ((P - h) @ d) / max(d @ d, 1e-12)
        if base is not None and h[2] - base > 0 and h[2] > t[2]:
            u -= min((h[2] - base) / (h[2] - t[2]), 0.5) * (top[piece] > h[2] + HIP_FADE * (h[2] - t[2]))
        m = (u < 0) & (W[:, j] > 0) & (W[:, torso].sum(1) > 0)
        if not m.any():
            continue
        keep = np.clip(1.0 + u[m] / HIP_FADE, 0.0, 1.0)
        moved = W[m, j] * (1.0 - keep)
        rows = W[m][:, torso]
        rows += moved[:, None] * rows / rows.sum(1, keepdims=True)  # to the torso bones it already has
        W[np.ix_(np.flatnonzero(m), np.flatnonzero(torso))] = rows
        W[m, j] *= keep


REACH_DOWN = 0.75  # how far down its thighs (in their lengths) a trunk piece must reach for its legs to turn inside it
PUSHED_IN = 0.5  # and how far up inside it (in thigh lengths) the leg pieces must reach


def _trunk_hips(W, P, piece, skip, bvh, tri_piece, rig, names):
    """A trunk piece that the legs are separate pieces pushed up into (a game mini's shorts block
    over its leg blocks, a skeleton's pelvis over its thigh bones) gives its thighs' weight to the
    pelvis: the legs turn inside it about the hips, as a ball in its socket. Bone heat gave a
    KayKit mini's whole shorts front 0.8 of the thighs up to its belt, and sitting, the thighs
    swung that front down and tore the belt; spread up the front instead, the blend between two
    bones turned that far apart collapsed the skin. The trunk piece holds the pelvis bone's middle
    and not the thighs' ends by the knees (a body in one piece holds both), reaches REACH_DOWN of
    the way down the thighs, and the leg pieces reach PUSHED_IN up inside it. Not clothes (`skip`).
    Returns how many points changed, and masks of the trunk and the legs (None when none): binding
    touching pieces together later must leave them apart."""
    col = {n: j for j, n in enumerate(names)}
    pelvis = next((j for j, n in enumerate(names) if rig.data.bones[n].get(ROLE) == "pelvis"), None)
    thighs = [col[f"thigh.{s}"] for s in ("L", "R") if f"thigh.{s}" in col]
    trunk = np.zeros(len(P), bool)
    if pelvis is None or not thighs:
        return 0, None, None
    segs = _bone_segments(rig, names)
    dirs = [Vector(d).normalized() for d in ((1, 0.013, 0.021), (-0.017, 1, 0.011), (0.019, -0.012, 1))]
    h0, t0 = segs[pelvis]
    up = (t0 - h0) / max(float(np.linalg.norm(t0 - h0)), 1e-12)
    knees = set()
    for j in thighs:
        knees |= set(_inside(bvh, tri_piece, segs[j][0] + 0.9 * (segs[j][1] - segs[j][0]), dirs))
    hip = np.mean([segs[j][0] for j in thighs], axis=0)
    L = float(np.mean([np.linalg.norm(segs[j][1] - segs[j][0]) for j in thighs]))
    around = set(_inside(bvh, tri_piece, 0.5 * (h0 + t0), dirs))
    if around & knees:  # legs and trunk in one piece
        return 0, None, None
    legs = np.isin(piece, list(knees))
    changed = 0
    for pc in around:
        if pc in skip:
            continue
        m = piece == pc
        bottom = float(((P[m] - hip) @ up).min())
        # Most of the way down to the knees (a mini's shorts block 0.84 to 0.96 of a thigh, a
        # skeleton's pelvis 0.83), so the legs turn inside it: shorts ending 0.58 of the way down
        # over a realistic body's thighs (Phil's) must follow them, or the thighs' skin lags.
        if bottom > -REACH_DOWN * L:
            continue
        # The legs pushed up inside it, half a thigh or more (a mini's leg blocks 0.65 of a thigh,
        # a skeleton's thigh bones 0.97), mostly hidden in it: legs that only meet it at its hem
        # wrap the thighs from outside.
        lz = (P - hip) @ up
        tops = np.flatnonzero(legs & (lz > bottom + 0.1 * L))
        if not len(tops) or float(lz[tops].max()) < bottom + PUSHED_IN * L:
            continue
        sample = tops[np.linspace(0, len(tops) - 1, min(len(tops), 40)).astype(int)]
        hidden = np.mean([pc in _inside(bvh, tri_piece, P[i], dirs) for i in sample])
        if hidden < 0.5:
            continue
        rows = np.flatnonzero(m & (W[:, thighs].sum(1) > 0))
        W[rows, pelvis] += W[np.ix_(rows, thighs)].sum(1)
        W[np.ix_(rows, thighs)] = 0.0
        changed += len(rows)
        trunk |= m
    return (changed, trunk, legs) if changed else (0, None, None)


PAST = 0.1  # how far below a trunk's bottom (in thigh lengths) a loose piece must hang to be past it


def _past_trunk(W, P, others, piece, trunk, heated, Vb, Tb, bi, rig, names):
    """Loose pieces (`others`, which copied the body's weights into W) hanging PAST of a thigh's
    length or more below the trunk the legs turn inside (a cape down to the shins) take bone heat's weights
    (`heated`, before the trunk rode the pelvis) below the hips, fading in from the hip joints down
    to there: riding the pelvis, squatting stretched a cape from hips to shins and it collapsed.
    What lies over the trunk (a belt a little wider than it, a pouch, a skirt's waistband) keeps
    riding the pelvis with it. Copied from the body alone: clothes rows were still empty then."""
    col = {n: j for j, n in enumerate(names)}
    segs = _bone_segments(rig, names)
    thighs = [segs[col[f"thigh.{s}"]] for s in ("L", "R") if f"thigh.{s}" in col]
    if not thighs:
        return
    hip = float(np.mean([h[2] for h, _ in thighs]))
    L = float(np.mean([np.linalg.norm(t - h) for h, t in thighs]))
    low = float(P[trunk, 2].min()) - PAST * L
    pids, pinv = np.unique(piece[others], return_inverse=True)
    lowest = np.full(len(pids), np.inf)
    np.minimum.at(lowest, pinv, P[others, 2])
    o = others[(lowest < low)[pinv]]
    if not len(o) or hip <= low:
        return
    x = np.clip((hip - P[o, 2]) / (hip - low), 0.0, 1.0)
    f = (x * x * (3 - 2 * x))[:, None]
    down = f[:, 0] > 0
    W[o[down]] = (1 - f[down]) * W[o[down]] + f[down] * transfer(Vb, Tb, heated[bi], P[o[down]])


CORE = 0.9  # least share of a thigh's or shin's middle skin its bone carries
CORE_FADE = (0.15, 0.3)  # that share fades in from this far along the bone (from either end) to full
ARM_HANG = 40  # degrees below level past which an upper arm hangs by the body and keeps bone heat's middle


def _limb_cores(W, P, T, rig, names, piece, stiff=None, arms=None, own_skin=None):
    """The middle of a thigh moves with its bone, as artists paint it: bone heat spreads the
    pelvis's share far down a short thigh (half of it at the back of a goblin's mid-thigh, a fifth
    on a cartoon's), and that skin lagged the bent leg. Skin in the middle of the thigh's length
    keeps at least CORE on it, fading out toward the hip and knee, where another limb's bone is
    about as near (a hand resting on the thigh, the other leg), and past the leg's own surface (a
    skirt stays loose). A rigid piece (a holster on the thigh) stays whole with its one bone.

    The shin's middle gives the thigh no more than the rest (1 - CORE), the excess going to the
    shin, so the knee's blend ends a set share of the shin below the knee however few rings there
    are: a low-poly leg's first ring, a third of the way down, kept a fifth on the thigh and lagged
    the bent shin. What else holds a shin point (the other shin, a foot, a plate's bone) keeps it.

    So do the middles of arms held out, on points in `arms` (a coarse mesh's, off pieces around a
    single bone; an upper arm and its shoulder helper, a forearm and its twist bone, count as one),
    changing only the arm's own skin (`own_skin`, {side: mask}; the rest still sets where its
    surface lies): a game mini's short upper arm took a third of the forearm halfway to the elbow
    over its few rings,
    and its skin lagged the reaching arm 3% of the height. A robot's arm plates (a bone each) and
    dense bodies keep bone heat's: raised, a mech's arms folded. The arm's own bones do not count
    as another limb near it; arms hanging by the body (over ARM_HANG below level) are left alone, as
    their skin lies beside the body's. Returns how many points changed."""
    col = {n: j for j, n in enumerate(names)}
    segs = _bone_segments(rig, names)
    e = _edges(T)
    span = np.zeros(len(P))  # each point's longest edge
    np.maximum.at(span, e.ravel(), np.repeat(np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1), 2))
    total = 0
    legs = ("thigh", "shin")
    groups = {"thigh": (), "shin": (), "upperarm": ("upperarm_swing", "upperarm_twist"),
              "forearm": ("forearm_twist",)}
    for kind, s in [(k, s) for k in (groups if arms is not None else legs) for s in ("L", "R")]:
        j = col.get(f"{kind}.{s}")
        if j is None:
            continue
        grp = [j] + [col[f"{g}.{s}"] for g in groups[kind] if f"{g}.{s}" in col]
        h, t = segs[j]
        if kind not in legs and f"upperarm.{s}" in col:
            ua = segs[col[f"upperarm.{s}"]]
            da = ua[1] - ua[0]
            if -da[2] > np.sin(np.radians(ARM_HANG)) * np.linalg.norm(da):
                continue
        d = t - h
        u = ((P - h) @ d) / max(d @ d, 1e-12)
        mid = np.minimum(u, 1 - u)
        rows = np.flatnonzero((mid > CORE_FADE[0]) & (True if stiff is None else ~stiff) & (True if kind in legs else arms))
        # A thigh of a few long edges (a box leg, its points' longest edges 0.86 to 1.4 of the bone)
        # has no rings to carry the blends at its ends; a game character's (0.3 to 0.4) has.
        if len(rows) < 8 or np.median(span[rows]) > 0.5 * np.linalg.norm(d):
            continue
        points = P[rows]
        own = np.linalg.norm(points - (h + np.clip(u[rows], 0, 1)[:, None] * d), axis=1)
        other = np.full(len(rows), np.inf)
        # The distance ramp saturates at twice the distance to this limb.
        reach = 2 * np.maximum(own, 1e-12)
        low, high = points[:, 2] - reach, points[:, 2] + reach
        b = rig.data.bones[f"{kind}.{s}"]
        chain = {b.name} | {c.name for c in b.children} | ({b.parent.name} if b.parent else set())
        if kind not in legs:  # the whole arm: the fade along the bone handles the elbow and wrist
            chain |= {n for n in names if n.endswith(f".{s}") and n.partition(".")[0].split("_0")[0] in ARM_BONES + ("clavicle",)}
        for k, (h2, t2) in enumerate(segs):
            if names[k] in chain:  # the hip and knee: the fade along the bone handles them
                continue
            near = np.flatnonzero((high >= min(h2[2], t2[2])) & (low <= max(h2[2], t2[2])))
            if not len(near):
                continue
            d2 = t2 - h2
            u2 = np.clip(((points[near] - h2) @ d2) / max(d2 @ d2, 1e-12), 0, 1)
            dist = np.linalg.norm(points[near] - (h2 + u2[:, None] * d2), axis=1)
            other[near] = np.minimum(other[near], dist)
        near = own < other
        if near.sum() < 8:
            continue
        surface = np.percentile(own[near], 20)

        def ramp(x):
            x = np.clip(x, 0, 1)
            return x * x * (3 - 2 * x)

        c = (ramp((mid[rows] - CORE_FADE[0]) / (CORE_FADE[1] - CORE_FADE[0]))
             * ramp((other / np.maximum(own, 1e-12) - 1.0) / 1.0)
             * ramp((2.0 * surface - own) / (0.6 * surface)))
        target = CORE * c
        S = W[rows].sum(1)
        if kind == "shin":  # only the thigh's share is the knee's blend: what else a shin point holds stays
            k = col.get(f"thigh.{s}")
            if k is None:
                continue
            # A piece the thigh holds most of somewhere along the shin's middle (a robot's block hinged at
            # knee and ankle) is not the shin's skin: capped, its points tore from their neighbours.
            # (A whole piece: on a one-piece body a few thigh-heavy points, a kneeling rest pose or a
            # welded hem, switch the cap off for that side. Keeping the body's own piece capped tore a
            # one-piece robot whose biggest piece holds its leg blocks, so that stays a known gap.)
            rides = np.unique(piece[rows[(W[rows, k] >= W[rows, j]) & (target >= 0.5 * CORE)]])
            over = np.where(np.isin(piece[rows], rides), 0.0, W[rows, k] - (1 - target) * S)
            hit = over > 1e-6
            W[rows[hit], k] -= over[hit]
            W[rows[hit], j] += over[hit]
            total += int(hit.sum())
            continue
        have = W[np.ix_(rows, grp)].sum(1)
        low = (have < target * S) & (S > 0)
        if kind not in legs and own_skin is not None:
            low &= own_skin[s][rows]
        if not low.any():
            continue
        r, tg, S, have = rows[low], target[low], S[low], have[low]
        Wr = W[r]
        rest = S - have
        split = W[np.ix_(r, grp)] / np.maximum(have, 1e-12)[:, None]  # the group's own split stays
        split[have <= 1e-12, 0] = 1.0
        Wr *= ((1 - tg) * S / np.maximum(rest, 1e-12))[:, None]
        Wr[:, grp] = split * (tg * S)[:, None]
        W[r] = Wr
        total += len(r)
    return total


def _twist_ramp(W, P, rig, names):
    """Share each forearm's weight with its twist helper, rising from elbow to wrist, so a turned
    wrist turns the forearm gradually."""
    col = {n: j for j, n in enumerate(names)}
    mw = rig.matrix_world
    for s in ("L", "R"):
        f, t = col.get(f"forearm.{s}"), col.get(f"forearm_twist.{s}")
        if f is None or t is None:
            continue
        b = rig.data.bones[f"forearm.{s}"]
        e, w = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
        d = w - e
        x = np.clip(((P - e) @ d) / max(d @ d, 1e-12), 0, 1)
        r = np.clip((x - 0.15) / 0.8, 0, 1)
        r = r * r * (3 - 2 * r)
        total = W[:, f] + W[:, t]
        W[:, t] = total * r
        W[:, f] = total * (1 - r)


UPPER_TWIST = (0.25, 0.85)  # along the upper arm: skin before here rides the twist helper alone, after it the arm
UPPER_TWIST_REACH = (1.3, 2.2)  # off the arm's axis, in arm radii, over which skin stops taking the helper
UPPER_TWIST_IN = (-0.15, 0.0)  # and toward the body past the shoulder (upper arm lengths)


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _head_and_shoulder_bleed(W, P, rig, names, stiff, height, max_influences=4):
    """Strip stray `head` weight leaking onto lateral shoulder straps back into `spine_03`
    so turning the head never pulls the collarbone or upper shoulder."""
    col = {n: j for j, n in enumerate(names)}
    head_j = col.get("head")
    chest_j = col.get("spine_03")
    if (head_j is None or chest_j is None or "head" not in rig.data.bones
            or "upperarm.L" not in rig.data.bones or "upperarm.R" not in rig.data.bones):
        return
    mw = rig.matrix_world
    hj = np.array(mw @ rig.data.bones["head"].head_local, dtype=np.float64)
    ul = np.array(mw @ rig.data.bones["upperarm.L"].head_local, dtype=np.float64)
    ur = np.array(mw @ rig.data.bones["upperarm.R"].head_local, dtype=np.float64)
    sh_z = 0.5 * (ul[2] + ur[2])
    sh_hw = max(0.5 * abs(ul[0] - ur[0]), 0.04 * height)
    cx = 0.5 * (ul[0] + ur[0])
    ax = np.abs(P[:, 0] - cx)
    bleed = (
        (~stiff)
        & (W[:, head_j] > 0.01)
        & (P[:, 2] < hj[2] - 0.02 * height)
        & (P[:, 2] > sh_z - 0.08 * height)
        & (ax > 0.45 * sh_hw)
    )
    if bleed.any():
        bi = np.flatnonzero(bleed)
        fx = _smooth((ax[bi] - 0.45 * sh_hw) / max(0.25 * sh_hw, 1e-4 * height))
        fz = 1.0 - _smooth((P[bi, 2] - (hj[2] - 0.04 * height)) / max(0.02 * height, 1e-4 * height))
        take = W[bi, head_j] * fx * fz
        m = take > 1e-4
        if m.any():
            idx = bi[m]
            W[idx, chest_j] += take[m]
            W[idx, head_j] -= take[m]
            W[idx] = clean(W[idx], max_influences)


def _face_lite_weights(W, P, rig, names, stiff, height, T=None):
    """Assign smooth face-lite weights for `jaw` and `eyelid_upper/lower.{L,R}` from `head`.

    Only non-rigid vertices weighted mainly to `head` are affected, transferring a smooth share
    from `head` so rigid eyeballs (`stiff`), neck, and spine stay untouched."""
    col = {n: j for j, n in enumerate(names)}
    head_j = col.get("head")
    if head_j is None:
        return
    mw = rig.matrix_world
    tot = W.sum(1)
    # Keep jaw on non-stiff head skin so rigid hair/collar/helmet pieces stay intact; allow
    # eyelids on detachable head pieces marked stiff (e.g. KayKit hooded heads), excluding eyeballs.
    eye_cols = [col[f"eye.{s}"] for s in ("L", "R") if f"eye.{s}" in col]
    on_eye = (W[:, eye_cols].sum(1) > 0.25) if eye_cols else np.zeros(len(P), bool)
    on_head = (~stiff) & (tot > 1e-6) & (W[:, head_j] >= 0.5 * tot)
    on_head_lid = (~on_eye) & (tot > 1e-6) & (W[:, head_j] >= 0.5 * tot)
    if not on_head.any() and not on_head_lid.any():
        return

    jaw_j = col.get("jaw")
    if jaw_j is not None and "jaw" in rig.data.bones:
        jb = rig.data.bones["jaw"]
        jh = np.array(mw @ jb.head_local, dtype=np.float64)
        jt = np.array(mw @ jb.tail_local, dtype=np.float64)
        jd = jt - jh
        jaw_len = max(float(np.linalg.norm(jd)), 1e-4 * height)
        jd_u = jd / jaw_len
        # World up orthogonalized against the jaw direction points up-and-forward, so the
        # mouth plane slopes cleanly below the nose and upper lip from the jaw hinge to the chin.
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        jup = up - (up @ jd_u) * jd_u
        jup /= max(float(np.linalg.norm(jup)), 1e-12)
        rel_j = P - jh
        along = rel_j @ jd_u
        above = rel_j @ jup
        ax = np.abs(P[:, 0] - jh[0])
        # Keep mouth separation crisp at the lips, then widen the vertical falloff and gently lower
        # the transition plane onto the cheeks so opening the jaw stretches smoothly without a crease.
        cheek_t = _smooth((ax - 0.18 * jaw_len) / max(0.32 * jaw_len, 1e-4 * height))
        z_band = np.maximum((0.24 + 0.85 * cheek_t) * jaw_len, 1e-4 * height)
        z_mid = (-0.04 - 0.24 * cheek_t) * jaw_len
        fz = _smooth((z_mid + 0.5 * z_band - above) / z_band)
        fy = _smooth((along + 0.14 * jaw_len) / max(0.95 * jaw_len, 1e-4 * height))
        fx = 1.0 - _smooth((ax - 0.55 * jaw_len) / max(0.75 * jaw_len, 1e-4 * height))
        head_share = W[:, head_j] / np.maximum(tot, 1e-12)
        fh = _smooth((head_share - 0.60) / 0.35)
        w_raw = np.where(on_head, fz * fy * fx, 0.0)
        if T is not None and len(T):
            # Smooth jaw falloff along head mesh edges on the cheeks only, leaving center lips crisp
            # and never pulling from or bleeding into rigid eyeballs or neck vertices.
            head_tri = on_head[T].all(1)
            if head_tri.any():
                th = T[head_tri]
                e = np.concatenate([th[:, [0, 1]], th[:, [1, 2]], th[:, [2, 0]]])
                e = np.concatenate([e, e[:, ::-1]])
                n = len(P)
                deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
                alpha = 0.72 * _smooth((ax - 0.14 * jaw_len) / max(0.14 * jaw_len, 1e-4 * height))
                has = on_head & (deg > 0) & (alpha > 0.0)
                if has.any():
                    for _ in range(16):
                        avg = np.bincount(e[:, 0], weights=w_raw[e[:, 1]], minlength=n)
                        w_raw[has] = (1.0 - alpha[has]) * w_raw[has] + alpha[has] * (avg[has] / deg[has])
        w_jaw = w_raw * fh
        m = on_head & (w_jaw > 1e-4)
        if m.any():
            take = W[m, head_j] * w_jaw[m]
            W[m, jaw_j] += take
            W[m, head_j] -= take

    for s in ("L", "R"):
        eye_name = f"eye.{s}"
        up_name = f"eyelid_upper.{s}"
        if eye_name in rig.data.bones:
            eb = rig.data.bones[eye_name]
            ec = np.array(mw @ eb.head_local, dtype=np.float64)
            et = np.array(mw @ eb.tail_local, dtype=np.float64)
            # eye bone length is 0.6 * eyeball_diameter = 1.2 * eyeball_radius (see detect._eyes).
            eye_r = max(float(np.linalg.norm(et - ec)) / 1.2, 1e-4 * height)
        elif up_name in rig.data.bones:
            # Merged sculpted-eye fallback: eyelid_upper length is hypot(0.85, 0.35) * eye_r.
            eb = rig.data.bones[up_name]
            ec = np.array(mw @ eb.head_local, dtype=np.float64)
            et = np.array(mw @ eb.tail_local, dtype=np.float64)
            eye_r = max(float(np.linalg.norm(et - ec)) / 0.9192, 1e-4 * height)
        else:
            continue
        rel = P - ec
        dist = np.linalg.norm(rel, axis=1)
        radial = 1.0 - _smooth((dist - 1.00 * eye_r) / (0.75 * eye_r))
        front = _smooth((ec[1] + 0.15 * eye_r - P[:, 1]) / (0.45 * eye_r))
        horiz = 1.0 - _smooth((np.abs(rel[:, 0]) - 0.90 * eye_r) / (0.65 * eye_r))
        lid_mask = radial * front * horiz
        up_j = col.get(f"eyelid_upper.{s}")
        lo_j = col.get(f"eyelid_lower.{s}")
        band = 0.12 * eye_r
        w_up = np.zeros(len(P), dtype=np.float64)
        w_lo = np.zeros(len(P), dtype=np.float64)
        if up_j is not None:
            f_up = _smooth((rel[:, 2] + 0.02 * eye_r) / band) * (1.0 - _smooth((rel[:, 2] - 0.85 * eye_r) / (0.65 * eye_r)))
            w_up = lid_mask * f_up
        if lo_j is not None:
            f_lo = _smooth((-rel[:, 2] - 0.02 * eye_r) / band) * (1.0 - _smooth((-rel[:, 2] - 0.85 * eye_r) / (0.65 * eye_r)))
            w_lo = lid_mask * f_lo
        scale = np.maximum(w_up + w_lo, 1.0)
        w_up /= scale
        w_lo /= scale
        m = on_head_lid & ((w_up > 1e-4) | (w_lo > 1e-4))
        if m.any():
            base = W[m, head_j].copy()
            if up_j is not None:
                take_u = base * w_up[m]
                W[m, up_j] += take_u
                W[m, head_j] -= take_u
            if lo_j is not None:
                take_l = base * w_lo[m]
                W[m, lo_j] += take_l
                W[m, head_j] -= take_l


def _shoulder_budget(W, names, mask):
    """Fit the transferred shoulder blend into chest, clavicle, swing and twist."""
    col = {n: j for j, n in enumerate(names)}
    torso = ("pelvis", "spine_01", "spine_02", "neck", "head")
    arm = ("clavicle", "upperarm", "upperarm_twist", "upperarm_swing")
    if "spine_03" not in col or not all(n in col for n in torso):
        return
    chest = col["spine_03"]
    for side, other in (("L", "R"), ("R", "L")):
        if not all(f"{n}.{side}" in col for n in arm):
            continue
        clav, upper, twist, swing = (col[f"{n}.{side}"] for n in arm)
        mass = W[:, upper] + W[:, twist] + W[:, swing]
        rows = np.flatnonzero(mask & (mass > 0) & (W[:, clav] + W[:, chest] + W[:, swing] > 0))
        if not len(rows):
            continue
        w = W[rows]
        opposite = [col[f"{n}.{other}"] for n in arm if f"{n}.{other}" in col]
        fade = _smooth(mass[rows] / .055) * _smooth((.25 - w[:, opposite].sum(1)) / .22)
        fade *= _smooth((mass[rows] + w[:, clav]) / .55)
        fade *= _smooth((.22 - w[:, col["neck"]] - w[:, col["head"]]) / .17)
        remote = [col[n] for n in torso] + opposite
        take = w[:, remote] * fade[:, None]
        w[:, chest] += take.sum(1)
        w[:, remote] -= take
        roll = w[:, upper] * _smooth((w[:, chest] + w[:, clav] + w[:, swing]) / .18)
        w[:, twist] += roll
        w[:, upper] -= roll
        # Equal shares from arm and clavicle preserve the bend angle on the half-swing helper.
        reach = w[:, upper] + w[:, twist]
        half = .5 * w[:, swing]
        share = np.maximum(0, (reach + half) * (w[:, clav] + half) - half)
        w[:, swing] += 2 * share
        w[:, clav] -= share
        w[:, [upper, twist]] *= (1 - share / np.maximum(reach, 1e-12))[:, None]
        W[rows] = w


def _upperarm_twist(W, P, rig, names, mask, max_influences=4):
    """Hand each upper arm's weight to its twist helper by where it lies along the arm: all of it up
    to UPPER_TWIST[0] of the way to the elbow (the deltoid's cap and the armpit), none past
    UPPER_TWIST[1], so a rolled arm turns its middle and leaves the cap in place. Around the
    shoulder the helper replaces the arm instead of joining it, so no point there gains a bone (a
    fifth bone made the clean-up cut every weight of the point, the chest's too, and the armpit
    tore); the hand-over happens down the arm, where few bones meet, and depends only on how far
    along the arm a point lies (a split varying across the arm tore it rolled), and fades out on
    trunk skin off the arm (below). Down the arm a point past the bones it may keep is left to the
    clean-up's gradual cut (skipping such points, judged by weights the clean-up drops anyway, left
    a ring round a hanging arm with and without the helper, which tore rolled). Last of the blends, on points not
    riding one bone rigidly (`mask`); the practice poses (fit.py) never roll the arm."""
    col = {n: j for j, n in enumerate(names)}
    mw = rig.matrix_world
    lo, hi = UPPER_TWIST
    for s in ("L", "R"):
        u, t = col.get(f"upperarm.{s}"), col.get(f"upperarm_twist.{s}")
        if u is None or t is None:
            continue
        b = rig.data.bones[f"upperarm.{s}"]
        J, E = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
        d = E - J
        x = ((P - J) @ d) / max(d @ d, 1e-12)
        r = np.clip((x - lo) / (hi - lo), 0, 1)
        r = r * r * (3 - 2 * r)
        # Only the arm's own skin: the helper turns about the arm's axis, so trunk skin with some of
        # the arm's weight (a hanging arm's side of the waist, a T pose's chest past the shoulder)
        # sits far off it and was dragged a hand's width by a roll of 20 degrees, tearing at the
        # waist. Fading out by distance from the axis and past the shoulder only gives that skin
        # back the arm's own turn, as before the helper.
        rho = np.linalg.norm(P - J - np.outer(x, d), axis=1)
        own = (x > 0.2) & (x < 0.8) & (W[:, u] + W[:, t] > 0.5)
        # The arm's radius; a low-poly arm may have only a ring or two mid-arm (it then skipped the
        # helper altogether and its cap rolled whole), and an arm with none a fifth of its length.
        R = float(np.percentile(rho[own], 75)) if own.sum() >= 3 else 0.2 * float(np.linalg.norm(d))
        f = 1 - _smooth((rho / R - UPPER_TWIST_REACH[0]) / (UPPER_TWIST_REACH[1] - UPPER_TWIST_REACH[0]))
        f *= _smooth((x - UPPER_TWIST_IN[0]) / (UPPER_TWIST_IN[1] - UPPER_TWIST_IN[0]))
        h = (1 - r) * f  # the helper's share of the arm's weight
        m = mask & (W[:, u] + W[:, t] > 0)
        total = W[m, u] + W[m, t]
        W[m, t] = total * h[m]
        W[m, u] = total * (1 - h[m])


SWING_REACH = 1.3  # how far around its shoulder the helper's blend reaches, in upper arm lengths
SWING_ARM = 0.3  # share of the way down the upper arm from which its skin follows it alone
# Degrees below horizontal over which an arm comes to hang at the body's side (arms-down bodies 77;
# A poses 55 to 66, which the blend made tear raised: their shoulders are open already). The blend
# fades in across them, per arm, so two bodies a degree apart get nearly the same shoulders.
SWING_HANG = (66.0, 76.0)
SWING_TORSO = ("pelvis", "spine")  # with the arm's own clavicle, the bones the blend counts as chest
ARMED = 0.95  # past there, skin bone heat gives at least this much of the arm stays as it is
SWING_DEEP = 0.5  # and past here, all the arm's own skin (most of it on the arm): its middle must not lag


def _swung(W, P, T, rig, names, rep, mask=None):
    zone = _swing(W, P, T, rig, names, np.ones(len(P), bool) if mask is None else mask)
    if zone.any():
        rep.add(f"{int(zone.sum())} points of hanging arms' shoulders blend through the shoulder helper")
    return zone


def _swing(W, P, T, rig, names, mask, hang_range=SWING_HANG):
    """Hanging arms: blend each shoulder's skin from the chest to the upper arm by how far along
    the surface it lies between them, through the shoulder helper (skeleton.py).

    Raised overhead, a hanging arm turns about 150 degrees, and bone heat puts its armpit's blend in
    a few rings of the fold: linear blending of bones that far apart pinches the shoulder flat and
    tears the fold. Here the arm's share f of each point near the shoulder (within SWING_REACH of
    the upper arm's length, above SWING_ARM down the arm) is the smoothest field between the skin
    around it (the arm below, the chest and back beyond), weighted by how far each edge lies from
    the shoulder (far skin travels further for the same change), and splits as chest (1-f)^2,
    helper 2f(1-f), arm f^2: on average each point turns f of the arm's turn. Arm skin past
    SWING_ARM that bone heat already gives the arm (ARMED), and all of it past SWING_DEEP, stays
    put; anchored at bone heat's in-between values in the armpit's crease, the field stepped there
    and tore. Runs before the practice-pose fit, which then shapes the three-way blend to every
    pose (run after it, the fold tore again). Chest means the spine chain and the arm's clavicle
    only. The blend fades in as the arm hangs lower (SWING_HANG). Returns a mask of the points
    changed."""
    col = {n: j for j, n in enumerate(names)}
    mw = rig.matrix_world
    kinds = [n.partition(".")[0].split("_0")[0] for n in names]
    e = np.unique(np.sort(_edges(T[mask[T].all(1)]), 1), axis=0)
    total = np.zeros(len(P), bool)
    for s in ("L", "R"):
        h, u = col.get(f"upperarm_swing.{s}"), col.get(f"upperarm.{s}")
        if h is None or u is None:
            continue
        b = rig.data.bones[f"upperarm.{s}"]
        J, E = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
        d = E - J
        Lb = float(np.linalg.norm(d))
        if Lb < 1e-9:
            continue
        hang = np.degrees(np.arcsin(np.clip(-d[2] / Lb, -1, 1)))
        fade = float(np.clip((hang - hang_range[0]) / (hang_range[1] - hang_range[0]), 0.0, 1.0))
        fade = fade * fade * (3 - 2 * fade)
        if fade <= 0.0:
            continue
        arm = np.array([k in ARM_BONES and n.endswith(f".{s}") for k, n in zip(kinds, names)])
        # Only the spine chain and this arm's clavicle: neck, head (a hunched creature's jaw by the
        # shoulder), parts, props and the other arm keep their weights, as the legs do.
        torso = np.array([k in SWING_TORSO or n == f"clavicle.{s}" for k, n in zip(kinds, names)])
        a, t = W[:, arm].sum(1), W[:, torso].sum(1)
        x = ((P - J) @ d) / (Lb * Lb)
        r = np.linalg.norm(P - J, axis=1)
        f0 = np.where(a + t > 0, a / np.maximum(a + t, 1e-12), 0.0)
        # The arm's own skin down the arm stays the arm's; the torso's beside it is free.
        armed = ((x >= SWING_ARM) & (f0 >= ARMED)) | ((x >= SWING_DEEP) & (f0 >= 0.5))
        free = mask & (r < SWING_REACH * Lb) & ~armed & (a + t > 0.9 * W.sum(1)) & (a + t > 0)
        if not free.any():
            continue
        # The smoothest field: minimise sum over edges of w (f_i - f_j)^2, w = (r / length)^2.
        ee = e[free[e[:, 0]] | free[e[:, 1]]]
        le = np.maximum(np.linalg.norm(P[ee[:, 0]] - P[ee[:, 1]], axis=1), 1e-12)
        re = np.maximum(0.5 * (r[ee[:, 0]] + r[ee[:, 1]]), 0.2 * Lb)
        w = (re / le) ** 2
        fi = np.flatnonzero(free)
        loc = np.full(len(P), -1)
        loc[fi] = np.arange(len(fi))
        n = len(fi)
        diag = np.zeros(n)
        b_ = np.zeros(n)
        inner = free[ee[:, 0]] & free[ee[:, 1]]
        for c0, c1 in ((0, 1), (1, 0)):
            m = free[ee[:, c0]]
            np.add.at(diag, loc[ee[m, c0]], w[m])
            ob = m & ~free[ee[:, c1]]
            np.add.at(b_, loc[ee[ob, c0]], w[ob] * f0[ee[ob, c1]])
        if not (diag > 0).all():
            diag = np.maximum(diag, 1e-12)
        ia, ib, wi = loc[ee[inner, 0]], loc[ee[inner, 1]], w[inner]

        def matvec(X):
            out = diag[:, None] * X
            out -= np.stack([np.bincount(ia, wi * X[ib, k], n) + np.bincount(ib, wi * X[ia, k], n)
                             for k in range(X.shape[1])], 1)
            return out

        f = fit._cg(matvec, b_[:, None], f0[fi][:, None], diag, 2000, 1e-8)[:, 0]
        f = np.clip(f, 0.0, 1.0)
        rows = W[fi]
        tw = rows[:, torso]
        ts = tw.sum(1, keepdims=True)
        share = np.where(ts > 1e-9, tw / np.maximum(ts, 1e-12), 0.0)
        cl = col.get(f"clavicle.{s}")
        if cl is not None:
            share[ts[:, 0] <= 1e-9, list(np.flatnonzero(torso)).index(cl)] = 1.0
        mass = a[fi] + t[fi]  # bones of neither (a leg's, the neck's, a part's) keep theirs
        new = rows.copy()
        new[:, arm] = 0.0
        new[:, torso] = share * (mass * (1 - f) ** 2)[:, None]
        new[:, h] += mass * 2 * f * (1 - f)
        new[:, u] += mass * f * f
        W[fi] = fade * new + (1 - fade) * rows
        total |= free
    return total


def _read(ob, names):
    """Current weights of `names` on ob, as a vertices x bones matrix."""
    col = {n: j for j, n in enumerate(names)}
    gi = {g.index: col[g.name] for g in ob.vertex_groups if g.name in col}
    W = np.zeros((len(ob.data.vertices), len(names)), np.float32)
    for v in ob.data.vertices:
        for g in v.groups:
            j = gi.get(g.group)
            if j is not None:
                W[v.index, j] = g.weight
    return W


def _write(ob, W, names, keep_rows=None, max_influences=4, rig=None, saved=None):
    """Replace ob's weights for `names` with W. Locked vertex groups keep their weights (the rest
    of each vertex shares what is left, within the weight limit), and rows in keep_rows keep all
    their old weights."""
    locked = {vg.name for vg in ob.vertex_groups if vg.name in names and vg.lock_weight}
    if keep_rows is not None and keep_rows.all():
        return
    ids = np.flatnonzero(~keep_rows) if keep_rows is not None else np.arange(len(W))
    restore = (W == saved).all(1) if saved is not None else None
    if locked:
        W = W.copy()
        old = _read(ob, names)
        lk = np.array([n in locked for n in names])
        if lk.all():
            return
        if restore is not None:
            restore &= (old[:, lk] == saved[:, lk]).all(1)
        n_locked = (old[:, lk] > 0).sum(1)
        held = old[:, lk].sum(1)
        rest = W[:, ~lk]
        empty = ~rest.any(1)
        rest[empty] = old[empty][:, ~lk]
        orphan = ~rest.any(1) & (held < 1) & (n_locked < max_influences)
        if orphan.any() and rig is not None:
            unlocked = [n for n in names if n not in locked]
            owner = nearest_bone(_original_verts(ob)[orphan], _bone_segments(rig, unlocked))
            rest[np.flatnonzero(orphan), owner] = 1
        for k in range(max_influences):
            rows = n_locked == k
            if rows.any():
                rest[rows] = clean(rest[rows], max_influences - k, 0.0)
        rest[n_locked >= max_influences] = 0.0
        W[:, ~lk] = rest
    made = set()
    replace = ids.tolist()
    for n in names:
        vg = ob.vertex_groups.get(n)
        if vg is not None:
            made.add(n)
            if n not in locked:
                vg.remove(replace)
    if locked:
        # Removing a weight can reorder the others. Blender sums locks in vertex order.
        groups = {ob.vertex_groups[n].index for n in locked}
        for i in ids[n_locked[ids] > 2]:
            weights = [g.weight for g in ob.data.vertices[int(i)].groups if g.group in groups]
            held[i] = np.add.accumulate(weights, dtype=np.float32)[-1]
        free = np.maximum(1.0 - held[ids], 0.0)
        unit = np.spacing(free)
        unit[free == 0] = 1.0  # Blender can flush spacing(0) to zero.
        units = free / unit
    if restore is not None:
        restore = np.flatnonzero(restore[ids])
    total = np.zeros(len(ids))
    previous = 0.
    for j, n in enumerate(names):
        if n in locked:
            continue
        # Round cumulative shares so Blender's Normalize All leaves automatic rows alone.
        total += W[ids, j]
        end = np.rint(total * WEIGHT_STEPS) / WEIGHT_STEPS
        if locked:
            end = np.rint(end * units) * unit
        q = end - previous
        previous = end
        if restore is not None:
            q[restore] = saved[ids[restore], j]
        rows = np.flatnonzero(q)
        if not len(rows):
            continue
        vg = ob.vertex_groups.get(n)
        if vg is None:
            vg = ob.vertex_groups.new(name=n)
            made.add(n)
        rows = rows[np.argsort(q[rows], kind="stable")]
        values, starts = np.unique(q[rows], return_index=True)
        for value, group in zip(values, np.split(ids[rows], starts[1:])):
            vg.add(group.tolist(), float(value), "REPLACE")
    if any(m.type == "MIRROR" and m.use_mirror_vertex_groups for m in ob.modifiers):
        # A Mirror modifier hands its copy the other side's group only when that group exists: a
        # knight's armour, modelled as its left half, had no upperarm.R, so its right half followed
        # the left arm and tore 15x raising it. Give every side's twin a group, empty if need be.
        for n in sorted(made):
            twin = n[:-2] + {".L": ".R", ".R": ".L"}[n[-2:]] if n[-2:] in (".L", ".R") else n
            if twin in names and twin not in made:
                ob.vertex_groups.new(name=twin)


def _hook(ob, rig):
    """Armature modifier after mirror/multires, before subdivision; parent to the rig."""
    mod = next((m for m in ob.modifiers if m.type == "ARMATURE" and m.object == rig), None)
    if mod is None:
        mod = ob.modifiers.new("Rigifier", "ARMATURE")
        mod.object = rig
    mod.show_viewport = True
    mod.use_deform_preserve_volume = False  # engines skin linearly; match them
    mod.use_vertex_groups = True
    others = [m for m in ob.modifiers if m != mod]
    first_sub = next((i for i, m in enumerate(others) if m.type == "SUBSURF"), len(others))
    want = 0
    for i, m in enumerate(others[:first_sub]):  # after mirror/multires, never after subdivision
        if m.type in {"MIRROR", "MULTIRES"}:
            want = i + 1
    cur = list(ob.modifiers).index(mod)
    if cur != want:
        ob.modifiers.move(cur, want)
    _parent(ob, rig)


def _leave_other_rigs(objects, rig):
    """A mesh under another armature (its parent, one of its bones, or further up: an Empty that hangs
    from the old rig) keeps where it stands but leaves that chain, and Armature modifiers on other
    armatures are switched off (kept, for the user to turn back on): otherwise that armature moved
    the mesh too, on top of this rig's skin. Returns what changed, for _undo_leave."""
    undo = []
    for ob in objects:
        rec = {"ob": ob, "mods": []}
        up = ob.parent
        while up is not None and up != rig and up.type != "ARMATURE":  # up to this rig, or another
            up = up.parent
        if up is not None and up != rig:  # another armature above it, before this rig
            rec["parent"] = (ob.parent, ob.parent_type, ob.parent_bone, ob.matrix_parent_inverse.copy(),
                             ob.matrix_basis.copy())
            mw = ob.matrix_world.copy()
            ob.parent = None
            ob.matrix_world = mw
        for m in ob.modifiers:
            if m.type == "ARMATURE" and m.object is not None and m.object != rig and (m.show_viewport or m.show_render):
                rec["mods"].append((m, m.show_viewport, m.show_render))
                m.show_viewport = m.show_render = False
        if "parent" in rec or rec["mods"]:
            undo.append(rec)
    return undo


def _undo_leave(undo):
    """Put back what _leave_other_rigs changed (skinning stopped with nothing to skin)."""
    for rec in undo:
        ob = rec["ob"]
        if "parent" in rec:
            parent, kind, bone, inverse, basis = rec["parent"]
            ob.parent = parent
            ob.parent_type = kind
            if kind == "BONE":
                ob.parent_bone = bone
            ob.matrix_parent_inverse = inverse
            ob.matrix_basis = basis
        for m, viewport, render in rec["mods"]:
            m.show_viewport, m.show_render = viewport, render


def _creature_branches(rig, names):
    """Assign each deform bone a purely topological branch ID from the skeleton tree (zero bone-name
    dependence, so renamed user bones produce identical grouping): every root or multi-child hub bone
    starts distinct branches for each of its children, and unbranched chains share one branch ID."""
    n = len(names)
    idx = {nm: i for i, nm in enumerate(names)}
    parent = [-1] * n
    children = [[] for _ in range(n)]
    for i, nm in enumerate(names):
        b = rig.data.bones.get(nm)
        p = b.parent if b is not None else None
        while p is not None and p.name not in idx:
            p = p.parent
        if p is not None:
            j = idx[p.name]
            parent[i] = j
            children[j].append(i)
    branches = [-1] * n
    next_id = 0
    # Top-down traversal from roots: an unbranched child continues its parent's chain unless
    # the parent is a root or hub (>= 2 children), in which case each child starts its own branch.
    roots = [i for i in range(n) if parent[i] < 0]
    queue = list(roots)
    for r in roots:
        branches[r] = next_id
        next_id += 1
    for u in queue:
        kids = children[u]
        is_hub = (parent[u] < 0) or (len(kids) >= 2)
        for v in kids:
            if is_hub:
                branches[v] = next_id
                next_id += 1
            else:
                branches[v] = branches[u]
            queue.append(v)
    return branches, parent, children


def _prune_creature_cross_bleed(W, rig, names):
    """Strip faint bone-heat bleed between distant skeleton branches on non-humanoid creatures
    (e.g. spider abdomen bleeding onto a rear leg claw tip, or mandible bleeding onto leg1)
    using pure skeleton topology (invariant to bone renames) and a smooth continuous vertex-weight
    compatibility score (zero step/jump when dominant bones swap)."""
    n = len(names)
    if n < 2 or len(W) == 0:
        return
    branches, parent, children = _creature_branches(rig, names)
    adj = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] >= 0:
            adj[i].append(parent[i])
            adj[parent[i]].append(i)
    dist = np.full((n, n), 99, dtype=np.int32)
    for src in range(n):
        dist[src, src] = 0
        q = [src]
        for u in q:
            du = dist[src, u] + 1
            for v in adj[u]:
                if dist[src, v] > du:
                    dist[src, v] = du
                    q.append(v)
    branch_counts = {}
    for br in branches:
        branch_counts[br] = branch_counts.get(br, 0) + 1
    is_hub = np.array([(parent[i] < 0) or (len(children[i]) >= 2) for i in range(n)], dtype=bool)
    is_long = np.array([branch_counts[br] >= 7 for br in branches], dtype=bool)
    same_br = np.array([[branches[i] == branches[j] for j in range(n)] for i in range(n)], dtype=bool)
    # Conflict matrix: 1.0 for distant cross-branch bones (dist >= 3). For immediate hub siblings
    # (dist == 2, e.g. quadruped neck vs shoulder or tail vs hip vs sprawling spider legs), weight
    # conflict by geometric midpoint separation so converging body sockets keep smooth blends while
    # radiating spider legs still prune cross-bleed. Zero bone-name dependence.
    conflict_mat = np.zeros((n, n), dtype=np.float64)
    non_hub_pair = (~is_hub[:, None]) & (~is_hub[None, :])
    conflict_mat[non_hub_pair & (~same_br) & (dist >= 3)] = 1.0
    mids = np.array([0.5 * (np.array(rig.data.bones[nm].head_local) + np.array(rig.data.bones[nm].tail_local))
                     for nm in names], dtype=np.float64)
    blens = np.array([max(float(rig.data.bones[nm].length), 1e-6) for nm in names], dtype=np.float64)
    sib_mask = non_hub_pair & (~same_br) & (dist == 2)
    if sib_mask.any():
        mdist = np.linalg.norm(mids[:, None, :] - mids[None, :, :], axis=2)
        min_l = np.minimum(blens[:, None], blens[None, :])
        sep = np.clip((mdist / np.maximum(min_l, 1e-6) - 0.9) / 0.8, 0.0, 1.0)
        conflict_mat[sib_mask] = sep[sib_mask]
    conflict_mat[same_br & (~is_long[:, None]) & (dist >= 2)] = 0.75
    conflict_mat[same_br & is_long[:, None] & (dist >= 3)] = 0.75
    W_sum = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    W_norm = W / W_sum
    # Continuous per-(vertex, bone) conflict mass from incompatible bones on the same vertex
    conflict = np.clip(W_norm @ conflict_mat, 0.0, 1.0)
    # Only fade when incompatible bones carry real weight (>= 0.20) AND this bone is weak (< 0.42).
    # Smooth ramp in both conflict and weight -> C0 continuous across every boundary (zero jumps).
    c_strength = np.clip((conflict - 0.15) / 0.25, 0.0, 1.0)
    w_keep = np.clip((W_norm - 0.22) / 0.20, 0.0, 1.0)
    fade = 1.0 - c_strength * (1.0 - w_keep)
    if (fade >= 0.9999).all():
        return
    W *= fade
    s = W.sum(axis=1, keepdims=True)
    ok = s[:, 0] > 0
    W[ok] /= s[ok]


def _parent(ob, rig):
    """Parent a mesh to the rig where it stands. Done before skinning reads the mesh: parented, its
    world matrix is rebuilt from its parts and comes out about 1e-7 m off, so a mesh read before and
    after parenting gave the first skin and every Re-skin points that differ by that much, and a
    choice on the edge (brain_stem: 72 points from one bone to another) flipped between them."""
    if ob.parent is None:
        mw = ob.matrix_world.copy()
        ob.parent = rig
        ob.matrix_parent_inverse = rig.matrix_world.inverted()
        ob.matrix_world = mw
