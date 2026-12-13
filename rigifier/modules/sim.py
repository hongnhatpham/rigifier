"""Cloth & Hair Simulation rig modules (`hair` 1D strand, `cloth` 2D sheet/cape/skirt).

Each simulated module builds:
  - Connected deform bone chain(s) parented to `mod["parent"]` (or `root`).
  - FK control chain (`c_{b}_fk`), IK mechanism chain (`mch_{b}_ik`) with tip IK handle
    (`c_{chain_id}_ik`), and Sim mechanism chain (`mch_{b}_sim`).
  - A hidden Blender Cloth proxy mesh (`RF_SIM_{rig_id}_{mod_key}`) directly BONE-parented to
    `mod["parent"]` (zero ARMATURE modifier -> zero dependency cycles, survives bone & rig renames)
    with a CLOTH modifier (pinned top rows), tracked back onto `mch_{b}_sim` via COPY_LOCATION +
    DAMPED_TRACK + LOCKED_TRACK (zero Python auto-run).
  - Lightweight BONE-parented body capsule colliders (`RF_COLLIDER_{rig_id}_{bone}`) with zero
    dependency cycles.
  - Layered COPY_TRANSFORMS on deform bones: FK (1.0) -> IK (driven by `ik`) -> Sim (driven by `sim`).
"""

from __future__ import annotations

import math
import sys
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import base, register_handler
from .base import BuildContext

CON = "rf "
_SKIP_COLLIDER_PREFIXES = ("thumb_", "index_", "middle_", "ring_", "pinky_", "eye", "toe")


# --- naming & chains ---------------------------------------------------------------------------


def _chains(mod: dict) -> list[tuple[str, list[str], list[list[float]]]]:
    """Return [(chain_id, deform_bone_names, joints)] for a hair (1 chain) or cloth (C chains) module."""
    m = base.normalize(mod)
    name = m["name"]
    suf = base.suffix_of(m)
    if m["kind"] == "cloth":
        out = []
        for c_idx, col in enumerate(m["columns"], start=1):
            chain_id = f"{name}_c{c_idx:02d}{suf}"
            bnames = [f"{name}_c{c_idx:02d}_{i:02d}{suf}" for i in range(1, len(col))]
            out.append((chain_id, bnames, col))
        return out
    chain_id = base.mod_key(m)
    bnames = [f"{name}_{i:02d}{suf}" for i in range(1, len(m["joints"]))]
    return [(chain_id, bnames, m["joints"])]


def bone_names(mod: dict) -> list[str]:
    """All deform bone names owned by `mod`."""
    out: list[str] = []
    for _, bnames, _ in _chains(mod):
        out.extend(bnames)
    return out


def _ik_ctl_name(chain_id: str, mod: dict) -> str:
    suf = base.suffix_of(mod)
    stem = chain_id[:-len(suf)] if (suf and chain_id.endswith(suf)) else chain_id
    return f"c_{stem}_ik{suf}"


def primary_control(rig, mod: dict) -> str:
    """Primary control bone holding `sim` and `ik` properties."""
    m = base.normalize(mod)
    return base.ctl_name("c", m, "_sim" if m["kind"] == "cloth" else "_ik")


def is_ik(rig, mod: dict) -> bool:
    """Return True if the module's `ik` switch is >= 0.5."""
    ctl = primary_control(rig, mod)
    p = rig.pose.bones.get(ctl) if rig is not None and rig.pose is not None else None
    if p is None:
        return True
    return float(p.get("ik", 1.0)) >= 0.5


def proxy_name(rig, mod: dict) -> str:
    """Object name of the Blender Cloth proxy mesh for `mod`."""
    return f"RF_SIM_{base.rig_id(rig)}_{base.mod_key(base.normalize(mod))}"


def collider_name(rig, bone_name: str | None = None) -> str:
    """Object name of a body collider for `rig` (optionally scoped to `bone_name`)."""
    rid = base.rig_id(rig)
    return f"RF_COLLIDER_{rid}_{bone_name}" if bone_name else f"RF_COLLIDER_{rid}"


def find_proxy(rig, mod: dict):
    """Find the Cloth proxy mesh object owned by `rig` for `mod` (survives rig renames)."""
    m = base.normalize(mod)
    key = base.mod_key(m)
    for ob in base.find_sim_proxies(rig):
        if ob.get(base.MOD_TAG) == key:
            return ob
    for candidate in (proxy_name(rig, m), f"RF_SIM_{rig.name}_{key}"):
        ob = bpy.data.objects.get(candidate)
        if ob is not None and ob.type == "MESH" and base.is_owned_by(ob, rig):
            return ob
    return None


def find_colliders(rig) -> list:
    """Return all body collider mesh objects owned by `rig` (survives rig renames)."""
    return [
        ob for ob in bpy.data.objects
        if ob.type == "MESH"
        and base.is_owned_by(ob, rig)
        and (ob.get("rf_collider") == 1 or ob.name.startswith("RF_COLLIDER_"))
    ]


def _bone_parent_rest_matrix(bone) -> Matrix:
    """Rest transform Blender applies to a child with `parent_type = 'BONE'`."""
    if getattr(bone, "use_relative_parent", False):
        return bone.matrix_local.copy()
    return bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))


# --- internal helpers --------------------------------------------------------------------------


def _con(ctx: BuildContext | None, pbone, kind: str):
    if ctx is not None and ctx.con is not None:
        return ctx.con(pbone, kind)
    c = pbone.constraints.new(kind)
    c.name = CON + kind.lower()
    return c


def _copy(ctx: BuildContext, owner: str, target: str, kind: str = "COPY_TRANSFORMS", influence: float = 1.0):
    if ctx.copy is not None:
        return ctx.copy(owner, target, kind, influence)
    c = _con(ctx, ctx.pb[owner], kind)
    c.target = ctx.rig
    c.subtarget = target
    c.influence = influence
    return c


def _put(ctx: BuildContext, name: str, coll: str) -> None:
    if ctx.put is not None:
        ctx.put(name, coll)
        return
    arm = ctx.rig.data
    c = arm.collections.get(coll) or arm.collections.new(coll)
    c.assign(arm.bones[name])


def _look(ctx: BuildContext, name: str, shape: str, size: float, length: float | None = None) -> None:
    if ctx.look is not None:
        ctx.look(name, shape, size, length)
        return
    p = ctx.pb[name]
    if shape in ctx.shapes:
        p.custom_shape = ctx.shapes[shape]
        p.use_custom_shape_bone_size = False
        ln = length if length is not None else ctx.bones[name].length
        p.custom_shape_scale_xyz = (size, ln, size)


def _prop(pbone, name: str, value: float, description: str, lo: float = 0.0, hi: float = 1.0) -> None:
    pbone[name] = float(value)
    pbone.id_properties_ui(name).update(
        min=lo,
        max=hi,
        soft_min=lo,
        soft_max=hi,
        description=description,
    )


def _average_driver(rig, fc, data_path: str, var_name: str = "v") -> None:
    """Wire a simple AVERAGE driver (no scripted expression; runs with --disable-autoexec)."""
    drv = fc.driver
    drv.type = "AVERAGE"
    v = drv.variables.new()
    v.name = var_name
    v.type = "SINGLE_PROP"
    v.targets[0].id_type = "OBJECT"
    v.targets[0].id = rig
    v.targets[0].data_path = data_path


def _update(context, rig=None) -> None:
    if rig is not None:
        rig.update_tag()
    context.view_layer.update()


def _parent_control(ctx: BuildContext, mod: dict) -> str:
    parent = mod.get("parent", "root")
    if f"c_{parent}" in ctx.eb:
        return f"c_{parent}"
    if parent in ctx.eb:
        return parent
    if "c_root" in ctx.eb:
        return "c_root"
    return "root"


def _parent_deform(rig, mod: dict) -> str:
    parent = mod.get("parent", "root")
    if parent in rig.data.bones:
        return parent
    return "root" if "root" in rig.data.bones else next(iter(rig.data.bones.keys()))


def _remove_object(ob) -> None:
    if ob is not None:
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None and data.users == 0 and isinstance(data, bpy.types.Mesh):
            bpy.data.meshes.remove(data)


def _remove_object_and_mesh(name: str) -> None:
    _remove_object(bpy.data.objects.get(name))


def _cloth_roll_z(columns: list[list[list[float]]], c_idx: int, i: int, head: Vector, tail: Vector) -> Vector:
    """Compute roll Z for cloth bone (c_idx, i) so local +X aligns exactly with sheet lateral edge."""
    y = tail - head
    if y.length < 1e-9:
        return base.default_roll_z(head, tail)
    y = y.normalized()
    n_cols = len(columns)
    if n_cols >= 2:
        if c_idx < n_cols - 1:
            s = Vector(columns[c_idx + 1][i]) - Vector(columns[c_idx][i])
        else:
            s = Vector(columns[c_idx][i]) - Vector(columns[c_idx - 1][i])
        x = s - y * s.dot(y)
        if x.length > 1e-7:
            x.normalize()
            z = x.cross(y)
            if z.length > 1e-7:
                return z.normalized()
    return base.default_roll_z(head, tail)


def _apply_cloth_settings(cloth_mod, mod: dict, height: float) -> None:
    """Apply `SIM_PRESETS[preset]` and collision settings to a Blender CLOTH modifier."""
    sim_cfg = mod.get("sim", {})
    default_preset = "hair" if mod["kind"] == "hair" else "heavy_cloth"
    preset_name = sim_cfg.get("preset", default_preset)
    params = base.SIM_PRESETS.get(preset_name) or base.SIM_PRESETS[default_preset]

    cs = cloth_mod.settings
    cs.quality = 5
    cs.mass = float(params["mass"])
    cs.tension_stiffness = float(params["tension_stiffness"])
    cs.compression_stiffness = float(params["compression_stiffness"])
    cs.shear_stiffness = float(params["shear_stiffness"])
    cs.bending_stiffness = float(params["bending_stiffness"])
    cs.air_damping = float(params["air_damping"])
    cs.tension_damping = float(params["tension_damping"])
    cs.compression_damping = float(params["tension_damping"])
    cs.shear_damping = float(params["tension_damping"])
    cs.bending_damping = float(params["bending_damping"])
    cs.pin_stiffness = float(params["pin_stiffness"])
    cs.vertex_group_mass = "rf_pin"

    col = cloth_mod.collision_settings
    col.use_collision = bool(sim_cfg.get("use_colliders", True))
    col.distance_min = max(0.005, 0.004 * float(height))


# --- module lifecycle --------------------------------------------------------------------------


def build_deform(arm, mod: dict, height: float) -> list[Any]:
    """In edit mode: create connected deform bone chain(s) for hair or cloth."""
    m = base.normalize(mod)
    eb = arm.edit_bones
    root_parent = eb.get(m["parent"]) or eb.get("root")
    min_len = max(1e-4 * float(height), 1e-4)
    created = []

    if m["kind"] == "cloth":
        cols = m["columns"]
        for c_idx, (_, bnames, js) in enumerate(_chains(m)):
            prev = root_parent
            for i, bname in enumerate(bnames):
                b = eb.new(bname)
                h = Vector(js[i])
                t = Vector(js[i + 1])
                if (t - h).length < min_len:
                    t = h + Vector((0.0, 0.0, -0.02 * max(float(height), 0.1)))
                b.head, b.tail = h, t
                z = _cloth_roll_z(cols, c_idx, i, h, t)
                base.tag_deform(b, bname, m, z)
                b.parent = prev
                b.use_connect = i > 0
                prev = b
                created.append(b)
    else:
        _, bnames, js = _chains(m)[0]
        # Consistent strand-wide roll target so adjacent segments never flip 90 deg across |d.z|=0.8.
        z_ref = base.default_roll_z(Vector(js[0]), Vector(js[-1]))
        prev = root_parent
        for i, bname in enumerate(bnames):
            b = eb.new(bname)
            h = Vector(js[i])
            t = Vector(js[i + 1])
            if (t - h).length < min_len:
                t = h + Vector((0.0, 0.0, -0.02 * max(float(height), 0.1)))
            b.head, b.tail = h, t
            d = (t - h).normalized()
            z = base.default_roll_z(h, t) if abs(d.dot(z_ref)) > 0.95 else z_ref
            base.tag_deform(b, bname, m, z)
            b.parent = prev
            b.use_connect = i > 0
            prev = b
            created.append(b)
    return created


def sync_from_bones(rig, mod: dict) -> dict:
    """Read edited deform bone positions back into `mod['joints']` (and `mod['columns']` for cloth)."""
    m = base.normalize(mod)
    bones = rig.data.bones
    if m["kind"] == "cloth":
        cols = []
        for _, bnames, old_js in _chains(m):
            if bnames and all(n in bones for n in bnames):
                js = [list(bones[bnames[0]].head_local)] + [list(bones[n].tail_local) for n in bnames]
                cols.append([[float(c) for c in p] for p in js])
            else:
                cols.append(old_js)
        m["columns"] = cols
        m["joints"] = cols[len(cols) // 2]
        m["sim"]["grid_cols"] = len(cols)
    else:
        bnames = bone_names(m)
        if bnames and all(n in bones for n in bnames):
            js = [list(bones[bnames[0]].head_local)] + [list(bones[n].tail_local) for n in bnames]
            m["joints"] = [[float(c) for c in p] for p in js]
    return m


def build_controls(ctx: BuildContext, mod: dict) -> None:
    """In edit mode: create FK, IK, Sim mechanism, and master controls for hair/cloth."""
    m = base.normalize(mod)
    eb = ctx.eb
    p_ctl = _parent_control(ctx, m)
    chains = _chains(m)

    for chain_id, bnames, _ in chains:
        if not bnames or not all(n in eb for n in bnames):
            continue
        # FK chain (parented root-to-tip; kept unconnected so Sim->FK snap & bake preserve cloth stretch cleanly)
        for i, bname in enumerate(bnames):
            fk_parent = p_ctl if i == 0 else f"c_{bnames[i - 1]}_fk"
            b_fk = ctx.new(f"c_{bname}_fk", eb[bname], fk_parent, connect=False)
            base.tag_control(b_fk, m)

        # IK mechanism chain (connected root-to-tip)
        for i, bname in enumerate(bnames):
            ik_parent = p_ctl if i == 0 else f"mch_{bnames[i - 1]}_ik"
            b_ik = ctx.new(f"mch_{bname}_ik", eb[bname], ik_parent, connect=(i > 0))
            base.tag_control(b_ik, m)

        # Tip IK control placed at EXACT tail of the last bone so rest drift is 0.000 mm
        last = eb[bnames[-1]]
        d = last.tail - last.head
        d_dir = d.normalized() if d.length > 1e-7 else Vector((0.0, 0.0, -1.0))
        ik_len = max(0.04 * float(ctx.height), 0.35 * d.length)
        b_ik_ctl = ctx.new(_ik_ctl_name(chain_id, m), last, p_ctl, connect=False)
        b_ik_ctl.head = last.tail.copy()
        b_ik_ctl.tail = last.tail + d_dir * ik_len
        b_ik_ctl.roll = last.roll
        base.tag_control(b_ik_ctl, m)

        # Sim mechanism chain (unconnected, exact rest pose of deform bone, parented to parent control)
        for bname in bnames:
            b_sim = ctx.new(f"mch_{bname}_sim", eb[bname], p_ctl, connect=False)
            base.tag_control(b_sim, m)

    # Master control for cloth sheets placed at top-center
    if m["kind"] == "cloth":
        top_pts = []
        for _, bnames, _ in chains:
            if bnames and bnames[0] in eb:
                top_pts.append(eb[bnames[0]].head.copy())
        if top_pts:
            top_center = sum(top_pts, Vector((0.0, 0.0, 0.0))) / len(top_pts)
            step = Vector((0.0, 0.05 * float(ctx.height), 0.0))
            b_master = ctx.flat(base.ctl_name("c", m, "_sim"), top_center, step)
            b_master.parent = ctx.made.get(p_ctl) or eb.get(p_ctl)
            base.tag_control(b_master, m)


def _build_proxy_mesh(ctx: BuildContext, mod: dict, chains: list[tuple[str, list[str], list[list[float]]]]):
    """Build the hidden Blender Cloth proxy mesh in RF_Mechanisms and return (proxy, track_axes)."""
    rig = ctx.rig
    bones = ctx.bones
    key = base.mod_key(mod)
    pname = proxy_name(rig, mod)
    legacy_name = f"RF_SIM_{rig.name}_{key}"
    for old in list(bpy.data.objects):
        if not base.is_owned_by(old, rig):
            continue
        if old.type == "MESH" and (
            (old.get("rf_sim_proxy") == 1 and old.get(base.MOD_TAG) == key)
            or old.name in (pname, legacy_name)
        ):
            _remove_object(old)

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    joint_vidx: dict[tuple[int, int], int] = {}
    rail_vidx: dict[tuple[int, int], int] = {}
    pin_verts: list[int] = []
    track_axes: dict[tuple[int, int], str] = {}

    pin_count = max(1, int(mod["sim"].get("pin_count", 1)))

    if mod["kind"] == "hair":
        _, bnames, _ = chains[0]
        n_segs = len(bnames)
        n_rows = n_segs + 1
        pin_rows = min(pin_count, max(1, n_rows - 1))
        width = max(float(mod["sim"].get("width", max(0.03, 1.5 * float(mod["radius"])))), 0.01 * float(ctx.height))
        half_w = 0.5 * width

        # Exact joint positions from the deform bones in armature space
        j_pts = [bones[bnames[0]].head_local.copy()] + [bones[n].tail_local.copy() for n in bnames]
        # Consistent ribbon lateral vectors aligned with each bone's exact local +X (or -X to avoid twist)
        ribbon_x: list[Vector] = []
        signs: list[int] = []
        for i in range(n_segs):
            x_b = bones[bnames[i]].matrix_local.to_3x3().col[0].normalized()
            if i > 0 and x_b.dot(ribbon_x[-1]) < 0.0:
                ribbon_x.append(-x_b)
                signs.append(-1)
            else:
                ribbon_x.append(x_b)
                signs.append(1)
        ribbon_x.append(ribbon_x[-1])

        for i in range(n_rows):
            p = j_pts[i]
            rx = ribbon_x[i] * half_w
            v_left = len(verts)
            verts.append(tuple(p - rx))
            v_mid = len(verts)
            verts.append(tuple(p))
            v_right = len(verts)
            verts.append(tuple(p + rx))

            joint_vidx[(0, i)] = v_mid
            rail_vidx[(0, i)] = v_right
            if i < n_segs:
                track_axes[(0, i)] = "TRACK_X" if signs[i] > 0 else "TRACK_NEGATIVE_X"
            if i < pin_rows:
                pin_verts.extend((v_left, v_mid, v_right))

        for i in range(n_segs):
            r0 = 3 * i
            r1 = 3 * (i + 1)
            faces.append((r0, r0 + 1, r1 + 1, r1))
            faces.append((r0 + 1, r0 + 2, r1 + 2, r1 + 1))
    else:
        n_cols = len(chains)
        n_segs = len(chains[0][1])
        n_rows = n_segs + 1
        pin_rows = min(pin_count, max(1, n_rows - 1))

        # Build exact grid from deform bones so vertices match bone heads/tails to 0.000 mm
        grid_pts: list[list[Vector]] = []
        for _, bnames, _ in chains:
            pts = [bones[bnames[0]].head_local.copy()] + [bones[n].tail_local.copy() for n in bnames]
            grid_pts.append(pts)

        grid_idx: list[list[int]] = []
        for c in range(n_cols):
            col_indices = []
            for i in range(n_rows):
                idx = len(verts)
                verts.append(tuple(grid_pts[c][i]))
                col_indices.append(idx)
                joint_vidx[(c, i)] = idx
                if i < pin_rows:
                    pin_verts.append(idx)
            grid_idx.append(col_indices)

        # Quad faces between adjacent columns and rows
        for c in range(n_cols - 1):
            for i in range(n_segs):
                faces.append((grid_idx[c][i], grid_idx[c + 1][i], grid_idx[c + 1][i + 1], grid_idx[c][i + 1]))

        # Side rail vertex & exact track axis sign per bone
        for c in range(n_cols):
            nbr = c + 1 if c < n_cols - 1 else max(0, c - 1)
            _, bnames, _ = chains[c]
            for i in range(n_rows):
                rail_vidx[(c, i)] = grid_idx[nbr][i]
                if i < n_segs:
                    b = bones[bnames[i]]
                    y_b = (b.tail_local - b.head_local).normalized()
                    x_b = b.matrix_local.to_3x3().col[0].normalized()
                    s = grid_pts[nbr][i] - grid_pts[c][i]
                    s_perp = s - y_b * s.dot(y_b)
                    if s_perp.length > 1e-8 and s_perp.normalized().dot(x_b) < 0.0:
                        track_axes[(c, i)] = "TRACK_NEGATIVE_X"
                    else:
                        track_axes[(c, i)] = "TRACK_X"

    me = bpy.data.meshes.new(pname)
    me.from_pydata(verts, [], faces)
    me.update()

    proxy = bpy.data.objects.new(pname, me)
    coll = base.mech_collection(ctx.scene)
    coll.objects.link(proxy)
    # Ensure RF_Mechanisms is not excluded in the active view layer so Cloth simulates!
    for vl in ctx.scene.view_layers:
        for lc in vl.layer_collection.children:
            if lc.collection == coll:
                lc.exclude = False
    coll.hide_viewport = False

    base.tag_aux(proxy, rig, mod)
    proxy["rf_sim_proxy"] = 1

    # BONE-parent directly to the single parent deform bone (NO Armature modifier -> ZERO depsgraph cycles,
    # and Blender auto-updates parent_bone if deform bones are renamed during engine export).
    parent_bone = _parent_deform(rig, mod)
    p_bone_data = rig.data.bones[parent_bone]
    proxy.parent = rig
    proxy.parent_type = "BONE"
    proxy.parent_bone = parent_bone
    proxy.matrix_parent_inverse = _bone_parent_rest_matrix(p_bone_data).inverted()
    proxy.matrix_basis.identity()
    proxy.hide_render = True
    proxy.display_type = "WIRE"
    proxy.hide_viewport = False
    proxy.hide_set(True)
    proxy.hide_select = True

    # Pin vertex group (pinned rows follow parent_bone rigidly via proxy.matrix_world)
    vg_pin = proxy.vertex_groups.new(name="rf_pin")
    vg_pin.add(pin_verts, 1.0, "REPLACE")

    # Tracking vertex groups for each chain and joint row
    for (c, i), vidx in joint_vidx.items():
        vg_j = proxy.vertex_groups.new(name=f"rf_j_{c}_{i}")
        vg_j.add([vidx], 1.0, "REPLACE")
    for (c, i), vidx in rail_vidx.items():
        vg_r = proxy.vertex_groups.new(name=f"rf_r_{c}_{i}")
        vg_r.add([vidx], 1.0, "REPLACE")

    # CLOTH modifier (simulates unpinned vertices in world space around bone-parented transform)
    cloth_mod = proxy.modifiers.new(name="Cloth", type="CLOTH")
    _apply_cloth_settings(cloth_mod, mod, ctx.height)

    return proxy, track_axes


def setup_pose(ctx: BuildContext, mod: dict) -> set[str]:
    """In object mode: create Cloth proxy mesh, wire sim/IK/FK constraints, drivers, widgets, collections."""
    m = base.normalize(mod)
    rig = ctx.rig
    pb = ctx.pb
    bones = ctx.bones
    chains = _chains(m)
    ctl = primary_control(rig, m)

    if ctl not in pb:
        return set()

    # Primary properties: sim (default 1.0) and ik (default 1.0)
    sim_def = 1.0 if m.get("sim_default", True) else 0.0
    ik_def = 1.0 if m.get("ik_default", True) else 0.0
    _prop(pb[ctl], "sim", float(pb[ctl].get("sim", sim_def)),
          "Blend from manual FK/IK (0) to Cloth simulation (1)", 0.0, 1.0)
    _prop(pb[ctl], "ik", float(pb[ctl].get("ik", ik_def)),
          "Blend from FK (0) to IK (1) when simulation is off", 0.0, 1.0)

    sim_path = f'pose.bones["{ctl}"]["sim"]'
    ik_path = f'pose.bones["{ctl}"]["ik"]'

    # Build hidden Blender Cloth proxy mesh
    proxy, track_axes = _build_proxy_mesh(ctx, m, chains)

    # Widget sizes
    radius = float(m.get("radius", 0.03))
    fk_size = max(1.5 * radius, 0.012 * float(ctx.height))
    ik_size = max(1.6 * radius, 0.018 * float(ctx.height))

    if m["kind"] == "cloth":
        sheet_w = float(m["sim"].get("width", max(0.18, 4.0 * radius)))
        master_size = max(0.05 * float(ctx.height), 0.25 * sheet_w)
        _look(ctx, ctl, "square", master_size, master_size)
        _put(ctx, ctl, "Parts")
        pb[ctl].rotation_mode = "QUATERNION"

    # Wire every chain
    for c_idx, (chain_id, bnames, _) in enumerate(chains):
        if not bnames or not all(n in pb for n in bnames):
            continue
        n_segs = len(bnames)
        ik_ctl = _ik_ctl_name(chain_id, m)

        # Tip IK handle styling & unlocked location
        if ik_ctl in pb:
            _look(ctx, ik_ctl, "ball", ik_size, ik_size)
            _put(ctx, ik_ctl, "Parts IK")
            pb[ik_ctl].rotation_mode = "QUATERNION"
            pb[ik_ctl].lock_location = (False, False, False)

        # IK constraint on last mechanism bone of the chain
        last_ik = f"mch_{bnames[-1]}_ik"
        ik_con = _con(ctx, pb[last_ik], "IK")
        ik_con.target = rig
        ik_con.subtarget = ik_ctl
        ik_con.chain_count = n_segs

        for i, bname in enumerate(bnames):
            fk_name = f"c_{bname}_fk"
            ik_name = f"mch_{bname}_ik"
            sim_name = f"mch_{bname}_sim"

            # FK control styling
            _look(ctx, fk_name, "ring", fk_size)
            _put(ctx, fk_name, "Parts FK")
            pb[fk_name].rotation_mode = "QUATERNION"

            # Mechanism collection assignment
            _put(ctx, ik_name, "Mechanism")
            _put(ctx, sim_name, "Mechanism")

            # Drive mch_{b}_sim from Cloth proxy mesh (ZERO Python auto-run!)
            c_loc = _con(ctx, pb[sim_name], "COPY_LOCATION")
            c_loc.target = proxy
            c_loc.subtarget = f"rf_j_{c_idx}_{i}"

            c_aim = _con(ctx, pb[sim_name], "DAMPED_TRACK")
            c_aim.target = proxy
            c_aim.subtarget = f"rf_j_{c_idx}_{i + 1}"
            c_aim.track_axis = "TRACK_Y"

            c_roll = _con(ctx, pb[sim_name], "LOCKED_TRACK")
            c_roll.target = proxy
            c_roll.subtarget = f"rf_r_{c_idx}_{i}"
            c_roll.lock_axis = "LOCK_Y"
            c_roll.track_axis = track_axes.get((c_idx, i), "TRACK_X")

            # Layered COPY_TRANSFORMS on deform bone: FK -> IK -> Sim
            _copy(ctx, bname, fk_name, "COPY_TRANSFORMS", 1.0)

            con_ik = _copy(ctx, bname, ik_name, "COPY_TRANSFORMS", 1.0)
            _average_driver(rig, con_ik.driver_add("influence"), ik_path, "ik")

            con_sim = _copy(ctx, bname, sim_name, "COPY_TRANSFORMS", 1.0)
            _average_driver(rig, con_sim.driver_add("influence"), sim_path, "sim")

    keep = {proxy.name}
    for ob in find_colliders(rig):
        keep.add(ob.name)
    return keep


# --- body collider -----------------------------------------------------------------------------


def _is_skipped_collider_bone(bname: str) -> bool:
    if bname == "root":
        return True
    stem = bname[:-2] if bname.endswith((".L", ".R")) else bname
    if stem.endswith(("_twist", "_swing")):
        return True
    return stem.startswith(_SKIP_COLLIDER_PREFIXES)


def _resolve_collider_bone(rig, bname: str, allowed: set[str]) -> str | None:
    """Map a body deform bone (including twist/swing helpers or fingers) to its collider bone."""
    if bname in allowed:
        return bname
    for suf in (".L", ".R", ""):
        if suf and not bname.endswith(suf):
            continue
        stem = bname[:-len(suf)] if suf else bname
        for strip in ("_twist", "_swing"):
            if stem.endswith(strip):
                cand = stem[:-len(strip)] + suf
                if cand in allowed:
                    return cand
    b = rig.data.bones.get(bname)
    while b is not None and b.parent is not None:
        b = b.parent
        if b.name in allowed:
            return b.name
    return None


def _make_elliptical_capsule(pts_rig: np.ndarray, bone, height: float, n_seg: int = 12) -> tuple[list, list]:
    """Fit a closed, outward-normal elliptical capsule in `bone`'s frame and return (verts, faces) in rig space."""
    m_local = bone.matrix_local
    m_inv = m_local.inverted()
    rot = np.array(m_inv.to_3x3(), dtype=np.float64)
    trans = np.array(m_inv.translation, dtype=np.float64)
    pts_loc = pts_rig @ rot.T + trans

    xs, ys, zs = pts_loc[:, 0], pts_loc[:, 1], pts_loc[:, 2]
    if len(pts_loc) >= 16:
        y0 = float(np.percentile(ys, 4))
        y1 = float(np.percentile(ys, 96))
        cx = float(np.median(xs))
        cz = float(np.median(zs))
        rx = float(np.percentile(np.abs(xs - cx), 92))
        rz = float(np.percentile(np.abs(zs - cz), 92))
    else:
        y0, y1 = float(ys.min()), float(ys.max())
        cx, cz = float(xs.mean()), float(zs.mean())
        rx = float(np.max(np.abs(xs - cx)))
        rz = float(np.max(np.abs(zs - cz)))

    min_r = max(0.008 * float(height), 0.005)
    rx = max(rx, min_r)
    rz = max(rz, min_r)
    span = max(y1 - y0, 2.0 * min_r)
    mid_y = 0.5 * (y0 + y1)
    y0, y1 = mid_y - 0.5 * span, mid_y + 0.5 * span

    ry_cap = min(0.5 * (rx + rz), 0.48 * span)
    y_cyl_0 = y0 + ry_cap
    y_cyl_1 = y1 - ry_cap

    # Rings from bottom to top: 2 bottom cap rings, cylinder bottom, cylinder top, 2 top cap rings
    ring_specs: list[tuple[float, float]] = []
    for theta in (-math.pi / 3.0, -math.pi / 6.0):
        ring_specs.append((y_cyl_0 + ry_cap * math.sin(theta), math.cos(theta)))
    ring_specs.append((y_cyl_0, 1.0))
    if y_cyl_1 - y_cyl_0 > 1e-5:
        ring_specs.append((y_cyl_1, 1.0))
    for theta in (math.pi / 6.0, math.pi / 3.0):
        ring_specs.append((y_cyl_1 + ry_cap * math.sin(theta), math.cos(theta)))

    verts_loc: list[tuple[float, float, float]] = [(cx, y0, cz)]  # 0 = bottom pole
    for ry_pos, r_scale in ring_specs:
        for j in range(n_seg):
            phi = 2.0 * math.pi * j / n_seg
            verts_loc.append((cx + rx * r_scale * math.cos(phi), ry_pos, cz + rz * r_scale * math.sin(phi)))
    top_pole = len(verts_loc)
    verts_loc.append((cx, y1, cz))

    faces: list[tuple[int, ...]] = []
    n_rings = len(ring_specs)
    # Bottom cap (outward normal -Y)
    r0_start = 1
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append((0, r0_start + j, r0_start + jn))
    # Side quads between consecutive rings (outward radial normal)
    for r in range(n_rings - 1):
        a0 = 1 + r * n_seg
        a1 = 1 + (r + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            faces.append((a0 + j, a1 + j, a1 + jn, a0 + jn))
    # Top cap (outward normal +Y)
    rl_start = 1 + (n_rings - 1) * n_seg
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append((rl_start + j, top_pole, rl_start + jn))

    # Transform back to rig-local space
    verts_rig = [tuple(m_local @ Vector(v)) for v in verts_loc]
    return verts_rig, faces


def ensure_body_collider(context, rig, meshes) -> Any:
    """Build or update BONE-parented elliptical body capsule colliders in RF_Mechanisms (zero cycles)."""
    for old in find_colliders(rig):
        _remove_object(old)

    # Exclude sim deform bones so colliders follow only body bones (no self-collision / no cycles)
    sim_bones = {
        b.name for b in rig.data.bones
        if b.get(base.MOD_KIND) in ("hair", "cloth")
    }
    deform_body = [b.name for b in rig.data.bones if b.use_deform and b.name not in sim_bones]
    allowed_list = [bn for bn in deform_body if not _is_skipped_collider_bone(bn)]
    if not allowed_list:
        allowed_list = deform_body or [b.name for b in rig.data.bones if b.name not in sim_bones]
    allowed = set(allowed_list)
    if not allowed:
        return None

    rig_bones = set(rig.data.bones.keys())
    body_bones = rig_bones - sim_bones

    valid_meshes = []
    for ob in (meshes or []):
        if ob is None or ob.type != "MESH" or ob.data is None:
            continue
        if (
            ob.get("rf_owner")
            or ob.get("rf_owner_id")
            or ob.get("rf_sim_proxy")
            or ob.get("rf_collider")
            or ob.name.startswith(("RF_SIM_", "RF_COLLIDER_", "WGT-"))
        ):
            continue
        # Skip meshes weighted exclusively to sim bones
        vgs = [vg.name for vg in ob.vertex_groups if vg.name in rig_bones]
        if vgs and not any(g in body_bones for g in vgs):
            continue
        valid_meshes.append(ob)

    if not valid_meshes:
        return None

    # Precompute allowed bone segments in rig space for unskinned-mesh fallback
    seg_names = list(allowed_list)
    seg_heads = np.array([list(rig.data.bones[bn].head_local) for bn in seg_names], dtype=np.float64)
    seg_dirs = np.array(
        [list(rig.data.bones[bn].tail_local - rig.data.bones[bn].head_local) for bn in seg_names],
        dtype=np.float64,
    )
    seg_len2 = np.maximum(np.sum(seg_dirs * seg_dirs, axis=1), 1e-12)

    rig_inv = rig.matrix_world.inverted()
    bone_pts: dict[str, list[tuple[float, float, float]]] = {}

    for ob in valid_meshes:
        me = ob.data
        if len(me.vertices) == 0:
            continue
        xf = rig_inv @ ob.matrix_world
        idx_to_bone: dict[int, str] = {}
        for vg in ob.vertex_groups:
            if vg.name in body_bones:
                target = _resolve_collider_bone(rig, vg.name, allowed)
                if target is not None:
                    idx_to_bone[vg.index] = target

        if idx_to_bone:
            # A cloth or hair vertex blended into its attachment must not inflate the body's collider.
            simulated = {vg.index for vg in ob.vertex_groups if vg.name in sim_bones}
            for v in me.vertices:
                if simulated and any(g.group in simulated and g.weight > 1e-4 for g in v.groups):
                    continue
                best_b = None
                best_w = 0.0
                sums: dict[str, float] = {}
                for g in v.groups:
                    target = idx_to_bone.get(g.group)
                    if target is not None and g.weight > 1e-4:
                        w = sums.get(target, 0.0) + float(g.weight)
                        sums[target] = w
                        if w > best_w:
                            best_w = w
                            best_b = target
                if best_b is not None:
                    bone_pts.setdefault(best_b, []).append(tuple(xf @ v.co))
        else:
            # Unskinned mesh fallback: assign each vertex to nearest allowed body bone segment
            coords = np.array([tuple(xf @ v.co) for v in me.vertices], dtype=np.float64)
            # Vectorized point-to-segment distance: (N, 1, 3) vs (1, B, 3)
            diff = coords[:, None, :] - seg_heads[None, :, :]
            t = np.clip(np.sum(diff * seg_dirs[None, :, :], axis=2) / seg_len2[None, :], 0.0, 1.0)
            proj = seg_heads[None, :, :] + t[:, :, None] * seg_dirs[None, :, :]
            d2 = np.sum((coords[:, None, :] - proj) ** 2, axis=2)
            nearest = np.argmin(d2, axis=1)
            for v_idx, b_idx in enumerate(nearest):
                bone_pts.setdefault(seg_names[int(b_idx)], []).append(tuple(coords[v_idx]))

    if not bone_pts:
        return None

    coll = base.mech_collection(context.scene)
    for vl in context.scene.view_layers:
        for lc in vl.layer_collection.children:
            if lc.collection == coll:
                lc.exclude = False
    coll.hide_viewport = False

    height = float(rig.get("rf_height", 1.8))
    colliders = []

    for bname in allowed_list:
        pts_list = bone_pts.get(bname)
        if not pts_list or len(pts_list) < 4:
            continue
        bone = rig.data.bones[bname]
        verts_rig, faces = _make_elliptical_capsule(np.asarray(pts_list, dtype=np.float64), bone, height)
        cname = collider_name(rig, bname)
        col_me = bpy.data.meshes.new(cname)
        col_me.from_pydata(verts_rig, [], faces)
        col_me.update()

        col_ob = bpy.data.objects.new(cname, col_me)
        coll.objects.link(col_ob)

        base.tag_aux(col_ob, rig)
        col_ob["rf_collider"] = 1
        col_ob["rf_collider_bone"] = bname

        # BONE-parent directly to this body bone (NO Armature modifier -> ZERO dependency cycles!)
        col_ob.parent = rig
        col_ob.parent_type = "BONE"
        col_ob.parent_bone = bname
        col_ob.matrix_parent_inverse = _bone_parent_rest_matrix(bone).inverted()
        col_ob.matrix_basis.identity()
        col_ob.hide_render = True
        col_ob.display_type = "WIRE"
        col_ob.hide_viewport = False
        col_ob.hide_set(True)
        col_ob.hide_select = True

        col_ob.modifiers.new(name="Collision", type="COLLISION")
        if col_ob.collision is not None:
            col_ob.collision.thickness_outer = max(0.005, 0.008 * height)
            col_ob.collision.damping = 0.2
            col_ob.collision.cloth_friction = 5.0
        colliders.append(col_ob)

    return colliders[0] if colliders else None


# --- animator helpers: preset, snap, bake ------------------------------------------------------


def set_preset(rig, mod: dict, preset: str) -> dict:
    """Update `mod['sim']['preset']`, persist to `rig`, and live-update the Cloth modifier."""
    if preset not in base.SIM_PRESETS:
        raise ValueError(f"Unknown sim preset: {preset!r} (expected one of {sorted(base.SIM_PRESETS)})")
    m = base.normalize(mod)
    m["sim"]["preset"] = preset
    mod.setdefault("sim", {})["preset"] = preset

    # Persist into rig's module plan if present
    key = base.mod_key(m)
    mods = base.load(rig)
    changed = False
    for entry in mods:
        if base.mod_key(entry) == key:
            entry.setdefault("sim", {})["preset"] = preset
            changed = True
    if changed:
        base.save(rig, mods)

    proxy = find_proxy(rig, m)
    if proxy is not None:
        height = float(rig.get("rf_height", 1.8))
        for md in proxy.modifiers:
            if md.type == "CLOTH":
                _apply_cloth_settings(md, m, height)
                break
        proxy.update_tag()
    return m


def snap(context, rig, mod: dict, to_ik: bool) -> bool:
    """Zero-jump switch between Sim/IK and FK, or FK/Sim and IK."""
    m = base.normalize(mod)
    pb = rig.pose.bones
    ctl = primary_control(rig, m)
    if ctl not in pb:
        return False

    chains = _chains(m)
    all_bnames = [b for _, bnames, _ in chains for b in bnames]
    if not all_bnames or not all(b in pb for b in all_bnames):
        return False

    _update(context, rig)
    pose_mats = {b: pb[b].matrix.copy() for b in all_bnames}
    pose_tails = {b: pb[b].tail.copy() for b in all_bnames}

    if to_ik:
        for chain_id, bnames, _ in chains:
            ik_ctl = _ik_ctl_name(chain_id, m)
            if ik_ctl in pb and bnames:
                mat = pb[ik_ctl].matrix.copy()
                mat.translation = pose_tails[bnames[-1]]
                pb[ik_ctl].matrix = mat
        pb[ctl]["sim"] = 0.0
        pb[ctl]["ik"] = 1.0
    else:
        for _, bnames, _ in chains:
            for b in bnames:
                fk = f"c_{b}_fk"
                if fk in pb:
                    pb[fk].matrix = pose_mats[b]
                    context.view_layer.update()
        pb[ctl]["sim"] = 0.0
        pb[ctl]["ik"] = 0.0

    _update(context, rig)
    base.set_module_ik_visibility(rig, base.mod_key(m), bool(to_ik))
    return True


def bake_sim_to_fk(context, rig, mod: dict, frame_start: int | None = None, frame_end: int | None = None) -> bool:
    """Simulate frames, copy evaluated deform matrices onto `c_{b}_fk` with keyframes, then disable sim & ik."""
    m = base.normalize(mod)
    pb = rig.pose.bones
    ctl = primary_control(rig, m)
    if ctl not in pb:
        return False

    chains = _chains(m)
    all_bnames = [b for _, bnames, _ in chains for b in bnames]
    if not all_bnames or not all(b in pb for b in all_bnames):
        return False

    scene = context.scene
    f_start = int(scene.frame_start if frame_start is None else frame_start)
    f_end = int(scene.frame_end if frame_end is None else frame_end)
    if f_end < f_start:
        f_start, f_end = f_end, f_start
    orig_frame = scene.frame_current

    # Determine point cache start for proper Cloth simulation warm-up
    cache_start = f_start
    proxy = find_proxy(rig, m)
    if proxy is not None:
        for md in proxy.modifiers:
            if md.type == "CLOTH" and md.point_cache is not None:
                cache_start = min(cache_start, int(md.point_cache.frame_start))
                break

    # Pass 1: step sequentially without mutating rig so Cloth point cache evaluates cleanly
    captured: dict[int, dict[str, Any]] = {}
    for frame in range(cache_start, f_end + 1):
        scene.frame_set(frame)
        if frame >= f_start:
            depsgraph = context.evaluated_depsgraph_get()
            rig_eval = rig.evaluated_get(depsgraph)
            captured[frame] = {b: rig_eval.pose.bones[b].matrix.copy() for b in all_bnames}

    # Pass 2: turn off sim & ik and keyframe exact FK poses
    pb[ctl]["sim"] = 0.0
    pb[ctl]["ik"] = 0.0
    rig.update_tag()
    context.view_layer.update()

    for frame in range(f_start, f_end + 1):
        scene.frame_set(frame)
        mats = captured[frame]
        for _, bnames, _ in chains:
            for b in bnames:
                fk = f"c_{b}_fk"
                if fk not in pb:
                    continue
                p_fk = pb[fk]
                p_fk.matrix = mats[b]
                context.view_layer.update()
                p_fk.keyframe_insert("location", frame=frame)
                rot_path = "rotation_quaternion" if p_fk.rotation_mode == "QUATERNION" else "rotation_euler"
                p_fk.keyframe_insert(rot_path, frame=frame)

    scene.frame_set(orig_frame)
    base.set_module_ik_visibility(rig, base.mod_key(m), False)
    _update(context, rig)
    return True


# Register handlers for both 1D hair strands and 2D cloth sheets at import time
_THIS = sys.modules[__name__]
register_handler("hair", _THIS)
register_handler("cloth", _THIS)
