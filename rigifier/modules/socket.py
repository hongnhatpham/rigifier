"""Rigid Socket (single FK) and Aim / Look-At (Damped-Track IK + FK) modules."""

from __future__ import annotations

from mathutils import Vector

from . import base, register_handler

CON = "rf "


# --- context helper fallbacks ------------------------------------------------------------------


def _con(ctx, pbone, kind: str):
    if ctx.con is not None:
        return ctx.con(pbone, kind)
    c = pbone.constraints.new(kind)
    c.name = CON + kind.lower()
    return c


def _prop(ctx, pbone, name: str, value, description: str, lo=None, hi=None, angle: bool = False):
    if ctx.prop is not None:
        ctx.prop(pbone, name, value, description, lo, hi, angle)
        return
    pbone[name] = value
    kw = {"description": description}
    if lo is not None:
        kw.update(min=lo, max=hi, soft_min=lo, soft_max=hi)
    if angle:
        kw["subtype"] = "ANGLE"
    pbone.id_properties_ui(name).update(**kw)


def _switch(ctx, con, prop_bone: str):
    if ctx.switch is not None:
        ctx.switch(con, prop_bone)
        return
    fc = con.driver_add("influence")
    drv = fc.driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.name = "ik"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "OBJECT"
    var.targets[0].id = ctx.rig
    var.targets[0].data_path = f'pose.bones["{prop_bone}"]["ik"]'


def _resolve_ctl_parent(eb, mod: dict) -> str | None:
    parent = mod.get("parent") or "root"
    cand = f"c_{parent}"
    if cand in eb:
        return cand
    if parent in eb:
        return parent
    if "c_root" in eb:
        return "c_root"
    if "root" in eb:
        return "root"
    return None


def _build_single_deform(arm, mod: dict, height: float, fallback_dir: Vector) -> list:
    m = base.normalize(mod)
    eb = arm.edit_bones
    suf = base.suffix_of(m)
    name = f"{m['name']}_01{suf}"
    js = m["joints"]
    head = Vector(js[0])
    tail = Vector(js[-1]) if len(js) >= 2 else head + fallback_dir * (0.1 * height)
    if (tail - head).length < 1e-6:
        tail = head + fallback_dir * (0.1 * height)
    b = eb.new(name)
    b.head = head
    b.tail = tail
    z = base.default_roll_z(head, tail)
    base.tag_deform(b, name, m, z)
    b.parent = eb.get(m.get("parent") or "root") or eb.get("root")
    b.use_connect = False
    return [b]


def _sync_single_bone(rig, mod: dict, name: str) -> dict:
    m = base.normalize(mod)
    bones = rig.data.bones
    if name in bones:
        b = bones[name]
        m["joints"] = [[float(c) for c in b.head_local], [float(c) for c in b.tail_local]]
    return m


# --- rigid socket handler ----------------------------------------------------------------------


class _SocketHandler:
    def bone_names(self, mod: dict) -> list[str]:
        m = base.normalize(mod)
        return [f"{m['name']}_01{base.suffix_of(m)}"]

    def build_deform(self, arm, mod: dict, height: float) -> list:
        return _build_single_deform(arm, mod, height, Vector((0.0, 0.0, 1.0)))

    def sync_from_bones(self, rig, mod: dict) -> dict:
        return _sync_single_bone(rig, mod, self.bone_names(mod)[0])

    def build_controls(self, ctx: base.BuildContext, mod: dict) -> None:
        m = base.normalize(mod)
        eb = ctx.eb
        deform = self.bone_names(m)[0]
        if deform not in eb:
            return
        ctl_parent = _resolve_ctl_parent(eb, m)
        ctl = ctx.new(f"c_{deform}", eb[deform], ctl_parent)
        base.tag_control(ctl, m)

    def setup_pose(self, ctx: base.BuildContext, mod: dict) -> set[str]:
        m = base.normalize(mod)
        deform = self.bone_names(m)[0]
        ctl = f"c_{deform}"
        if deform not in ctx.pb or ctl not in ctx.pb:
            return set()
        ctx.copy(deform, ctl)
        size = 1.6 * float(m["radius"]) if m.get("radius") else ctx.rad(deform, 1.3, 0.01)
        ctx.look(ctl, "square", size)
        ctx.put(ctl, "Parts")
        ctx.pb[ctl].lock_location = (False, False, False)
        return set()

    def primary_control(self, rig, mod: dict) -> str:
        return f"c_{self.bone_names(mod)[0]}"

    def is_ik(self, rig, mod: dict) -> bool | None:
        return None

    def snap(self, context, rig, mod: dict, to_ik: bool) -> bool:
        return False


# --- aim / look-at handler ---------------------------------------------------------------------


class _AimHandler:
    def bone_names(self, mod: dict) -> list[str]:
        m = base.normalize(mod)
        return [f"{m['name']}_01{base.suffix_of(m)}"]

    def _fk_name(self, mod: dict) -> str:
        m = base.normalize(mod)
        return f"c_{m['name']}_01_fk{base.suffix_of(m)}"

    def _ik_mch_name(self, mod: dict) -> str:
        m = base.normalize(mod)
        return f"mch_{m['name']}_01_ik{base.suffix_of(m)}"

    def build_deform(self, arm, mod: dict, height: float) -> list:
        return _build_single_deform(arm, mod, height, Vector((0.0, -1.0, 0.0)))

    def sync_from_bones(self, rig, mod: dict) -> dict:
        return _sync_single_bone(rig, mod, self.bone_names(mod)[0])

    def build_controls(self, ctx: base.BuildContext, mod: dict) -> None:
        m = base.normalize(mod)
        eb = ctx.eb
        deform = self.bone_names(m)[0]
        if deform not in eb:
            return
        src = eb[deform]
        ctl_parent = _resolve_ctl_parent(eb, m)

        fk = ctx.new(self._fk_name(m), src, ctl_parent)
        base.tag_control(fk, m)

        ik_mch = ctx.new(self._ik_mch_name(m), src, ctl_parent)
        base.tag_control(ik_mch, m)

        d = (src.tail - src.head).normalized() if (src.tail - src.head).length > 1e-6 else Vector((0.0, -1.0, 0.0))
        dist = max(3.0 * src.length, 0.15 * ctx.height)
        target_head = src.head + d * dist
        target_len = max(0.03 * ctx.height, 0.5 * src.length)
        ik_parent = "c_root" if "c_root" in eb else ctl_parent
        ik_ctl = ctx.new(self.primary_control(ctx.rig, m), src, ik_parent)
        ik_ctl.head = target_head
        ik_ctl.tail = target_head + d * target_len
        ik_ctl.roll = src.roll
        base.tag_control(ik_ctl, m)

    def setup_pose(self, ctx: base.BuildContext, mod: dict) -> set[str]:
        m = base.normalize(mod)
        rig = ctx.rig
        pb = ctx.pb
        deform = self.bone_names(m)[0]
        fk_ctl = self._fk_name(m)
        ik_mch = self._ik_mch_name(m)
        ik_ctl = self.primary_control(rig, m)

        if deform not in pb or fk_ctl not in pb or ik_mch not in pb or ik_ctl not in pb:
            return set()

        ik_default = 1.0 if m.get("ik_default", True) else 0.0
        _prop(ctx, pb[ik_ctl], "ik", float(pb[ik_ctl].get("ik", ik_default)),
              "Blend from FK (0) to Aim IK (1)", 0.0, 1.0)

        # Damped track along +Y gives 0.000 mm rest drift since ik_ctl sits on the rest +Y ray.
        dt = _con(ctx, pb[ik_mch], "DAMPED_TRACK")
        dt.target = rig
        dt.subtarget = ik_ctl
        dt.track_axis = "TRACK_Y"

        ctx.copy(deform, fk_ctl)
        _switch(ctx, ctx.copy(deform, ik_mch), ik_ctl)

        fk_size = 1.6 * float(m["radius"]) if m.get("radius") else ctx.rad(deform, 1.3, 0.008)
        ctx.look(fk_ctl, "ring", fk_size)
        ctx.put(fk_ctl, "Parts FK")

        ctx.look(ik_ctl, "ball", 0.025 * ctx.height, 0.025 * ctx.height)
        ctx.put(ik_ctl, "Parts IK")
        pb[ik_ctl].lock_location = (False, False, False)

        ctx.put(ik_mch, "Mechanism")
        return set()

    def primary_control(self, rig, mod: dict) -> str:
        return base.ctl_name("c", base.normalize(mod), "_ik")

    def is_ik(self, rig, mod: dict) -> bool | None:
        p = rig.pose.bones.get(self.primary_control(rig, mod))
        if p is None:
            return None
        return float(p.get("ik", 1.0)) >= 0.5

    def snap(self, context, rig, mod: dict, to_ik: bool) -> bool:
        m = base.normalize(mod)
        pb = rig.pose.bones
        bones = rig.data.bones
        deform = self.bone_names(m)[0]
        fk_ctl = self._fk_name(m)
        ik_ctl = self.primary_control(rig, m)
        key = base.mod_key(m)

        if deform not in pb or fk_ctl not in pb or ik_ctl not in pb:
            return False

        context.view_layer.update()
        pose = pb[deform].matrix.copy()

        if to_ik:
            dist = max((bones[ik_ctl].head_local - bones[deform].head_local).length, 1e-4)
            y_dir = pose.to_3x3().col[1].normalized()
            target_pos = pose.translation + y_dir * dist
            im = pb[ik_ctl].matrix.copy()
            im.translation = target_pos
            pb[ik_ctl].matrix = im
            pb[ik_ctl]["ik"] = 1.0
            rig.update_tag()
            context.view_layer.update()
        else:
            pb[fk_ctl].matrix = pose
            context.view_layer.update()
            pb[ik_ctl]["ik"] = 0.0
            rig.update_tag()
            context.view_layer.update()

        base.set_module_ik_visibility(rig, key, to_ik)
        return True


register_handler("socket", _SocketHandler())
register_handler("aim", _AimHandler())
