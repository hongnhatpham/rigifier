"""Limb handles over the editable armature. Blender owns the actual move and Undo."""

from __future__ import annotations

import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d

from . import picker, pipeline, skin_check
from .picker_view import _circle, _fill, _round_rect, _text

PINS = tuple(f"{bone}.{side}" for bone in ("thigh", "shin", "foot", "upperarm", "forearm", "hand")
             for side in ("L", "R"))


def select_head(rig, name):
    bones = rig.data.edit_bones
    bpy.ops.armature.select_all(action="DESELECT")
    bone = bones[name]
    bones.active = bone
    bone.select = bone.select_tail = False
    bone.select_head = True
    if bone.use_connect:
        bone.parent.select_tail = True


class RIGIFIER_OT_reset_pins(bpy.types.Operator):
    """Return the limb pins to their last applied positions"""

    bl_idname = "rigifier.reset_pins"
    bl_label = "Reset Pins"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        rig = context.active_object
        return (context.mode == "EDIT_ARMATURE" and pipeline.is_rig(rig) and not rig.get("rf_kind")
                and "rf_jpos" in rig)

    def execute(self, context):
        rig = context.active_object
        for name in PINS:
            b = rig.data.edit_bones.get(name)
            if b and name in rig["rf_jpos"]:
                b.head = rig["rf_jpos"][name][:3]
        return {"FINISHED"}


class RIGIFIER_OT_move_joint(bpy.types.Operator):
    """Drag a joint or press X, Y or Z to move it along one axis"""

    bl_idname = "rigifier.move_joint"
    bl_label = "Move Joint"
    bl_options = {"INTERNAL"}

    joint: bpy.props.StringProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        rig = context.active_object
        if context.mode != "EDIT_ARMATURE" or self.joint not in rig.data.edit_bones:
            return {"CANCELLED"}
        select_head(rig, self.joint)
        bpy.ops.transform.translate("INVOKE_DEFAULT", release_confirm=True)
        return {"FINISHED"}


class RIGIFIER_GT_joints(bpy.types.Gizmo):
    bl_idname = "RIGIFIER_GT_joints"
    __slots__ = ("dots", "hover", "radius")

    def setup(self):
        self.dots = {}
        self.hover = -1
        self.radius = 8

    def test_select(self, context, location):
        x, y = location
        d, self.hover = min((((p.x - x) ** 2 + (p.y - y) ** 2, i) for i, p in reversed(self.dots.items())),
                            key=lambda pair: pair[0], default=(float("inf"), -1))
        return self.hover if d < (self.radius * 1.5) ** 2 else -1

    def draw(self, context):
        bones = context.active_object.data.edit_bones
        hover = self.hover if self.is_highlight else -1
        scale = context.preferences.system.ui_scale
        for i, (x, y) in self.dots.items():
            name = PINS[i]
            if name not in bones:
                continue
            selected = bones[name].select_head
            r = self.radius * (1.25 if i == hover else 1.0)
            color = picker.COLORS[name[-1]]
            _fill(_circle(x, y, r + 2 * scale), (0.03, 0.04, 0.06, 0.92))
            _fill(_circle(x, y, r), (*color, 1.0))
            _fill(_circle(x, y, r * 0.53), (1, 1, 1, 1) if selected or i == hover else (0.12, 0.14, 0.18, 1))
        if hover in self.dots:
            x, y = self.dots[hover]
            text = skin_check.joint_label(PINS[hover])
            width = (20 + 7 * len(text)) * scale
            x = max(width / 2, min(x, context.region.width - width / 2))
            y += (30 if y < context.region.height - 50 * scale else -30) * scale
            _fill(_round_rect(x - width / 2, y - 12 * scale, width, 24 * scale, 5 * scale), (0.05, 0.06, 0.08, 0.97))
            _text(x, y, text, 12 * scale, (1, 1, 1, 1), center=True)
        gpu.state.blend_set("NONE")


class RIGIFIER_GGT_joints(bpy.types.GizmoGroup):
    bl_idname = "RIGIFIER_GGT_joints"
    bl_label = "Rigifier Joint Pins"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT", "SHOW_MODAL_ALL"}

    @classmethod
    def poll(cls, context):
        rig = context.active_object
        return (context.mode == "EDIT_ARMATURE" and pipeline.is_rig(rig) and not rig.get("rf_kind")
                and context.scene.rigifier.joint_pins and context.space_data.overlay.show_overlays)

    def setup(self, context):
        self.gz = self.gizmos.new(RIGIFIER_GT_joints.bl_idname)
        for i, joint in enumerate(PINS):
            self.gz.target_set_operator("rigifier.move_joint", index=i).joint = joint

    def draw_prepare(self, context):
        rig = context.active_object
        dots = []
        view = context.region_data
        for i, name in enumerate(PINS):
            b = rig.data.edit_bones.get(name)
            if b is None or b.hide or b.get("rf_stub"):
                continue
            world = rig.matrix_world @ b.head
            p = location_3d_to_region_2d(context.region, view, world)
            if p is not None:
                dots.append(((view.view_matrix @ world).z, i, p))
        self.gz.dots = {i: p for _, i, p in sorted(dots)}
        self.gz.radius = 7.5 * context.preferences.system.ui_scale
