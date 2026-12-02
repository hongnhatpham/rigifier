"""Panel and operators: rig, check, export. Three steps, one button each."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import controls, export, motion, parts, picker, pipeline, snap
from .detect import DetectError

ENGINE_ITEMS = (
    ("UNITY", "Unity", "FBX for Unity's Humanoid avatar"),
    ("UNREAL", "Unreal", "FBX with UE mannequin bone names and a root bone"),
    ("GODOT", "Godot", "GLB with Godot's humanoid bone names"),
)


class RigifierSettings(bpy.types.PropertyGroup):
    fingers: BoolProperty(name="Fingers", default=True, description="Find and rig separate fingers")
    max_influences: IntProperty(
        name="Weights", default=4, min=1, max=8,
        description="Most bones that move one vertex. Game engines use 4",
    )
    engine: EnumProperty(name="Engine", items=ENGINE_ITEMS, default="UNITY")
    export_path: StringProperty(
        name="File", subtype="FILE_PATH", default="",
        description="Where to save. Empty saves next to the .blend file",
    )
    animations: BoolProperty(name="Animations", default=True, description="Bake and export every action")
    part_name: StringProperty(name="Name", default="",
                              description="Name for the next part (tail, ear, horn...). Empty guesses one")


def _settings(context):
    return context.scene.rigifier


def _failed(op, what, err):
    """Report a failure plainly. Operators are undoable, so Ctrl+Z clears any partial change."""
    msg = str(err) if isinstance(err, (DetectError, RuntimeError)) else f"{type(err).__name__}: {err}"
    op.report({"ERROR"}, f"{what} failed: {msg}. Ctrl+Z undoes anything half done.")
    import traceback
    traceback.print_exc()
    return {"CANCELLED"}


def _active_rig(context):
    return pipeline.rig_of(context.active_object)


class RIGIFIER_OT_rig(bpy.types.Operator):
    """Find the joints, build the rig and skin the selected meshes (all visible ones if none)"""

    bl_idname = "rigifier.rig"
    bl_label = "Rig Character"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = _settings(context)
        meshes = pipeline.character_meshes(context)
        if not meshes:
            self.report({"ERROR"}, "Select your character's meshes first")
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, 1)
        try:
            rig, summary = pipeline.rig_character(context, meshes, fingers=s.fingers,
                                                  max_influences=s.max_influences)
        except Exception as e:  # noqa: BLE001 - report every failure in plain words
            return _failed(self, "Rigging", e)
        finally:
            wm.progress_end()
        self.report({"INFO"}, summary[0])
        return {"FINISHED"}


class RIGIFIER_OT_edit_joints(bpy.types.Operator):
    """Move the joints yourself (mirrored left to right), then press Apply Joints"""

    bl_idname = "rigifier.edit_joints"
    bl_label = "Adjust Joints"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        if motion.is_playing(rig):
            motion.stop(context, rig)
        pipeline.edit_joints(context, rig)
        return {"FINISHED"}


class RIGIFIER_OT_apply_joints(bpy.types.Operator):
    """Rebuild the controls and skin from the joints as you placed them"""

    bl_idname = "rigifier.apply_joints"
    bl_label = "Apply Joints"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        try:
            lines = pipeline.apply_joints(context, rig, _settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Applying joints", e)
        self.report({"INFO"}, lines[-1] if lines else "Joints applied")
        return {"FINISHED"}


class RIGIFIER_OT_reskin(bpy.types.Operator):
    """Recompute the skin weights of every mesh on this rig"""

    bl_idname = "rigifier.reskin"
    bl_label = "Re-skin"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            lines = pipeline.reskin(context, _active_rig(context), _settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Skinning", e)
        self.report({"INFO"}, lines[-1])
        return {"FINISHED"}


class RIGIFIER_OT_test_motion(bpy.types.Operator):
    """Play a short motion that bends every joint, or stop it"""

    bl_idname = "rigifier.test_motion"
    bl_label = "Test Motion"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        if context.mode != "OBJECT" and context.mode != "POSE":
            bpy.ops.object.mode_set(mode="OBJECT")
        playing = context.screen.is_animation_playing if context.screen else False
        if motion.is_playing(rig):
            if playing:
                bpy.ops.screen.animation_cancel(restore_frame=False)
            motion.stop(context, rig)
        else:
            motion.start(context, rig)
            if context.screen and not playing:
                bpy.ops.screen.animation_play()
        return {"FINISHED"}


class RIGIFIER_OT_ik_fk(bpy.types.Operator):
    """Switch between FK and IK, keeping the pose exactly where it is"""

    bl_idname = "rigifier.ik_fk"
    bl_label = "IK/FK"
    bl_options = {"REGISTER", "UNDO"}

    limb: EnumProperty(items=(("arm", "Arms", ""), ("leg", "Legs", "")))
    value: IntProperty(min=0, max=1)
    side: EnumProperty(items=(("BOTH", "Both", ""), ("L", "Left", ""), ("R", "Right", "")), default="BOTH")

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        for s in (("L", "R") if self.side == "BOTH" else (self.side,)):
            if snap.is_ik(rig, self.limb, s) != bool(self.value):
                snap.snap_limb(context, rig, self.limb, s, bool(self.value))
        if self.side == "BOTH":
            controls.set_ik(rig, self.limb, self.value)
        return {"FINISHED"}


class RIGIFIER_OT_space(bpy.types.Operator):
    """Choose what this control follows. It stays exactly where it is"""

    bl_idname = "rigifier.space"
    bl_label = "Follow"
    bl_options = {"REGISTER", "UNDO"}

    bone: StringProperty()
    value: IntProperty(min=0)

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        if self.bone not in rig.pose.bones:
            return {"CANCELLED"}
        snap.switch_space(context, rig, self.bone, self.value)
        return {"FINISHED"}


class RIGIFIER_OT_add_part(bpy.types.Operator):
    """Rig a tail, ear, horn or extra limb: put the 3D cursor on its tip (Shift+Right-click), then press this"""

    bl_idname = "rigifier.add_part"
    bl_label = "Add Part"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        s = _settings(context)
        rig = _active_rig(context)
        try:
            lines = pipeline.add_part(context, rig, tuple(context.scene.cursor.location), s.part_name.strip(),
                                      s.max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Adding the part", e)
        if not lines:
            self.report({"ERROR"}, "No part at the 3D cursor. Put it on the tip of the part (Shift+Right-click)")
            return {"CANCELLED"}
        s.part_name = ""
        self.report({"INFO"}, lines[0])
        return {"FINISHED"}


class RIGIFIER_OT_remove_part(bpy.types.Operator):
    """Remove this part (and its mirror twin) from the rig"""

    bl_idname = "rigifier.remove_part"
    bl_label = "Remove Part"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            pipeline.remove_part(context, _active_rig(context), self.name, _settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Removing the part", e)
        return {"FINISHED"}


class RIGIFIER_OT_export(bpy.types.Operator):
    """Export the character for the chosen game engine"""

    bl_idname = "rigifier.export"
    bl_label = "Export"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        s = _settings(context)
        rig = _active_rig(context)
        path = s.export_path or export.default_path(rig, s.engine)
        if not s.export_path and not bpy.data.filepath:
            self.report({"WARNING"}, "Save the .blend first, or pick a file to export to")
        try:
            lines = export.export(context, rig, s.engine, path, animations=s.animations)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Export", e)
        rig["rf_export"] = "\n".join(lines)
        self.report({"INFO"}, lines[0])
        return {"FINISHED"}


def _limb_of(name):
    """(limb, side) that a control belongs to, or None."""
    side = name.rsplit(".", 1)[1] if name.endswith((".L", ".R")) else None
    if side is None:
        return None
    if any(k in name for k in ("upperarm", "forearm", "hand", "arm_pole")):
        return "arm", side
    if any(k in name for k in ("thigh", "shin", "foot", "knee_pole", "toe")):
        return "leg", side
    return None


def _selected_box(layout, context, rig):
    """Switches for the control the animator has selected: its limb's IK/FK, what it follows, foot roll,
    how much a shoulder follows its arm."""
    pb = context.active_pose_bone
    if context.mode != "POSE" or pb is None or pb.id_data != rig:
        return
    limb = _limb_of(pb.name)
    space_names = controls.SPACES.get(pb.name.split(".")[0]) if "space" in pb else None
    part = next((p["name"] for p in parts.load(rig) if pb.name[2:] in parts.bone_names(p)), None)
    if part:
        limb = None
    if not limb and not space_names and not part and "follow" not in pb:
        return
    box = layout.box()
    box.label(text=picker.friendly(pb.name), icon="BONE_DATA")
    if limb:
        ik = snap.is_ik(rig, *limb)
        row = box.row(align=True)
        row.label(text="Arm" if limb[0] == "arm" else "Leg")
        for text, v in (("FK", 0), ("IK", 1)):
            op = row.operator("rigifier.ik_fk", text=text, depress=ik == bool(v))
            op.limb, op.value, op.side = limb[0], v, limb[1]
    if space_names:
        row = box.row(align=True)
        row.label(text="Follows")
        for i, n in enumerate(space_names):
            op = row.operator("rigifier.space", text=n, depress=int(pb["space"]) == i)
            op.bone, op.value = pb.name, i
    if "curl" in pb:
        box.prop(pb, '["curl"]', text="Curl", slider=True)
    if "follow" in pb:  # the automatic shoulder (controls._auto_shoulder)
        box.prop(pb, '["follow"]', text="Follow Arm", slider=True)
    if part:
        box.operator("rigifier.remove_part", text=f"Remove {part}", icon="X").name = part
    if "roll" in pb:
        col = box.column(align=True)
        col.prop(pb, '["roll"]', text="Roll", slider=True)
        col.prop(pb, '["bank"]', text="Bank", slider=True)
        col.prop(pb, '["roll_break"]', text="Toe Break")
        if "stretch" in pb:
            col.prop(pb, '["stretch"]', text="Stretch", slider=True)


def _ik_row(layout, rig, limb, label):
    ctl = "c_hand_ik.L" if limb == "arm" else "c_foot_ik.L"
    pb = rig.pose.bones.get(ctl)
    ik = pb is not None and pb.get("ik", 0.0) >= 0.5
    row = layout.row(align=True)
    row.label(text=label)
    op = row.operator("rigifier.ik_fk", text="FK", depress=not ik)
    op.limb, op.value = limb, 0
    op = row.operator("rigifier.ik_fk", text="IK", depress=ik)
    op.limb, op.value = limb, 1


class VIEW3D_PT_rigifier(bpy.types.Panel):
    bl_label = "Rigifier"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Rigifier"

    def draw(self, context):
        layout = self.layout
        s = _settings(context)
        rig = _active_rig(context)

        box = layout.box()
        box.label(text="1. Rig", icon="ARMATURE_DATA")
        n = len(pipeline.character_meshes(context))
        col = box.column()
        col.scale_y = 1.6
        col.operator("rigifier.rig", text="Re-rig Character" if rig else "Rig Character", icon="PLAY")
        row = box.row(align=True)
        row.prop(s, "fingers", toggle=True)
        row.prop(s, "max_influences")
        if not rig:
            box.label(text=f"{n} mesh(es) will be rigged" if n else "Select your character",
                      icon="INFO")
        else:
            col = box.column(align=True)
            for line in rig.get("rf_summary", "").split("\n"):
                warn = line.startswith("! ")
                col.label(text=line[2:] if warn else line, icon="ERROR" if warn else "NONE")

        if not rig:
            return
        box = layout.box()
        box.label(text="2. Check", icon="VIEWZOOM")
        playing = motion.is_playing(rig)
        box.operator("rigifier.test_motion", text="Stop Test Motion" if playing else "Play Test Motion",
                     icon="PAUSE" if playing else "PLAY", depress=playing)
        _ik_row(box, rig, "arm", "Arms")
        _ik_row(box, rig, "leg", "Legs")
        row = box.row(align=True)
        row.operator("rigifier.add_part", icon="CURSOR")
        row.prop(s, "part_name", text="")
        _selected_box(box, context, rig)
        row = box.row(align=True)
        if context.mode == "EDIT_ARMATURE":
            row.operator("rigifier.apply_joints", icon="CHECKMARK")
        else:
            row.operator("rigifier.edit_joints", icon="BONE_DATA")
        row.operator("rigifier.reskin", icon="MOD_VERTEX_WEIGHT")
        if context.mode == "EDIT_ARMATURE":  # which way the IK folds them, applied with the joints
            row = box.row(align=True)
            pending = False
            for key, text in (("rf_knees_back", "Knees Bend Back"), ("rf_elbows_back", "Elbows Bend Back")):
                if key in rig:
                    row.prop(rig, f'["{key}"]', text=text, toggle=True)
                    pending |= bool(rig[key]) != bool(rig.get(key + "_built", rig[key]))
            if pending:  # changed but not built yet: say so, rather than seem to do nothing
                box.label(text="Apply Joints to use it", icon="INFO")
            sides = dict(rig.get("rf_bend_back", {}))
            for limb, joint in (("leg", "knee"), ("arm", "elbow")):  # an asymmetric rig: say which side
                if sides.get(f"{limb}.L") != sides.get(f"{limb}.R") and f"{limb}.L" in sides:
                    side = "Left" if sides[f"{limb}.L"] else "Right"
                    box.label(text=f"{side} {joint} bends back", icon="INFO")

        box = layout.box()
        box.label(text="3. Export", icon="EXPORT")
        box.row().prop(s, "engine", expand=True)
        box.prop(s, "export_path", text="")
        box.prop(s, "animations")
        col = box.column()
        col.scale_y = 1.4
        label = dict((k, v) for k, v, _ in ENGINE_ITEMS)[s.engine]
        col.operator("rigifier.export", text=f"Export for {label}", icon="EXPORT")
        done = rig.get("rf_export")
        if done:
            col = box.column(align=True)
            for line in done.split("\n")[1:]:
                col.label(text=line)


class VIEW3D_PT_rigifier_picker(bpy.types.Panel):
    """The picker as buttons, for when the floating one is in the way."""

    bl_label = "Picker"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Rigifier"
    bl_parent_id = "VIEW3D_PT_rigifier"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.mode == "POSE" and _active_rig(context) is not None

    def draw(self, context):
        self.layout.prop(context.window_manager.rigifier_picker, "show")
        picker.draw_panel(self.layout, context, _active_rig(context))


CLASSES = (
    RigifierSettings,
    RIGIFIER_OT_rig,
    RIGIFIER_OT_edit_joints,
    RIGIFIER_OT_apply_joints,
    RIGIFIER_OT_reskin,
    RIGIFIER_OT_test_motion,
    RIGIFIER_OT_ik_fk,
    RIGIFIER_OT_space,
    RIGIFIER_OT_add_part,
    RIGIFIER_OT_remove_part,
    RIGIFIER_OT_export,
    VIEW3D_PT_rigifier,
    VIEW3D_PT_rigifier_picker,
)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.rigifier = bpy.props.PointerProperty(type=RigifierSettings)
    picker.register()


def unregister():
    picker.unregister()
    del bpy.types.Scene.rigifier
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
