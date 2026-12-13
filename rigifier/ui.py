"""Panel and operators: rig (humanoid or custom), custom bone modules, check, export."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import controls, export, joint_view, motion, parts, picker, pipeline, skin, skin_check, snap
from .detect import DetectError

ENGINE_ITEMS = (
    ("UNITY", "Unity", "FBX for Unity (Humanoid avatar or Generic custom skeleton)"),
    ("UNREAL", "Unreal", "FBX with UE mannequin bone names (Humanoid) or custom bones (Generic)"),
    ("GODOT", "Godot", "GLB with Godot bone names (Humanoid) or custom bones (Generic)"),
)

EXPORT_PROFILE_ITEMS = (
    ("AUTO", "Auto", "Humanoid for humanoid rigs, Generic for creature and custom rigs"),
    ("HUMANOID", "Humanoid", "Map humanoid bones and fold helper joints for engine humanoid avatars"),
    ("GENERIC", "Generic", "Preserve the custom/creature bone hierarchy without humanoid mapping"),
)

PART_KIND_ITEMS = tuple((k, label, desc) for k, label, desc in parts.KINDS)
PRESET_ITEMS = tuple((k, label, desc) for k, label, desc in parts.presets_mod.PRESETS)
END_EFFECTOR_ITEMS = (
    ("none", "None", "Plain tip IK control"),
    ("foot", "Foot / Paw Roll", "Planted reverse-foot roll, bank & toe break"),
    ("hand", "Hand / Claw", "Dedicated wrist/hand orientation decoupled from limb stretch"),
)

SIM_PRESET_ITEMS = (
    ("hair", "Hair", "Elastic hair strands, ponytails, braids"),
    ("light_cloth", "Light Cloth", "Silk, ribbons, scarves, light skirts"),
    ("heavy_cloth", "Heavy Cape", "Capes, coats, thick fabrics"),
    ("stiff", "Stiff", "Armour flaps, bouncy ears, antennae"),
)


class RigifierSettings(bpy.types.PropertyGroup):
    fingers: BoolProperty(name="Fingers", default=True, description="Find and rig separate fingers")
    max_influences: IntProperty(
        name="Weights", default=4, min=1, max=8,
        description="Most bones that move one vertex. Game engines use 4",
    )
    engine: EnumProperty(name="Engine", items=ENGINE_ITEMS, default="UNITY")
    export_profile: EnumProperty(
        name="Profile", items=EXPORT_PROFILE_ITEMS, default="AUTO",
        description="Humanoid avatar mapping or Generic custom/creature skeleton",
    )
    export_path: StringProperty(
        name="File", subtype="FILE_PATH", default="",
        description="Where to save. Empty saves next to the .blend file",
    )
    animations: BoolProperty(name="Animations", default=True, description="Bake and export every action")
    joint_pins: BoolProperty(name="Joint Pins", default=True,
                             description="Drag a colored pin to move a shoulder, elbow, wrist, hip, knee or ankle")
    part_name: StringProperty(
        name="Name", default="",
        description="Name for the next module (tail, cape, spider_leg...). Empty guesses one",
    )
    part_kind: EnumProperty(
        name="Type", items=PART_KIND_ITEMS, default="limb",
        description="Custom bone module type to add",
    )
    part_auto_joints: BoolProperty(
        name="Auto Joints", default=True,
        description="Choose the joint count automatically from the module type or traced mesh length",
    )
    part_segments: IntProperty(
        name="Joints", default=4, min=2, max=24,
        description="Number of bone segments for this module",
    )
    part_grid_cols: IntProperty(
        name="Columns", default=3, min=2, max=12,
        description="Parallel bone chains across a 2D cloth sheet (capes, skirts)",
    )
    part_mirror: BoolProperty(
        name="Mirror", default=True,
        description="Also add the mirrored left/right twin when placed off the centre line",
    )
    part_end_effector: EnumProperty(
        name="End", items=END_EFFECTOR_ITEMS, default="none",
        description="Optional foot-roll or hand sub-module at the tip of a custom limb",
    )
    rig_preset: EnumProperty(
        name="Preset", items=PRESET_ITEMS, default="quadruped",
        description="Starter modular creature rig preset",
    )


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


def _joint_target(context):
    ob = context.active_object
    if pipeline.reviewing(ob):
        return ob
    rig = _active_rig(context)
    if not rig and ob and ob.type == "MESH":
        return pipeline.review_for(context, [ob])
    return rig


class RIGIFIER_OT_rig(bpy.types.Operator):
    """Find the joints, build the humanoid rig and skin the selected meshes (all visible ones if none)"""

    bl_idname = "rigifier.rig"
    bl_label = "Rig Character"
    bl_options = {"REGISTER", "UNDO"}

    review: BoolProperty(name="Adjust Joints First", default=False, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if properties.review:
            return "Find the joints now. Drag the pins before building the controls and skin"
        return cls.__doc__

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
                                                  max_influences=s.max_influences, review=self.review)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Rigging", e)
        finally:
            wm.progress_end()
        self.report({"INFO"}, summary[0])
        return {"FINISHED"}


class RIGIFIER_OT_new_custom_rig(bpy.types.Operator):
    """Create a modular custom or creature rig (Quadruped, Spider, Dragon, Octopus, or Blank)"""

    bl_idname = "rigifier.new_custom_rig"
    bl_label = "Create Creature / Custom Rig"
    bl_options = {"REGISTER", "UNDO"}

    preset: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context):
        s = _settings(context)
        preset = self.preset or s.rig_preset
        meshes = pipeline.character_meshes(context)
        try:
            _, summary = pipeline.new_custom_rig(context, meshes, preset=preset,
                                                 max_influences=s.max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Creating custom rig", e)
        self.report({"INFO"}, summary[0])
        return {"FINISHED"}


class RIGIFIER_OT_edit_joints(bpy.types.Operator):
    """Move the joints yourself (mirrored left to right), then press Apply Joints"""

    bl_idname = "rigifier.edit_joints"
    bl_label = "Adjust Joints"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _joint_target(context) is not None

    def execute(self, context):
        rig = _joint_target(context)
        hit = skin_check.current(rig)
        joint = hit.get("joint") if hit else None
        pipeline.edit_joints(context, rig)
        if joint and joint in rig.data.edit_bones:
            joint_view.select_head(rig, joint)
        return {"FINISHED"}


class RIGIFIER_OT_cancel_review(bpy.types.Operator):
    """Discard these pins and return the character to its original orientation"""

    bl_idname = "rigifier.cancel_review"
    bl_label = "Cancel"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return pipeline.reviewing(_joint_target(context))

    def execute(self, context):
        pipeline.cancel_review(context, _joint_target(context))
        return {"FINISHED"}


class RIGIFIER_OT_pose(bpy.types.Operator):
    """Switch between posing the rig and Object Mode"""

    bl_idname = "rigifier.pose"
    bl_label = "Pose"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "POSE"} and _active_rig(context) is not None

    def execute(self, context):
        if context.mode == "POSE":
            bpy.ops.object.mode_set(mode="OBJECT")
        else:
            pipeline.activate(context, _active_rig(context))
            bpy.ops.object.mode_set(mode="POSE")
        return {"FINISHED"}


class RIGIFIER_OT_apply_joints(bpy.types.Operator):
    """Rebuild the controls and skin from the joints as you placed them"""

    bl_idname = "rigifier.apply_joints"
    bl_label = "Apply Joints"
    bl_options = {"REGISTER", "UNDO"}

    pose_after: BoolProperty(name="Enter Pose Mode", default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _joint_target(context) is not None

    def execute(self, context):
        rig = _joint_target(context)
        try:
            lines = pipeline.apply_joints(context, rig, _settings(context).max_influences)
            if self.pose_after:
                pipeline.activate(context, rig)
                bpy.ops.object.mode_set(mode="POSE")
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
        self.report({"INFO"}, lines[-1] if lines else "Re-skinned")
        return {"FINISHED"}


class RIGIFIER_OT_check_skin(bpy.types.Operator):
    """Look for stretching, opening seams and new overlaps in six poses"""

    bl_idname = "rigifier.check_skin"
    bl_label = "Check Skin"
    bl_options = {"UNDO"}

    pose: EnumProperty(items=[("scan", "Check Skin", "Check all poses"),
                              ("bends", "Check In-Betweens", "Inspect each bend at 25%, 50%, 75% and 100%")] +
                       [(k, label, f"Hold the {label.lower()} pose") for k, label in motion.TEST_POSES.items()],
                       default="scan", options={"SKIP_SAVE"})
    percent: IntProperty(min=0, max=100, default=0, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        rig = _active_rig(context)
        return rig is not None and "thigh.L" in rig.data.bones and context.mode in {"OBJECT", "POSE"}

    def execute(self, context):
        rig = _active_rig(context)
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        try:
            scan = self.pose in ("scan", "bends")
            if scan or not skin_check.current(rig):
                skin_check.scan(context, rig, bends=self.pose == "bends")
            if not scan:
                steps = skin_check.samples(rig[motion.STATE], self.pose)
                percent = self.percent if self.percent in steps else skin_check.peak(steps)
                motion.hold(context, rig, self.pose, percent)
        except Exception as e:
            return _failed(self, "Checking skin", e)
        return {"FINISHED"}


class RIGIFIER_OT_test_motion(bpy.types.Operator):
    """Play a short motion that bends every joint, or stop it"""

    bl_idname = "rigifier.test_motion"
    bl_label = "Test Motion"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        rig = _active_rig(context)
        return rig is not None and "thigh.L" in rig.data.bones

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
            try:
                motion.start(context, rig)
            except Exception as e:
                return _failed(self, "Starting test motion", e)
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
        active = context.active_pose_bone if context.mode == "POSE" else None
        sides = ("L", "R") if self.side == "BOTH" else (self.side,)
        for s in sides:
            if snap.is_ik(rig, self.limb, s) != bool(self.value):
                snap.snap_limb(context, rig, self.limb, s, bool(self.value))
        if self.side == "BOTH":
            controls.set_ik(rig, self.limb, self.value)
        selected = _limb_of(active.name) if active else None
        if selected and selected[0] == self.limb and selected[1] in sides and not picker.live(rig, active.name):
            spec = snap.LIMBS[self.limb]
            target = spec["ctl"] if self.value else spec["fk"][-1]
            keep = [n for n in picker.selected_controls(rig) if picker.live(rig, n)]
            picker.select(rig, [f"{target}.{selected[1]}", *keep])
        return {"FINISHED"}


class RIGIFIER_OT_module_ik_fk(bpy.types.Operator):
    """Switch a custom bone module between FK and IK without jumping"""

    bl_idname = "rigifier.module_ik_fk"
    bl_label = "Module IK/FK"
    bl_options = {"REGISTER", "UNDO"}

    module_key: StringProperty()
    value: IntProperty(min=0, max=1)

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        snap.snap_module(context, rig, self.module_key, bool(self.value))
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
    """Add a custom bone module: trace from the 3D cursor on a mesh tip, or spawn directly at the cursor"""

    bl_idname = "rigifier.add_part"
    bl_label = "Add Part"
    bl_options = {"REGISTER", "UNDO"}

    spawn: BoolProperty(default=False, options={"SKIP_SAVE"})
    kind: StringProperty(default="", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        s = _settings(context)
        rig = _active_rig(context)
        kind = self.kind or s.part_kind
        try:
            lines = pipeline.add_part(
                context, rig, tuple(context.scene.cursor.location), s.part_name.strip(),
                max_influences=s.max_influences, kind=kind,
                segments=0 if s.part_auto_joints else s.part_segments,
                grid_cols=s.part_grid_cols, spawn=self.spawn, mirror=s.part_mirror,
                end_effector=s.part_end_effector if kind == "limb" else "none",
            )
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Adding module", e)
        if not lines:
            self.report({"ERROR"}, "No mesh tube at the 3D cursor. Put it on the tip (Shift+Right-click) or use Spawn")
            return {"CANCELLED"}
        s.part_name = ""
        self.report({"INFO"}, lines[0])
        return {"FINISHED"}


class RIGIFIER_OT_remove_part(bpy.types.Operator):
    """Remove this module (and its mirror twin) from the rig"""

    bl_idname = "rigifier.remove_part"
    bl_label = "Remove Module"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            pipeline.remove_part(context, _active_rig(context), self.name, _settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Removing module", e)
        return {"FINISHED"}


class RIGIFIER_OT_resize_part(bpy.types.Operator):
    """Change the number of joint segments (or cloth columns) on this module"""

    bl_idname = "rigifier.resize_part"
    bl_label = "Adjust Joints Count"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()
    delta_segments: IntProperty(default=0)
    delta_cols: IntProperty(default=0)

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        rig = _active_rig(context)
        mod = parts.find_module(rig, self.name)
        if mod is None:
            return {"CANCELLED"}
        segs = max(1, (len(mod["joints"]) - 1) + self.delta_segments)
        cols = None
        if mod["kind"] == "cloth":
            cols = max(2, len(mod["columns"]) + self.delta_cols)
        try:
            pipeline.resize_part(context, rig, mod["name"], segs, grid_cols=cols,
                                 max_influences=_settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Resizing module", e)
        return {"FINISHED"}


class RIGIFIER_OT_convert_part(bpy.types.Operator):
    """Convert this module to a different custom bone type"""

    bl_idname = "rigifier.convert_part"
    bl_label = "Convert Module Type"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()
    new_kind: EnumProperty(items=PART_KIND_ITEMS)

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            pipeline.convert_part(context, _active_rig(context), self.name, self.new_kind,
                                  max_influences=_settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Converting module", e)
        return {"FINISHED"}


class RIGIFIER_OT_part_bend_back(bpy.types.Operator):
    """Toggle backwards IK bend direction (digitigrade / insect / mech) on a custom limb"""

    bl_idname = "rigifier.part_bend_back"
    bl_label = "Bend Back"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()
    value: BoolProperty()

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            pipeline.set_part_bend_back(context, _active_rig(context), self.name, self.value,
                                        max_influences=_settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Updating bend direction", e)
        return {"FINISHED"}


class RIGIFIER_OT_part_end_effector(bpy.types.Operator):
    """Switch the end-effector sub-module (None, Foot/Paw Roll, Hand/Claw) on a custom limb"""

    bl_idname = "rigifier.part_end_effector"
    bl_label = "End Effector"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()
    end_effector: EnumProperty(items=END_EFFECTOR_ITEMS)

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            pipeline.set_part_end_effector(context, _active_rig(context), self.name, self.end_effector,
                                           max_influences=_settings(context).max_influences)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Updating end-effector", e)
        return {"FINISHED"}


class RIGIFIER_OT_part_preset(bpy.types.Operator):
    """Apply a cloth/hair physics preset"""

    bl_idname = "rigifier.part_preset"
    bl_label = "Sim Preset"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()
    preset: EnumProperty(items=SIM_PRESET_ITEMS)

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            pipeline.set_part_preset(_active_rig(context), self.name, self.preset)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Setting sim preset", e)
        return {"FINISHED"}


class RIGIFIER_OT_bake_sim(bpy.types.Operator):
    """Bake cloth/hair simulation onto FK controls over the current frame range"""

    bl_idname = "rigifier.bake_sim"
    bl_label = "Bake Sim to FK"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            n = pipeline.bake_part_sim(context, _active_rig(context), self.name)
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Baking simulation", e)
        self.report({"INFO"}, f"Baked {n} simulation module(s) to FK")
        return {"FINISHED"}


class RIGIFIER_OT_update_collider(bpy.types.Operator):
    """Rebuild the automatic body collision mesh for cloth and hair simulation"""

    bl_idname = "rigifier.update_collider"
    bl_label = "Update Body Collider"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_rig(context) is not None

    def execute(self, context):
        try:
            ob = pipeline.update_body_collider(context, _active_rig(context))
        except Exception as e:  # noqa: BLE001
            return _failed(self, "Updating body collider", e)
        self.report({"INFO"}, f"Updated collider {ob.name}" if ob else "No skinned meshes for collider")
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
            lines = export.export(context, rig, s.engine, path, animations=s.animations, profile=s.export_profile)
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


def _draw_module_box(box, rig, mod, pb=None):
    """Controls for a selected custom bone module (in Pose Mode or Adjust Joints)."""
    key = parts.mod_key(mod)
    kind = mod["kind"]
    segs = len(mod["joints"]) - 1
    pctl_name = parts.primary_control(rig, mod)
    pctl = rig.pose.bones.get(pctl_name) if (pctl_name and rig.pose) else None

    if kind not in ("socket", "aim"):
        row = box.row(align=True)
        row.label(text=f"Joints: {segs}")
        op = row.operator("rigifier.resize_part", text="", icon="REMOVE")
        op.name, op.delta_segments, op.delta_cols = mod["name"], -1, 0
        op = row.operator("rigifier.resize_part", text="", icon="ADD")
        op.name, op.delta_segments, op.delta_cols = mod["name"], 1, 0
    if kind == "cloth":
        row = box.row(align=True)
        row.label(text=f"Columns: {len(mod['columns'])}")
        op = row.operator("rigifier.resize_part", text="", icon="REMOVE")
        op.name, op.delta_segments, op.delta_cols = mod["name"], 0, -1
        op = row.operator("rigifier.resize_part", text="", icon="ADD")
        op.name, op.delta_segments, op.delta_cols = mod["name"], 0, 1

    ik = parts.is_module_ik(rig, mod)
    if ik is not None and pctl is not None:
        row = box.row(align=True)
        row.label(text="Mode")
        for text, v in (("FK", 0), ("IK", 1)):
            op = row.operator("rigifier.module_ik_fk", text=text, depress=(ik == bool(v)))
            op.module_key, op.value = key, v

    if pctl is not None:
        if "sim" in pctl:
            box.prop(pctl, '["sim"]', text="Cloth/Hair Sim", slider=True)
            preset = mod.get("sim", {}).get("preset", "hair")
            row = box.row(align=True)
            for pid, plabel, _ in SIM_PRESET_ITEMS:
                op = row.operator("rigifier.part_preset", text=plabel, depress=(preset == pid))
                op.name, op.preset = mod["name"], pid
            row = box.row(align=True)
            row.operator("rigifier.bake_sim", text="Bake to FK", icon="KEYTYPE_KEYFRAME_VEC").name = mod["name"]
            row.operator("rigifier.update_collider", text="Collider", icon="MOD_PHYSICS")
        if "stretch" in pctl:
            box.prop(pctl, '["stretch"]', text="Stretch", slider=True)
        if "roll" in pctl:
            col = box.column(align=True)
            col.prop(pctl, '["roll"]', text="Roll", slider=True)
            col.prop(pctl, '["bank"]', text="Bank", slider=True)
            col.prop(pctl, '["roll_break"]', text="Toe Break")
        if "curl" in pctl:
            box.prop(pctl, '["curl"]', text="Curl", slider=True)
        if "space" in pctl and kind == "limb":
            row = box.row(align=True)
            row.label(text="Follows")
            for i, label in enumerate(("Root", "Parent")):
                op = row.operator("rigifier.space", text=label, depress=int(pctl["space"]) == i)
                op.bone, op.value = pctl.name, i

    if kind == "limb":
        bb = bool(mod.get("bend_back", False))
        op = box.operator("rigifier.part_bend_back", text="Bend Back", depress=bb)
        op.name, op.value = mod["name"], not bb
        ee = mod.get("end_effector", "none")
        row = box.row(align=True)
        row.label(text="End")
        for ek, elbl in (("none", "None"), ("foot", "Foot"), ("hand", "Hand")):
            op = row.operator("rigifier.part_end_effector", text=elbl, depress=(ee == ek))
            op.name, op.end_effector = mod["name"], ek

    col = box.column(align=True)
    col.label(text="Type")
    for grp in ((("limb", "Limb"), ("tentacle", "Tentacle"), ("hair", "Hair")),
                (("cloth", "Cloth"), ("aim", "Aim"), ("socket", "Socket"))):
        row = col.row(align=True)
        for k, short_lbl in grp:
            op = row.operator("rigifier.convert_part", text=short_lbl, depress=(kind == k))
            op.name, op.new_kind = mod["name"], k

    box.operator("rigifier.remove_part", text=f"Remove {mod['name']}", icon="X").name = mod["name"]


def _hand_pose_bone(rig, name):
    """If `name` is a hand or finger control, return its side's `c_hand_pose.{L,R}` pose bone."""
    side = name.rsplit(".", 1)[1] if name.endswith((".L", ".R")) else None
    if side is None:
        return None
    base = name.rsplit(".", 1)[0]
    if base in ("c_hand_pose", "c_hand_ik", "c_hand_fk") or any(
        base.startswith(f"c_{f}_") for f in ("thumb", "index", "middle", "ring", "pinky")
    ):
        hp = rig.pose.bones.get(f"c_hand_pose.{side}")
        if hp is not None and "fist" in hp:
            return hp
    return None


def _face_head_bone(rig, name):
    """If `name` is head, jaw or an eyelid control, return `c_head` when it carries Face Lite blink."""
    if name in ("c_head", "c_jaw") or name.startswith("c_eyelid_"):
        head = rig.pose.bones.get("c_head")
        if head is not None and "blink" in head:
            return head
    return None


def _selected_box(layout, context, rig):
    """Switches for the active bone/module in Pose Mode or Adjust Joints."""
    if context.mode == "EDIT_ARMATURE":
        eb = context.active_bone
        if eb is None or eb.id_data != rig.data:
            return
        mod = parts.find_module(rig, eb.name)
        if mod is None:
            return
        box = layout.box()
        box.label(text=f"{mod['name']} ({mod['kind']})", icon="BONE_DATA")
        _draw_module_box(box, rig, mod)
        return

    pb = context.active_pose_bone
    if context.mode != "POSE" or pb is None or pb.id_data != rig:
        return
    mod = parts.find_module(rig, pb.name)
    limb = None if mod is not None else _limb_of(pb.name)
    space_names = controls.SPACES.get(pb.name.split(".")[0]) if ("space" in pb and mod is None) else None
    hand_pose = None if mod is not None else _hand_pose_bone(rig, pb.name)
    face_head = None if mod is not None else _face_head_bone(rig, pb.name)
    if not limb and not space_names and mod is None and "follow" not in pb and hand_pose is None and face_head is None:
        return
    box = layout.box()
    title = f"{picker.friendly(pb.name)} ({mod['kind']})" if mod else picker.friendly(pb.name)
    box.label(text=title, icon="BONE_DATA")
    if mod is not None:
        _draw_module_box(box, rig, mod, pb)
        return
    if limb:
        ik = snap.is_ik(rig, *limb)
        row = box.row(align=True)
        row.label(text="Arm" if limb[0] == "arm" else "Leg")
        for text, v in (("FK", 0), ("IK", 1)):
            op = row.operator("rigifier.ik_fk", text=text, depress=ik == bool(v))
            op.limb, op.value, op.side = limb[0], v, limb[1]
    if space_names:
        split = box.split(factor=.245)
        split.label(text="Follows")
        row = split.row(align=True)
        for i, n in enumerate(space_names):
            op = row.operator("rigifier.space", text=n, depress=int(pb["space"]) == i)
            op.bone, op.value = pb.name, i
    if "follow" in pb:
        box.prop(pb, '["follow"]', text="Follow Arm", slider=True)
    if "stretch" in pb:
        box.prop(pb, '["stretch"]', text="Stretch", slider=True)
    if face_head is not None:
        col = box.column(align=True)
        col.prop(face_head, '["blink"]', text="Blink", slider=True)
        row = col.row(align=True)
        if "blink_L" in face_head:
            row.prop(face_head, '["blink_L"]', text="Wink L", slider=True)
        if "blink_R" in face_head:
            row.prop(face_head, '["blink_R"]', text="Wink R", slider=True)
    if hand_pose is not None:
        col = box.column(align=True)
        col.prop(hand_pose, '["fist"]', text="Fist", slider=True)
        col.prop(hand_pose, '["spread"]', text="Spread", slider=True)
        for f, lbl in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"),
                       ("ring", "Ring"), ("pinky", "Pinky")):
            prop = f"{f}_curl"
            if prop in hand_pose:
                col.prop(hand_pose, f'["{prop}"]', text=lbl, slider=True)
    if "roll" in pb:
        col = box.column(align=True)
        col.prop(pb, '["roll"]', text="Roll", slider=True)
        col.prop(pb, '["bank"]', text="Bank", slider=True)
        col.prop(pb, '["roll_break"]', text="Toe Break")


def _ik_row(layout, rig, limb, label):
    ctl = snap.LIMBS[limb]["ctl"]
    modes = {snap.is_ik(rig, limb, side) for side in ("L", "R") if f"{ctl}.{side}" in rig.pose.bones}
    if not modes:
        return
    row = layout.row(align=True)
    row.label(text=label)
    op = row.operator("rigifier.ik_fk", text="FK", depress=modes == {False})
    op.limb, op.value = limb, 0
    op = row.operator("rigifier.ik_fk", text="IK", depress=modes == {True})
    op.limb, op.value = limb, 1


def _check_box(layout, rig):
    def icon(result):
        if result["span"] > 0:
            return "ERROR"
        return "INFO" if result["skipped"] else "NONE"

    state = rig[motion.STATE]
    box = layout.box()
    row = box.row(align=True)
    row.label(text="Skin Check", icon="VIEWZOOM")
    row.operator("rigifier.test_motion", text="Done", icon="CHECKMARK")
    kind = state["pose_name"]
    grid = box.grid_flow(columns=2, even_columns=True, align=True)
    for key, label in motion.TEST_POSES.items():
        steps = skin_check.samples(state, key)
        grid.operator("rigifier.check_skin", text=label, icon=icon(steps[skin_check.peak(steps)]),
                      depress=kind == key).pose = key
    steps = skin_check.samples(state, kind)
    if len(steps) == 1:
        box.operator("rigifier.check_skin", text="Check In-Betweens", icon="TIME").pose = "bends"
    else:
        row = box.row(align=True)
        for percent in sorted(steps):
            op = row.operator("rigifier.check_skin", text=f"{percent}%", icon=icon(steps[percent]),
                              depress=state["percent"] == percent)
            op.pose, op.percent = kind, percent
    hit = skin_check.current(rig)
    if not hit.get("checked", 1):
        box.label(text="No matching edges to check", icon="INFO")
        return
    if hit["skipped"]:
        box.label(text=f'{hit["checked"]} meshes checked, {hit["skipped"]} skipped', icon="INFO")
    if hit.get("overlap"):
        arm = {"L": "Left arm overlaps", "R": "Right arm overlaps", "LR": "Arms overlap"}[hit["overlap"]]
        target = "chest" if state["pose_name"] == "reach" else "head"
        box.label(text=f"{arm} the {target}", icon="ERROR")
    if hit.get("primary_clip"):
        box.label(text=f'{skin_check.joint_label(hit["joint"])}   Possible clipping', icon="ERROR")
    elif hit.get("primary_gap"):
        box.label(text=f'{skin_check.joint_label(hit["joint"])}   Possible gap', icon="ERROR")
    elif hit["count"]:
        box.label(text=f'{skin_check.joint_label(hit["joint"])}   {hit["ratio"]:.1f}× stretch', icon="ERROR")
    elif hit["checked"] and not hit.get("overlap"):
        box.label(text="No issues flagged in this pose", icon="CHECKMARK")
    if hit.get("gaps"):
        box.label(text=f'Gap opens by {hit["gap"]:.1%} of height')
    if hit.get("clip"):
        box.label(text=hit["clip_mesh"], icon="MESH_DATA")
        if hit["clip_target"] != hit["clip_mesh"]:
            box.label(text=hit["clip_target"], icon="MESH_DATA")
        box.label(text=f'Overlap depth {hit["clip"]:.1%} of height')
    if hit["count"]:
        box.label(text=f'{hit["count"]} stretched edge' + ("s" if hit["count"] != 1 else ""))
    box.operator("rigifier.edit_joints", icon="BONE_DATA")


class VIEW3D_PT_rigifier(bpy.types.Panel):
    bl_label = "Rigifier"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Rigifier"

    def draw(self, context):
        layout = self.layout
        s = _settings(context)
        rig = _joint_target(context)
        review = pipeline.reviewing(rig)

        if rig and skin_check.current(rig):
            _check_box(layout, rig)
            return
        editing = context.mode == "EDIT_ARMATURE" and context.active_object == rig
        playing = bool(rig and motion.is_playing(rig))
        if not rig:
            box = layout.box()
            row = box.row()
            row.scale_y = 1.5
            row.operator("rigifier.rig", icon="PLAY")
            box.operator("rigifier.rig", text="Adjust Joints First", icon="BONE_DATA").review = True
            row = box.row(align=True)
            row.prop(s, "fingers", toggle=True)
            row.prop(s, "max_influences")
            n = len(pipeline.character_meshes(context))
            box.label(text=(f"{n} meshes to rig" if n > 1 else "1 mesh to rig") if n else "Select your character",
                      icon="INFO")
            box = layout.box()
            box.prop(s, "rig_preset", text="")
            box.operator("rigifier.new_custom_rig", icon="ADD")
            return

        box = layout.box()
        humanoid = not rig.get("rf_kind")
        if editing:
            header = box.row(align=True)
            header.label(text="Adjust Joints", icon="BONE_DATA")
            if humanoid:
                header.operator("rigifier.reset_pins", text="Reset Pins", icon="LOOP_BACK")
                row = box.row(align=True)
                row.prop(s, "joint_pins", toggle=True, text="Pins", icon="PIVOT_CURSOR")
                row.prop(rig.data, "use_mirror_x", text="Mirror X", toggle=True, icon="MOD_MIRROR")
                row = box.row(align=True)
                row.operator_context = "EXEC_REGION_WIN"
                row.operator("view3d.view_axis", text="Front").type = "FRONT"
                row.operator("view3d.view_axis", text="Side").type = "RIGHT"
        if review:
            if not editing:
                box.operator("rigifier.edit_joints", text="Resume Adjusting", icon="BONE_DATA")
            row = box.row(align=True)
            row.scale_y = 1.5
            row.operator("rigifier.apply_joints", text="Build Rig", icon="CHECKMARK").pose_after = True
            row.operator("rigifier.cancel_review")
            return
        if editing:
            row = box.row()
            row.scale_y = 1.5
            row.operator("rigifier.apply_joints", icon="CHECKMARK").pose_after = humanoid
        elif not playing:
            if context.mode != "POSE":
                for line in rig.get("rf_summary", "").splitlines():
                    if line.startswith("! "):
                        box.label(text=line[2:], icon="ERROR")
            row = box.row(align=True)
            row.scale_y = 1.5
            row.operator("rigifier.edit_joints", icon="BONE_DATA")
            posing = context.mode == "POSE"
            row.operator("rigifier.pose", text="Done" if posing else "Pose",
                         icon="CHECKMARK" if posing else "POSE_HLT", depress=posing)
        if "thigh.L" in rig.data.bones and not editing:
            row = box.row(align=True)
            if playing:
                row.operator("rigifier.test_motion", text="Stop", icon="PAUSE", depress=True)
            else:
                row.operator("rigifier.test_motion", text="Test Motion", icon="PLAY")
            row.operator("rigifier.check_skin", icon="VIEWZOOM")

        if editing:
            row = box.row(align=True)
            pending = False
            for key, text in (("rf_knees_back", "Knees Bend Back"), ("rf_elbows_back", "Elbows Bend Back")):
                if key in rig:
                    row.prop(rig, f'["{key}"]', text=text, toggle=True)
                    pending |= bool(rig[key]) != bool(rig.get(key + "_built", rig[key]))
            if pending:
                box.label(text="Apply Joints to use it", icon="INFO")
            sides = dict(rig.get("rf_bend_back", {}))
            for limb, joint in (("leg", "knee"), ("arm", "elbow")):
                if sides.get(f"{limb}.L") != sides.get(f"{limb}.R") and f"{limb}.L" in sides:
                    side = "Left" if sides[f"{limb}.L"] else "Right"
                    box.label(text=f"{side} {joint} bends back", icon="INFO")

        if not playing:
            if not editing:
                box = layout.box()
                box.label(text="Controls", icon="BONE_DATA")
            if not editing and "thigh.L" in rig.data.bones:
                _ik_row(box, rig, "arm", "Arms")
                _ik_row(box, rig, "leg", "Legs")
            _selected_box(box, context, rig)
            header, sub = layout.panel("rigifier_modules", default_closed=True)
            header.label(text="Add Custom Bone Module", icon="ADD")
            if sub:
                sub.prop(s, "part_kind", text="")
                row = sub.row(align=True)
                row.prop(s, "part_name", text="Name")
                row.prop(s, "part_mirror", toggle=True)
                if s.part_kind not in ("socket", "aim"):
                    row = sub.row(align=True)
                    row.prop(s, "part_auto_joints", toggle=True)
                    if not s.part_auto_joints:
                        row.prop(s, "part_segments")
                    if s.part_kind == "cloth":
                        row.prop(s, "part_grid_cols")
                if s.part_kind == "limb":
                    sub.prop(s, "part_end_effector", text="End")
                row = sub.row(align=True)
                op = row.operator("rigifier.add_part", text="Trace", icon="CURSOR")
                op.spawn = False
                op = row.operator("rigifier.add_part", text="Spawn", icon="ADD")
                op.spawn = True

        if editing:
            return
        if not playing:
            header, sub = layout.panel("rigifier_rebuild", default_closed=True)
            header.label(text="Rebuild", icon="FILE_REFRESH")
            if sub:
                for line in rig.get("rf_summary", "").splitlines():
                    if not line.startswith("! "):
                        sub.label(text=line)
                row = sub.row(align=True)
                if humanoid:
                    row.prop(s, "fingers", toggle=True)
                row.prop(s, "max_influences")
                if humanoid:
                    sub.operator("rigifier.rig", text="Re-rig Humanoid", icon="ARMATURE_DATA")
                else:
                    sub.operator("rigifier.apply_joints", text="Rebuild Controls", icon="FILE_REFRESH")
                sub.operator("rigifier.reskin", icon="MOD_VERTEX_WEIGHT")
        box = layout.box()
        box.label(text="Export", icon="EXPORT")
        box.row().prop(s, "engine", expand=True)
        box.row().prop(s, "export_profile", expand=True)
        box.prop(s, "export_path", text="File")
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
        rig = _active_rig(context)
        return context.mode == "POSE" and rig is not None and not motion.is_playing(rig)

    def draw(self, context):
        self.layout.prop(context.window_manager.rigifier_picker, "show")
        picker.draw_panel(self.layout, context, _active_rig(context))


CLASSES = (
    RigifierSettings,
    RIGIFIER_OT_rig,
    RIGIFIER_OT_new_custom_rig,
    joint_view.RIGIFIER_OT_move_joint,
    joint_view.RIGIFIER_OT_reset_pins,
    RIGIFIER_OT_pose,
    joint_view.RIGIFIER_GT_joints,
    joint_view.RIGIFIER_GGT_joints,
    RIGIFIER_OT_edit_joints,
    RIGIFIER_OT_cancel_review,
    RIGIFIER_OT_apply_joints,
    RIGIFIER_OT_reskin,
    RIGIFIER_OT_test_motion,
    RIGIFIER_OT_check_skin,
    RIGIFIER_OT_ik_fk,
    RIGIFIER_OT_module_ik_fk,
    RIGIFIER_OT_space,
    RIGIFIER_OT_add_part,
    RIGIFIER_OT_remove_part,
    RIGIFIER_OT_resize_part,
    RIGIFIER_OT_convert_part,
    RIGIFIER_OT_part_bend_back,
    RIGIFIER_OT_part_end_effector,
    RIGIFIER_OT_part_preset,
    RIGIFIER_OT_bake_sim,
    RIGIFIER_OT_update_collider,
    RIGIFIER_OT_export,
    VIEW3D_PT_rigifier,
    VIEW3D_PT_rigifier_picker,
)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.rigifier = bpy.props.PointerProperty(type=RigifierSettings)
    picker.register()
    skin_check.register()
    bpy.app.handlers.load_pre.append(skin.clear_proxy)


def unregister():
    bpy.app.handlers.load_pre.remove(skin.clear_proxy)
    skin.clear_proxy()
    skin_check.unregister()
    picker.unregister()
    del bpy.types.Scene.rigifier
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
