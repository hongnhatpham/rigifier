"""Drive Blender's real UI with a throwaway profile: install the built zip, rig a file through the
panel, add a part at the 3D cursor, snap IK/FK, switch a space, play the test motion, export, and
save screenshots. Run by `tools/dev.py ui`.

    blender --factory-startup --python tools/ui_check.py -- ZIP OUT_DIR FILE.blend
"""
import os
import sys
import time
import traceback

import bpy
import numpy as np

ZIP, OUT, BLEND = sys.argv[sys.argv.index("--") + 1:][:3]
state = {"step": -1, "t0": time.time()}


def log(*a):
    print("[ui]", *a, flush=True)  # flush: a killed Blender loses buffered output


def view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return win, area, next(r for r in area.regions if r.type == "WINDOW")
    return None, None, None


def shot(name):
    win, _, _ = view3d()
    with bpy.context.temp_override(window=win, screen=win.screen):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name))


def select_bone(rig, name):
    # Blender 5 keeps pose-mode selection on pose bones; older versions on bones.
    owners = rig.pose.bones if hasattr(rig.pose.bones[0], "select") else rig.data.bones
    for b in owners:
        b.select = False
    rig.data.bones.active = rig.data.bones[name]
    owners[name].select = True


def step():
    s = state["step"]
    state["step"] += 1
    if time.time() - state["t0"] > 150:
        log("FAILED: timed out at step", s)
        bpy.ops.wm.quit_blender()
        return None
    if s == -1:  # open the file into the default layout, which always has a 3D view
        bpy.ops.wm.open_mainfile(filepath=BLEND, load_ui=False)
        return 1.0
    win, area, region = view3d()
    ctx = {"window": win, "area": area, "region": region}
    try:
        if s == 0:
            bpy.ops.extensions.package_install_files(filepath=ZIP, repo="user_default", enable_on_install=True)
            # Scripts cannot pick a sidebar tab, so show the panels under the tab that is open.
            panels = (bpy.types.VIEW3D_PT_rigifier, bpy.types.VIEW3D_PT_rigifier_picker)
            for panel in reversed(panels):  # the child panel goes first, and comes back last
                bpy.utils.unregister_class(panel)
            for panel in panels:
                panel.bl_category = "Item"  # the default layout opens the sidebar on Item
                bpy.utils.register_class(panel)
            space = area.spaces.active
            space.show_region_ui = True
            space.shading.type = "SOLID"
            for o in bpy.context.view_layer.objects:
                o.select_set(o.type == "MESH")
            with bpy.context.temp_override(**ctx):
                bpy.ops.view3d.view_axis(type="FRONT")
                bpy.ops.view3d.view_all()
            return 1.0
        if s == 1:
            shot("ui_before.png")
            with bpy.context.temp_override(**ctx):
                log("rig:", bpy.ops.rigifier.rig())
            return 1.0
        if s == 2:
            rig = bpy.context.view_layer.objects.active
            hz = rig.data.bones["head"].head_local.z
            V = np.array([m.matrix_world @ v.co for m in bpy.data.objects
                          if m.type == "MESH" and not m.name.startswith("WGT") for v in m.data.vertices])
            cand = V[V[:, 2] > hz]
            bpy.context.scene.cursor.location = cand[np.argmax(cand[:, 0])]
            with bpy.context.temp_override(**ctx):
                log("add part:", bpy.ops.rigifier.add_part(kind="tentacle"))
                bpy.ops.object.mode_set(mode="POSE")
            ear_ctl = next(p.name for p in rig.pose.bones if "curl" in p and p.name.endswith(".L"))
            select_bone(rig, ear_ctl)
            rig.pose.bones[ear_ctl]["curl"] = -0.8
            rig.update_tag()
            return 1.0
        if s == 3:
            shot("ui_part.png")
            rig = bpy.context.view_layer.objects.active
            select_bone(rig, "c_foot_ik.L")
            rig.pose.bones["c_foot_ik.L"]["roll"] = 0.5
            rig.update_tag()
            with bpy.context.temp_override(**ctx):
                log("arms to IK:", bpy.ops.rigifier.ik_fk(limb="arm", value=1))
                log("hand follows chest:", bpy.ops.rigifier.space(bone="c_hand_ik.L", value=2))
            return 1.0
        if s == 4:
            shot("ui_selected.png")
            with bpy.context.temp_override(**ctx):
                bpy.ops.object.mode_set(mode="OBJECT")
                log("test motion:", bpy.ops.rigifier.test_motion())
            return 1.5
        if s == 5:
            if bpy.context.screen.is_animation_playing:
                bpy.ops.screen.animation_cancel(restore_frame=False)
            bpy.context.scene.frame_set(14)
            return 1.0
        if s == 6:
            shot("ui_motion.png")
            with bpy.context.temp_override(**ctx):
                log("export:", bpy.ops.rigifier.export())
            return 1.0
        if s == 7:
            shot("ui_exported.png")
            bpy.ops.wm.quit_blender()
            return None
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        log("FAILED at step", s, e)
        bpy.ops.wm.quit_blender()
        return None
    return 1.0


bpy.app.timers.register(step, first_interval=2.0, persistent=True)
