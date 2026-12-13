"""Click the floating picker in Blender's real UI with simulated mouse events, check what each
click did, and save screenshots. Run by `tools/dev.py picker`.

    blender --factory-startup --enable-event-simulate --python tools/picker_check.py -- ZIP OUT_DIR FILE.blend
"""
import json
import os
import sys
import time
import traceback

import bpy

ZIP, OUT, BLEND = sys.argv[sys.argv.index("--") + 1:][:3]
state = {"step": -1, "t0": time.time(), "ok": True, "pos": None, "checks": []}


def log(*a):
    print("[picker]", *a, flush=True)


def check(what, good):
    ok = bool(good)
    state["ok"] &= ok
    state["checks"].append({"check": what, "ok": ok})
    log(("ok  " if ok else "FAIL") + " " + what)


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


def addon(name):
    return next(m for k, m in sys.modules.items() if k.endswith("rigifier." + name))


def view():
    win, area, region = view3d()
    with bpy.context.temp_override(window=win, area=area, region=region):
        return addon("picker_view").View(bpy.context, rig())


def rig():
    return next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rigifier" in o)


def where(test):
    """Window position of the first picker part passing test(part)."""
    _, _, region = view3d()
    v = view()
    for p in v.parts[1:]:
        if test(p):
            x, y, w, h = p.box
            if p.dot is not None:
                _, x, y = p.dot
            else:
                x, y = x + w / 2, y + h / 2
            return region.x + int(x), region.y + int(y)
    return None


def background():
    _, _, region = view3d()
    v = view()
    x0, y0, w, h = v.map_box
    for fy in (0.95, 0.9, 0.5, 0.3):
        for fx in (0.02, 0.05, 0.95):
            x, y = x0 + fx * w, y0 + fy * h
            if v.hit((x, y)) == 0:
                return region.x + int(x), region.y + int(y)
    return None


def move(pos):
    win, _, _ = view3d()
    state["pos"] = pos
    win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=pos[0], y=pos[1])


def click(shift=False):
    win, _, _ = view3d()
    x, y = state["pos"]
    win.event_simulate(type="LEFTMOUSE", value="PRESS", x=x, y=y, shift=shift)
    win.event_simulate(type="LEFTMOUSE", value="RELEASE", x=x, y=y, shift=shift)


def selected():
    return set(addon("picker").selected_controls(rig()))


def is_dot(name):
    return lambda p: p.dot is not None and p.dot[0].names == [name]


def is_op(op):
    return lambda p: p.dot is None and p.op == op


STEPS = []


def step_fn(f):
    STEPS.append(f)
    return f


@step_fn
def install(ctx):
    bpy.context.scene.frame_set(1)
    bpy.ops.extensions.package_install_files(filepath=ZIP, repo="user_default", enable_on_install=True)
    ui = addon("ui")
    for c in (ui.VIEW3D_PT_rigifier_picker, ui.VIEW3D_PT_rigifier):
        bpy.utils.unregister_class(c)
    for c in (ui.VIEW3D_PT_rigifier, ui.VIEW3D_PT_rigifier_picker):
        c.bl_category = "Item"  # scripts cannot pick a sidebar tab; show it under the open one
        c.bl_options = set()  # and open, so the screenshot shows the button map
        bpy.utils.register_class(c)
    space = ctx["area"].spaces.active
    space.show_region_ui = True
    space.shading.type = "SOLID"
    for o in bpy.context.view_layer.objects:
        o.select_set(o.type == "MESH")
    with bpy.context.temp_override(**ctx):
        bpy.ops.view3d.view_axis(type="FRONT")
        bpy.ops.view3d.view_all()
        log("rig:", bpy.ops.rigifier.rig())


@step_fn
def pose(ctx):
    with bpy.context.temp_override(**ctx):
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.select_all(action="DESELECT")


@step_fn
def hover_head(ctx):
    shot("picker_body.png")
    move(where(is_dot("c_head")))


@step_fn
def click_head(ctx):
    click()


@step_fn
def shift_arm(ctx):
    check("click selects the head", selected() == {"c_head"} and rig().data.bones.active.name == "c_head")
    move(where(is_dot("c_hand_ik.L")))


@step_fn
def shift_click(ctx):
    click(shift=True)


@step_fn
def background_click(ctx):
    check("shift-click adds the IK hand", selected() == {"c_head", "c_hand_ik.L"})
    shot("picker_hover.png")
    move(background())


@step_fn
def background_click2(ctx):
    click()


@step_fn
def dim_click(ctx):
    check("a click on the picker's background keeps the selection", selected() == {"c_head", "c_hand_ik.L"})
    p = where(is_op("rigifier.picker_tab"))
    check("the rig has a Hand tab", p is not None)
    v = view()
    hand = next(p for p in v.parts[1:] if p.op == "rigifier.picker_tab" and p.props["tab"] == "HAND_L")
    _, _, region = view3d()
    x, y, w, h = hand.box
    move((region.x + int(x + w / 2), region.y + int(y + h / 2)))


@step_fn
def hand_tab(ctx):
    click()


@step_fn
def finger(ctx):
    check("the Hand L tab opens", bpy.context.window_manager.rigifier_picker.tab == "HAND_L")
    move(where(is_dot("c_index_02.L")))


@step_fn
def finger_click(ctx):
    click()


@step_fn
def fold(ctx):
    check(f"a finger is picked ({sorted(selected())})", selected() == {"c_index_02.L"})
    shot("picker_hand.png")
    v = view()
    face = next((p for p in v.parts[1:] if p.op == "rigifier.picker_tab" and p.props["tab"] == "FACE"), None)
    check("the rig has a Face tab", face is not None)
    _, _, region = view3d()
    x, y, w, h = face.box
    move((region.x + int(x + w / 2), region.y + int(y + h / 2)))


@step_fn
def face_tab_click(ctx):
    click()


@step_fn
def face_jaw(ctx):
    check("the Face tab opens", bpy.context.window_manager.rigifier_picker.tab == "FACE")
    move(where(is_dot("c_jaw")))


@step_fn
def face_jaw_click(ctx):
    click()


@step_fn
def face_done(ctx):
    check(f"jaw is picked on the Face tab ({sorted(selected())})", selected() == {"c_jaw"})
    shot("picker_face.png")
    move(where(is_op("rigifier.picker_fold")))


@step_fn
def fold_click(ctx):
    click()


@step_fn
def unfold(ctx):
    check("the picker folds", bpy.context.window_manager.rigifier_picker.folded)
    shot("picker_folded.png")
    move(where(is_op("rigifier.picker_fold")))


@step_fn
def unfold_click(ctx):
    click()


@step_fn
def mirror(ctx):
    check("the picker opens again", not bpy.context.window_manager.rigifier_picker.folded)
    bpy.context.window_manager.rigifier_picker.tab = "BODY"
    r = rig()
    addon("controls").set_ik(r, "arm", 0)
    addon("picker").select(r, ["c_upperarm_fk.L", "c_forearm_fk.L"])
    from mathutils import Euler
    for n, e in (("c_upperarm_fk.L", (0.3, 0.5, -0.7)), ("c_forearm_fk.L", (-0.4, 0.2, 0.1))):
        pb = r.pose.bones[n]
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = Euler(e).to_quaternion()
        else:
            pb.rotation_euler = e
    move(where(is_op("rigifier.mirror_pose")))


@step_fn
def mirror_click(ctx):
    click()


@step_fn
def key(ctx):
    from mathutils import Matrix
    r = rig()
    bpy.context.view_layer.update()
    M = Matrix.Diagonal((-1.0, 1.0, 1.0))
    worst, turned = 0.0, 0.0
    for b in ("upperarm", "forearm", "hand"):  # each bone turns by the mirror image of its twin's turn
        d = {s: r.pose.bones[f"{b}.{s}"].matrix.to_3x3() @ r.data.bones[f"{b}.{s}"].matrix_local.to_3x3().inverted()
             for s in "LR"}
        worst = max(worst, (M @ d["L"] @ M).to_quaternion().rotation_difference(d["R"].to_quaternion()).angle)
        turned = max(turned, d["R"].to_quaternion().angle)
    check(f"Mirror turns the right arm as the left one's mirror image (off by {worst * 57.2958:.3f} deg, "
          f"turned {turned * 57.2958:.0f} deg)", worst < 0.5 / 57.2958 and turned > 0.3)
    move(where(is_op("rigifier.key_selected")))


@step_fn
def key_click(ctx):
    click()


@step_fn
def reset(ctx):
    r = rig()
    ad = r.animation_data
    curves = []
    if ad and ad.action:
        for layer in ad.action.layers:
            for st in layer.strips:
                for bag in st.channelbags:
                    curves += [fc.data_path for fc in bag.fcurves]
    check("Key keys the selected controls", any("c_upperarm_fk.L" in c for c in curves)
          and any("c_forearm_fk.L" in c for c in curves))
    move(where(is_op("rigifier.reset_selected")))


@step_fn
def reset_click(ctx):
    click()


@step_fn
def limb(ctx):
    pb = rig().pose.bones["c_upperarm_fk.L"]
    rest = pb.rotation_quaternion if pb.rotation_mode == "QUATERNION" else pb.rotation_euler.to_quaternion()
    check("Reset puts the controls back", abs(rest.angle) < 1e-6)
    addon("picker").select(rig(), ["c_hand_fk.L"])
    move(where(is_op("rigifier.select_limb")))


@step_fn
def limb_click(ctx):
    click()


@step_fn
def done(ctx):
    got = selected()
    check("Select Limb selects the arm's FK chain", {"c_clavicle.L", "c_upperarm_fk.L", "c_forearm_fk.L",
                                                     "c_hand_fk.L"} <= got and "c_hand_ik.L" not in got)
    addon("controls").set_ik(rig(), "arm", 1)
    move(where(is_dot("c_head")))
    shot("picker_end.png")


@step_fn
def panel(ctx):
    ui = next(r for r in ctx["area"].regions if r.type == "UI")
    with bpy.context.temp_override(window=ctx["window"], area=ctx["area"], region=ui):
        for _ in range(20):
            bpy.ops.view2d.scroll_down(deltax=0, deltay=0, page=True)
    ui.tag_redraw()


@step_fn
def panel_shot(ctx):
    shot("picker_panel.png")


@step_fn
def foot(ctx):  # the foot's IK control selected: its Roll, Bank, Toe Break and Stretch sliders
    addon("picker").select(rig(), ["c_foot_ik.L"])
    rig().data.bones.active = rig().data.bones["c_foot_ik.L"]
    for r in ctx["area"].regions:
        r.tag_redraw()


@step_fn
def foot_shot(ctx):
    check("the foot control shows a Stretch slider", "stretch" in rig().pose.bones["c_foot_ik.L"])
    shot("picker_foot_panel.png")


@step_fn
def adjust(ctx):  # Adjust Joints: Apply Joints and the Knees / Elbows Bend Back toggles
    with bpy.context.temp_override(**ctx):
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.rigifier.edit_joints("EXEC_DEFAULT", True)
        rig().data.use_mirror_x = True
    for r in ctx["area"].regions:
        r.tag_redraw()


@step_fn
def hip_pin(ctx):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    bones = rig().data.edit_bones
    state["heads"] = {b.name: b.head.copy() for b in bones}
    region = ctx["region"]
    p = location_3d_to_region_2d(region, ctx["area"].spaces.active.region_3d,
                                 rig().matrix_world @ bones["thigh.L"].head)
    move((region.x + round(p.x), region.y + round(p.y)))


@step_fn
def press_pin(ctx):
    shot("picker_hip.png")
    x, y = state["pos"]
    ctx["window"].event_simulate(type="LEFTMOUSE", value="PRESS", x=x, y=y)


@step_fn
def drag_pin(ctx):
    x, y = state["pos"]
    move((x, y + 14))


@step_fn
def release_pin(ctx):
    x, y = state["pos"]
    ctx["window"].event_simulate(type="LEFTMOUSE", value="RELEASE", x=x, y=y)


@step_fn
def undo_pin(ctx):
    delta = {b.name: b.head - state["heads"][b.name] for b in rig().data.edit_bones}
    check("dragging the hip pin moves both hips and no other joints",
          {n for n, v in delta.items() if v.length > 1e-5} == {"thigh.L", "thigh.R"}
          and delta["thigh.L"].z > 0 and abs(delta["thigh.L"].z - delta["thigh.R"].z) < 1e-5)
    with bpy.context.temp_override(**ctx):
        bpy.ops.ed.undo()
    check("undo restores the hips in Edit Mode", rig().mode == "EDIT"
          and all((b.head - state["heads"][b.name]).length < 1e-5 for b in rig().data.edit_bones))


@step_fn
def adjust_shot(ctx):
    check("Adjust Joints offers the bend toggles", "rf_knees_back" in rig() and "rf_elbows_back" in rig())
    shot("picker_adjust_joints.png")
    tip = rig().id_properties_ui("rf_knees_back").as_dict().get("description", "")
    check("the bend toggle's tooltip says it takes effect on Apply Joints", "Apply Joints" in tip)
    foot = rig().pose.bones["c_foot_ik.L"]
    tip = foot.id_properties_ui("stretch").as_dict().get("description", "")
    check("the Stretch slider's tooltip says what 1 and 0 do", "1:" in tip and "0:" in tip)
    rig()["rf_knees_back"] = not rig()["rf_knees_back"]  # ticked but not yet applied
    for r in ctx["area"].regions:
        r.tag_redraw()


@step_fn
def pending_shot(ctx):
    shot("picker_adjust_pending.png")
    rig()["rf_knees_back"] = not rig()["rf_knees_back"]
    with bpy.context.temp_override(**ctx):
        # Multi-operator Undo/Redo verification: IK/FK switch, Mirror Pose, and Reset Selected
        bpy.ops.object.mode_set(mode="POSE")
        # 1. Undo/redo IK -> FK switch
        was_ik = bool(addon("snap").is_ik(rig(), "arm", "L"))
        bpy.ops.ed.undo_push(message="before ik_fk")
        bpy.ops.rigifier.ik_fk("EXEC_DEFAULT", True, limb="arm", value=0 if was_ik else 1, side="L")
        ik_switched = (addon("snap").is_ik(rig(), "arm", "L") != was_ik)
        bpy.ops.ed.undo()
        ik_undone = (addon("snap").is_ik(rig(), "arm", "L") == was_ik)
        bpy.ops.ed.redo()
        ik_redone = (addon("snap").is_ik(rig(), "arm", "L") != was_ik)
        bpy.ops.ed.undo()  # restore original IK mode

        # 2. Undo/redo Mirror Pose
        addon("picker").select(rig(), ["c_hand_ik.L"])
        rig().pose.bones["c_hand_ik.L"].location = (0.05, -0.08, 0.12)
        rig().pose.bones["c_hand_ik.R"].location = (0.0, 0.0, 0.0)
        bpy.ops.ed.undo_push(message="before mirror")
        bpy.ops.rigifier.mirror_pose("EXEC_DEFAULT", True)
        mir_ok = rig().pose.bones["c_hand_ik.R"].location.length > 0.05
        bpy.ops.ed.undo()
        mir_undone = rig().pose.bones["c_hand_ik.R"].location.length < 1e-4
        bpy.ops.ed.redo()
        mir_redone = rig().pose.bones["c_hand_ik.R"].location.length > 0.05

        # 3. Undo/redo Reset Selected
        addon("picker").select(rig(), ["c_jaw"])
        pb = rig().pose.bones["c_jaw"]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.35, 0.0, 0.0)
        bpy.ops.ed.undo_push(message="pose jaw")
        bpy.ops.rigifier.reset_selected("EXEC_DEFAULT", True)
        reset_ok = abs(rig().pose.bones["c_jaw"].rotation_euler[0]) < 1e-4
        bpy.ops.ed.undo()
        undo_ok = abs(rig().pose.bones["c_jaw"].rotation_euler[0] - 0.35) < 1e-3
        bpy.ops.ed.redo()
        redo_ok = abs(rig().pose.bones["c_jaw"].rotation_euler[0]) < 1e-4

        all_ur = (ik_switched and ik_undone and ik_redone
                  and mir_ok and mir_undone and mir_redone
                  and reset_ok and undo_ok and redo_ok)
        check(f"multi-op undo/redo works cleanly (ik={ik_switched}/{ik_undone}/{ik_redone}, "
              f"mirror={mir_ok}/{mir_undone}/{mir_redone}, reset={reset_ok}/{undo_ok}/{redo_ok})", all_ur)
        bpy.ops.object.mode_set(mode="OBJECT")


def tick():
    s = state["step"]
    state["step"] += 1
    if time.time() - state["t0"] > 150:
        log("FAILED: timed out at step", s)
        bpy.ops.wm.quit_blender()
        return None
    if s == -1:
        bpy.ops.wm.open_mainfile(filepath=BLEND, load_ui=False)
        return 1.0
    if s >= len(STEPS):
        rep = {
            "ok": bool(state["ok"]),
            "blend": BLEND,
            "zip": ZIP,
            "passed": sum(1 for c in state["checks"] if c["ok"]),
            "total": len(state["checks"]),
            "checks": state["checks"],
        }
        with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        log("ALL OK" if state["ok"] else "SOME CHECKS FAILED")
        bpy.ops.wm.quit_blender()
        return None
    win, area, region = view3d()
    try:
        STEPS[s]({"window": win, "area": area, "region": region})
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        log("FAILED at", STEPS[s].__name__, e)
        bpy.ops.wm.quit_blender()
        return None
    return 0.6 if s > 1 else 1.5


bpy.app.timers.register(tick, first_interval=2.0, persistent=True)
