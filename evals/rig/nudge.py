"""Does the skin hold when the joints move a little? (Not a case yet: a measuring harness.)

For each character, its one-click rig (the suite's cached rigged.blend) is reopened for every trial,
deform bone heads are moved as a user dragging a joint in Adjust Joints would (the parent's tail
that meets the head goes along), the real Apply Joints operator rebuilds controls and skin, the
bones are checked against the request (an ignored edit fails loudly), and the suite's poses are
measured again (measure.deform). No detection, controls check or export on nudged rigs.

Trials (rig-local; a size is a share of height, capped at a fifth of the shorter bone at the joint):
  zero                    Apply Joints with no move: must reproduce the one-click rig
  JOINT/DIR/SIZE          one joint on the left side: hip (toward the knee, away, front, back),
                          knee (toward the ankle, away), shoulder (toward the elbow, away, up,
                          down), elbow (toward the wrist, away); sizes 0.5, 2 and 4 %
  all/toward/SIZE         the four joints together, both sides, toward the next joint
  artist                  hips, knees, shoulders and elbows moved onto the answer's joints
  repin                   hips and knees at set heights (--repin 0.50,0.27, share of height above the
                          floor) on the leg's own line, pelvis and spine stretched to match below the
                          neck, as a user re-pinning a hip that sits too low would leave them
  moves                   joints given by --moves FILE ({character: {"hip.L": [x, y, z], ...}},
                          world space), e.g. another version's detection
Arm trials are skipped on bodies whose arms are stubs (rf_no_arms): a move over 1% of height turns
them into skinned arms.

    python evals/rig/nudge.py NAME... [--trials zero,single,all,artist,moves] [--sizes 0.5,2,4]
                              [--moves FILE] [--repin HIP,KNEE] [--controls some|all] [--jobs N]
                              [--tag TAG] [--save TRIAL]
    --controls some: also the animator check (controls case) on every trial but zero; all: on zero too
    -> .cache/<code hash>/<NAME>-<stamp>/nudge[-TAG]/nudge.json, and a judged report.json beside it
    python evals/rig/nudge.py --report TAG[,TAG] NAME... [--json FILE]   judge again (runs merged; "-" for
                              no tag) and print the tables
    python evals/rig/nudge.py --joints CACHE_DIR OUT.json   joints of every rig cached there, for --moves

Judging: every case of the character but rigs, joints, controls and export. A flip is a check the
one-click rig passes and a nudged rig fails. Pose checks use the case's own lines; crumple and
interpenetration use today's growth rule against the same run's one-click rig (not reference.json),
so every crumple and interpenetration check is eligible.
"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
JOINTS = {"hip": ("thigh", "shin"), "knee": ("shin", "foot"), "shoulder": ("upperarm", "forearm"),
          "elbow": ("forearm", "hand")}  # joint: (the bone whose head it is, the next bone)
DIRS = {"hip": ("toward", "away", "front", "back"), "knee": ("toward", "away"),
        "shoulder": ("toward", "away", "up", "down"), "elbow": ("toward", "away")}
ARMS = ("shoulder", "elbow")
SIZES = (0.5, 2.0, 4.0)
SKIP = ("rigs", "joints", "export", "artist_weights", "repin")  # controls: only trials run with --controls
REPIN = {"hip": 0.50, "knee": 0.27}  # where a user re-pins a hip and knee (share of height above the floor)
DENSE = 5000  # vertices: a character with more is a dense mesh


# ---------------------------------------------------------------- inside Blender

def _deform_bones(rig):
    return {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in rig.data.bones if b.use_deform}


def _weights(meshes, names):
    """{mesh: {vertex: {deform bone: weight}}} over the given bone names, weights over 0.001."""
    out = {}
    for m in meshes:
        idx = {g.index: g.name for g in m.vertex_groups if g.name in names}
        out[m.name] = [{idx[g.group]: g.weight for g in v.groups if g.group in idx and g.weight > 0.001}
                       for v in m.data.vertices]
    return out


def _weight_diff(a, b):
    worst, moved, n = 0.0, 0, 0
    for mesh, verts in a.items():
        for va, vb in zip(verts, b.get(mesh, [])):
            d = max((abs(va.get(k, 0.0) - vb.get(k, 0.0)) for k in set(va) | set(vb)), default=0.0)
            worst = max(worst, d)
            moved += d > 0.01
            n += 1
    return {"max": round(worst, 5), "over_0.01": moved, "vertices": n}


def _trials(rig, res, a):
    """[(trial id, {bone name: new head, rig-local})] for this rig."""
    from mathutils import Vector
    H = float(res["height"])
    eb = {b.name: b for b in rig.data.bones}
    stub = bool(rig.get("rf_no_arms"))
    want = a.get("trials", ["zero", "single", "all", "artist", "moves"])
    inv = rig.matrix_world.inverted()
    out = []
    if "zero" in want:
        out.append(("zero", {}))

    def move(joint, side, d, size):
        bone, nxt = (f"{r}.{side}" for r in JOINTS[joint])
        if bone not in eb or nxt not in eb:
            return None
        b = eb[bone]
        beside = [b.length] + [eb[n].length for n in eb
                               if eb[n].use_deform and (eb[n].tail_local - b.head_local).length < 1e-5 * H]
        step = min(size / 100 * H, 0.2 * min(beside))
        along = (b.tail_local - b.head_local).normalized()
        v = {"toward": along, "away": -along, "front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)),
             "up": Vector((0, 0, 1)), "down": Vector((0, 0, -1))}[d]
        return bone, b.head_local + v * step

    joints = [j for j in JOINTS if not (stub and j in ARMS)]
    for size in a.get("sizes", SIZES):
        if "single" in want:
            for j in joints:
                for d in DIRS[j]:
                    m = move(j, "L", d, size)
                    if m:
                        out.append((f"{j}/{d}/{size:g}", dict([m])))
        if "all" in want:
            ms = [move(j, s, "toward", size) for j in joints for s in "LR"]
            out.append((f"all/toward/{size:g}", dict(m for m in ms if m)))

    def onto(targets, name):
        moves = {}
        for k, p in targets.items():
            joint, _, side = k.partition(".")
            if joint in JOINTS and not (stub and joint in ARMS) and f"{JOINTS[joint][0]}.{side}" in eb:
                moves[f"{JOINTS[joint][0]}.{side}"] = inv @ Vector(p)
        if moves:
            out.append((name, moves))

    if "repin" in want:  # hips and knees re-pinned at set heights, the trunk re-spaced to match
        from mathutils import Vector
        floor = float(rig.get("rf_floor", 0.0))
        fr = a.get("repin") or REPIN
        moves = {}

        def on_line(p, q, z):  # the point of the line p-q at height z (x and y kept on the leg's line)
            return p + (q - p) * ((z - p.z) / (q.z - p.z)) if abs(q.z - p.z) > 1e-6 else Vector((p.x, p.y, z))

        loc = {n: (eb[n].head_local, eb[n].tail_local) for n in eb}
        for s in "LR":
            th, sh = f"thigh.{s}", f"shin.{s}"
            if th in eb and sh in eb:
                moves[th] = on_line(loc[th][0], loc[th][1], floor + fr["hip"] * H)
                moves[sh] = on_line(loc[sh][0], loc[sh][1], floor + fr["knee"] * H)
        if moves and "pelvis" in eb and "neck" in eb:
            dz = sum(moves[f"thigh.{s}"].z - loc[f"thigh.{s}"][0].z for s in "LR" if f"thigh.{s}" in moves) / 2
            top = loc["neck"][0].z
            low = loc["pelvis"][0].z
            for n in ("pelvis", "spine_01", "spine_02", "spine_03"):  # neck stays; the trunk between stretches
                if n in eb:
                    h = loc[n][0]
                    k = (top - h.z) / (top - low) if top > low else 0.0
                    moves[n] = Vector((h.x, h.y, h.z + dz * k))
        if moves:
            out.append(("repin", moves))
    if "artist" in want and res.get("answer"):
        onto(res["answer"], "artist")
    if "moves" in want and a.get("moves"):
        onto(a["moves"], "moves")
    return out


def _apply(rig, moves, H):
    """Move the heads (and the parents' tails that meet them) in Adjust Joints, then Apply Joints."""
    import bpy
    from rigifier import skeleton
    ctx = bpy.context
    for o in ctx.view_layer.objects:
        o.select_set(False)
    ctx.view_layer.objects.active = rig
    rig.select_set(True)
    if "FINISHED" not in bpy.ops.rigifier.edit_joints():
        raise RuntimeError("Adjust Joints did not start")
    rig.data.use_mirror_x = False  # each side is moved here, as asked
    eb = rig.data.edit_bones
    for name, head in moves.items():
        b = eb[name]
        old = b.head.copy()
        b.head = head
        if b.parent is not None and (b.parent.tail - old).length < 1e-5 * H:
            b.parent.tail = head
    if "FINISHED" not in bpy.ops.rigifier.apply_joints():
        raise RuntimeError("Apply Joints failed (its report is in the log)")
    return {f"{h}.{s}" for h in skeleton.HELPERS for s in "LR"}


def _check(rig, before, moves, H, helpers):
    """Every deform bone where the request puts it: moved heads (and the parents' tails that met
    them) at their targets, every other head and tail where it was. Raises on any miss."""
    want = {n: [h.copy(), t.copy()] for n, (h, t) in before.items()}
    for name, head in moves.items():
        old = before[name][0]
        want[name][0] = head
        for n, (h, t) in before.items():
            if (t - old).length < 1e-5 * H and rig.data.bones.get(name) and rig.data.bones[name].parent \
                    and rig.data.bones[name].parent.name == n:
                want[n][1] = head
    bones = _deform_bones(rig)
    bad = []
    for n, (h, t) in want.items():
        if n in helpers:
            continue
        if n not in bones:
            bad.append(f"{n} is gone")
            continue
        for what, w, got in (("head", h, bones[n][0]), ("tail", t, bones[n][1])):
            if (w - got).length > 1e-4 * H:
                bad.append(f"{n} {what} off by {(w - got).length / H:.4%} of height")
    if bad:
        raise RuntimeError("Apply Joints did not keep the requested joints: " + "; ".join(bad[:8]))
    return max(((before[n][0] - bones[n][0]).length for n in moves), default=0.0) / H


def joints_of(a):
    """Inside Blender: each cached rig's hips, knees, shoulders and elbows (world space), as --moves."""
    import bpy
    out = {}
    for name, folder in a["folders"].items():
        bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, "rigged.blend"), load_ui=False)
        rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "rf_height" in o)
        out[name] = {f"{j}.{s}": list(rig.matrix_world @ rig.data.bones[f"{b}.{s}"].head_local)
                     for j, (b, _) in JOINTS.items() for s in "LR" if f"{b}.{s}" in rig.data.bones}
    json.dump(out, open(a["joints_out"], "w"), indent=1)


def inner(a):
    import bpy
    if "joints_out" in a:
        joints_of(a)
        return
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "tools"))
    sys.path.insert(0, HERE)
    import measure
    import rigifier
    from rigifier import pipeline
    rigifier.register()
    src = os.path.join(a["folder"], "rigged.blend")
    res = json.load(open(os.path.join(a["folder"], "result.json"), encoding="utf-8"))
    H = float(res["height"])
    poses = a.get("poses") or list(measure.POSES)

    def load():
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
        rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
        return rig, pipeline.skinned_meshes(rig)

    rig, meshes = load()
    trials = _trials(rig, res, a)
    # The unnudged rig's watched points for skin lag: every trial is held to the same skin (chosen
    # afresh along a bone the move shortened, the window took in shorts made to ride the pelvis).
    measure.deform(rig, meshes, H, [])
    watched = dict(measure.LAST_RIDERS)
    if a.get("save"):
        trials = [t for t in trials if t[0] == a["save"]]
    out = {"height": H, "no_arms": bool(rig.get("rf_no_arms")), "trials": {}}
    path = os.path.join(a["out"], "nudge.json")
    for tid, moves in trials:
        rig, meshes = load()
        before = _deform_bones(rig)
        mods = {o.name: {md.name for md in o.modifiers} for o in meshes}
        w0 = _weights(meshes, set(before)) if tid == "zero" else None
        t = {"moves": {n: [round(c, 5) for c in p] for n, p in moves.items()}}
        try:
            t0 = time.time()
            helpers = _apply(rig, moves, H)
            t["apply_s"] = round(time.time() - t0, 1)
            t["moved"] = round(_check(rig, before, moves, H, helpers), 4)
            meshes = pipeline.skinned_meshes(rig)
            for o in meshes:  # as measure.py: linear skinning, nothing added on top
                for md in o.modifiers:
                    if md.type == "ARMATURE":
                        md.use_deform_preserve_volume = False
                    elif md.name not in mods.get(o.name, ()):
                        md.show_viewport = False
            t0 = time.time()
            t["stretch"] = measure.deform(rig, meshes, H, poses, riders=dict(watched))
            t["measure_s"] = round(time.time() - t0, 1)
            t["weights"] = measure.deform_weights(rig, meshes)
            if a.get("controls") and tid != "zero" or a.get("controls") == "all":
                import bl  # the suite's animator check: rest drift, IK/FK snap, space switch, foot roll
                t["drift"] = bl.rest_drift(rig)
                t["animator"] = bl.animator_check(rig)
            if w0 is not None:
                t["weight_diff"] = _weight_diff(w0, _weights(meshes, set(before)))
            if a.get("save"):
                folder = os.path.join(a["out"], "saved", tid.replace("/", "_"))
                os.makedirs(folder, exist_ok=True)
                bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "rigged.blend"))
                json.dump({**res, "stretch": t["stretch"]}, open(os.path.join(folder, "result.json"), "w"),
                          default=float)
        except Exception as e:  # noqa: BLE001
            import traceback
            t["error"] = f"{type(e).__name__}: {e}"
            t["trace"] = traceback.format_exc()[-1500:]
            print("NUDGE ERROR", tid, t["error"], flush=True)
        out["trials"][tid] = json.loads(json.dumps(t, default=float))
        print("NUDGE", tid, t.get("error") or f"apply {t.get('apply_s')} s, measure {t.get('measure_s')} s", flush=True)
        if not a.get("save"):
            json.dump(out, open(path, "w"), indent=1)


# ---------------------------------------------------------------- judging (plain Python)

def causes(case, s):
    """Which of a pose case's lines a measurement breaks (the same lines run.judge applies)."""
    if "error" in s:
        return ["error"]
    c = []
    if s["missing_controls"] or s["not_reached"]:
        c.append("not reached")
    if s["lag"] > case["max_lag"]:
        c.append("lag")
    if s["big_tears"] > case["max_big_tears"] or s["tears"] > case["max_tears"] \
            or s["stretched_permille"] > case["max_stretched"] or s["smeared_permille"] > case["max_smeared"]:
        c.append("tear")
    if s["big_gaps"] > case["max_big_gaps"] or s["gaps"] > case["max_gaps"]:
        c.append("gap")
    if s["rigid_bent"] > case["max_rigid_bent"]:
        c.append("rigid bent")
    if s["collapsed_permille"] > case["max_collapsed"]:
        c.append("collapse")
    return c


POSE_NUMBERS = ("lag", "tears", "big_tears", "gaps", "big_gaps", "stretched_permille", "smeared_permille",
                "collapsed_permille", "rigid_bent", "worst", "folds_permille", "creases_permille")


def numbers(case, m):
    if case["check"] == "pose":
        s = m["stretch"].get(case["pose"], {})
        return {k: s.get(k) for k in POSE_NUMBERS} if "error" not in s else {"error": s["error"]}
    if case["check"] == "weights":
        return m["weights"]
    if case["check"] == "controls":
        a = m["animator"]
        return {"drift_mm": round(max((v[0] for v in m["drift"].values()), default=0) * 1000, 4),
                "snap_mm": max(a["snap"].values(), default=0), "space_jump_mm": a["space_jump"],
                "snap_switched": a.get("snap_switched"), "space_switched": a.get("space_switched"),
                "roll_slide_mm": max(abs(c) for k, p in (("ball", "ball"), ("toe_tip", "tip")) for c in a["roll"][k][p]),
                "simple_drivers": a["simple_drivers"]}
    key =(lambda s: [s["folds_permille"], s["collapsed_permille"], s.get("creases_permille", 0.0)]) \
        if case["check"] == "crumple" else (lambda s: [s["interpenetration"]["permille"], s["interpenetration"]["depth"]])
    return {p: key(m["stretch"][p]) for p in case["ref"] if p in m["stretch"] and "error" not in m["stretch"][p]}


def relative(case, base):
    """A crumple or interpenetration case judged against the one-click rig of the same run."""
    c = dict(case)
    c["ref"] = numbers(case, base)
    return c


def judge(cases, base, nudged):
    import run
    rows = []
    for case in cases:
        if case["check"] in SKIP:
            continue
        c = relative(case, base) if case["check"] in ("crumple", "interpenetration") else case
        was = run.judge(c, base)[0] if case["check"] != "controls" or "animator" in base else None
        for tid, t in nudged["trials"].items():
            if "error" in t:
                rows.append({"case": case["id"], "trial": tid, "error": t["error"]})
                continue
            if case["check"] == "controls" and ("animator" not in t or "animator" not in base):
                continue
            m = {**base, "stretch": t["stretch"], "weights": t["weights"],
                 **{k: t[k] for k in ("drift", "animator") if k in t}}
            ok, detail = run.judge(c, m)
            row = {"case": case["id"], "check": case["check"], "trial": tid, "was": was, "now": ok}
            if case["check"] == "controls":
                row["detail"] = detail
            if was and not ok:
                row["detail"] = detail
                row["before"], row["after"] = numbers(c, base), numbers(c, m)
                if case["check"] == "pose":
                    row["cause"] = causes(case, m["stretch"][case["pose"]])
                elif case["check"] == "weights":
                    row["cause"] = ["weights"]
                else:
                    row["cause"] = [case["check"]]
            rows.append(row)
    return rows


# ---------------------------------------------------------------- driving it

def _cases(name):
    return [json.loads(line) for line in open(os.path.join(HERE, "cases.jsonl"), encoding="utf-8")
            if line.strip() and json.loads(line)["character"] == name]


def _folder(name, tag):
    import run
    cases = _cases(name)
    if not cases:
        sys.exit(f"{name} is not in the visible suite")
    run.measured(cases[0])  # measures it first if this code has not
    f = run.folder(cases[0])
    return f, os.path.join(f, "nudge" + (f"-{tag}" if tag else ""))


def one(name, a):
    folder, out = _folder(name, a.get("tag"))
    os.makedirs(out, exist_ok=True)
    cases = _cases(name)
    moves = json.load(open(a["moves"]))[name] if a.get("moves") and name in json.load(open(a["moves"])) else None
    args = {"folder": folder, "out": out, "poses": cases[0].get("poses"), "trials": a["trials"],
            "sizes": a["sizes"], **({"moves": moves} if moves else {}), **({"save": a["save"]} if a.get("save") else {}),
            **{k: a[k] for k in ("controls", "repin") if a.get(k)}}
    import run
    t0 = time.time()
    p = subprocess.run([run.BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python", __file__, "--",
                        json.dumps(args)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(os.path.join(out, "blender.log" if not a.get("save") else "save.log"), "w", encoding="utf-8").write(p.stdout + p.stderr)
    if a.get("save"):
        return name, None
    if not os.path.exists(os.path.join(out, "nudge.json")):
        return name, {"error": f"nudge wrote nothing (exit {p.returncode})"}
    rep = report_one(name, a.get("tag"))
    rep["seconds"] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    return name, rep


def report_one(name, tag):
    folder, out = _folder(name, tag)
    base = json.load(open(os.path.join(folder, "result.json"), encoding="utf-8"))
    nudged = json.load(open(os.path.join(out, "nudge.json"), encoding="utf-8"))
    rows = judge(_cases(name), base, nudged)
    full = None
    try:  # the one-click measurement's own wall time: its folder made, its result written
        full = round(os.path.getmtime(os.path.join(folder, "result.json")) - os.path.getctime(folder), 1)
    except OSError:
        pass
    vertices = base.get("weights", {}).get("vertices", 0)
    return {"character": name, "dense": vertices > DENSE, "vertices": vertices, "full_measure_s": full,
            "no_arms": nudged.get("no_arms"), "rows": rows,
            "trials": {k: {x: t.get(x) for x in ("moved", "apply_s", "measure_s", "error", "weight_diff")}
                       for k, t in nudged["trials"].items()}}


def summary(reps):
    """Flips per trial kind, joint, direction and size, and the zero-nudge parity."""
    lines = []
    flips = [(r["character"], r["dense"], row) for r in reps for row in r.get("rows", ()) if row.get("was") and row.get("now") is False]
    errors = [(r["character"], row["trial"], row["error"]) for r in reps for row in r.get("rows", ()) if "error" in row]
    for r in reps:
        z = r.get("trials", {}).get("zero")
        if z is not None:
            zf = [row["case"] for row in r["rows"] if row["trial"] == "zero" and row.get("was") and row.get("now") is False]
            zw = [row["case"] for row in r["rows"] if row["trial"] == "zero" and row.get("was") is False and row.get("now")]
            lines.append(f"zero {r['character']:28s} weights {z.get('weight_diff')} lost {zf} won {zw}")
    elig = {}
    for r in reps:
        for row in r.get("rows", ()):
            if "error" in row or row["trial"] == "zero":
                continue
            k = row["trial"].split("/")[0]
            e = elig.setdefault(k, [0, 0])
            e[0] += bool(row["was"])
            e[1] += bool(row["was"] and not row["now"])
    lines.append("flips / eligible checks by trial kind: " + ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(elig.items())))
    by = {}
    for ch, dense, row in flips:
        if row["trial"] == "zero":
            continue
        for c in row.get("cause", ["?"]):
            key = (row["trial"], c, "dense" if dense else "coarse")
            by.setdefault(key, []).append(f"{ch}/{row['case'].split('/')[1]}")
    for (trial, cause, dense), who in sorted(by.items()):
        lines.append(f"  {trial:22s} {cause:16s} {dense:6s} {len(who):3d}  {', '.join(who)}")
    for ch, tid, err in sorted(set(errors)):
        lines.append(f"ERROR {ch} {tid}: {err}")
    return "\n".join(lines)


def main():
    argv = sys.argv[1:]
    if "--" in sys.argv:  # inside Blender
        inner(json.loads(sys.argv[sys.argv.index("--") + 1]))
        return

    def opt(k, default=None):
        return argv[argv.index(k) + 1] if k in argv else default

    flags = {"--trials", "--sizes", "--moves", "--jobs", "--tag", "--save", "--report", "--joints", "--json", "--controls", "--repin"}
    names = [x for i, x in enumerate(argv) if not x.startswith("--") and (i == 0 or argv[i - 1] not in flags)]
    if "--joints" in argv:  # --joints CACHE_DIR OUT.json: another version's joints, for --moves
        import run
        cache, dst = opt("--joints"), names[-1]
        folders = {f.rsplit("-", 1)[0]: os.path.join(cache, f) for f in sorted(os.listdir(cache))
                   if os.path.exists(os.path.join(cache, f, "rigged.blend"))}
        args = {"folders": folders, "joints_out": os.path.abspath(dst)}
        subprocess.run([run.BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python", __file__, "--",
                        json.dumps(args)], capture_output=True)
        print(len(json.load(open(dst))), "characters' joints in", dst)
        return
    if "--report" in argv:  # TAG[,TAG...] ("-": no tag): one character's runs merged
        reps = []
        for n in names:
            parts = [report_one(n, None if t == "-" else t) for t in opt("--report").split(",")
                     if os.path.exists(os.path.join(_folder(n, None if t == "-" else t)[1], "nudge.json"))]
            if parts:
                reps.append({**parts[0], "rows": [r for p in parts for r in p["rows"]],
                             "trials": {k: v for p in parts for k, v in p["trials"].items()}})
        if opt("--json"):
            json.dump(reps, open(opt("--json"), "w"), indent=1)
        print(summary(reps))
        return
    a = {"trials": opt("--trials", "zero,single,all,artist,moves").split(","),
         "sizes": [float(s) for s in opt("--sizes", ",".join(f"{s:g}" for s in SIZES)).split(",")],
         "moves": opt("--moves"), "tag": opt("--tag"), "save": opt("--save"), "controls": opt("--controls"),
         **({"repin": dict(zip(("hip", "knee"), map(float, opt("--repin").split(","))))} if opt("--repin") else {})}
    from concurrent.futures import ThreadPoolExecutor
    reps = []
    with ThreadPoolExecutor(int(opt("--jobs", "3"))) as pool:
        for name, rep in pool.map(lambda n: one(n, a), names):
            if rep is None:
                print(name, "saved", flush=True)
                continue
            if "error" in rep:
                print(name, rep["error"], flush=True)
                continue
            reps.append(rep)
            n = sum(1 for r in rep["rows"] if r.get("was") and r.get("now") is False and r["trial"] != "zero")
            print(f"{name}: {len(rep['trials'])} trials, {n} flips, {rep['seconds']} s", flush=True)
    if reps:
        print(summary(reps))


if __name__ == "__main__":
    main()
