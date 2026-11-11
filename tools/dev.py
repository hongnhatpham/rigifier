"""Agent and developer CLI for Rigifier. Runs Blender headless.

    python tools/dev.py fixtures            build test characters from the downloaded bundles
    python tools/dev.py variants [NAME ...] T-pose, tiny and backwards copies of rigged fixtures
    python tools/dev.py posed [NAME ...]    arms-down and A-pose copies of artist-rigged suite characters,
                                            posed by their own rigs, into RIGIFIER_TESTDATA/posed/
    python tools/dev.py rig [NAME ...] [--method voxel]  rig fixtures (voxel results go to out/NAME_voxel) -> out/NAME/{rigged.blend, joints.png, poses.png, report.json}
    python tools/dev.py joints [NAME ...]    joint error against the true joints stored in variant fixtures
    python tools/dev.py yardstick [NAME ...] score heat and voxel weights against artist-weighted characters
    python tools/dev.py workflow [NAME]     floor, re-rig, moved rig, user bones, locked weights, two characters
    python tools/dev.py parts               add a tail to a human and ears to the goblin by 3D cursor; render
    python tools/dev.py export [NAME ...]   export rigged fixtures for every engine and re-import them
    python tools/dev.py orient [NAME ...] [--jobs N] [--shots]  suite characters turned, laid down and
                                            edited: Rig Character must stand each up facing -Y (no
                                            skinning). What detect saw per copy: out/orient/NAME.json;
                                            --shots: pictures of the edited bodies there too
    python tools/dev.py ui [NAME]           real Blender UI with a throwaway profile: install, rig, screenshot
    python tools/dev.py picker [NAME]       real UI: click the floating picker with simulated mouse events
    python tools/dev.py repeat NAME [--processes]  rig a suite character (or fixture) twice, in one
                                            session or two Blender processes, and report the first
                                            skinning step whose output differs (out/repeat/NAME/)
    python tools/dev.py shoulder NAME ... [--tag T] [--rerig]  pose the arms through raises, reaches, IK
                                            pulls and rolls; render the left shoulder front/back/above
                                            and measure it -> out/shoulder/T/NAME/{shoulder.png, .json}
                                            (NAME: a fixture, a tnc build, or a suite character);
                                            --follows 0,0.2,0.4: tiles of arms_up, reach and side_120 at
                                            each shoulder follow share, with tear counts (follow.json);
                                            --refcmp: the poses of the drawn references (out/refs/NAME/)
                                            at their views, and the shoulder widths; then
                                            tools/refcmp_sheet.py TAG NAME pairs them -> out/refcmp/TAG/
    python tools/dev.py build               package the extension zip into dist/
    python tools/dev.py list                list fixtures

Set BLENDER to pick a Blender; defaults to the 5.2 install.
"""

import argparse
import glob
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("RIGIFIER_TESTDATA", r"D:\dev-space\_downloads\rigifier-testdata")
FIXTURES = os.path.join(DATA, "fixtures")
OUT = os.path.join(REPO, "out")
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
BUNDLE = os.path.join(DATA, "hbm", "human-base-meshes-bundle-v1.4.1", "human_base_meshes_bundle.blend")
GLBS = {
    "goblin": r"D:\dev-space\best-blender-mcp\bench\runs\stage\fixtures\goblin-short-neck\body.glb",
    "generated_tnc": r"D:\dev-space\best-blender-mcp\bench\runs\stage\neck-option\tnc\model.glb",
}


def blender(cmd, args, quiet=False):
    line = [BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python",
            os.path.join(REPO, "tools", "bl.py"), "--", cmd, json.dumps(args)]
    p = subprocess.run(line, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("[bl]") or "Error" in ln or "Traceback" in ln
           or ln.startswith("  File") or ln.startswith("    ")]
    if not quiet or p.returncode:
        print("\n".join(out))
    if p.returncode:
        print(p.stderr[-3000:])
        print("\n".join(p.stdout.splitlines()[-40:]))
    return p.returncode


# The orientation test's edited bodies (each also turned or laid down): one arm raised, a shield or a
# staff held at one side, a Build modifier on the body, a floor-length gown; and a chibi.
ORIENT_VARIANTS = {n: ["arm_up", "shield", "staff", "build", "gown"]
                   for n in ("male_realistic", "male_stylized", "q_lis", "kenney_female_a")}
ORIENT_VARIANTS["male_stylized_legs_together"] = ["big_head"]
# How a character lies in its file when it has no answer joints to say (the rest stand as built,
# facing -Y): brain_stem lies face down, head toward -Y (its feet say so once stood up).
ORIENT_FRAME = {"brain_stem": {"left": "+X", "up": "-Y"}}


def orient(given, jobs, shots=False):
    """Every visible suite character (or those named) as copies turned 0/90/180/270 degrees and laid
    down 8 ways, plus the edited bodies; pipeline.orient must stand each up head first, facing -Y,
    its left on +X. One Blender per character, `jobs` at a time. Returns the exit code."""
    from concurrent.futures import ThreadPoolExecutor
    rows = [json.loads(ln) for ln in open(os.path.join(REPO, "evals", "rig", "cases.jsonl"), encoding="utf-8")
            if ln.strip()]
    chars = {c["character"]: c for c in rows if c["check"] == "rigs"}
    if set(given) - set(chars):
        sys.exit(f"not in the suite: {sorted(set(given) - set(chars))}")

    def one(n):
        c = chars[n]
        args = {"name": n, "source": os.path.join(DATA, c["source"]), "artist": c.get("artist", False),
                "variants": ORIENT_VARIANTS.get(n, []), "frame": ORIENT_FRAME.get(n),
                **{k: c[k] for k in ("props", "upright_x") if k in c},
                "out": os.path.join(OUT, "orient"), **({"shots": os.path.join(OUT, "orient")} if shots else {})}
        p = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python",
                            os.path.join(REPO, "tools", "bl.py"), "--", "orient", json.dumps(args)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        return n, [ln[len("[bl] orient "):] for ln in p.stdout.splitlines() if ln.startswith("[bl] orient ")], p

    passed = failed = broken = 0
    with ThreadPoolExecutor(jobs) as ex:
        for n, lines, p in ex.map(one, given or list(chars)):
            for ln in lines:
                if ln.startswith(("PASS", "FAIL")):
                    print(ln, flush=True)
                    passed += ln.startswith("PASS")
                    failed += ln.startswith("FAIL")
            if not any(ln.startswith("TOTAL") for ln in lines):
                broken += 1
                print(f"ERROR {n}: the test stopped (exit {p.returncode})\n" + (p.stdout + p.stderr)[-1500:], flush=True)
    print(f"orient: {passed} of {passed + failed} copies pass" + (f", {broken} character(s) stopped" if broken else ""))
    return 1 if failed or broken else 0


# Inside Blender, for `repeat`: prepare a suite character as measure.py does (or open a fixture),
# then rig it RUNS times with skin.TRACE on and save each run's steps; or compare two saved runs.
REPEAT = r'''
import json, os, sys
import bpy
import numpy as np
a = json.loads(sys.argv[sys.argv.index("--") + 1])
for p in (os.path.join(a["repo"], "evals", "rig"), os.path.join(a["repo"], "tools"), a["repo"]):
    sys.path.insert(0, p)


def compare(paths):
    runs = [np.load(p, allow_pickle=False) for p in paths]
    steps = [list(r["steps"]) for r in runs]
    first = None
    for i, (s0, s1) in enumerate(zip(*steps)):
        if s0 != s1:
            print(f"[bl] repeat step {i}: '{s0}' in one run, '{s1}' in the other")
            first = first or s0
            break
        k = 0
        worst, why = 0.0, []
        while f"a{i}_{k}" in runs[0].files:
            x, y = runs[0][f"a{i}_{k}"], runs[1][f"a{i}_{k}"]
            if x.shape != y.shape:
                why.append(f"array {k}: shape {x.shape} vs {y.shape}")
                worst = np.inf
            elif not np.array_equal(x, y):
                d = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max())
                n = int((x != y).sum())
                why.append(f"array {k}: {n} of {x.size} values differ, by up to {d:.3g}")
                worst = max(worst, d)
            k += 1
        print(f"[bl] repeat {i:2d} {s0:32s} " + ("same" if not why else "DIFFERS: " + "; ".join(why)))
        if why and first is None:
            first = s0
    if len(steps[0]) != len(steps[1]):
        print(f"[bl] repeat the runs took {len(steps[0])} and {len(steps[1])} steps")
    print(f"[bl] repeat FIRST DIFFERENCE: {first}" if first else "[bl] repeat RESULT: the runs match exactly")


def prepare():
    """The character as the suite hands it to Rig Character, saved to a neutral file."""
    import measure
    if a.get("artist"):
        measure.load_artist(a["source"], a.get("props"), a.get("upright_x", 0.0))
    else:
        bpy.ops.wm.open_mainfile(filepath=a["source"], load_ui=False)
    bpy.context.scene.pop("rf_answer", None)
    for o in bpy.data.objects:
        ad = o.animation_data
        for fc in list(ad.drivers) if ad else ():
            if fc.data_path in ("hide_viewport", "hide_render") or fc.data_path.endswith((".show_viewport", ".show_render")):
                ad.drivers.remove(fc)
    for coll in (bpy.data.armatures, bpy.data.actions):
        for item in list(coll):
            coll.remove(item)
    for o in bpy.data.objects:
        if o.type == "MESH":
            for md in o.modifiers:
                if md.type in measure.DEFORMERS:
                    md.show_viewport = False
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get() and len(o.data.polygons)]
    for i, o in enumerate(meshes):
        o.name = o.data.name = f"mesh{i:02d}"
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=a["neutral"])


def rig_runs():
    import rigifier
    from rigifier import pipeline, skin
    rigifier.register()
    for r, path in enumerate(a["saves"]):
        bpy.ops.wm.open_mainfile(filepath=a["neutral"], load_ui=False)
        for o in bpy.context.view_layer.objects:
            if o is not None:
                o.select_set(False)
        bpy.context.view_layer.objects.active = None
        skin.TRACE = []
        got = bpy.ops.rigifier.rig()
        rig = next((o for o in bpy.data.objects if pipeline.is_rig(o)), None)
        if "FINISHED" not in got or rig is None:
            raise RuntimeError("Rig Character did not make a rig")
        skin.TRACE.append(("rig bones", [np.array([np.r_[b.head_local, b.tail_local] for b in rig.data.bones])]))
        arrays = {"steps": np.array([s for s, _ in skin.TRACE])}
        for i, (_, xs) in enumerate(skin.TRACE):
            for k, x in enumerate(xs):
                arrays[f"a{i}_{k}"] = x
        np.savez_compressed(path, **arrays)
        skin.TRACE = None
        print(f"[bl] repeat run {r + 1}: {len(arrays['steps'])} steps saved")


if a["mode"] == "compare":
    compare(a["paths"])
else:
    if a.get("prepare"):
        prepare()
    rig_runs()
'''


def repeat(name, processes):
    """Rig one character twice and report the first skinning step whose output differs."""
    rows = [json.loads(ln) for ln in open(os.path.join(REPO, "evals", "rig", "cases.jsonl"), encoding="utf-8") if ln.strip()]
    case = next((c for c in rows if c["character"] == name and c["check"] == "rigs"), None)
    if case:
        src = {"source": os.path.join(DATA, case["source"]), "artist": case.get("artist", False),
               **{k: case[k] for k in ("props", "upright_x") if k in case}}
    else:
        src = {"source": os.path.join(FIXTURES, names([name])[0] + ".blend")}
    out = os.path.join(OUT, "repeat", name)
    os.makedirs(out, exist_ok=True)
    script = os.path.join(out, "repeat_bl.py")
    open(script, "w", encoding="utf-8").write(REPEAT)
    saves = [os.path.join(out, f"run{i}.npz") for i in (1, 2)]
    for f in saves:
        if os.path.exists(f):
            os.remove(f)

    def run(args):
        line = [BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python", script, "--",
                json.dumps({"repo": REPO, "neutral": os.path.join(out, "character.blend"), **args})]
        p = subprocess.run(line, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\n".join(ln for ln in p.stdout.splitlines() if ln.startswith("[bl]") or "Error" in ln))
        if p.returncode:
            print((p.stdout + p.stderr)[-3000:])
            sys.exit(p.returncode)

    if processes:  # two Blender processes, one run each
        run({"mode": "rig", "prepare": True, **src, "saves": saves[:1]})
        run({"mode": "rig", "saves": saves[1:]})
    else:  # one session, the second run right after the first
        run({"mode": "rig", "prepare": True, **src, "saves": saves})
    run({"mode": "compare", "paths": saves})


def names(given):
    have = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(FIXTURES, "*.blend")))
    if not given:
        return have
    missing = [n for n in given if n not in have]
    if missing:
        sys.exit(f"unknown fixture(s): {missing}; have {have}")
    return given


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fixtures", "variants", "rig", "parts", "workflow", "yardstick", "joints", "export", "build", "ui",
                                            "picker", "orient", "repeat", "posed", "list", "shoulder"])
    ap.add_argument("--processes", action="store_true", help="repeat: rig in two Blender processes, not one session")
    ap.add_argument("--jobs", type=int, default=4, help="orient: Blender processes at a time")
    ap.add_argument("--shots", action="store_true", help="orient: pictures of the edited bodies in out/orient/")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--tag", default="now", help="shoulder: output folder under out/shoulder/")
    ap.add_argument("--rerig", action="store_true", help="shoulder: rig again even if a rig is saved")
    ap.add_argument("--follows", default="", help="shoulder: follow shares to compare (e.g. 0,0.2,0.4) -> tiles/")
    ap.add_argument("--refcmp", action="store_true", help="shoulder: render the reference poses -> refcmp/")
    ap.add_argument("--cap-loss", default="", help="shoulder: where the cap sinks in this reference pose -> cap_loss.png")
    ap.add_argument("--kinds", default="", help="variants to make, comma separated (default: all)")
    ap.add_argument("--no-fingers", action="store_true")
    ap.add_argument("--method", default="heat", choices=["heat", "voxel"],
                    help="skin weights: Blender bone heat, or distance through the body")
    a = ap.parse_args()

    if a.command == "list":
        print("\n".join(names([])))
    elif a.command == "orient":
        sys.exit(orient(a.names, a.jobs, shots=a.shots))
    elif a.command == "repeat":
        if len(a.names) != 1:
            sys.exit("repeat takes one character (a suite character or a fixture)")
        repeat(a.names[0], a.processes)
    elif a.command == "fixtures":
        glbs = {k: v for k, v in GLBS.items() if os.path.exists(v)}
        sys.exit(blender("fixtures", {"bundle": BUNDLE, "out": FIXTURES, "glbs": glbs}))
    elif a.command == "variants":
        bad = 0
        for n in names(a.names or ["male_realistic", "male_stylized"]):
            bad |= blender("variants", {"rigged": os.path.join(OUT, n, "rigged.blend"), "name": n, "out": FIXTURES,
                                        **({"kinds": a.kinds.split(",")} if a.kinds else {})})
        sys.exit(bad)
    elif a.command == "posed":
        # Posed copies of artist-rigged suite characters, posed by their own rigs (evals/rig/posed.py).
        sys.path.insert(0, os.path.join(REPO, "evals", "rig"))
        import make_cases
        known = {**make_cases.POSED, **make_cases.POSED_FIXTURES}
        given = a.names or list(known)
        if set(given) - set(known):
            sys.exit(f"not a posed copy: {sorted(set(given) - set(known))}")
        for n in given:  # fixtures are posed by Rigifier's rig of them: rig them first
            if n in make_cases.POSED_FIXTURES:
                base = make_cases.POSED_FIXTURES[n][0]
                os.makedirs(os.path.join(OUT, base), exist_ok=True)
                if blender("rig", {"fixture": os.path.join(FIXTURES, base + ".blend"), "out": os.path.join(OUT, base),
                                   "render": False}, quiet=True):
                    sys.exit(f"rigging {base} failed")
        p = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python",
                            os.path.join(REPO, "evals", "rig", "posed.py"), "--",
                            json.dumps({"names": given, "data": DATA, "out": os.path.join(DATA, "posed"), "fixtures": FIXTURES, "rigged": OUT,
                                        "shots": not a.no_render})],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\n".join(ln for ln in (p.stdout + p.stderr).splitlines()
                        if ln.startswith("[posed]") or "Error" in ln or "Traceback" in ln or ln.startswith("  File")))
        sys.exit(p.returncode)
    elif a.command == "joints":
        # Fixtures that carry the true joints (variants): detection error per joint, share of height.
        sys.exit(blender("joints", {"fixtures": [os.path.join(FIXTURES, n + ".blend") for n in names(a.names)]}))
    elif a.command == "yardstick":
        # Characters with artist weights: Rigifier's weights are scored against them per method.
        files = sorted(glob.glob(os.path.join(DATA, "yardstick", "*.glb")) +
                       glob.glob(os.path.join(DATA, "yardstick", "*.fbx")))
        pick = [f for f in files if not a.names or any(n.lower() in f.lower() for n in a.names)]
        for f in pick[: (8 if not a.names else len(pick))]:
            print("==", os.path.basename(f))
            blender("yardstick", {"fbx": f, "methods": ["heat", "voxel"]})
    elif a.command == "workflow":
        out = os.path.join(OUT, "workflow")
        os.makedirs(out, exist_ok=True)
        n = (a.names or ["male_stylized"])[0]
        sys.exit(blender("workflow", {"fixture": os.path.join(FIXTURES, n + ".blend"), "out": out}))
    elif a.command == "parts":
        out = os.path.join(OUT, "parts")
        os.makedirs(out, exist_ok=True)
        sys.exit(blender("parts", {"human": os.path.join(FIXTURES, "male_stylized.blend"),
                                   "goblin": os.path.join(FIXTURES, "goblin.blend"), "out": out}))
    elif a.command == "rig":
        bad = 0
        for n in names(a.names):
            print(f"== {n}")
            out = os.path.join(OUT, n if a.method == "heat" else f"{n}_{a.method}")
            os.makedirs(out, exist_ok=True)
            bad |= blender("rig", {"fixture": os.path.join(FIXTURES, n + ".blend"), "out": out,
                                   "render": not a.no_render, "fingers": not a.no_fingers, "method": a.method})
        sys.exit(bad)
    elif a.command == "shoulder":
        rows = [json.loads(ln) for ln in open(os.path.join(REPO, "evals", "rig", "cases.jsonl"), encoding="utf-8")
                if ln.strip()]
        suite = {c["character"]: c for c in rows if c["check"] == "rigs"}
        bad = 0
        for n in a.names:
            tnc = os.path.join(DATA, "tnc", n + ".blend")
            if os.path.exists(os.path.join(FIXTURES, n + ".blend")):
                src = {"fixture": os.path.join(FIXTURES, n + ".blend")}
            elif os.path.exists(tnc):
                src = {"fixture": tnc}
            elif n in suite:
                c = suite[n]
                src = {"source": os.path.join(DATA, c["source"]), "artist": c.get("artist", False),
                       **{k: c[k] for k in ("props", "upright_x") if k in c}}
            else:
                sys.exit(f"unknown character: {n}")
            print(f"== {n}")
            bad |= blender("shoulder", {**src, "out": os.path.join(OUT, "shoulder", a.tag, n), "rerig": a.rerig,
                                        **({"follows": [float(f) for f in a.follows.split(",")]} if a.follows else {}),
                                        **({"refcmp": True} if a.refcmp else {}),
                                        **({"cap_loss": a.cap_loss} if a.cap_loss else {})})
        sys.exit(bad)
    elif a.command == "export":
        bad = 0
        for n in names(a.names):
            print(f"== {n}")
            out = os.path.join(OUT, n, "export")
            os.makedirs(out, exist_ok=True)
            bad |= blender("export", {"blend": os.path.join(OUT, n, "rigged.blend"), "out": out,
                                      "engines": ["UNITY", "UNREAL", "GODOT"], "motion": True})
        sys.exit(bad)
    elif a.command == "ui":
        # Real UI, throwaway profile: install the built zip, rig through the panel, screenshot.
        import shutil
        n = (a.names or ["male_stylized"])[0]
        out = os.path.join(OUT, "ui")
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        blend = os.path.join(out, n + ".blend")
        shutil.copy(os.path.join(FIXTURES, n + ".blend"), blend)
        zips = sorted(glob.glob(os.path.join(REPO, "dist", "*.zip")))
        env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(out, "profile"))
        p = subprocess.run([BLENDER, "--factory-startup", "--disable-autoexec", "--python",
                            os.path.join(REPO, "tools", "ui_check.py"), "--", zips[-1], out, blend],
                           env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=300)
        print(chr(10).join(ln for ln in p.stdout.splitlines() if "[ui]" in ln or "Error" in ln or "Trace" in ln))
        print("screenshots:", sorted(f for f in os.listdir(out) if f.endswith(".png")))
        sys.exit(p.returncode)
    elif a.command == "picker":
        # Real UI with simulated mouse clicks on the floating picker.
        import shutil
        n = (a.names or ["male_realistic"])[0]
        out = os.path.join(OUT, "picker")
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        blend = os.path.join(out, n + ".blend")
        shutil.copy(os.path.join(FIXTURES, n + ".blend"), blend)
        zips = sorted(glob.glob(os.path.join(REPO, "dist", "*.zip")))
        env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(out, "profile"))
        p = subprocess.run([BLENDER, "--factory-startup", "--disable-autoexec", "--enable-event-simulate",
                            "--python", os.path.join(REPO, "tools", "picker_check.py"), "--", zips[-1], out, blend],
                           env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=300)
        print(chr(10).join(ln for ln in (p.stdout + p.stderr).splitlines() if "[picker]" in ln or "Error" in ln
                           or "Trace" in ln or "File " in ln))
        print("screenshots:", sorted(f for f in os.listdir(out) if f.endswith(".png")))
        sys.exit(0 if "ALL OK" in p.stdout and "Traceback" not in p.stdout + p.stderr else 1)
    elif a.command == "build":
        os.makedirs(os.path.join(REPO, "dist"), exist_ok=True)
        p = subprocess.run([BLENDER, "--factory-startup", "--command", "extension", "build",
                            "--source-dir", os.path.join(REPO, "rigifier"),
                            "--output-dir", os.path.join(REPO, "dist")])
        sys.exit(p.returncode)


if __name__ == "__main__":
    main()
