"""Agent and developer CLI for Rigifier. Runs Blender headless.

    python tools/dev.py fixtures            build test characters from the downloaded bundles
    python tools/dev.py variants [NAME ...] T-pose, tiny and backwards copies of rigged fixtures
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
                                            "picker", "orient", "list"])
    ap.add_argument("--jobs", type=int, default=4, help="orient: Blender processes at a time")
    ap.add_argument("--shots", action="store_true", help="orient: pictures of the edited bodies in out/orient/")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--kinds", default="", help="variants to make, comma separated (default: all)")
    ap.add_argument("--no-fingers", action="store_true")
    ap.add_argument("--method", default="heat", choices=["heat", "voxel"],
                    help="skin weights: Blender bone heat, or distance through the body")
    a = ap.parse_args()

    if a.command == "list":
        print("\n".join(names([])))
    elif a.command == "orient":
        sys.exit(orient(a.names, a.jobs, shots=a.shots))
    elif a.command == "fixtures":
        glbs = {k: v for k, v in GLBS.items() if os.path.exists(v)}
        sys.exit(blender("fixtures", {"bundle": BUNDLE, "out": FIXTURES, "glbs": glbs}))
    elif a.command == "variants":
        bad = 0
        for n in names(a.names or ["male_realistic", "male_stylized"]):
            bad |= blender("variants", {"rigged": os.path.join(OUT, n, "rigged.blend"), "name": n, "out": FIXTURES,
                                        **({"kinds": a.kinds.split(",")} if a.kinds else {})})
        sys.exit(bad)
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
