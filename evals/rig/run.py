"""Judge one rig-suite case (JSON on stdin) and print {"pass": ..., "detail": ...} last.

A case names a character and one check. The character is measured once per version of the code
(measure.py in Blender, cached under .cache/<code hash>/), so every check of one character shares a
single rig. Test data lives in RIGIFIER_TESTDATA (default D:\\dev-space\\_downloads\\rigifier-testdata).

Checks (millimetre lines scale with the character's height, measured from its meshes):
  rigs       Rig Character makes a rig with no error, skins every visible mesh, keeps their points,
             and agrees with the measured height within 10%
  pose       one test pose (arms_up, reach, squat, twist, sit, kick_side, frozen in measure.py):
             the deform bones reach it; tears (edges stretched past 3x, or past 1.5x what an ideal
             bend of the pose stretches them to when that is more; measure.py's Ideal) and gaps
             (points on two pieces that touched at rest, or the two sides of a split seam, pulling
             apart): none over 1% of height, at most `max_tears` / `max_gaps` over 0.4%; at most
             `max_stretched` per mille of edges past 2.5x; no small piece (a helmet, a cuff)
             bending more than 5%; collapsed and smeared surface (faces under 0.3x or over 3x their
             area) within lines
  crumple    folds (edges bending 40 degrees more than at rest), creases (15 degrees) and collapsed
             surface, on outside surfaces only (not a lining or skin under clothes; measure.py's
             outside), against the accepted version's (reference.json): over all poses at most 25%
             more (or 1 per mille a pose), and no pose over twice its reference plus 1 per mille
  interpenetration  points of one piece pushed inside another (closed) piece that were not inside it
             at rest, as per mille of points and the deepest as a share of height (measure.py's
             Pierce), against the accepted version's (reference.json): as crumple, over all poses
             at most 25% more and no pose over twice its reference, plus `floor`
  weights    every vertex weighted by the rig's deform bones, at most 4 each, adding up to one
  controls   rest drift, IK/FK snap and space switch jumps under 0.1 mm per metre; an IK hand
             control stays put in Root space and follows in Chest space; the foot rolls on its
             pivots (sliding under 0.05% of height); only simple drivers
  export     Unity, Unreal and Godot files re-import with every bone and the clip, the motion
             within 0.1 mm per metre
  joints     the finished rig's joints within `max_mean` (mean) and `max_joint` (worst) of the true
             ones, as a share of height, with every joint the answer has (but `unknown_joints`)
  artist_weights  weights agree with the artist's, compared per group of matching bones: the main
             group on at least `min_match` of vertices, bleed under `max_bleed`, weight difference
             under `max_error`

    python evals/rig/run.py --measure NAME...   measure visible characters ahead (all of them with no NAME)
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.environ.get("RIGIFIER_TESTDATA", r"D:\dev-space\_downloads\rigifier-testdata")
_DEFAULT_BLENDER = (r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
                    if os.name == "nt" else (shutil.which("blender") or "blender"))
BLENDER = os.environ.get("BLENDER", _DEFAULT_BLENDER)
CACHE = os.environ.get("RIG_CACHE", os.path.join(HERE, ".cache"))  # the lead keeps held-out results elsewhere
_BLENDER_VER = None


def blender_version():
    global _BLENDER_VER
    if _BLENDER_VER is None:
        try:
            out = subprocess.run([BLENDER, "--version"], capture_output=True, text=True, timeout=15).stdout
            _BLENDER_VER = (out.splitlines()[0].strip() if out else "") or os.path.basename(BLENDER)
        except Exception:
            _BLENDER_VER = os.path.basename(BLENDER)
    return _BLENDER_VER


def code_hash():
    h = hashlib.sha1()
    files = [os.path.join(REPO, "tools", "bl.py"), os.path.join(HERE, "measure.py"), os.path.join(HERE, "families.py"),
             os.path.join(HERE, "nudge.py")]  # measure.py repins through nudge.py
    for root, dirs, names in os.walk(os.path.join(REPO, "rigifier")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        files += [os.path.join(root, n) for n in names]  # every file: data tables count too
    for f in sorted(files):
        h.update(open(f, "rb").read().replace(b"\r\n", b"\n"))  # the same code on any checkout
    h.update(blender_version().encode())
    return h.hexdigest()[:12]


# What a case may ask measure.py to skip: the poses to measure (posed copies take the arm poses only),
# and whether to run the controls check and the export round trip.
MEASURE_ARGS = ("poses", "animator", "export")


def folder(case):
    """Where the character's measurement (result.json, rigged.blend) is cached for this code."""
    src = os.path.join(DATA, case["source"])
    stamp = hashlib.sha1(json.dumps([DATA, case["source"], os.path.getsize(src), os.path.getmtime(src),
                                     case.get("props"), case.get("upright_x")]
                                    + [case[k] for k in MEASURE_ARGS if k in case]).encode()).hexdigest()[:8]  # the test file itself
    return os.path.join(CACHE, code_hash(), f"{case['character']}-{stamp}")


def measured(case):
    """The character's measurement, made now or waited for if another case is making it."""
    out = folder(case)
    result = os.path.join(out, "result.json")
    lock = os.path.join(out, ".lock")
    os.makedirs(out, exist_ok=True)
    while not os.path.exists(result):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) > 2400:  # a measurement that died
                os.remove(lock)
            time.sleep(2)
            continue
        try:
            args = {"source": os.path.join(DATA, case["source"]), "out": out, "artist": case.get("artist", False),
                    **({"props": case["props"]} if "props" in case else {}),
                    **({"upright_x": case["upright_x"]} if "upright_x" in case else {}),
                    **{k: case[k] for k in MEASURE_ARGS if k in case}}
            p = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python",
                                os.path.join(HERE, "measure.py"), "--", json.dumps(args)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            open(os.path.join(out, "blender.log"), "w", encoding="utf-8").write(p.stdout + p.stderr)
            if not os.path.exists(result):
                json.dump({"error": f"measure.py wrote nothing (exit {p.returncode})"}, open(result, "w"))
        finally:
            os.close(fd)
            os.remove(lock)
    return json.load(open(result))


def judge(case, m):
    check = case["check"]
    if "error" in m:
        return False, f"rigging failed: {m['error']}"
    H = m["height"]  # metres, measured from the meshes before rigging
    if check == "rigs":
        bad = []
        if m["unskinned"]:
            bad.append(f"meshes left unskinned: {m['unskinned']}")
        if m["topology_changed"]:
            bad.append(f"meshes whose points changed: {m['topology_changed']}")
        if not m.get("faces_front"):
            bad.append("the rig faces the wrong way (its toes point back, or its left limbs sit on the "
                       "character's right): the character was turned the wrong way")
        if abs(m["rig_height"] - m["height"]) > 0.1 * m["height"]:
            bad.append(f"the rig thinks the character is {m['rig_height']} tall, it is {m['height']}")
        return not bad, "; ".join(bad) or f"rigged in {m.get('seconds')} s"
    if check == "pose":
        s = m["stretch"].get(case["pose"], {})
        if "error" in s:
            return False, s["error"]
        bad = []
        if s["missing_controls"]:
            bad.append(f"controls the pose sets are missing: {s['missing_controls']}")
        if s["not_reached"]:
            bad.append(f"the pose was not reached: {s['not_reached']} ({s['reached']})")
        if s["lag"] > case["max_lag"]:
            bad.append(f"skin lags its bone: {s['lag_bone']} by {s['lag']} of height")
        if s["big_tears"] > case["max_big_tears"] or s["tears"] > case["max_tears"]:
            bad.append(f"{s['tears']} tears, {s['big_tears']} over 1% of height")
        if s["big_gaps"] > case["max_big_gaps"] or s["gaps"] > case["max_gaps"]:
            bad.append(f"{s['gaps']} gaps between pieces, {s['big_gaps']} over 1% of height")
        if s["stretched_permille"] > case["max_stretched"]:
            bad.append(f"{s['stretched_permille']} per mille of edges stretched past 2.5x")
        if s["rigid_bent"] > case["max_rigid_bent"]:
            bad.append(f"{s['rigid_bent']} of {s['small_pieces']} small pieces bend: {s['bent_pieces']}")
        if s["collapsed_permille"] > case["max_collapsed"] or s["smeared_permille"] > case["max_smeared"]:
            bad.append(f"surface collapsed {s['collapsed_permille']}, smeared {s['smeared_permille']} per mille "
                       f"(lines {case['max_collapsed']}, {case['max_smeared']})")
        where = [f"longest tear at {s['longest_tear']['at']} ({s['longest_tear']['mesh']})"] if "longest_tear" in s else []
        where += [f"widest gap at {s['widest_gap']['at']} ({s['widest_gap']['meshes']})"] if "widest_gap" in s else []
        info = (f"crumpled {s['folds_permille']}, collapsed {s['collapsed_permille']}, smeared {s['smeared_permille']} "
                f"per mille; worst stretch {s['worst']}x")
        return not bad, "; ".join(bad + where + [info])
    if check in ("crumple", "interpenetration"):
        if check == "crumple":
            names = ("folds", "collapsed", "creases")
            floors = [case["floor"]] * 3
        else:
            names = ("per mille of points inside another piece", "deepest (share of height)")
            floors = case["floor"]

        def values(st):
            return _growth_values(check, st)
        now, bad = {}, []
        for pose, ref in case["ref"].items():
            st = m["stretch"].get(pose, {})
            if "error" in st:
                bad.append(f"{pose}: {st['error']}")
                continue
            now[pose] = values(st)
            for k, (v, r) in enumerate(zip(now[pose], ref)):
                if v > case["pose_growth"] * r + floors[k]:
                    bad.append(f"{pose} {names[k]} {v} (reference {r})")
        for k, n in enumerate(names):
            ref = sum(r[k] for p, r in case["ref"].items() if p in now)
            got = sum(v[k] for v in now.values())
            if got > max(case["total"] * ref, ref + floors[k] * len(now)):
                bad.append(f"{n} over all poses {round(got, 4)} (reference {round(ref, 4)})")
        if check == "crumple":
            return not bad, ("crumples more than the accepted version: " + "; ".join(bad)) if bad else "no more crumpling"
        worst = max(((p, m["stretch"][p]["interpenetration"]) for p in now), key=lambda kv: kv[1]["depth"], default=None)
        where = f"; deepest in {worst[0]} at {worst[1]['at']} ({worst[1]['meshes']})" if worst and "at" in worst[1] else ""
        return not bad, (("passes into itself more than the accepted version: " + "; ".join(bad)) if bad
                         else "no more interpenetration") + where
    if check == "weights":
        w = m["weights"]
        return w["unweighted"] == 0 and w["max_influences"] <= 4 and w["bad_sum"] == 0, json.dumps(w)
    if check == "controls":
        a = m["animator"]
        bad = []
        tol = 0.1 * H  # mm: 0.1 mm per metre of height
        for k, v in m["drift"].items():
            if v[0] > tol / 1000:
                bad.append(f"rest drift {k} {v[0] * 1000:.3f} mm at {v[1]}")
        for k, v in a["snap"].items():
            if v > tol:
                bad.append(f"snap {k} jumps {v} mm")
        if a["space_jump"] > tol:
            bad.append(f"space switch jumps {a['space_jump']} mm")
        if not a.get("snap_switched"):
            bad.append("an IK/FK snap did not switch the limb")
        if not a.get("space_switched"):
            bad.append("a space switch did not change the space")
        lifts = {k: v for k, v in a.get("roll_moves_ankle_mm", {}).items() if v < 2 * H}
        if lifts:
            bad.append(f"foot roll or bank moves nothing: {lifts}")
        if a["hand_moves_with_root_turn_mm"] > tol:
            bad.append("an IK hand in Root space moves when the chest turns")
        if a["hand_moves_with_chest_turn_mm"] < 10 * tol:
            bad.append("an IK hand in Chest space does not follow the chest")
        roll = a["roll"]
        slide = 0.5 * H  # mm: 0.05% of the height, about what an animator could see
        for pose, pivot in (("ball", "ball"), ("toe_tip", "tip")):
            moved = max(abs(c) for c in roll[pose][pivot])
            if moved > slide:
                bad.append(f"foot roll {pose}: the {pivot} slides {moved} mm")
        if not a["simple_drivers"]:
            bad.append("a driver needs Python")
        return not bad, "; ".join(bad) or "all within 0.1 mm"
    if check == "export":
        e = m.get("export") or {}
        bad = [k for k in ("UNITY", "UNREAL", "GODOT") if k not in e or e[k]["missing_bones"] or not e[k]["clips"]
               or not e[k]["anim"] or e[k]["pose_error_mm"] is None or e[k]["pose_error_mm"] > 0.1 * H
               or (e[k].get("skinned_meshes") or 0) < m.get("export_meshes", 1)
               # The frame with a leg stretched past its reach: every bone's scale and the skin it
               # moves come back too (an engine keeping heads but dropping scale fails here). Scale to
               # 1e-4 (a hundred times the files' float precision: 0.1 mm on a metre-long bone), skin
               # to the heads' line; both read 0.0 when added.
               # and the frame must have stretched the leg (2% or more), or there was nothing to check
               or (e[k].get("leg_stretched") or 0.0) < 0.02
               or e[k].get("stretch_scale_error") is None or e[k]["stretch_scale_error"] > 1e-4
               or e[k].get("stretch_skin_error_mm") is None or e[k]["stretch_skin_error_mm"] > 0.1 * H]
        return not bad, ("failed: " + ", ".join(bad) + "; " if bad else "") + json.dumps(e)
    if check == "joints":
        j = m.get("joints")
        if not j or "error" in j or not j.get("errors"):
            return False, f"joints not found: {j and (j.get('error') or j.get('missing'))}"
        errs = {k: v for k, v in j["errors"].items() if k not in case.get("unknown_joints", ())}
        worst = max(errs.items(), key=lambda kv: kv[1])
        mean = sum(errs.values()) / len(errs)
        ok = mean <= case["max_mean"] and worst[1] <= case["max_joint"] and not j["missing"]
        return ok, f"mean {mean:.4f}, worst {worst[0]} {worst[1]:.4f} of height, missing {j['missing']}"
    if check == "repin":
        return _judge_repin(case, m)
    if check == "artist_weights":
        w = m.get("artist_weights")
        if not w:
            return False, "no artist weights"
        ok = (w["dominant_match"] >= case["min_match"] and w["bleed"] <= case["max_bleed"]
              and w["weight_error"] <= case["max_error"])
        return ok, json.dumps(w)
    raise ValueError(f"unknown check {check}")


def _growth_values(check, st):
    """What a crumple or interpenetration case holds a pose to (per mille, and depth)."""
    if check == "crumple":
        return [st["folds_permille"], st["collapsed_permille"], st.get("creases_permille", 0.0)]
    return [st["interpenetration"]["permille"], st["interpenetration"]["depth"]]


def _judge_repin(case, m):
    """The rig with its joints repinned where a user would put them (measure.repin) fails nothing the
    one-click rig of the same measurement passes: each pose with the pose lines; crumpling and
    interpenetration against the accepted version's lines, as the one-click cases; the weights; and,
    where the controls are checked, the animator check and the knees and elbows folding the way a
    body does. A report beside the headline, not part of it (headline.py); a rig that could not be
    repinned is reported as skipped, not passed."""
    r = m.get("repin")
    if not r:
        return False, "not repinned"
    if "error" in r:
        return False, f"repinning failed: {r['error']}"
    if "skipped" in r:  # reported apart, never counted a pass
        return False, f"skipped: {r['skipped']}"
    new = {**m, "stretch": r["stretch"], "weights": r["weights"], **{k: r[k] for k in ("drift", "animator") if k in r}}
    flips = []
    for pose in case["repin_poses"]:
        c = {"check": "pose", "pose": pose, **case["pose_lines"]}
        if judge(c, m)[0]:
            ok, detail = judge(c, new)
            if not ok:
                flips.append(f"{pose}: {detail}")
    for check, lines in (("crumple", case.get("crumple")), ("interpenetration", case.get("interpenetration"))):
        if lines is None:  # no accepted version to hold it to (a character new to the suite)
            continue
        c_one = {"check": check, **lines}
        if judge(c_one, m)[0]:
            # Judge repinned crumple/interpenetration against the same-run one-click rig (as
            # nudge.py does) rather than stale historical reference.json: one-click itself is
            # still held to reference.json, while repinning is judged on not regressing it.
            rel_ref = {p: _growth_values(check, m["stretch"][p])
                       for p in lines["ref"] if p in m["stretch"] and "error" not in m["stretch"][p]}
            c_rel = {**c_one, "ref": rel_ref}
            ok, detail = judge(c_rel, new)
            if not ok:
                flips.append(f"{check}: {detail}")
    if judge({"check": "weights"}, m)[0] and not judge({"check": "weights"}, new)[0]:
        flips.append(f"weights: {json.dumps(r['weights'])}")
    if "animator" in r and "animator" in m:
        if judge({"check": "controls"}, m)[0]:
            ok, detail = judge({"check": "controls"}, new)
            if not ok:
                flips.append(f"controls: {detail}")
        wrong = {k: v for k, v in r.get("bends", {}).items() if v < case["min_bend"]}
        if wrong:
            flips.append(f"knees or elbows fold the wrong way or not at all (share of height): {wrong}")
    moved = f"joints moved up to {r['moved']:.1%} of height ({r['how']})"
    return not flips, ("; ".join(flips) + f"; {moved}") if flips else f"holds: {moved}"


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--measure":
        from concurrent.futures import ThreadPoolExecutor
        cases = [json.loads(l) for l in open(os.path.join(HERE, "cases.jsonl"), encoding="utf-8") if l.strip()]
        chars = {c["character"]: c for c in cases if not sys.argv[2:] or c["character"] in sys.argv[2:]}
        workers = max(1, int(os.environ.get("RIG_WORKERS", "4")))
        with ThreadPoolExecutor(workers) as pool:
            for name, m in zip(chars, pool.map(measured, chars.values())):
                print(name, "error: " + m["error"] if "error" in m else "ok", flush=True)
        return
    case = json.loads(sys.stdin.read())
    ok, detail = judge(case, measured(case))
    print(json.dumps({"pass": ok, "detail": detail}))


if __name__ == "__main__":
    main()
