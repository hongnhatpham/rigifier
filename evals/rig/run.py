"""Judge one rig-suite case (JSON on stdin) and print {"pass": ..., "detail": ...} last.

A case names a character and one check. The character is measured once per version of the code
(measure.py in Blender, cached under .cache/<code hash>/), so every check of one character shares a
single rig. Test data lives in RIGIFIER_TESTDATA (default D:\\dev-space\\_downloads\\rigifier-testdata).

Checks:
  rigs       Rig Character makes a rig with no error
  pose       one test pose (arms_up, reach, squat, twist): no more than `max_big_tears` tears longer
             than 1% of height and `max_tears` longer than 0.4% (a tear: an edge stretched past 3x),
             and no more than `max_folds` per mille of edges crumpled (folding 40 degrees sharper
             than at rest)
  weights    every vertex weighted, at most 4 bones each
  controls   rest drift, IK/FK snap and space switch jumps under 0.1 mm, the foot rolls on its pivots,
             only simple drivers
  export     Unity, Unreal and Godot files re-import with the motion within 0.1 mm
  joints     joints found within `max_mean` (mean) and `max_joint` (worst) of the true ones, as a
             share of height
  artist_weights  weights agree with the artist's: main bone on at least `min_match` of vertices,
             bleed under `max_bleed`

    python evals/rig/run.py --measure NAME...   measure characters ahead (all cases' characters with no NAME)
"""

import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.environ.get("RIGIFIER_TESTDATA", r"D:\dev-space\_downloads\rigifier-testdata")
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
MM = 1e-4  # 0.1 mm, in metres


def code_hash():
    h = hashlib.sha1()
    files = [os.path.join(REPO, "tools", "bl.py"), os.path.join(HERE, "measure.py")]
    for root, _, names in os.walk(os.path.join(REPO, "rigifier")):
        files += [os.path.join(root, n) for n in names if n.endswith(".py")]
    for f in sorted(files):
        h.update(open(f, "rb").read())
    h.update(BLENDER.encode())
    return h.hexdigest()[:12]


def measured(case):
    """The character's measurement, made now or waited for if another case is making it."""
    out = os.path.join(HERE, ".cache", code_hash(), case["character"])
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
                    **({"props": case["props"]} if "props" in case else {})}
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
    if "error" in m and check != "joints":
        return False, f"rigging failed: {m['error']}"
    if check == "rigs":
        return True, f"rigged in {m.get('seconds')} s"
    if check == "pose":
        s = m["stretch"].get(case["pose"], {})
        if "error" in s:
            return False, s["error"]
        folds = s.get("folds_permille", 0.0)
        ok = (s["big_tears"] <= case.get("max_big_tears", 0) and s["tears"] <= case.get("max_tears", 0)
              and folds <= case.get("max_folds", 1e9))
        where = s.get("longest_tear")
        detail = (f"{s['tears']} tears ({s['big_tears']} over 1% of height), crumpled {folds} per mille, "
                  f"{s['stretched_permille']} per mille stretched, worst {s['worst']}x")
        if where:
            detail += f"; longest at {where['at']} (share of height), {where['ratio']}x, bones {where['bones']}"
        return ok, detail
    if check == "weights":
        w = m["weights"]
        return w["unweighted"] == 0 and w["max_influences"] <= 4, json.dumps(w)
    if check == "controls":
        a = m["animator"]
        bad = []
        for k, v in m["drift"].items():
            if v[0] > MM:
                bad.append(f"rest drift {k} {v[0] * 1000:.3f} mm at {v[1]}")
        for k, v in a["snap"].items():
            if v > 0.1:
                bad.append(f"snap {k} jumps {v} mm")
        if a["space_jump"] > 0.1:
            bad.append(f"space switch jumps {a['space_jump']} mm")
        if a["hand_moves_with_root_turn_mm"] > 0.1:
            bad.append("a hand in Root space moves when the chest turns")
        if a["hand_moves_with_chest_turn_mm"] < 1.0:
            bad.append("a hand in Chest space does not follow the chest")
        roll = a["roll"]
        for pose, pivot in (("ball", "ball"), ("toe_tip", "tip")):
            moved = max(abs(c) for c in roll[pose][pivot])
            if moved > 0.1:
                bad.append(f"foot roll {pose}: the {pivot} slides {moved} mm")
        if not a["simple_drivers"]:
            bad.append("a driver needs Python")
        return not bad, "; ".join(bad) or "all within 0.1 mm"
    if check == "export":
        e = m.get("export") or {}
        bad = {k: v for k, v in e.items() if v is None or v > 0.1}
        return bool(e) and not bad, json.dumps(e)
    if check == "joints":
        j = m.get("joints")
        if not j or "error" in j:
            return False, f"joints not found: {j and j.get('error')}"
        worst = j["max"]
        ok = j["mean"] <= case["max_mean"] and worst[1] <= case["max_joint"] and not j["missing"]
        return ok, f"mean {j['mean']:.4f}, worst {worst[0]} {worst[1]:.4f} of height, missing {j['missing']}"
    if check == "artist_weights":
        w = m.get("artist_weights")
        if not w:
            return False, "no artist weights"
        ok = w["dominant_match"] >= case["min_match"] and w["bleed"] <= case["max_bleed"]
        return ok, json.dumps(w)
    raise ValueError(f"unknown check {check}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--measure":
        from concurrent.futures import ThreadPoolExecutor
        cases = [json.loads(l) for f in ("cases.jsonl", "hidden.jsonl") if os.path.exists(os.path.join(HERE, f))
                 for l in open(os.path.join(HERE, f), encoding="utf-8") if l.strip()]
        chars = {c["character"]: c for c in cases if not sys.argv[2:] or c["character"] in sys.argv[2:]}
        with ThreadPoolExecutor(4) as pool:
            for name, m in zip(chars, pool.map(measured, chars.values())):
                print(name, "error: " + m["error"] if "error" in m else "ok", flush=True)
        return
    case = json.loads(sys.stdin.read())
    ok, detail = judge(case, measured(case))
    print(json.dumps({"pass": ok, "detail": detail}))


if __name__ == "__main__":
    main()
