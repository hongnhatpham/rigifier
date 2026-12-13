"""The rig suite's headline from a bench run: the share of characters that rig with one click and no
defect (every case of the character passes). Beside it, as information only, the repin report
(repin.jsonl, which the bench does not read; judged here from the cached measurements): the share
still clean after the user repins the joints (every case passes and the repin report holds;
DECISIONS.md, 11 Nov 2026), how many the repin report holds on, and any not repinned (skipped).

    python <hill-climb>/scripts/bench.py evals/rig | python evals/rig/headline.py [SUITE_DIR] [--chars A,B]

SUITE_DIR (default: this folder) is where the case files are, such as the lead's own suite.
--chars: the run scored only these characters (hp.py bench --chars or --sentinel), so the share is
over them; without it a character the run never scored would count as clean.
"""

import json
import os
import sys

args = sys.argv[1:]
ONLY = set(args[args.index("--chars") + 1].split(",")) if "--chars" in args else None
args = [a for i, a in enumerate(args) if a != "--chars" and (i == 0 or args[i - 1] != "--chars")]
HERE = args[0] if args else os.path.dirname(os.path.abspath(__file__))


def lines(fname):
    path = os.path.join(HERE, fname)
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def characters(fname):
    return {c["character"] for c in lines(fname)}


def edited_issues(case, result, judge):
    """Apply the original pose and skin limits directly to the corrected rig."""
    edit = result.get("repin") or {}
    if "stretch" not in edit:
        return ["apply"]
    rig = {**result, **edit}
    checks = [{"check": "pose", "pose": p, **case["pose_lines"]} for p in case["repin_poses"]]
    checks.extend({"check": k, **case[k]} for k in ("crumple", "interpenetration") if case.get(k))
    checks.append({"check": "weights"})
    if "animator" in edit:
        checks.append({"check": "controls"})
    issues = [c.get("pose", c["check"]) for c in checks if not judge(c, rig)[0]]
    if any(v < case["min_bend"] for v in edit.get("bends", {}).values()):
        issues.append("bend")
    return issues


def repin_report(cases, visible, bad, label):
    """The repin report over `visible`, judged from the cached measurements (no bench)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run as runner
    flips, skipped, unmeasured = {}, set(), set()
    edited = {}
    for c in cases:
        if c["character"] not in visible:
            continue
        result = os.path.join(runner.folder(c), "result.json")
        if not os.path.exists(result):
            unmeasured.add(c["character"])
            continue
        with open(result, encoding="utf-8") as f:
            measurement = json.load(f)
        ok, detail = runner.judge(c, measurement)
        if detail.startswith("skipped"):
            skipped.add(c["character"])
            continue
        edited[c["character"]] = edited_issues(c, measurement, runner.judge)
        if not ok:
            flips[c["character"]] = detail
    tried = {c["character"] for c in cases if c["character"] in visible} - skipped - unmeasured
    after = sorted(tried - bad - set(flips))
    print(f"(information) {label}after repinning: {len(after)}/{len(tried)} characters clean "
          f"({len(after) / max(len(tried), 1):.0%}); the repin report holds on {len(tried - set(flips))}/{len(tried)}"
          + (f", {len(skipped)} not repinned" if skipped else "") + (f", {len(unmeasured)} not measured" if unmeasured else ""))
    print("  repin flips:", ", ".join(sorted(flips)) or "none")
    passed = sum(not issues for issues in edited.values())
    print(f"(information) {label}corrected rigs passing fixed pose, weight and available control checks: "
          f"{passed}/{len(edited)}")
    print("  issues after editing:", ", ".join(f"{n} ({'/'.join(v)})" for n, v in sorted(edited.items()) if v)
          or "none")
    if skipped:
        print("  not repinned:", ", ".join(sorted(skipped)))


run = json.load(sys.stdin)
bad = {f["id"].split("/")[0] for key in ("failures", "errors", "flaky") for f in run.get(key, [])}
visible = characters("cases.jsonl")
if ONLY:
    visible &= ONLY
clean = sorted(visible - bad)
if run.get("score") is not None:  # a held-out-only run scores no visible cases
    print(f"visible: {len(clean)}/{len(visible)} characters clean ({len(clean) / max(len(visible), 1):.0%}), "
          f"cases {run['score']}")
    print("  defects:", ", ".join(sorted(visible & bad)) or "none")
    if lines("repin.jsonl"):
        repin_report(lines("repin.jsonl"), visible, bad, "")
if "hidden" in run:
    hidden = characters("hidden.jsonl")
    hbad = {i.split("/")[0] for i in run["hidden"]["failed_ids"] + run["hidden"]["error_ids"]}
    print(f"hidden: {len(hidden - hbad)}/{len(hidden)} characters clean, "
          f"cases {run['hidden']['passed']}/{run['hidden']['cases']}")
    if lines("hidden_repin.jsonl"):
        repin_report(lines("hidden_repin.jsonl"), hidden, hbad, "hidden ")
