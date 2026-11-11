"""The rig suite's headlines from a bench run: the share of characters that rig with one click and
no defect (every case of the character passes, the repin case aside), and beside it the share still
clean after the user repins the joints (every case and the repin case pass; DECISIONS.md, 11 Nov
2026), with how many hold under repinning alone (the repin case).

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


def characters(fname):
    path = os.path.join(HERE, fname)
    if not os.path.exists(path):
        return set()
    return {json.loads(line)["character"] for line in open(path, encoding="utf-8") if line.strip()}


run = json.load(sys.stdin)
failed = [f["id"] for key in ("failures", "errors", "flaky") for f in run.get(key, [])]
bad = {i.split("/")[0] for i in failed if not i.endswith("/repin")}  # the one-click headline, as before
unrepinned = {i.split("/")[0] for i in failed if i.endswith("/repin")}
visible = characters("cases.jsonl")
if ONLY:
    visible &= ONLY
clean = sorted(visible - bad)
if run.get("score") is not None:  # a held-out-only run scores no visible cases
    print(f"visible: {len(clean)}/{len(visible)} characters clean ({len(clean) / max(len(visible), 1):.0%}), "
          f"cases {run['score']}")
    print("  defects:", ", ".join(sorted(visible & bad)) or "none")
    with_repin = {json.loads(line)["character"] for line in open(os.path.join(HERE, "cases.jsonl"), encoding="utf-8")
                  if line.strip() and json.loads(line)["check"] == "repin"} & visible
    if with_repin:
        after = sorted(with_repin - bad - unrepinned)
        print(f"after repinning: {len(after)}/{len(with_repin)} characters clean "
              f"({len(after) / len(with_repin):.0%}); the repin case holds on "
              f"{len(with_repin - unrepinned)}/{len(with_repin)}")
        print("  repin flips:", ", ".join(sorted(with_repin & unrepinned)) or "none")
if "hidden" in run:
    hidden = characters("hidden.jsonl")
    hbad = {i.split("/")[0] for i in run["hidden"]["failed_ids"] + run["hidden"]["error_ids"]}
    print(f"hidden: {len(hidden - hbad)}/{len(hidden)} characters clean, "
          f"cases {run['hidden']['passed']}/{run['hidden']['cases']}")
