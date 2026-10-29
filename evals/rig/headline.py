"""The rig suite's headline from a bench run: the share of characters that rig with one click and
no defect (every case of the character passes).

    python <hill-climb>/scripts/bench.py evals/rig [--hidden] | python evals/rig/headline.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def characters(fname):
    path = os.path.join(HERE, fname)
    if not os.path.exists(path):
        return set()
    return {json.loads(line)["character"] for line in open(path, encoding="utf-8") if line.strip()}


run = json.load(sys.stdin)
bad = {f["id"].split("/")[0] for key in ("failures", "errors", "flaky") for f in run.get(key, [])}
visible = characters("cases.jsonl")
clean = sorted(visible - bad)
print(f"visible: {len(clean)}/{len(visible)} characters clean ({len(clean) / max(len(visible), 1):.0%}), "
      f"cases {run['score']}")
print("  defects:", ", ".join(sorted(visible & bad)) or "none")
if "hidden" in run:
    hidden = characters("hidden.jsonl")
    hbad = {i.split("/")[0] for i in run["hidden"]["failed_ids"] + run["hidden"]["error_ids"]}
    print(f"hidden: {len(hidden - hbad)}/{len(hidden)} characters clean, "
          f"cases {run['hidden']['passed']}/{run['hidden']['cases']}")
