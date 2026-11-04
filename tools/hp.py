"""Run the rig suite on the HP laptop (hp-zbook), where the heavy runs go.

    python tools/hp.py setup              clone the checkout there, copy the test data and the scorer
    python tools/hp.py sync               check out this branch there, plus uncommitted changes
    python tools/hp.py bench [ARGS...]    measure four characters at a time, then bench.py on evals/rig
                                          there (ARGS pass through) and the headline
    python tools/hp.py measure [NAME...]  measure characters ahead (every case's character by default)
    python tools/hp.py sheets NAME...     render contact sheets there and copy them to out/hp/
    python tools/hp.py fetch NAME...      copy characters' result.json back to out/hp/
    python tools/hp.py ps SCRIPT          run a PowerShell script there

Scripts go over SSH base64-encoded (PowerShell would otherwise eat quotes and $).
"""

import base64
import json
import os
import subprocess
import sys

HOST = "hp-zbook-personal"
ROOT = r"C:\Users\hong\dev"
REPO = ROOT + r"\rigifier"
DATA = r"C:\Users\hong\rigifier-testdata"
BENCH = ROOT + r"\hill-climb\bench.py"
LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DATA = os.environ.get("RIGIFIER_TESTDATA", r"D:\dev-space\_downloads\rigifier-testdata")
SKILL_BENCH = os.path.expanduser(r"~\.claude\skills\hill-climb\scripts\bench.py")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", HOST]


def ps(script, capture=False):
    """Run a PowerShell script on the HP. Returns its stdout when capture is set."""
    b = base64.b64encode(("$ProgressPreference='SilentlyContinue'\n" + script).encode("utf-16-le")).decode()
    p = subprocess.run(SSH + [f"powershell -NoProfile -NonInteractive -EncodedCommand {b}"],
                       capture_output=capture, text=True, encoding="utf-8", errors="replace")
    if p.returncode and not capture:
        sys.exit(p.returncode)
    return p.stdout if capture else None


def scp(src, dst, recursive=False):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR"] + (["-r"] if recursive else [])
                   + [src, f"{HOST}:{dst}"], check=True)


def git(*args):
    return subprocess.run(["git", "-C", LOCAL, *args], capture_output=True, text=True, check=True).stdout.strip()


def setup():
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    ps(f"""New-Item -ItemType Directory -Force '{ROOT}\\hill-climb','{DATA}' | Out-Null
if (-not (Test-Path '{REPO}')) {{ git clone -q https://github.com/hongnhatpham/rigifier.git '{REPO}' }}""")
    scp(SKILL_BENCH, ROOT + r"\hill-climb\bench.py")
    for d in ("fixtures", "yardstick", "artists"):
        print("copying", d, flush=True)
        scp(os.path.join(LOCAL_DATA, d), DATA.replace("\\", "/") + "/", recursive=True)
    sync()


def sync():
    """Push this branch, check it out on the HP, and copy uncommitted changes over it."""
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    subprocess.run(["git", "-C", LOCAL, "push", "-q", "origin", branch], check=True)
    ps(f"""Set-Location '{REPO}'
git fetch -q origin
git reset -q --hard
git clean -q -fd
git checkout -q -B {branch} origin/{branch}""")
    status = subprocess.run(["git", "-C", LOCAL, "status", "--porcelain", "--untracked-files=all"],
                            capture_output=True, text=True, check=True).stdout  # unstripped: columns matter
    changed = [line for line in status.splitlines() if line.strip()]
    for line in changed:
        path = line[3:].strip().strip('"')
        if line[:2].strip() == "D" or not os.path.isfile(os.path.join(LOCAL, path)):
            continue
        remote = (REPO + "/" + path).replace("\\", "/")
        ps(f"New-Item -ItemType Directory -Force '{os.path.dirname(remote)}' | Out-Null")
        scp(os.path.join(LOCAL, path), remote)
    ps(f"Set-Location '{REPO}'; python evals/rig/make_cases.py | Out-Null")  # the lead's hidden cases live only there
    print(f"HP on {branch} at {git('rev-parse', '--short', 'HEAD')}" + (f" plus {len(changed)} changed file(s)" if changed else ""))


def bench(args):
    if "--hidden" in args:
        sys.exit("The held-out cases are the lead's alone; the climb scores the visible suite.")
    sync()
    # Measure the characters four at a time first: bench.py's workers take cases in order, so they
    # would all wait on one character's measurement at a time.
    only = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--only"), None)
    names = " ".join(sorted({c.split("/")[0] for c in only.split(",")})) if only else ""
    quoted = " ".join(f"'{a}'" for a in args)
    out = ps(f"""$env:RIGIFIER_TESTDATA='{DATA}'
Set-Location '{REPO}'
python evals/rig/run.py --measure {names} | Out-Null
python '{BENCH}' evals/rig {quoted}""", capture=True)
    print(out.strip())
    try:
        p = subprocess.run([sys.executable, os.path.join(LOCAL, "evals", "rig", "headline.py")],
                           input=out.strip().splitlines()[-1], capture_output=True, text=True)
        print(p.stdout.strip())
    except IndexError:
        pass


def measure(names):
    sync()
    ps(f"""$env:RIGIFIER_TESTDATA='{DATA}'
Set-Location '{REPO}'
python evals/rig/run.py --measure {' '.join(names)}""")


def _cache():
    return ps(f"""Set-Location '{REPO}'
python -c "import sys; sys.argv=['x']; sys.path.insert(0,'evals/rig'); import run; print(run.code_hash())" """,
              capture=True).strip()


def fetch(names, files=("result.json",)):
    visible = {json.loads(line)["character"] for line in open(os.path.join(LOCAL, "evals", "rig", "cases.jsonl"))}
    if set(names) - visible:
        sys.exit(f"Not in the visible suite: {sorted(set(names) - visible)}")
    h = _cache()
    for n in names:
        dst = os.path.join(LOCAL, "out", "hp", n)
        os.makedirs(dst, exist_ok=True)
        for f in files:
            src = f"{HOST}:{REPO}/evals/rig/.cache/{h}/{n}-*/{f}".replace("\\", "/")  # folders: CHARACTER-STAMP
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", src, dst])
    print("copied to", os.path.join(LOCAL, "out", "hp"))


def sheets(names):
    sync()
    ps(f"""$env:RIGIFIER_TESTDATA='{DATA}'
Set-Location '{REPO}'
python evals/rig/sheets.py {' '.join(names)}""")
    fetch(names, ("sheet.png", "result.json"))


if __name__ == "__main__":
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("help", [])
    if cmd == "setup":
        setup()
    elif cmd == "sync":
        sync()
    elif cmd == "bench":
        bench(rest)
    elif cmd == "measure":
        measure(rest)
    elif cmd == "sheets":
        sheets(rest)
    elif cmd == "fetch":
        fetch(rest)
    elif cmd == "ps":
        print(ps(rest[0], capture=True))
    else:
        print(__doc__)
