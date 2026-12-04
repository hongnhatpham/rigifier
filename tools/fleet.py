"""Run the rig suite on the Linux compute host (default: kage), where heavy runs go.

    python tools/fleet.py setup              clone repo, copy bench.py and test data
    python tools/fleet.py sync               push branch, check out there, overlay uncommitted files
    python tools/fleet.py bench [ARGS...]    measure characters in parallel, run bench.py + headline + regions
                                             (--sentinel for 14 stratified chars; --chars A,B)
    python tools/fleet.py regions NAME...|--summary
    python tools/fleet.py measure [NAME...]  measure characters ahead
    python tools/fleet.py sheets NAME... [--base HASH]
    python tools/fleet.py fetch NAME...      copy result.json back to out/fleet/
    python tools/fleet.py exp NAME...|all [--base HASH] [--sheet]
    python tools/fleet.py rerig NAME...|all [--base HASH] [--sheet]
    python tools/fleet.py blend SCRIPT NAME [--exp] [--base HASH] [ARGS...]
    python tools/fleet.py prune              keep full caches for only the KEEP newest code versions
    python tools/fleet.py sh SCRIPT          run a bash snippet on the compute host

Environment overrides:
    RIGIFIER_HOST        SSH host alias (default: kage)
    RIGIFIER_BLENDER     Blender binary on the host (default: $HOME/.local/opt/blender-5.2/blender)
    RIGIFIER_REMOTE_ROOT Base projects dir on host (default: $HOME/Projects)
    RIGIFIER_WORKERS     Parallel Blender workers (default: 6)
"""

import json
import os
import shlex
import subprocess
import sys

HOST = os.environ.get("RIGIFIER_HOST", "kage")
ROOT = os.environ.get("RIGIFIER_REMOTE_ROOT", "$HOME/Projects")
REPO = os.environ.get("RIGIFIER_REMOTE_REPO", f"{ROOT}/rigifier")
DATA = os.environ.get("RIGIFIER_REMOTE_DATA", f"{ROOT}/rigifier-testdata")
BENCH = f"{ROOT}/hill-climb/bench.py"
EXP = f"{ROOT}/climb"
BLENDER = os.environ.get("RIGIFIER_BLENDER", "$HOME/.local/opt/blender-5.2/blender")
WORKERS = os.environ.get("RIGIFIER_WORKERS", "6")

LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DATA = os.environ.get("RIGIFIER_TESTDATA", r"D:\dev-space\_downloads\rigifier-testdata")
SKILL_BENCH = os.path.expanduser(r"~\.claude\skills\hill-climb\scripts\bench.py")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", HOST]
KEEP = 4


def sh(script, capture=False, check=True):
    """Run a bash script on the remote host via stdin (LF-only for Windows->Linux SSH)."""
    full = f"set -euo pipefail\nexport BLENDER=\"{BLENDER}\"\nexport RIGIFIER_TESTDATA=\"{DATA}\"\nexport RIG_WORKERS=\"{WORKERS}\"\n{script}\n"
    full = full.replace("\r\n", "\n")
    p = subprocess.run(SSH + ["bash -s"], input=full.encode("utf-8"), capture_output=capture)
    if p.returncode and check and not capture:
        sys.exit(p.returncode)
    return p.stdout.decode("utf-8", errors="replace") if capture else p.returncode


def scp_to(src, dst, recursive=False):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR"] + (["-r"] if recursive else [])
                   + [src, f"{HOST}:{dst}"], check=True)


def scp_from(src, dst):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", f"{HOST}:{src}", dst], check=False)


def git(*args):
    return subprocess.run(["git", "-C", LOCAL, *args], capture_output=True, text=True, check=True).stdout.strip()


def setup():
    sh(f"""mkdir -p "{ROOT}/hill-climb" "{DATA}" "{EXP}"
if [ ! -d "{REPO}" ]; then git clone -q https://github.com/hongnhatpham/rigifier.git "{REPO}"; fi""")
    if os.path.exists(SKILL_BENCH):
        scp_to(SKILL_BENCH, f"Projects/hill-climb/bench.py")
    print("syncing testdata via tar stream...", flush=True)
    p1 = subprocess.Popen(["tar", "-C", LOCAL_DATA, "-cf", "-", "."], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(SSH + [f'tar -C "{DATA}" -xf -'], stdin=p1.stdout)
    p1.stdout.close()
    p2.communicate()
    p1.wait()
    if p2.returncode:
        sys.exit(p2.returncode)
    sync()


def sync():
    """Push current branch, check it out on host, and overlay uncommitted tracked/untracked files."""
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    subprocess.run(["git", "-C", LOCAL, "push", "-q", "origin", branch], check=True)
    sh(f"""cd "{REPO}"
git fetch -q origin
git reset -q --hard
git clean -q -fd
git checkout -q -B {shlex.quote(branch)} origin/{shlex.quote(branch)}""")
    status = subprocess.run(["git", "-C", LOCAL, "status", "--porcelain", "--untracked-files=all"],
                            capture_output=True, text=True, check=True).stdout
    files = []
    deleted = []
    for line in status.splitlines():
        if not line.strip():
            continue
        code = line[:2]
        path = line[3:].strip().strip('"')
        if path.startswith(".scratch/") or path.startswith("out/"):
            continue
        if "D" in code and not os.path.isfile(os.path.join(LOCAL, path)):
            deleted.append(path)
        elif os.path.isfile(os.path.join(LOCAL, path)):
            files.append(path)
    if deleted:
        rm_list = " ".join(shlex.quote(p) for p in deleted)
        sh(f'cd "{REPO}" && rm -f {rm_list}')
    if files:
        p1 = subprocess.Popen(["tar", "-C", LOCAL, "-cf", "-", *files], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(SSH + [f'tar -C "{REPO}" -xf -'], stdin=p1.stdout)
        p1.stdout.close()
        p2.communicate()
        p1.wait()
        if p2.returncode:
            sys.exit(p2.returncode)
    sh(f'cd "{REPO}" && python3 evals/rig/make_cases.py >/dev/null')
    extra = f" plus {len(files)} changed file(s)" if files else ""
    print(f"{HOST} on {branch} at {git('rev-parse', '--short', 'HEAD')}{extra}", flush=True)


def _cache():
    return sh(f"""cd "{REPO}"
python3 -c "import sys; sys.argv=['x']; sys.path.insert(0,'evals/rig'); import run; print(run.code_hash())" """,
              capture=True).strip()


def bench(args):
    if "--hidden" in args:
        sys.exit("The held-out cases are separate; the climb scores the visible suite.")
    if "--sentinel" in args:
        sys.path.insert(0, os.path.join(LOCAL, "evals", "rig"))
        import make_cases
        args = [a for a in args if a != "--sentinel"] + ["--chars", ",".join(make_cases.SENTINEL)]
    sync()
    only = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--only"), None)
    chars = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--chars"), None)
    names = sorted({c.split("/")[0] for c in (only or chars).split(",")}) if (only or chars) else []
    if chars:
        i = args.index("--chars")
        args = args[:i] + args[i + 2:]
    extra_args = " ".join(shlex.quote(a) for a in args)
    names_arg = " ".join(shlex.quote(n) for n in names)
    pick_cmd = ""
    if chars:
        py = (
            "import json; ns=set(" + repr(chars.split(",")) + "); "
            "print(','.join(json.loads(l)['id'] for l in open('evals/rig/cases.jsonl') "
            "if l.strip() and json.loads(l)['character'] in ns))"
        )
        pick_cmd = f'IDS=$(python3 -c {shlex.quote(py)})\n'
        extra_args = (extra_args + ' --only "$IDS"').strip()
    out = sh(f"""cd "{REPO}"
{pick_cmd}python3 evals/rig/run.py --measure {names_arg} >/dev/null
RES=$(python3 "{BENCH}" evals/rig {extra_args})
printf '%s\n' "$RES"
printf '%s\n' "$RES" | tail -n 1 | python3 evals/rig/headline.py {('--chars ' + shlex.quote(','.join(names))) if names else ''}""", capture=True)
    print(out.strip(), flush=True)
    prune()
    regions(names + ["--summary"])


def regions(args):
    names = [a for a in args if not a.startswith("--")]
    visible = {json.loads(line)["character"] for line in open(os.path.join(LOCAL, "evals", "rig", "cases.jsonl"))}
    if set(names) - visible:
        sys.exit(f"Not in the visible suite: {sorted(set(names) - visible)}")
    h = _cache()
    q = " ".join(shlex.quote(a) for a in args)
    out = sh(f'cd "{REPO}" && python3 evals/rig/regions.py "evals/rig/.cache/{h}" {q}', capture=True)
    print(out.strip(), flush=True)


def prune():
    sh(f"""CACHE="{REPO}/evals/rig/.cache"
[ -d "$CACHE" ] || exit 0
KEEP_DIRS=$(ls -1t "$CACHE" | head -n {KEEP})
for d in "$CACHE"/*; do
  [ -d "$d" ] || continue
  base=$(basename "$d")
  if ! printf '%s\n' "$KEEP_DIRS" | grep -qx "$base"; then
    find "$d" -mindepth 2 -maxdepth 2 -type f ! -name 'result.json' ! -name 'blender.log' ! -name 'export.json' ! -name '*.png' -delete
    find "$d" -mindepth 2 -maxdepth 2 -type d -exec rm -rf {{}} +
  fi
done""")


def measure(names):
    sync()
    q = " ".join(shlex.quote(n) for n in names)
    sh(f'cd "{REPO}" && python3 evals/rig/run.py --measure {q}')


def fetch(names, files=("result.json",)):
    visible = {json.loads(line)["character"] for line in open(os.path.join(LOCAL, "evals", "rig", "cases.jsonl"))}
    if set(names) - visible:
        sys.exit(f"Not in the visible suite: {sorted(set(names) - visible)}")
    h = _cache()
    for n in names:
        dst = os.path.join(LOCAL, "out", "fleet", n)
        os.makedirs(dst, exist_ok=True)
        for f in files:
            remote = sh(f'ls -d "{REPO}/evals/rig/.cache/{h}/{n}-"*/{f} 2>/dev/null | head -n 1',
                        capture=True, check=False).strip()
            if remote:
                scp_from(remote, dst)
    print("copied to", os.path.join(LOCAL, "out", "fleet"))


def sheets(names):
    base = next((names[i + 1] for i, a in enumerate(names[:-1]) if a == "--base"), None)
    if base:
        names = [n for i, n in enumerate(names) if n != "--base" and (i == 0 or names[i - 1] != "--base")]
        q = " ".join(shlex.quote(n) for n in names)
        sh(f"""cd "{REPO}"
for n in {q}; do
  d=$(ls -d "evals/rig/.cache/{base}/${{n}}-"* 2>/dev/null | head -n 1)
  [ -n "$d" ] && "$BLENDER" -b --factory-startup --disable-autoexec --python evals/rig/sheets.py -- "$d" >/dev/null
done""")
        for n in names:
            dst = os.path.join(LOCAL, "out", "fleet", n)
            os.makedirs(dst, exist_ok=True)
            remote = sh(f'ls -d "{REPO}/evals/rig/.cache/{base}/{n}-"*/sheet.png 2>/dev/null | head -n 1',
                        capture=True, check=False).strip()
            if remote:
                scp_from(remote, os.path.join(dst, f"sheet_{base}.png"))
        print("sheets in", os.path.join(LOCAL, "out", "fleet"))
        return
    sync()
    q = " ".join(shlex.quote(n) for n in names)
    sh(f'cd "{REPO}" && python3 evals/rig/sheets.py {q}')
    fetch(names, ("sheet.png", "result.json"))


def exp(args, rerig=False):
    from hp import RESKIN, RERIG
    script = RERIG if rerig else RESKIN
    base = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--base"), None)
    names = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--base")]
    visible = {json.loads(line)["character"] for line in open(os.path.join(LOCAL, "evals", "rig", "cases.jsonl"))}
    if names == ["all"]:
        names = sorted(visible)
    if not names or set(names) - visible:
        sys.exit(f"Name visible characters (not: {sorted(set(names) - visible)})")
    sh(f'rm -rf "{EXP}/exp" && mkdir -p "{EXP}/exp" "{EXP}/out"')
    src_rig = os.environ.get("RF_SRC") or os.path.join(LOCAL, "rigifier")
    p1 = subprocess.Popen(["tar", "-C", os.path.dirname(src_rig), "-cf", "-", os.path.basename(src_rig)], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(SSH + [f'tar -C "{EXP}/exp" -xf -'], stdin=p1.stdout)
    p1.stdout.close()
    p2.communicate()
    p1.wait()
    kind = "rerig" if rerig else "reskin"
    tmp = os.path.join(LOCAL, "out", f"{kind}.py")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    open(tmp, "w", encoding="utf-8", newline="\n").write(script)
    scp_to(tmp, f"Projects/climb/{kind}.py")
    base = base or _cache()
    rf_env = "\n".join(f'export {k}={shlex.quote(v)}' for k, v in os.environ.items() if k.startswith("RF_"))
    qnames = " ".join(shlex.quote(n) for n in names)
    par = 3 if rerig else int(WORKERS)
    out = sh(f"""{rf_env}
CACHE="{REPO}/evals/rig/.cache"
run_one() {{
  n="$1"
  d=$(ls -d "$CACHE/{base}/${{n}}-"* 2>/dev/null | while read p; do [ -f "$p/rigged.blend" ] && echo "$p"; done | head -n 1)
  if [ -z "$d" ]; then
    d=$(ls -dt "$CACHE"/*/"${{n}}-"* 2>/dev/null | while read p; do [ -f "$p/rigged.blend" ] && echo "$p"; done | head -n 1)
  fi
  if [ -z "$d" ]; then echo "EXP $n has no cached rig"; return 0; fi
  rm -rf "{EXP}/out/$n"
  "$BLENDER" -b --factory-startup --disable-autoexec --python "{EXP}/{kind}.py" -- "{EXP}/exp" "{REPO}" "$d" "{EXP}/out/$n" >"{EXP}/out/$n.log" 2>"{EXP}/out/$n.err" || true
}}
export -f run_one
for n in {qnames}; do
  while [ "$(jobs -rp | wc -l)" -ge {par} ]; do sleep 0.3; done
  run_one "$n" &
done
wait
for n in {qnames}; do
  echo "== $n"
  grep -E '^(EXP|OUT)|Error|Traceback|line [0-9]+' "{EXP}/out/$n.log" "{EXP}/out/$n.err" 2>/dev/null || true
done""", capture=True)
    print(out.strip(), flush=True)
    if "--sheet" in args:
        sh(f"""cd "{REPO}"
for n in {qnames}; do
  "$BLENDER" -b --factory-startup --disable-autoexec --python evals/rig/sheets.py -- "{EXP}/out/$n" >/dev/null || true
done""")
        for n in names:
            dst = os.path.join(LOCAL, "out", "fleet", "exp", n)
            os.makedirs(dst, exist_ok=True)
            remote = sh(f'echo "{EXP}/out/{n}/sheet.png"', capture=True).strip()
            scp_from(remote, dst)
        print("sheets in", os.path.join(LOCAL, "out", "fleet", "exp"))


def blend(args):
    script, name, rest = args[0], args[1], args[2:]
    use_exp = "--exp" in rest
    base = next((rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--base"), None)
    rest = [a for i, a in enumerate(rest) if a not in ("--exp", "--base") and (i == 0 or rest[i - 1] != "--base")]
    sh(f'mkdir -p "{EXP}"')
    scp_to(script, f"Projects/climb/{os.path.basename(script)}")
    h = base or _cache()
    find = (f'd="{EXP}/out/{name}"' if use_exp
            else f'd=$(ls -d "{REPO}/evals/rig/.cache/{h}/{name}-"* 2>/dev/null | head -n 1)')
    qrest = " ".join(shlex.quote(a) for a in rest)
    out = sh(f"""{find}
"$BLENDER" -b --factory-startup --disable-autoexec --python "{EXP}/{os.path.basename(script)}" -- "{REPO}" "$d" {qrest} 2>&1 | grep -E '^OUT|Error|Traceback|line [0-9]+' || true""", capture=True)
    print(out.strip(), flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd, rest = (argv[0], argv[1:]) if argv else ("help", [])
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
    elif cmd == "exp":
        exp(rest, rerig=False)
    elif cmd == "rerig":
        exp(rest, rerig=True)
    elif cmd == "blend":
        blend(rest)
    elif cmd == "regions":
        regions(rest)
    elif cmd == "prune":
        prune()
    elif cmd == "sh":
        print(sh(rest[0], capture=True))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
