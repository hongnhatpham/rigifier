"""Run the rig suite on the HP laptop (hp-zbook), where the heavy runs go.

    python tools/hp.py setup              clone the checkout there, copy the test data and the scorer
    python tools/hp.py sync               check out this branch there, plus uncommitted changes
    python tools/hp.py bench [ARGS...]    measure four characters at a time, then bench.py on evals/rig
                                          there (ARGS pass through), the headline and the region
                                          summary; --chars A,B scores every case of those characters;
                                          --sentinel scores every case of the sentinel set
                                          (make_cases.SENTINEL, about 10 minutes): a first filter
    python tools/hp.py regions NAME...|--summary
                                          per-region stretch and folds of measured characters there
                                          (evals/rig/regions.py), this code version
    python tools/hp.py measure [NAME...]  measure characters ahead (every case's character by default)
    python tools/hp.py sheets NAME... [--base HASH]
                                          render contact sheets there and copy them to out/hp/
                                          (--base: that code version's cached rigs, no sync, to
                                          out/hp/NAME/sheet_HASH.png)
    python tools/hp.py fetch NAME...      copy characters' result.json back to out/hp/
    python tools/hp.py exp NAME...|all [--base HASH] [--sheet]
                                          quick skinning try (~15 s a character): re-skin each cached
                                          rig with this checkout's rigifier/ and judge its pose and
                                          weights cases (detection is not re-run); --sheet renders a
                                          contact sheet to out/hp/exp/NAME/. RF_* env vars pass through
    python tools/hp.py rerig NAME...|all [--base HASH] [--sheet]
                                          quick rig try: Rig Character again on each cached rig with
                                          this checkout's rigifier/ (bones and controls rebuilt too) and
                                          judge pose, weights, crumple and controls (RF_EXPORT=1: and
                                          export); three at a time
    python tools/hp.py blend SCRIPT NAME [--exp] [--base HASH] [ARGS...]
                                          run a Blender script on NAME's cached rig (--exp: its last
                                          exp re-skin) and print the lines it starts with OUT
    python tools/hp.py prune              keep only scores and logs for all but the newest code versions
                                          (bench does it after every run)
    python tools/hp.py ps SCRIPT          run a PowerShell script there

Scripts go over SSH base64-encoded (PowerShell would otherwise eat quotes and $).

RIG_HP_REPO names another checkout on the HP to work in (setup makes it from the shared one): runs
there neither reset the shared checkout other agents use nor rewrite the lead's held-out suite.
"""

import base64
import json
import os
import subprocess
import sys

HOST = "hp-zbook-personal"
ROOT = r"C:\Users\hong\dev"
SHARED = ROOT + r"\rigifier"
REPO = os.environ.get("RIG_HP_REPO", SHARED)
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
if (-not (Test-Path '{SHARED}')) {{ git clone -q https://github.com/hongnhatpham/rigifier.git '{SHARED}' }}
if (-not (Test-Path '{REPO}')) {{ git clone -q '{SHARED}' '{REPO}'; git -C '{REPO}' remote set-url origin https://github.com/hongnhatpham/rigifier.git }}""")
    scp(SKILL_BENCH, ROOT + r"\hill-climb\bench.py")
    for d in ("fixtures", "yardstick", "artists", "new", "posed"):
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
    # The lead's hidden cases live only there; a private checkout leaves them alone.
    lead = "" if REPO == SHARED else "$env:RIG_LEAD='none'; "
    ps(f"{lead}Set-Location '{REPO}'; python evals/rig/make_cases.py | Out-Null")
    print(f"HP on {branch} at {git('rev-parse', '--short', 'HEAD')}" + (f" plus {len(changed)} changed file(s)" if changed else ""))


def bench(args):
    if "--hidden" in args:
        sys.exit("The held-out cases are the lead's alone; the climb scores the visible suite.")
    if "--sentinel" in args:  # the sentinel set: every case of a few characters of every kind
        sys.path.insert(0, os.path.join(LOCAL, "evals", "rig"))
        import make_cases
        args = [a for a in args if a != "--sentinel"] + ["--chars", ",".join(make_cases.SENTINEL)]
    sync()
    # Measure the characters four at a time first: bench.py's workers take cases in order, so they
    # would all wait on one character's measurement at a time.
    only = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--only"), None)
    # --chars A,B: every case of those characters (the ids are listed there: a long --only overflows
    # the command line sent over SSH)
    chars = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--chars"), None)
    names = " ".join(sorted({c.split("/")[0] for c in (only or chars).split(",")})) if (only or chars) else ""
    if chars:
        i = args.index("--chars")
        args = args[:i] + args[i + 2:]
    quoted = " ".join(f"'{a}'" for a in args)
    pick = ""
    if chars:
        pick = (f"$names = @({','.join(repr(n) for n in chars.split(','))})\n"
                "$ids = (Get-Content evals/rig/cases.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | "
                "Where-Object { $names -contains $_.character } | ForEach-Object { $_.id }) -join ','\n")
        quoted += " '--only' $ids"
    out = ps(f"""$env:RIGIFIER_TESTDATA='{DATA}'
Set-Location '{REPO}'
{pick}python evals/rig/run.py --measure {names} | Out-Null
python '{BENCH}' evals/rig {quoted}""", capture=True)
    print(out.strip())
    prune()
    try:
        p = subprocess.run([sys.executable, os.path.join(LOCAL, "evals", "rig", "headline.py")]
                           + (["--chars", ",".join(names.split())] if names else []),
                           input=out.strip().splitlines()[-1], capture_output=True, text=True)
        print(p.stdout.strip())
    except IndexError:
        pass
    regions(names.split() + ["--summary"])


def regions(args):
    """evals/rig/regions.py on this code version's measured characters there."""
    names = [a for a in args if not a.startswith("--")]
    visible = {json.loads(line)["character"] for line in open(os.path.join(LOCAL, "evals", "rig", "cases.jsonl"))}
    if set(names) - visible:
        sys.exit(f"Not in the visible suite: {sorted(set(names) - visible)}")
    print(ps(f"""Set-Location '{REPO}'
python evals/rig/regions.py 'evals/rig/.cache/{_cache()}' {' '.join(args)}""", capture=True).strip())


KEEP = 4  # code versions whose rigged characters stay whole (for exp, blend and sheets)


def prune():
    """Keep the HP's disk from filling (a full set of rigged characters is about 1.3 GB per code
    version): versions older than the KEEP newest keep only their scores and logs."""
    cache = REPO + r"\evals\rig\.cache"
    ps(f"""$keep = Get-ChildItem '{cache}' -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First {KEEP} -ExpandProperty Name
Get-ChildItem '{cache}' -Directory | Where-Object {{ $keep -notcontains $_.Name }} | ForEach-Object {{
  Get-ChildItem $_.FullName -Directory | ForEach-Object {{
    Get-ChildItem $_.FullName -File | Where-Object {{ @('result.json','blender.log','export.json') -notcontains $_.Name -and $_.Extension -ne '.png' }} | Remove-Item -Force
    Get-ChildItem $_.FullName -Directory | Remove-Item -Recurse -Force
  }}
}}""")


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


EXP = ROOT + r"\climb"
RESKIN = r'''"""Inside Blender: re-skin a cached rig with an experimental rigifier/ and judge it with the
suite's own measure.deform and run.judge (unchanged). For quick tries only; the bench decides.
    blender -b --python reskin.py -- EXPDIR REPO CACHED_FOLDER OUT_FOLDER"""
import copy, json, os, sys, time
import bpy
exp, repo, src, out = sys.argv[sys.argv.index("--") + 1:][:4]
for p in (os.path.join(repo, "evals", "rig"), os.path.join(repo, "tools"), exp):
    sys.path.insert(0, p)
bpy.ops.wm.open_mainfile(filepath=os.path.join(src, "rigged.blend"), load_ui=False)
from rigifier import pipeline, skin
import measure, run
old = json.load(open(os.path.join(src, "result.json"), encoding="utf-8"))
rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
meshes = pipeline.skinned_meshes(rig)
t0 = time.time()
for line in skin.skin(bpy.context, rig, meshes, max_influences=int(rig.get("rf_max_weights", 4))):
    print("EXP skin", line)
t_skin = time.time() - t0
for o in meshes:  # as measure.py does: linear skinning only
    for md in o.modifiers:
        if md.type == "ARMATURE":
            md.use_deform_preserve_volume = False
new = copy.deepcopy(old)
new["stretch"] = measure.deform(rig, meshes, old["height"])
new["weights"] = measure.deform_weights(rig, meshes)
new = json.loads(json.dumps(new, default=float))  # plain numbers, as result.json holds them
name = os.path.basename(src).rsplit("-", 1)[0]
tally = []
for c in (json.loads(l) for l in open(os.path.join(repo, "evals", "rig", "cases.jsonl"), encoding="utf-8") if l.strip()):
    if c["character"] != name or c["check"] not in ("pose", "weights", "crumple", "interpenetration"):
        continue
    ok, detail = run.judge(c, new)
    was = run.judge(c, old)[0]
    print(f"EXP {c['id']:34s} {'pass' if ok else 'FAIL'} (was {'pass' if was else 'FAIL'})  {detail[:400]}")
    tally.append((c["id"].split("/")[1], ok, was))
print(f"EXP SUMMARY {name:28s} {sum(t[1] for t in tally)}/{len(tally)} (was {sum(t[2] for t in tally)})"
      f"  lost {[t[0] for t in tally if t[2] and not t[1]]}  won {[t[0] for t in tally if t[1] and not t[2]]}")
for p in measure.POSES:
    s, b = new["stretch"][p], old["stretch"][p]
    print(f"EXP   {p:9s} tears {s['tears']:4d}/{b['tears']:<4d} big {s['big_tears']:3d}/{b['big_tears']:<3d} "
          f"gaps {s['big_gaps']:3d}/{b['big_gaps']:<3d} lag {s['lag']:.4f}/{b['lag']:.4f} "
          f"collapsed {s['collapsed_permille']:5.2f}/{b['collapsed_permille']:<5.2f} folds {s['folds_permille']:5.2f}/{b['folds_permille']:<5.2f} "
          f"stretched {s['stretched_permille']:4.2f}/{b['stretched_permille']:<4.2f}  (new/cached)")
print(f"EXP seconds skin {t_skin:.1f}, all {time.time() - t0:.1f}")
os.makedirs(out, exist_ok=True)
json.dump(new, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "rigged.blend"))
'''


RERIG = r'''"""Inside Blender: re-rig a cached character with an experimental rigifier/ (Rig Character on its
rigged file: the rig is rebuilt, bones and controls included) and judge it with the suite's own
measure.py and run.judge (unchanged). For quick tries only; the bench decides.
    blender -b --python rerig.py -- EXPDIR REPO CACHED_FOLDER OUT_FOLDER"""
import copy, json, os, sys, time
import bpy
exp, repo, src, out = sys.argv[sys.argv.index("--") + 1:][:4]
for p in (os.path.join(repo, "evals", "rig"), os.path.join(repo, "tools"), exp):
    sys.path.insert(0, p)
bpy.ops.wm.open_mainfile(filepath=os.path.join(src, "rigged.blend"), load_ui=False)
import rigifier
from rigifier import pipeline
import bl, measure, run
old = json.load(open(os.path.join(src, "result.json"), encoding="utf-8"))
for o in bpy.context.view_layer.objects:
    o.select_set(False)
cached = next(o for o in bpy.data.objects if pipeline.is_rig(o))
bpy.context.view_layer.objects.active = cached  # Re-rig: Rig Character with the rig active
cached.select_set(True)
rigifier.register()
t0 = time.time()
got = bpy.ops.rigifier.rig()
t_rig = time.time() - t0
rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
meshes = pipeline.skinned_meshes(rig)
for line in rig.get("rf_summary", "").split(chr(10)):
    print("EXP rig", line)
for o in meshes:
    for md in o.modifiers:
        if md.type == "ARMATURE":
            md.use_deform_preserve_volume = False
new = copy.deepcopy(old)
new["stretch"] = measure.deform(rig, meshes, old["height"])
new["weights"] = measure.deform_weights(rig, meshes)
new["drift"] = bl.rest_drift(rig)
new["animator"] = bl.animator_check(rig)
os.makedirs(out, exist_ok=True)
blend = os.path.join(out, "rigged.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend)
checks = ("pose", "weights", "crumple", "interpenetration", "controls")
if os.environ.get("RF_EXPORT"):
    bl.do_export({"blend": blend, "out": out, "engines": ["UNITY", "UNREAL", "GODOT"], "keyer": measure.key_poses})
    ex = json.load(open(os.path.join(out, "export.json")))
    new["export"] = {e: {k: v["check"].get(k) for k in ("pose_error_mm", "missing_bones", "clips", "anim", "bones",
                                                         "skinned_meshes")} for e, v in ex.items()}
    checks += ("export",)
new = json.loads(json.dumps(new, default=float))
name = os.path.basename(src).rsplit("-", 1)[0]
tally = []
for c in (json.loads(l) for l in open(os.path.join(repo, "evals", "rig", "cases.jsonl"), encoding="utf-8") if l.strip()):
    if c["character"] != name or c["check"] not in checks:
        continue
    ok, detail = run.judge(c, new)
    was = run.judge(c, old)[0]
    print(f"EXP {c['id']:34s} {'pass' if ok else 'FAIL'} (was {'pass' if was else 'FAIL'})  {detail[:400]}")
    tally.append((c["id"].split("/")[1], ok, was))
print(f"EXP SUMMARY {name:28s} {sum(t[1] for t in tally)}/{len(tally)} (was {sum(t[2] for t in tally)})"
      f"  lost {[t[0] for t in tally if t[2] and not t[1]]}  won {[t[0] for t in tally if t[1] and not t[2]]}")
for p in measure.POSES:
    s, b = new["stretch"][p], old["stretch"][p]
    print(f"EXP   {p:9s} tears {s['tears']:4d}/{b['tears']:<4d} big {s['big_tears']:3d}/{b['big_tears']:<3d} "
          f"gaps {s['big_gaps']:3d}/{b['big_gaps']:<3d} lag {s['lag']:.4f}/{b['lag']:.4f} "
          f"collapsed {s['collapsed_permille']:5.2f}/{b['collapsed_permille']:<5.2f} folds {s['folds_permille']:5.2f}/{b['folds_permille']:<5.2f} "
          f"creases {s.get('creases_permille', 0):5.2f}/{b.get('creases_permille', 0):<5.2f}  (new/cached)")
print(f"EXP seconds rig {t_rig:.1f}")
json.dump(new, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)
'''


def exp(args, script=RESKIN):
    """Re-skin cached rigs with this checkout's rigifier/ (uncommitted changes too) and judge them."""
    base = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--base"), None)
    names = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--base")]
    visible = {json.loads(line)["character"] for line in open(os.path.join(LOCAL, "evals", "rig", "cases.jsonl"))}
    if names == ["all"]:
        names = sorted(visible)
    if not names or set(names) - visible:
        sys.exit(f"Name visible characters (not: {sorted(set(names) - visible)})")
    ps(f"Remove-Item -Recurse -Force '{EXP}\\exp' -ErrorAction SilentlyContinue; "
       f"New-Item -ItemType Directory -Force '{EXP}\\exp','{EXP}\\out' | Out-Null")
    # RF_SRC: another rigifier/ folder to try (a baseline copy, so tries compare like with like)
    subprocess.run(["scp", "-q", "-r", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", os.environ.get("RF_SRC") or os.path.join(LOCAL, "rigifier"),
                    f"{HOST}:{EXP.replace(chr(92), '/')}/exp/rigifier"], check=True)
    kind = "rerig" if script is RERIG else "reskin"
    tmp = os.path.join(LOCAL, "out", f"{kind}.py")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    open(tmp, "w", encoding="utf-8").write(script)
    scp(tmp, EXP + f"\\{kind}.py")
    base = base or _cache()
    env = "; ".join(f"$env:{k}='{v}'" for k, v in os.environ.items() if k.startswith("RF_"))
    blender = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
    out = ps(f"""{env}
$cache = '{REPO}\\evals\\rig\\.cache'
$procs = @()
foreach ($n in @({','.join(f"'{n}'" for n in names)})) {{
  $d = Get-ChildItem "$cache\\{base}" -Directory -ErrorAction SilentlyContinue | Where-Object {{ $_.Name -like "$n-*" -and (Test-Path "$($_.FullName)\\rigged.blend") }} | Select-Object -First 1
  if (-not $d) {{  # this code's cache lacks it: the newest measurement of it
    $d = Get-ChildItem $cache -Directory | ForEach-Object {{ Get-ChildItem $_.FullName -Directory | Where-Object {{ $_.Name -like "$n-*" -and (Test-Path "$($_.FullName)\\rigged.blend") }} }} | Sort-Object LastWriteTime -Descending | Select-Object -First 1
  }}
  if (-not $d) {{ "EXP $n has no cached rig"; continue }}
  "EXP $n from $($d.Parent.Name)"
  Remove-Item -Recurse -Force "{EXP}\\out\\$n" -ErrorAction SilentlyContinue
  while (@($procs | Where-Object {{ -not $_.HasExited }}).Count -ge {3 if script is RERIG else 6}) {{ Start-Sleep -Milliseconds 500 }}
  $procs += Start-Process -FilePath '{blender}' -NoNewWindow -PassThru -RedirectStandardOutput "{EXP}\\out\\$n.log" -RedirectStandardError "{EXP}\\out\\$n.err" `
    -ArgumentList @('-b','--factory-startup','--disable-autoexec','--python','{EXP}\\{kind}.py','--','{EXP}\\exp','{REPO}',$d.FullName,"{EXP}\\out\\$n")
}}
$procs | Wait-Process
foreach ($n in @({','.join(f"'{n}'" for n in names)})) {{
  "== $n"
  Get-Content "{EXP}\\out\\$n.log","{EXP}\\out\\$n.err" -ErrorAction SilentlyContinue | Select-String '^EXP|^OUT|Error|Traceback|line [0-9]+' | ForEach-Object {{ $_.Line }}
}}""", capture=True)
    print(out.strip())
    if "--sheet" in args:
        ps(f"""Set-Location '{REPO}'
foreach ($n in @({','.join(f"'{n}'" for n in names)})) {{
  & '{blender}' -b --factory-startup --disable-autoexec --python evals/rig/sheets.py -- "{EXP}\\out\\$n" | Out-Null
}}""", capture=True)
        for n in names:
            dst = os.path.join(LOCAL, "out", "hp", "exp", n)
            os.makedirs(dst, exist_ok=True)
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR",
                            f"{HOST}:{EXP.replace(chr(92), '/')}/out/{n}/sheet.png", dst])
        print("sheets in", os.path.join(LOCAL, "out", "hp", "exp"))


def blend(args):
    """Run a Blender script (a helper in out/) on a character's cached rig, or with --exp on its last
    `exp` re-skin: blender -b --python SCRIPT -- REPO FOLDER [ARGS]. Prints the lines it starts with OUT."""
    script, name, rest = args[0], args[1], args[2:]
    use_exp = "--exp" in rest
    base = next((rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--base"), None)
    rest = [a for i, a in enumerate(rest) if a not in ("--exp", "--base") and (i == 0 or rest[i - 1] != "--base")]
    scp(script, EXP + "\\" + os.path.basename(script))
    blender = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
    find = (f'$d = Get-Item "{EXP}\\out\\{name}"' if use_exp else
            f"""$d = Get-ChildItem '{REPO}\\evals\\rig\\.cache\\{base or _cache()}' -Directory | Where-Object {{ $_.Name -like '{name}-*' }} | Select-Object -First 1""")
    print(ps(f"""{find}
& '{blender}' -b --factory-startup --disable-autoexec --python '{EXP}\\{os.path.basename(script)}' -- '{REPO}' $d.FullName {' '.join(rest)} 2>&1 | Select-String '^OUT|Error|Traceback|line [0-9]+' | ForEach-Object {{ $_.Line }}""",
             capture=True).strip())


def sheets(names):
    base = next((names[i + 1] for i, a in enumerate(names[:-1]) if a == "--base"), None)
    if base:  # an earlier code version's cached rigs, as they are: no sync
        names = [n for i, n in enumerate(names) if n != "--base" and (i == 0 or names[i - 1] != "--base")]
        blender = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
        ps(f"""Set-Location '{REPO}'
foreach ($n in @({','.join(f"'{n}'" for n in names)})) {{
  $d = Get-ChildItem '{REPO}\\evals\\rig\\.cache\\{base}' -Directory | Where-Object {{ $_.Name -like "$n-*" }} | Select-Object -First 1
  & '{blender}' -b --factory-startup --disable-autoexec --python evals/rig/sheets.py -- $d.FullName | Out-Null
}}""", capture=True)
        for n in names:
            dst = os.path.join(LOCAL, "out", "hp", n)
            os.makedirs(dst, exist_ok=True)
            src = f"{HOST}:{REPO}/evals/rig/.cache/{base}/{n}-*/sheet.png".replace("\\", "/")
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", src,
                            os.path.join(dst, f"sheet_{base}.png")])
        print("sheets in", os.path.join(LOCAL, "out", "hp"))
        return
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
    elif cmd == "exp":
        exp(rest)
    elif cmd == "rerig":
        exp(rest, RERIG)
    elif cmd == "blend":
        blend(rest)
    elif cmd == "regions":
        regions(rest)
    elif cmd == "prune":
        prune()
    elif cmd == "ps":
        print(ps(rest[0], capture=True))
    else:
        print(__doc__)
