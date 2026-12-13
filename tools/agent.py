"""Verify an editing workflow in a fresh Blender or find a control in the sidebar.

    python tools/agent.py verify
    python tools/agent.py verify repin
    python tools/agent.py verify --changed
    python tools/agent.py verify all --pretty
    python tools/agent.py map check skin
"""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from dev import BLENDER, REPO

ROOT = Path(REPO)


def controls(words):
    path = ROOT / "rigifier/ui.py"
    for op in ast.parse(path.read_text(encoding="utf8")).body:
        if not isinstance(op, ast.ClassDef) or not op.name.startswith("RIGIFIER_OT_"):
            continue
        fields = {st.targets[0].id: st.value.value for st in op.body if isinstance(st, ast.Assign)
                  and isinstance(st.targets[0], ast.Name) and isinstance(st.value, ast.Constant)}
        label, hook = fields["bl_label"], fields["bl_idname"]
        text = f"{label} {hook} {ast.get_docstring(op) or ''}".lower()
        if all(word.lower() in text for word in words):
            yield {"control": label, "panel": "3D View > Sidebar > Rigifier",
                   "source": f"rigifier/ui.py:{op.lineno}", "operator": "bpy.ops." + hook}


def changed():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).splitlines()
    return set(git("diff", "--name-only", "HEAD") + git("ls-files", "--others", "--exclude-standard"))


def verify(path):
    if path.parent.name == "tests":
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", path.name]
    else:
        cmd = [BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
               "--python", "tools/verify.py", "--", path.stem]
    t = time.monotonic()
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding="utf-8", errors="replace")
    match = re.search(r"Ran (\d+) tests? in ", p.stdout)
    cases = int(match[1]) if match else 0
    result = {"pass": not p.returncode and cases > 0, "cases": cases,
              "seconds": round(time.monotonic() - t, 2), "command": cmd}
    if not result["pass"]:
        log = ROOT / "out" / "verify" / (path.stem + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(p.stdout, encoding="utf-8")
        error = re.search(r"^(?:\w*Error|FAIL|ERROR):.*$", p.stdout, re.M)
        result.update(reason=error[0] if error else f"exit {p.returncode}, see log", log=str(log))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["verify", "map"], nargs="?")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--changed", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    modules = {p.stem.removeprefix("test_"): p for folder in ("tests", "tools/checks")
               for p in sorted((ROOT / folder).glob("test_*.py"))}
    if args.command == "map":
        result = list(controls(args.names))
    elif not (args.names or args.changed):
        result = list(modules)
    else:
        names = args.names
        if args.changed:
            files = changed()
            names = [n for n, p in modules.items() if p.relative_to(ROOT).as_posix() in files
                     or any(f.startswith("rigifier/") or f in {"tools/verify.py", "tools/agent.py"} for f in files)]
        if names == ["all"]:
            names = list(modules)
        if set(names) - modules.keys():
            parser.error("Choose " + ", ".join(modules))
        result = {n: verify(modules[n]) for n in names}
    print(json.dumps(result, indent=2 if args.pretty else None))
    if isinstance(result, dict) and not all(r["pass"] for r in result.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
