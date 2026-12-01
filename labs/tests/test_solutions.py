"""
ABOUTME: Checks each lab's solution notebook: it fills in exactly the lab's TASKs, matches what
ABOUTME: build_notebooks.py generates, and when run passes every checkpoint with no fallback.

Needs the prepared data cache (see README). Takes about a minute.
Run with:  python tests/test_solutions.py
"""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LABS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LABS / "scripts"))

import build_notebooks as bn  # noqa: E402
import workshop_config as cfg  # noqa: E402

TASK_STUB = re.compile(r'raise NotImplementedError\("implement (\w+)"\)')
BOOT = bn.bootstrap(cfg.REPO, cfg.BRANCH, cfg.SUBDIR, cfg.DATA_URL)

FAILED = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label:<58} {detail}")
    if not ok:
        FAILED.append(label)


def run_code_cells(notebook):
    """Run a notebook's code cells top to bottom as one script; return (returncode, output)."""
    code = "\n\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    env = dict(os.environ, MPLBACKEND="Agg")
    env.pop("OPENAI_API_KEY", None)   # Lab 4 must take its offline path, not a paid API
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(code)
        p = subprocess.run([sys.executable, str(path)], cwd=LABS, env=env,
                           capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


for lab in sorted(LABS.glob("lab*/lab*.py")):
    name = lab.parent.name
    solutions = lab.parent / "solutions.py"
    notebook_path = lab.parent / f"{lab.stem}_solution.ipynb"
    if not solutions.exists():
        check(f"{name} has solutions.py", False)
        continue

    tasks = TASK_STUB.findall(lab.read_text())
    solved = [n.name for n in ast.parse(solutions.read_text()).body if isinstance(n, ast.FunctionDef)]
    check(f"{name} solves exactly its TASKs", sorted(solved) == sorted(tasks),
          f"TASKs {tasks}, solved {solved}")

    if not notebook_path.exists():
        check(f"{name} has {notebook_path.name}", False)
        continue
    notebook = json.loads(notebook_path.read_text())
    check(f"{notebook_path.name} is up to date with its sources",
          notebook == bn.solution_notebook(lab, BOOT), "re-run scripts/build_notebooks.py")
    sources = "".join("".join(c["source"]) for c in notebook["cells"])
    check(f"{notebook_path.name} has no TASK stubs left", not TASK_STUB.search(sources))

    code, out = run_code_cells(notebook)
    check(f"{notebook_path.name} runs to the end", code == 0,
          f"exit {code}" + ("" if code == 0 else f"\n{out[-2000:]}"))
    passed = re.findall(r"^CP(\d) PASS", out, re.M)
    check(f"{notebook_path.name} passes CP1 and CP2", passed == ["1", "2"], f"passed {passed}")
    check(f"{notebook_path.name} never falls back to the reference",
          "using the reference" not in out)

print()
if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all solution tests passed")
