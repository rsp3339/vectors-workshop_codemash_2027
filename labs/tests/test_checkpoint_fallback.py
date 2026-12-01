"""
ABOUTME: Runs each lab with every TASK function crashing, as a half-finished attempt would,
ABOUTME: and checks each checkpoint shows the error, falls back to the reference, and the lab finishes.

Needs the prepared data cache (see README). Takes about a minute.
Run with:  python tests/test_checkpoint_fallback.py
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LABS = Path(__file__).resolve().parent.parent
TASK_STUB = re.compile(r'raise NotImplementedError\("implement (\w+)"\)')

FAILED = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label:<58} {detail}")
    if not ok:
        FAILED.append(label)


def run_with_crashing_tasks(script):
    """Run a lab whose TASK stubs raise TypeError; return (task names, returncode, output)."""
    source = (LABS / script).read_text()
    tasks = TASK_STUB.findall(source)
    crashing = TASK_STUB.sub(r'raise TypeError("attendee bug in \1")', source)
    env = dict(os.environ, MPLBACKEND="Agg")
    env.pop("OPENAI_API_KEY", None)   # Lab 4 must take its offline path, not a paid API
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(script).name
        path.write_text(crashing)
        p = subprocess.run([sys.executable, str(path)], cwd=LABS, env=env,
                           capture_output=True, text=True)
    return tasks, p.returncode, p.stdout + p.stderr


for script in ("lab1_geometry/lab1.py", "lab2_ann_tuning/lab2.py",
               "lab3_hybrid/lab3.py", "lab4_rag_eval/lab4.py"):
    tasks, code, out = run_with_crashing_tasks(script)
    check(f"{script} has two TASK stubs", len(tasks) == 2, f"found {tasks}")
    check(f"{script} finishes when every TASK crashes", code == 0,
          f"exit {code}" + ("" if code == 0 else f"\n{out[-2000:]}"))
    for n, task in enumerate(tasks, 1):
        shown = re.search(rf"^CP{n} FAIL — TypeError: attendee bug in {task}\n.*using the reference",
                          out, re.M)
        check(f"{script} CP{n} shows the {task} error and uses the reference", shown is not None)

print()
if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all checkpoint fallback tests passed")
