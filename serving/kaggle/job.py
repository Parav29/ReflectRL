"""Kaggle batch job, run ON Kaggle (serving/kaggle_job.sh fills in JOB and pushes it). 2x T4: the executor runs on GPU 0 only
(vLLM data-parallel=2 died at startup on 2026-12-15, cause not read yet; GPU 1 idle). State (runs/ + split progress) comes in from the code dataset's state.tgz, then from an attached
previous run's output (newer, so it wins), and goes out as /kaggle/working/state.tgz every 10 minutes and at the end: a run stops at 12 h.
"""

import glob
import os
import subprocess
import threading
import time

JOB = "__JOB__"
REPO = "/tmp/ReflectRL"  # not under /kaggle/working: everything there becomes the output (the venvs were 26 MB+ of it)
OUT = "/kaggle/working"


def sh(cmd: str, check: bool = True, cwd: str | None = None) -> int:
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=check, cwd=cwd).returncode


def save_state() -> None:
    sh(f"cd {REPO} && tar czf {OUT}/state.tgz.tmp runs $(ls data/splits/verify_progress.jsonl 2>/dev/null) && mv {OUT}/state.tgz.tmp {OUT}/state.tgz", check=False)


def every(seconds: int, fn) -> None:
    def loop():
        while True:
            time.sleep(seconds)
            fn()

    threading.Thread(target=loop, daemon=True).start()


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
code = glob.glob("/kaggle/input/**/reflectrl_src.tgz", recursive=True)
assert code, f"code dataset not attached: {os.listdir('/kaggle/input')}"
os.makedirs(REPO, exist_ok=True)
sh(f"tar xzf {code[0]} -C {REPO}")
for st in glob.glob(os.path.join(os.path.dirname(code[0]), "state.tgz")) + [
    p for p in glob.glob("/kaggle/input/**/state.tgz", recursive=True) if os.path.dirname(p) != os.path.dirname(code[0])
]:
    sh(f"tar xzf {st} -C {REPO}")  # dataset copy first, then a previous run's output
sh("pip install -q uv")
sh(f"cd {REPO} && LOGDIR={OUT} EXECUTOR_DP=1 bash serving/colab_setup.sh")
every(600, save_state)
try:
    rc = sh(JOB, check=False, cwd=REPO)  # cwd, not "cd && JOB": a "&" inside JOB would background the cd too
    print("JOB EXIT", rc, flush=True)
finally:
    save_state()
    sh(f"cp {REPO}/runs/gates/*.json {OUT}/ 2>/dev/null; cp {REPO}/docs/mapcoder_record.json {REPO}/docs/executor_record_*.json {OUT}/ 2>/dev/null", check=False)
