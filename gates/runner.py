"""Gate runner.

A gate is a list of Checks. It is passed only when the script says so: the exit code and
runs/gates/<id>.json are the verdict, not anyone's impression that things look fine.

    python -m gates.p0            # every check
    python -m gates.p0 --cheap    # only the cheap ones (what CI reruns on every commit)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "runs" / "gates"


@dataclass(frozen=True)
class Check:
    name: str
    fn: Callable[[], str | None]  # raise on failure; the return value is an optional detail line
    cheap: bool = True


def git(*args: str) -> str | None:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def run_gate(gate_id: str, checks: list[Check], cheap_only: bool = False, report_dir: Path | None = None) -> bool:
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))  # before the checks, which may write files
    results = []
    for c in checks:
        if cheap_only and not c.cheap:
            results.append({"name": c.name, "cheap": False, "status": "skipped", "detail": "expensive check", "seconds": 0})
            continue
        t0 = time.monotonic()
        try:
            status, detail = "pass", c.fn() or ""
        except Exception as e:  # a crash is a failure too
            status, detail = "fail", f"{type(e).__name__}: {e}"
        results.append(
            {"name": c.name, "cheap": c.cheap, "status": status, "detail": detail, "seconds": round(time.monotonic() - t0, 2)}
        )

    passed = all(r["status"] != "fail" for r in results)
    mode = "cheap" if cheap_only else "full"
    report = {
        "gate": gate_id,
        "mode": mode,  # a passing "cheap" report does not certify the gate, only a "full" one does
        "passed": passed,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": dirty,
        "checks": results,
    }
    out = report_dir or REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / (f"{gate_id}.cheap.json" if cheap_only else f"{gate_id}.json")).write_text(json.dumps(report, indent=2) + "\n")

    print(f"gate {gate_id} ({mode}): {'PASS' if passed else 'FAIL'}")
    for r in results:
        print(f"  [{r['status']:<7}] {r['name']}" + (f" - {r['detail']}" if r["detail"] else ""))
    return passed


def main(gate_id: str, checks: list[Check], argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m gates.{gate_id}")
    ap.add_argument("--cheap", action="store_true", help="run only the cheap checks")
    args = ap.parse_args(argv)
    return 0 if run_gate(gate_id, checks, cheap_only=args.cheap) else 1
