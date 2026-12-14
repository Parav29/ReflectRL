"""Run untrusted Python with no network, a wall-clock limit, a CPU limit and a memory limit.

Isolation is Linux namespaces: `unshare -rn` gives the child its own user and network namespace
(loopback down, no interfaces) without needing root. Limits are rlimits applied with `prlimit`,
not a preexec_fn, which is unsafe to use from threads. There is no container runtime on this
machine, which is why it is built this way.

Known limits (written down so nobody assumes more than this gives):
  - The filesystem is still readable. Writes go to a throwaway directory and are size-capped.
  - A fork bomb is stopped only by the wall-clock timeout (the whole session is killed).
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MAX_OUTPUT_BYTES = 16 * 1024 * 1024


class SandboxUnavailable(RuntimeError):
    """Raised instead of quietly running without isolation."""


@dataclass(frozen=True)
class RunResult:
    status: str  # ok | runtime_error | timeout | memory_limit | output_limit
    stdout: str
    stderr: str
    returncode: int | None
    seconds: float


@lru_cache(maxsize=1)
def _check_available() -> None:
    for tool in ("unshare", "prlimit"):
        if shutil.which(tool) is None:
            raise SandboxUnavailable(f"{tool} not found (it ships with util-linux)")
    r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SandboxUnavailable(
            "cannot create user+network namespaces (" + r.stderr.strip() + "). On Ubuntu 24.04 try "
            "`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`"
        )


def run_python(code: str, stdin: str = "", *, time_limit: float = 4.0, memory_mb: int = 1024) -> RunResult:
    _check_available()
    with tempfile.TemporaryDirectory(prefix="ps-sbx-") as tmp:
        d = Path(tmp)
        (d / "solution.py").write_text(code)
        (d / "in.txt").write_text(stdin)
        cmd = [
            "prlimit", f"--as={memory_mb * 2**20}", f"--cpu={int(time_limit) + 1}",
            f"--fsize={MAX_OUTPUT_BYTES}", "--core=0", "--",
            "unshare", "-rn", sys.executable, "-s", "-B", "solution.py",
        ]  # fmt: skip  (not -I: isolated mode ignores PYTHONHASHSEED, and the env below is already minimal)
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8", "HOME": tmp}
        timed_out = False
        with open(d / "in.txt") as fin, open(d / "out.txt", "wb") as fout, open(d / "err.txt", "wb") as ferr:
            t0 = time.monotonic()
            p = subprocess.Popen(cmd, cwd=d, stdin=fin, stdout=fout, stderr=ferr, env=env, start_new_session=True)
            try:
                p.wait(timeout=time_limit)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(p.pid, signal.SIGKILL)  # the whole session, not just the direct child
                p.wait()
            seconds = time.monotonic() - t0
        out = (d / "out.txt").read_bytes()[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")
        err = (d / "err.txt").read_bytes()[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")

    rc = p.returncode
    if timed_out or rc == -signal.SIGXCPU:
        status = "timeout"
    elif rc == 0:
        status = "ok"
    elif "[Errno 27]" in err:  # Python ignores SIGXFSZ, so a capped write surfaces as EFBIG
        status = "output_limit"
    elif "MemoryError" in err or rc == -signal.SIGKILL:  # SIGKILL we did not send: the OOM killer
        status = "memory_limit"
    else:
        status = "runtime_error"
    return RunResult(status, out, err, rc, round(seconds, 3))
