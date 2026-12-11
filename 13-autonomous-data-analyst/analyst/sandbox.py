"""Parent side of the code sandbox: a persistent worker process with a timeout, a memory cap and auto-restart.

Persistent, because loading pandas and the dataset takes about a second, and an autonomous run executes dozens of snippets.
"""

from __future__ import annotations

import json
import selectors
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from analyst import sandbox_worker
from analyst.sandbox_worker import check

WORKER = Path(sandbox_worker.__file__).resolve()


@dataclass
class ExecResult:
    ok: bool
    stdout: str = ""
    result: Any = None
    chart: Optional[dict] = None
    error: Optional[str] = None
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    def for_llm(self, limit: int = 3500) -> str:
        """What the analyst model sees after running code."""
        if not self.ok:
            return f"ERROR\n{self.error}\n" + (f"stdout before the error:\n{self.stdout[-800:]}" if self.stdout else "")
        parts = []
        if self.stdout.strip():
            parts.append(f"stdout:\n{self.stdout[-1500:]}")
        parts.append("result = " + (json.dumps(self.result)[:limit] if self.result is not None else "None (set `result`)"))
        if self.chart:
            parts.append(f"chart captured: {self.chart['kind']} '{self.chart['title']}'")
        return "\n".join(parts)


def _limit_memory(mb: int):
    def apply():  # runs in the child before exec
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (mb * 1024 * 1024, mb * 1024 * 1024))
        except (ImportError, ValueError, OSError):
            pass
    return apply


class Sandbox:
    def __init__(self, csv_path: str | Path, timeout_s: float = 20.0, memory_mb: int = 2048):
        self.csv_path = str(Path(csv_path).resolve())
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.workdir = tempfile.mkdtemp(prefix="analyst-sandbox-")
        self.restarts = 0

    def _start(self) -> None:
        self.proc = subprocess.Popen([sys.executable, "-I", str(WORKER), self.csv_path], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=self.workdir,
                                     preexec_fn=_limit_memory(self.memory_mb) if sys.platform != "win32" else None)
        ready = self._readline(60)
        if not ready or not json.loads(ready).get("ready"):
            self.close()
            raise RuntimeError("sandbox worker failed to start")

    def _readline(self, timeout: float) -> Optional[str]:
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            return self.proc.stdout.readline() if sel.select(timeout) else None
        finally:
            sel.close()

    def run(self, code: str) -> ExecResult:
        reason = check(code)  # refuse early, without a round trip
        if reason:
            return ExecResult(ok=False, error=f"Blocked: {reason}")
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(json.dumps({"code": code}) + "\n")
            self.proc.stdin.flush()
            line = self._readline(self.timeout_s)
            if not line:  # timeout, or the worker died (e.g. memory limit): kill it and start fresh next time
                self.close()
                self.restarts += 1
                return ExecResult(ok=False, error=f"Timeout or crash: the code did not finish within {self.timeout_s:.0f}s "
                                                  "(or exceeded the memory limit). Use vectorised pandas and smaller outputs.")
            return ExecResult(**json.loads(line))

    def close(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait(timeout=5)
            self.proc = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
