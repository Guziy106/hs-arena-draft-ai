"""极简子进程管道：静默拉起严格只读 x64 ArenaDraftProbe.exe 并读取 JSON Lines。"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any


class ArenaProbeClient:
    def __init__(self, probe_exe: str | Path, interval_ms: int = 300) -> None:
        self.probe_exe = Path(probe_exe)
        self.interval_ms = max(50, int(interval_ms))
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_snapshot: dict[str, Any] = {"status": "starting"}
        self._version: int = 0

    def start(self) -> None:
        if not self.probe_exe.exists():
            raise FileNotFoundError(f"未找到只读探针程序：{self.probe_exe}")

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            [str(self.probe_exe), "--interval-ms", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw_line in self._proc.stdout:
            if self._stop_event.is_set():
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            with self._lock:
                self._latest_snapshot = data
                self._version += 1

        if not self._stop_event.is_set():
            with self._lock:
                self._latest_snapshot = {"status": "probe_exited"}
                self._version += 1

    def get_latest(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            return self._version, dict(self._latest_snapshot)

    def stop(self) -> None:
        self._stop_event.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
