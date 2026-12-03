from __future__ import annotations

import sys
import threading
import time
from types import TracebackType
from typing import Self


class TerminalSpinner:
    """Lightweight uv-style terminal spinner with live elapsed time feedback.

    Usage:
        with TerminalSpinner(message = "Analyzing beat grid"):
            result = extract_clean_loop(...)
    """

    def __init__(self, message: str = "Working", interval_sec: float = 0.08) -> None:
        self.message: str = message
        self.interval_sec: float = interval_sec
        self._frames: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
        self._stop_event: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time: float = 0.0

    def _animate(self) -> None:
        frame_idx: int = 0
        while not self._stop_event.is_set():
            elapsed: float = time.perf_counter() - self._start_time
            frame: str = self._frames[frame_idx % len(self._frames)]
            sys.stdout.write(f"\r{frame} {self.message}... ({elapsed:.1f}s)")
            sys.stdout.flush()
            frame_idx += 1
            self._stop_event.wait(timeout = self.interval_sec)

    def __enter__(self) -> Self:
        self._start_time = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target = self._animate, daemon = True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

        elapsed_ms: float = (time.perf_counter() - self._start_time) * 1000.0
        status_icon: str = "✔" if exc_type is None else "✖"
        # Overwrite the spinner line cleanly with final completion status
        sys.stdout.write(f"\r{status_icon} {self.message} ({elapsed_ms:.1f} ms)\n")
        sys.stdout.flush()
