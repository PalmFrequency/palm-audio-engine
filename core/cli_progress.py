"""Thread-safe, zero-dependency terminal spinner with optional progress tracking.

This module provides a context-managed CLI progress indicator (`TerminalSpinner`)
designed to run concurrently alongside CPU-bound tasks (such as audio decoding,
FFT spectral analysis, or candidate loop evaluation) without blocking the main
worker thread or flooding `stdout` with excessive terminal writes.

Architecture & Concurrency Model:
    - **Producer-Consumer Decoupling:** The main thread acts as the *producer*,
      performing heavy computation and occasionally calling `spinner.update(i, n)`
      to write two integers into shared memory. A lightweight daemon thread acts
      as the *consumer*, waking up on a fixed cadence (default: every 80ms) to
      read those counters and redraw a single terminal line in place using `\r`.
    - **Why Decouple Redraws from Loop Iterations?** If a loop evaluates 500
      audio slices in 1.5 seconds, writing to `sys.stdout` on every iteration
      introduces unnecessary I/O overhead and causes terminal flicker. Decoupling
      keeps `update()` down to a nanosecond-scale memory write while maintaining a
      smooth ~12.5 FPS animation.
    - **Thread Safety (`threading.Lock`):** Because the worker thread writes
      `_current` and `_total` while the background render thread reads them,
      a `threading.Lock` guarantees both values are read as a consistent snapshot
      (preventing torn reads such as `current=150, total=100` during resets).
"""

from __future__ import annotations

import itertools
import sys
import threading
import time
from types import TracebackType
from typing import Self


class TerminalSpinner:
    """Context manager displaying an animated CLI spinner, timer, and optional percentage.

    Operates in two automatic display modes depending on whether `update()` has
    been called:
        1. **Indeterminate Mode (default):** Used when total work units are unknown
           (e.g., reading a file from disk). Displays:
           `⠋ Loading 'track.wav'... [1.2s]`
        2. **Determinate Mode (after `update(current, total)`):** Used when a loop
           reports step counts. Displays:
           `⠋ Scanning all 8-bar candidates...  42.0% (84/200) [3.4s]`

    Example Usage:
        # Mode 1: Indeterminate elapsed timer
        with TerminalSpinner(message="Decoding audio"):
            y, sr = load_audio(filepath)

        # Mode 2: Determinate percentage via callback injection
        with TerminalSpinner(message="Evaluating candidates") as spinner:
            report = scan_loop_candidates(..., on_progress=spinner.update)
    """

    # Unicode Braille patterns provide smooth, compact 1-character rotation
    # in modern terminals (Windows Terminal, iTerm2, VS Code integrated terminal).
    _FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, message: str = "Working", interval_sec: float = 0.08) -> None:
        """Initializes spinner state without starting the background thread yet.

        Args:
            message: Descriptive label shown next to the spinner animation.
                Defaults to `"Working"`.
            interval_sec: Redraw interval in seconds for the background render
                thread. Defaults to `0.08` (80ms / ~12.5 frames per second).
        """
        self.message: str = message
        self.interval_sec: float = interval_sec

        # `_stop_event` coordinates clean shutdown between `__exit__` (main thread)
        # and `_spin` (background thread). Using `Event.wait(timeout)` instead of
        # `time.sleep(timeout)` allows `__exit__` to wake the thread immediately
        # when work finishes rather than waiting out the remaining 80ms slice.
        self._stop_event: threading.Event = threading.Event()

        # Mutex protecting shared progress state (`_current`, `_total`, `message`)
        # accessed across the main worker thread and the background render thread.
        self._lock: threading.Lock = threading.Lock()

        self._thread: threading.Thread | None = None
        self._start_time: float = 0.0
        self._current: int = 0
        self._total: int | None = None

    def update(self, current: int, total: int) -> None:
        """Thread-safely updates step counters from a running worker loop.

        Designed to be passed directly as a `Callable[[int, int], None]` callback
        into domain functions (e.g., `on_progress=spinner.update`) so the caller
        remains completely decoupled from `TerminalSpinner`.

        Args:
            current: Number of completed work units so far (0-indexed or 1-indexed).
            total: Total number of work units expected before completion.
        """
        with self._lock:
            self._current = current
            self._total = total

    def _format_status(self, frame: str, elapsed: float) -> str:
        """Builds the single-line carriage-return string for the current frame.

        Args:
            frame: Current Unicode spinner character from `_FRAMES`.
            elapsed: Wall-clock seconds elapsed since entering the `with` block.

        Returns:
            A `\r`-prefixed status string ready to write directly to `sys.stdout`.
        """
        with self._lock:
            current: int = self._current
            total: int | None = self._total
            msg: str = self.message

        if total is not None and total > 0:
            # Clamp percentage to [0.0, 100.0] in case a caller passes current > total.
            pct: float = max(0.0, min(100.0, (current / total) * 100.0))
            return (
                f"\r{frame} {msg}... "
                f"{pct:5.1f}% ({current}/{total}) [{elapsed:.1f}s]"
            )

        return f"\r{frame} {msg}... [{elapsed:.1f}s]"

    def _spin(self) -> None:
        """Background daemon worker that periodically redraws the terminal line.

        Runs inside `self._thread`. Uses `time.perf_counter()` (monotonic high-res
        clock) rather than `time.time()` so system clock adjustments never skew
        the elapsed duration readout.
        """
        for frame in itertools.cycle(self._FRAMES):
            if self._stop_event.is_set():
                break

            elapsed: float = time.perf_counter() - self._start_time
            sys.stdout.write(self._format_status(frame, elapsed))
            sys.stdout.flush()

            # Block for up to `interval_sec`, returning immediately if `__exit__`
            # calls `_stop_event.set()`.
            self._stop_event.wait(self.interval_sec)

    def __enter__(self) -> Self:
        """Starts the monotonic timer and spawns the background daemon thread.

        Setting `daemon=True` guarantees that if the main process terminates
        abruptly (e.g., `os._exit`), the background spinner thread will never
        hang Python shutdown.

        Returns:
            The active `TerminalSpinner` instance (`as spinner`).
        """
        self._start_time = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stops the spinner thread cleanly and prints the final completion line.

        Args:
            exc_type: Exception class if an error occurred inside the `with` block,
                otherwise `None`.
            exc_val: Exception instance if raised, otherwise `None`.
            exc_tb: Traceback object if raised, otherwise `None`.
        """
        # Signal the render loop to exit and wait for the final write to finish
        # so the completion line is never overwritten by a stray spinner frame.
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

        elapsed: float = time.perf_counter() - self._start_time
        status_icon: str = "✓" if exc_type is None else "✗"

        # Trailing spaces overwrite any leftover characters from longer determinate
        # lines (e.g., `100.0% (200/200) [4.2s]`) when collapsing to the final summary.
        sys.stdout.write(
            f"\r{status_icon} {self.message} ({elapsed:.2f}s)                    \n"
        )
        sys.stdout.flush()
