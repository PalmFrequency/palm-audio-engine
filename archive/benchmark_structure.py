from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from analyzers.structure import LoopSliceResult, extract_clean_loop
from core.audio_io import load_audio, save_audio, select_audio_file

# ==============================================================================
# Benchmark Reference Guide (What Good Looks Like & Why It Matters)
# ==============================================================================
# - Warm-up Pass: Excluded from both timers so Numba's JIT compilation overhead
#   does not unfairly penalize whichever analysis mode runs first.
# - Start / End Cut Drift: Typically 0 to ~200 samples (< 5 ms). Because both
#   modes snap to native 44.1 kHz zero-crossings at the end, small beat-frame
#   rounding differences often snap onto the exact same zero-crossing.
# - Seam Wrap Delta: < 0.005 (on a -1.0 to +1.0 float scale). Measures the
#   instantaneous voltage jump when the last sample wraps back to the first
#   sample. With edge micro-fades enabled, this reaches 0.000000.
# - Speedup Factor: Typically 2.0x to 3.5x faster. Downsampling the temporary
#   analysis buffer cuts STFT frame counts in half and skips high-frequency Mel
#   filterbank math above 11.025 kHz (where kicks and snares need less detail).
# ==============================================================================


def evaluate_seam_quality(audio_slice: np.ndarray) -> dict[str, float]:
    """Measures how clean the loop seam is when the end wraps back to the start.

    When an audio loop repeats seamlessly, the very last sample (`mono[-1]`) is
    played immediately before the very first sample (`mono[0]`). A large jump in
    amplitude across that boundary creates an audible click or pop.

    Args:
        audio_slice: 1D `(frames,)` or 2D `(frames, channels)` waveform array.

    Returns:
        A dictionary containing:
            - `start_abs_amp`: Absolute amplitude at the first sample (`0.0` is ideal).
            - `end_abs_amp`: Absolute amplitude at the final sample (`0.0` is ideal).
            - `wrap_delta`: Absolute sample-to-sample step across the wrap boundary.
    """
    # Convert stereo/multi-channel audio (axis = 1) to 1D mono so we evaluate
    # the combined boundary jump across channels.
    mono: np.ndarray = (
        np.mean(a = audio_slice, axis = 1) if audio_slice.ndim > 1 else audio_slice
    )

    start_amp: float = float(np.abs(mono[0]))
    end_amp: float = float(np.abs(mono[-1]))

    # Compute the instantaneous step size between the end of the loop and its start
    wrap_delta: float = float(np.abs(mono[0] - mono[-1]))

    return {
        "start_abs_amp": start_amp,
        "end_abs_amp": end_amp,
        "wrap_delta": wrap_delta,
    }


def benchmark_loop_extraction(
    filepath: Path,
    bars: int = 8,
    start_time_sec: float | None = None,
) -> None:
    from core.cli_progress import TerminalSpinner

    y: np.ndarray
    sr: int
    with TerminalSpinner(message = f"Loading '{filepath.name}'"):
        y, sr = load_audio(file_path = filepath, mono = False)

    with TerminalSpinner(message = "Warming up Numba JIT compiler"):
        warmup_samples: int = sr * 15
        _warmup_result: LoopSliceResult = extract_clean_loop(
            audio = y[:warmup_samples],
            sr = sr,
            bars = 4,
            analysis_sr = 22050,
        )

    # 1. Native Full-Resolution Run (analysis_sr = None)
    with TerminalSpinner(message = "Running Native (full sample rate) analysis"):
        t0_native: float = time.perf_counter()
        native_res: LoopSliceResult = extract_clean_loop(
            audio = y,
            sr = sr,
            bars = bars,
            start_time_sec = start_time_sec,
            analysis_sr = None,
        )
        native_ms: float = (time.perf_counter() - t0_native) * 1000.0

    # 2. Speed-Optimized Run (analysis_sr = 22050)
    with TerminalSpinner(message = "Running Fast (22050 Hz) analysis"):
        t0_fast: float = time.perf_counter()
        fast_res: LoopSliceResult = extract_clean_loop(
            audio = y,
            sr = sr,
            bars = bars,
            start_time_sec = start_time_sec,
            analysis_sr = 22050,
        )
        fast_ms: float = (time.perf_counter() - t0_fast) * 1000.0

    # Calculate speed, tempo, boundary drift, and seam quality metrics
    speedup: float = native_ms / fast_ms if fast_ms > 0.0 else 0.0
    detected_bpm_diff: float = abs(native_res.detected_bpm - fast_res.detected_bpm)
    clip_bpm_diff: float = abs(native_res.clip_bpm - fast_res.clip_bpm)

    start_drift_samples: int = abs(native_res.start_sample - fast_res.start_sample)
    end_drift_samples: int = abs(native_res.end_sample - fast_res.end_sample)
    start_drift_ms: float = (start_drift_samples / sr) * 1000.0
    end_drift_ms: float = (end_drift_samples / sr) * 1000.0

    native_seam: dict[str, float] = evaluate_seam_quality(
        audio_slice = native_res.audio_slice
    )
    fast_seam: dict[str, float] = evaluate_seam_quality(
        audio_slice = fast_res.audio_slice
    )

    # Print formatted comparison table
    header_title: str = f"=== Benchmark: {filepath.name} ({bars} bars @ {sr} Hz) ==="
    col_headers: str = f"{'Metric':<28} | {'Native (None)':<18} | {'Fast (22050 Hz)':<18}"
    divider: str = "-" * 70

    print(f"\n{header_title}")
    print(col_headers)
    print(divider)
    print(f"{'Execution Time':<28} | {native_ms:>14.1f} ms | {fast_ms:>14.1f} ms")
    print(f"{'Detected BPM':<28} | {native_res.detected_bpm:>17.2f} | {fast_res.detected_bpm:>17.2f}")
    print(f"{'Clip BPM':<28} | {native_res.clip_bpm:>17.2f} | {fast_res.clip_bpm:>17.2f}")
    print(f"{'Start Time (sec)':<28} | {native_res.start_time_sec:>17.4f} | {fast_res.start_time_sec:>17.4f}")
    print(f"{'End Time (sec)':<28} | {native_res.end_time_sec:>17.4f} | {fast_res.end_time_sec:>17.4f}")
    print(f"{'Loop Length (samples)':<28} | {len(native_res.audio_slice):>17d} | {len(fast_res.audio_slice):>17d}")
    print(f"{'Seam Wrap Delta (0=ideal)':<28} | {native_seam['wrap_delta']:>17.6f} | {fast_seam['wrap_delta']:>17.6f}")
    print(divider)
    print(f"Speedup Factor:          {speedup:.2f}x faster")
    print(f"Detected BPM Difference: {detected_bpm_diff:.2f} BPM")
    print(f"Clip BPM Difference:     {clip_bpm_diff:.2f} BPM")
    print(f"Start Cut Drift:         {start_drift_samples} samples ({start_drift_ms:.2f} ms)")
    print(f"End Cut Drift:           {end_drift_samples} samples ({end_drift_ms:.2f} ms)")

    # Export both loops so learners/producers can A/B test them in a DAW
    native_export_path: Path = Path("exports") / f"{filepath.stem}_native.wav"
    fast_export_path: Path = Path("exports") / f"{filepath.stem}_fast22k.wav"

    save_audio(file_path = native_export_path, audio = native_res.audio_slice, sr = sr)
    save_audio(file_path = fast_export_path, audio = fast_res.audio_slice, sr = sr)


if __name__ == "__main__":
    # --- User-Configurable Benchmark Parameters (Defaults) ---
    target_bars: int = 8
    target_start_sec: float | None = None  # e.g., 165.65 to target a specific timestamp

    chosen: Path | None = select_audio_file()
    if chosen:
        benchmark_loop_extraction(
            filepath = chosen,
            bars = target_bars,
            start_time_sec = target_start_sec,
        )