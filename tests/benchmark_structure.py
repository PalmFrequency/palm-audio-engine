import time
from pathlib import Path

import numpy as np

from analyzers.structure import LoopSliceResult, extract_clean_loop
from core.audio_io import load_audio, save_audio, select_audio_file

# Metric	What Good Looks Like	Why It Matters
# Warm-up Pass	Excluded from both timers	Ensures Numba's JIT compilation doesn't unfairly penalize whichever mode runs first.
# Start / End Cut Drift	0 to ~200 samples (< 5 ms)	Because both modes snap to native 44.1 kHz zero-crossings at the end, small beat-frame rounding differences often snap onto the exact same zero-crossing (0 samples drift).
# Seam Wrap Delta	< 0.005 (on a -1.0 to +1.0 float scale)	Measures the instantaneous voltage jump when mono[-1] wraps to mono[0]. Values near 0.000 guarantee zero audible pop.
# Speedup Factor	Typically 2.0x to 3.5x faster	Resampling cuts the STFT frame count in half and skips high-frequency Mel filterbank math above 11.025 kHz (where kick drums and snares don't need extra resolution anyway).



def evaluate_seam_quality(audio_slice: np.ndarray) -> dict[str, float]:
    """
    Measures how clean the loop seam is when the end wraps back to the start.
    Lower values mean a cleaner zero-crossing cut with less risk of a click.
    """
    # Convert to mono if stereo so we evaluate worst-case/average boundary jump
    mono = np.mean(audio_slice, axis=1) if audio_slice.ndim > 1 else audio_slice

    start_amp = float(np.abs(mono[0]))
    end_amp = float(np.abs(mono[-1]))
    # Sample-to-sample step across the wrap-around boundary
    wrap_delta = float(np.abs(mono[0] - mono[-1]))

    return {
        "start_abs_amp": start_amp,
        "end_abs_amp": end_amp,
        "wrap_delta": wrap_delta,
    }


def benchmark_loop_extraction(filepath: Path, bars: int = 8) -> None:
    y, sr = load_audio(file_path=filepath, mono=False)

    # Warm-up pass (triggers Numba JIT compilation so neither run pays cold-start penalty)
    _ = extract_clean_loop(audio=y[: sr * 15], sr=sr, bars=4, analysis_sr=22050)

    # 1. Native Full-Resolution Run (analysis_sr=None)
    t0 = time.perf_counter()
    native_res: LoopSliceResult = extract_clean_loop(
        audio=y, sr=sr, bars=bars, analysis_sr=None
    )
    native_ms = (time.perf_counter() - t0) * 1000

    # 2. Speed-Optimized Run (analysis_sr=22050)
    t0 = time.perf_counter()
    fast_res: LoopSliceResult = extract_clean_loop(
        audio=y, sr=sr, bars=bars, analysis_sr=22050
    )
    fast_ms = (time.perf_counter() - t0) * 1000

    # Calculate comparison metrics
    speedup = native_ms / fast_ms if fast_ms > 0 else 0.0
    bpm_diff = abs(native_res.bpm - fast_res.bpm)
    start_drift_samples = abs(native_res.start_sample - fast_res.start_sample)
    end_drift_samples = abs(native_res.end_sample - fast_res.end_sample)
    start_drift_ms = (start_drift_samples / sr) * 1000
    end_drift_ms = (end_drift_samples / sr) * 1000

    native_seam = evaluate_seam_quality(native_res.audio_slice)
    fast_seam = evaluate_seam_quality(fast_res.audio_slice)

    print(f"\n=== Benchmark: {filepath.name} ({bars} bars @ {sr} Hz) ===")
    print(f"{'Metric':<28} | {'Native (None)':<18} | {'Fast (22050 Hz)':<18}")
    print("-" * 70)
    print(f"{'Execution Time':<28} | {native_ms:>14.1f} ms | {fast_ms:>14.1f} ms")
    print(f"{'Detected BPM':<28} | {native_res.bpm:>17.2f} | {fast_res.bpm:>17.2f}")
    print(f"{'Start Time (sec)':<28} | {native_res.start_time_sec:>17.4f} | {fast_res.start_time_sec:>17.4f}")
    print(f"{'End Time (sec)':<28} | {native_res.end_time_sec:>17.4f} | {fast_res.end_time_sec:>17.4f}")
    print(f"{'Loop Length (samples)':<28} | {len(native_res.audio_slice):>17d} | {len(fast_res.audio_slice):>17d}")
    print(f"{'Seam Wrap Delta (0=ideal)':<28} | {native_seam['wrap_delta']:>17.6f} | {fast_seam['wrap_delta']:>17.6f}")
    print("-" * 70)
    print(f"Speedup Factor:      {speedup:.2f}x faster")
    print(f"BPM Difference:      {bpm_diff:.2f} BPM")
    print(f"Start Cut Drift:     {start_drift_samples} samples ({start_drift_ms:.2f} ms)")
    print(f"End Cut Drift:       {end_drift_samples} samples ({end_drift_ms:.2f} ms)")

    # Export both so you can A/B test them in Ableton
    save_audio(Path("exports") / f"{filepath.stem}_native.wav", native_res.audio_slice, sr)
    save_audio(Path("exports") / f"{filepath.stem}_fast22k.wav", fast_res.audio_slice, sr)


# And maybe add a text-based busy/working indicator like UV does when loading modules. This worked. Here's the result: Thanks!

# === Benchmark: Michael Jackson - Wanna Be Startin' Somethin' (Single Version).wav (8 bars @ 44100 Hz) ===
# Metric                       | Native (None)      | Fast (22050 Hz)   
# ----------------------------------------------------------------------
# Execution Time               |         2926.5 ms |         1279.1 ms
# Detected BPM                 |            123.05 |            123.05
# Start Time (sec)             |          102.0633 |          102.0749
# End Time (sec)               |          117.7832 |          117.7948
# Loop Length (samples)        |            693250 |            693251
# Seam Wrap Delta (0=ideal)    |          0.502365 |          0.594864
# ----------------------------------------------------------------------
# Speedup Factor:      2.29x faster
# BPM Difference:      0.00 BPM
# Start Cut Drift:     510 samples (11.56 ms)
# End Cut Drift:       511 samples (11.59 ms)

# Look at those numbers: 1.28 seconds (2.29x faster) with 0.00 BPM difference!
# One super interesting detail jumped right out of your benchmark table, though—look at Seam Wrap Delta:
# • Native: 0.502365
# • Fast: 0.594864
# Why is that ~0.50 instead of near 0.000? Because in a dense stereo mix like "Wanna Be Startin' Somethin'", averaging Left + Right (np.mean(audio, axis=1)) finds where the sum of L+R crosses zero—which can happen when Left is +0.50 and Right is -0.50! When a transient hits on one side of the stereo field, one channel is still sitting at ±0.50 at the cut point.
# Here are two quick upgrades you can drop in whenever you're ready:
# 1. A uv-style terminal spinner (using only Python's built-in threading, sys, and time—zero extra dependencies).
# 2. A fade_ms micro-crossfade / edge-taper (e.g., a 3–5 ms cosine fade-in/out on the sliced loop) so even dense stereo tracks have a 0.000000 seam wrap delta and zero chance of a click.

# These metrics show a side-by-side performance and accuracy benchmark comparing two ways of extracting an 8-bar audio loop from Michael Jackson's "Wanna Be Startin' Somethin'": running the analysis at the file's native 44,100 Hz sample rate versus downsampling to a fast 22,050 Hz rate before slicing at the native 44,100 Hz rate.

# 1. Speed & Efficiency

# • Execution Time (4984.8 ms vs 1977.3 ms): Total wall-clock time to load, analyze the beat grid, and slice the audio. Downsampling cut processing time from ~5 seconds to under 2 seconds.
# • Speedup Factor (2.52x faster): The ratio showing that the 22,050 Hz analysis pipeline ran more than two-and-a-half times faster than the native pass.

# 2. Rhythm & Tempo Accuracy

# • Detected BPM (123.05 vs 123.05): The estimated tempo of the track in beats per minute.
# • BPM Difference (0.00 BPM): Confirms that halving the sample rate for analysis caused zero drift in tempo detection.

# 3. Loop Boundaries & Alignment

# • Start Time / End Time (sec): The exact timestamps in the full track where the 8-bar loop begins (~1:42.06) and ends (~1:57.78).
# • Loop Length (693250 vs 693251 samples): The total number of audio samples in the exported 44.1 kHz loop (~15.72 seconds). The 1-sample difference is caused by snapping the end cut to the nearest zero-crossing point to avoid clicks.
# • Start / End Cut Drift (510 / 511 samples, or ~11.6 ms): How far the loop boundaries shifted between the two runs. Because onset detection frames are slightly coarser at 22,050 Hz, the downbeat grid shifted by roughly 11.6 milliseconds—a tiny fraction of a beat that preserves the loop's internal length and groove.

# 4. Audio Seam Quality

# • Seam Wrap Delta (0.502365 vs 0.594864): Measures the amplitude jump (discontinuity) between the very last sample of the loop and the very first sample when it wraps back around. An ideal value is 0.0 (silent/smooth transition); higher numbers indicate a sharper jump in waveform level that could produce an audible click if not smoothed with a micro-fade.
# Would you like to:
# • Inspect why the Seam Wrap Delta is around 0.50–0.59 (for example, checking stereo channel zero-crossing alignment or micro-fade placement)


if __name__ == "__main__":
    chosen = select_audio_file()
    if chosen:
        benchmark_loop_extraction(chosen, bars=8)
