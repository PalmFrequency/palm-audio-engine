from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

# Key Design Details
#
# - Mono & Stereo Safe (audio[..., clean_start:clean_end]): Works seamlessly 
#   whether your core/audio_io.py returns a 1D mono array (220500,) or a 2D 
#   stereo array (2, 220500).
# - Downbeat Phase Alignment: librosa.beat.beat_track finds individual 
#   quarter-note beats, not bar boundaries. _estimate_downbeat_offset groups 
#   beats into sets of 4 and picks the phase with the highest cumulative 
#   transient energy so your loop starts cleanly on Beat 1 rather than Beat 3.
# - Drop/Groove Selection (prefer_high_energy=True): Instead of blindly 
#   grabbing bars 1–8 (which is often a sparse ambient intro), it scans 
#   candidate windows and locks onto the section with the highest RMS energy.
# - Zero-Crossing Snap: Uses a ~12ms search window (sr * 0.012) around the
#   exact grid boundary to find where the amplitude crosses 0.0, eliminating 
#   pops when the loop repeats.
# 
# Ready to wire this into the next module, or would you like to test it first?
# - Harmonic/Key & Chord Extraction (analyzers/harmony.py)
# - Low-End / Punchy Bass Analyzer (analyzers/bass.py)
# - Exporting the sliced loop back to a .wav file via core/audio_io.py


@dataclass
class LoopSliceResult:
    """Data container for the extracted audio loop and its rhythmic metadata."""
    audio_slice: np.ndarray
    bpm: float
    bars: int
    start_sample: int
    end_sample: int
    start_time_sec: float
    end_time_sec: float


def find_nearest_zero_crossing(audio: np.ndarray, target_sample: int, search_window: int = 512) -> int:
    """
    Finds the sample index closest to `target_sample` where the waveform crosses zero.
    If audio is multi-channel (stereo), it evaluates the mono-summed signal for phase safety.
    """
    # Average across axis=1 (channels) instead of axis=0 (frames)
    eval_signal = np.mean(a = audio, axis = 1) if audio.ndim > 1 else audio

    total_samples = len(eval_signal)

    start_idx = max(0, target_sample - search_window)
    end_idx = min(total_samples - 1, target_sample + search_window)

    if start_idx >= end_idx:
        return int(np.clip(a = target_sample, a_min = 0, a_max = total_samples - 1))

    window = eval_signal[start_idx:end_idx]
    zero_crossings = np.where(librosa.zero_crossings(y = window, pad = False))[0]
    # ensure zero_crossings = np.where(librosa.zero_crossings(window, pad=False))[0] 
    # extracts the 1D index array from np.where.

    if len(zero_crossings) == 0:
        return int(np.clip(a = target_sample, a_min = 0, a_max = total_samples - 1))

    # Map local window indices back to global audio sample indices
    global_crossings = zero_crossings + start_idx
    closest_idx = global_crossings[np.argmin(np.abs(global_crossings - target_sample))]
    
    return int(closest_idx)


def _estimate_downbeat_offset(onset_env: np.ndarray, beat_frames: np.ndarray, beats_per_bar: int = 4) -> int:
    """
    Identifies which beat index (0, 1, 2, or 3) corresponds to the strongest 
    rhythmic downbeat (Beat 1) by summing onset strength across bar groupings.
    """
    if len(beat_frames) < beats_per_bar:
        return 0

    beat_strengths = onset_env[beat_frames]
    phase_scores = [
        np.sum(beat_strengths[phase::beats_per_bar])
        for phase in range(beats_per_bar)
    ]
    return int(np.argmax(a = phase_scores))


def extract_clean_loop(
    audio: np.ndarray,
    sr: int,
    bars: int = 8,
    beats_per_bar: int = 4,
    prefer_high_energy: bool = True,
    analysis_sr: int | None = 22050,
) -> LoopSliceResult:
    """
    Analyzes tempo and beat grid, selects a clean 4-, 8-, or 16-bar section,
    and snaps boundaries to zero-crossings to prevent clicks.

    Args:
        audio: 1D (frames,) or 2D (frames, channels) float32 numpy array.
        sr: Native sample rate in Hz (e.g., 44100 or 48000).
        bars: Desired loop length in bars (4, 8, or 16).
        beats_per_bar: Time signature numerator (default 4 for 4/4 electronic/pop).
        prefer_high_energy: If True, picks the loudest section rather than the first bar.
        analysis_sr: Optional lower sample rate (e.g., 22050) for fast beat tracking.
                     Pass None to analyze at the full native sample rate.
                     Final zero-crossing snap and slice always use native `sr`.

    Returns:
        LoopSliceResult containing the sliced waveform and timing metadata.
    """
    if bars not in (4, 8, 16):
        raise ValueError("Loop length `bars` must be 4, 8, or 16.")

    # Average across axis=1 (channels) so librosa gets a 1D (frames,) array
    mono_audio = \
        np.mean(a = audio, axis = 1) if audio.ndim > 1 else audio

    # Optional speed optimization: downsample only the analysis buffer
    if analysis_sr is not None and analysis_sr < sr:
        work_audio = librosa.resample(
            y = mono_audio, 
            orig_sr = sr, 
            target_sr = analysis_sr)
        work_sr = analysis_sr
        sr_scale = sr / analysis_sr
    else:
        work_audio = mono_audio
        work_sr = sr
        sr_scale = 1.0

    # 1. Compute onset envelope and track beats (use work_audio and work_sr!)
    onset_env = librosa.onset.onset_strength(
        y=work_audio,
        sr=work_sr,
    )
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=work_sr,
    )
    bpm = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)


    # 2. Align to the downbeat grid (Beat 1 of every bar)
    downbeat_phase = _estimate_downbeat_offset(onset_env, beat_frames, beats_per_bar)
    downbeat_frames = beat_frames[downbeat_phase::beats_per_bar]
    downbeat_work_samples = librosa.frames_to_samples(downbeat_frames)

    if len(downbeat_work_samples) <= bars:
        raise ValueError(
            f"Audio is too short to extract a {bars}-bar loop "
            f"(only {len(downbeat_work_samples)} downbeats detected)."
        )


    # 3. Select the starting downbeat (index into work_audio, not mono_audio!)
    max_start_bar_idx = len(downbeat_work_samples) - bars - 1

    if prefer_high_energy and max_start_bar_idx > 0:
        best_bar_idx = 0
        highest_rms = -1.0

        for i in range(max_start_bar_idx + 1):
            cand_start = downbeat_work_samples[i]
            cand_end = downbeat_work_samples[i + bars]
            segment = work_audio[cand_start:cand_end]
            rms = float(np.sqrt(np.mean(segment ** 2)))

            if rms > highest_rms:
                highest_rms = rms
                best_bar_idx = i
        start_bar_idx = best_bar_idx
    else:
        start_bar_idx = 1 if max_start_bar_idx >= 1 else 0

    # Map sample indices back to native sample rate
    raw_start_sample = int(round(number=downbeat_work_samples[start_bar_idx] * sr_scale))
    raw_end_sample = int(round(number=downbeat_work_samples[start_bar_idx + bars] * sr_scale))


    # 4. Snap cut points to nearest zero-crossings (within ~11ms window at 44.1kHz)
    snap_window = int(sr * 0.012)
    clean_start = find_nearest_zero_crossing(audio, target_sample = raw_start_sample, search_window = snap_window)
    clean_end = find_nearest_zero_crossing(audio, target_sample = raw_end_sample, search_window = snap_window)

    # Slice preserving original channel dimensions (1D or 2D)
    # Slice along the first axis (frames), preserving channels if 2D
    sliced_audio = audio[clean_start:clean_end]

    return LoopSliceResult(
        audio_slice = sliced_audio,
        bpm = round(number = bpm, ndigits = 2),
        bars = bars,
        start_sample = clean_start,
        end_sample = clean_end,
        start_time_sec = round(number = clean_start / sr, ndigits = 4),
        end_time_sec = round(number = clean_end / sr, ndigits = 4),
    )


if __name__ == "__main__":
    import sys
    import time

    from core.audio_io import load_audio, save_audio, select_audio_file

    filepath = Path(sys.argv[1]) if len(sys.argv) > 1 else select_audio_file()
    if not filepath:
        print("No file selected.")
        sys.exit(0)

    y, sr = load_audio(file_path = filepath, mono = False)

    t0 = time.perf_counter()
    result = extract_clean_loop(audio = y, sr = sr, bars = 8, analysis_sr = 22050)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Export next to an `exports/` folder in your project root for quick auditioning
    export_name = f"{filepath.stem}_{result.bars}bar_{int(round(number = result.bpm))}bpm.wav"
    export_path = Path("exports") / export_name
    save_audio(file_path = export_path, audio = result.audio_slice, sr = sr)

    print(f"Detected BPM: {result.bpm} (Analyzed in {elapsed_ms:.1f} ms)")
    print(f"Extracted {result.bars}-bar loop: {result.start_time_sec}s -> {result.end_time_sec}s")
    print(f"Slice shape: {result.audio_slice.shape}, dtype: {result.audio_slice.dtype}")
    print(f"Saved loop to: {export_path.resolve()}")