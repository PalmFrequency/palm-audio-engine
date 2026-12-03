from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

# Need to focus this for a genre first
# Need to describe workflow/recipe


# Input track
# Analysis mode
# Specify length in bars
# Scan entire track and identify every potential start point for a loop
# Quantify the energy and balance (starts and  ends on similar note and volume) properties across the clip.


# Core Elements of a Strong Loop

# • Groove and Pocket: A loop needs forward motion and rhythmic interplay rather than just clean sounds. Off-beat basslines, swung hats, and micro-timing variations lock into the four-on-the-floor kick.
# • Clean Loop Seams: Cuts should align cleanly with zero-crossings or use subtle micro-fades so the loop repeats without clicks, pops, or abrupt transient clipping.
# • Sub-Genre Fit: Afro house favors organic movement and percussion interplay, tech house leans on punch and repetition, and melodic or deep styles need harmonic space.
# • Frequency & Space Balance: Keep low-end elements focused and mono-compatible below 120 Hz, and leave mid-range and stereo space open so vocals, chords, or leads do not clash.
# • Subtle Variation: Small changes in velocity, filter movement, or turnaround hits at the end of a 4- or 8-bar cycle keep a repeating loop hypnotic rather than static.
# For more production workflows, Loopmasters covers sidechaining, stereo width, and bus compression, while Born To Produce breaks down foundational bass and drum groove building.
# This walkthrough demonstrates turning a house loop into a fuller groove using filter automation, reverb, and kick sidechaining:

# Different house sub-genres prioritize distinct rhythmic pockets, sound palettes, and arrangement densities to make a loop work.

# House Loop Variations by Sub-Genre


# Sub-Genre Groove & Swing Low-End & Kick Top-End & Texture Loop Length & Evolution
# Deep House Moderate to heavy 16th-note swing (55%–62%) for a laid-back, hypnotic pocket Warm, rounded sub-bass; soft-transient, muffled kick Lush, filtered 7th/9th chord stabs, dusty vinyl crackle, subtle shaker loops 8 to 16 bars; relies on slow filter sweeps and chord turnaround variations
# Progressive House Straight or very light swing; driving, forward-leaning momentum Rolling, sidechained mid-bass layered over a clean sub and punchy kick Wide stereo arps, atmospheric pads, crisp off-beat open hats 16 to 32 bars; built for gradual tension, automation, and layering
# Tech House Tight, syncopated 16th-note bounce with heavy micro-timing on percussion Short, punchy kick; percussive, resonant basslines acting as a lead hook Minimalist, dry hats, vocal chops, and snappy rimshots or claps 4 to 8 bars; relies on tight call-and-response and bar-4/8 drum fills
# Classic / Chicago House Raw, machine-driven swing (MPC or TR-909 style) with loose human feel Boomy 909 kick; bouncy, melodic FM or organ-style basslines Bright, raw 909 hats, piano riffs, and soulful disco-sampled stabs 4 to 8 bars; energetic repetition with abrupt muting or drum dropouts
# Afro House Polyrhythmic 3-over-2 syncopation and organic, unquantized percussion Deep, sustained sub-bass; warm, round kick with less high-end click Shakers, congas, djembes, wooden marimbas, and chant-style vocal loops 8 to 16 bars; driven by interlocking percussion layers rather than synths
# Minimal / Microhouse Subtle, glitchy micro-grooves with off-grid ghost hits and extreme space Deep, clean sine-wave sub; tight, clicky low-end kick Tiny percussive clicks, foley textures, short reverb tails, sparse stabs 8 to 16 bars; focuses on tiny timbral shifts and negative space
# Melodic House Smooth, steady pulse with gentle syncopation in the mid-range Sustained, warm bass notes following emotional chord progressions Emotive synth leads, organic plucks, airy pads, and soft top percussion 16 bars; structured around harmonic movement and subtle counter-melodies


# Key Takeaways for Loop Design

# • Layer Density: Minimal and Deep loops thrive on discrete, uncluttered layers where every hit has room to breathe, whereas Progressive and Afro loops rely on interlocking rhythmic or harmonic textures.
# • Boundary Behavior: Short, punchy genres (Tech, Classic) can loop seamlessly at 4 bars with a simple snare/hat turnaround, while harmonic genres (Deep, Progressive, Melodic) usually need 8 to 16 bars so chord voicings or filter movements resolve naturally.
# Would you like to dive deeper into:
# • Drum programming patterns (exact 16th-note placements for a specific sub-genre)
# • Loop slicing & extraction rules (how bar length and transient alignment shift across these styles)
# • Ableton Live rack setups for quick sub-genre sketching

# Techno loops shift the focus from soulful swing and chord progressions to relentless mechanical drive, timbral tension, and low-end rumble.

# Techno Loop Variations by Sub-Genre


# Sub-Genre Groove & Rhythm Low-End & Kick Top-End & Texture Loop Length & Evolution
# Minimal / Dub Techno Sparse, hypnotic 16th-note pulse with subtle polyrhythmic ghost hits Deep, clean sine-wave sub; soft, rounded kick with minimal click Filtered minor chord stabs soaked in tape delay, vinyl hiss, crisp micro-hats 8 to 16 bars; driven by slow delay feedback, filter modulation, and negative space
# Melodic Techno Driving, straight 16th-note momentum with occasional syncopated percussion Rolling, sustained sub-bass; punchy, mid-focused kick with clean separation Wide stereo arpeggios, emotive saw/FM leads, atmospheric pads, crisp off-beat hats 16 to 32 bars; structured around harmonic builds, filter sweeps, and melodic resolution
# Peak-Time / Driving Techno Relentless, quantized straight 16th-note grid built for maximum forward energy Heavy, distorted 909 kick paired with a sidechained, low-passed reverb rumble Aggressive synth stabs, metallic percussion, white noise sweeps, sharp ride cymbals 4 to 8 bars; relies on call-and-response synth hooks and bar-4/8 snare rolls
# Hypnotic / Raw Techno Polyrhythmic, interlocking 3-over-4 or 5-over-4 sequencer patterns Tight, punchy kick; dark, modulated low-mid bass pulse rather than a melodic bassline Atmo-drones, resonant modular bleeps, gritty drum machine hats, subtle industrial noise 4 to 8 bars; repetitive by design, evolving via tiny parameter tweaks (decay, FM, cutoff)
# Hard / Industrial Techno Fast, aggressive, straight-ahead propulsion with heavy off-beat accenting Overdriven, clipped kick with massive sub-tail and heavy distortion Metallic clangs, screeches, bit-crushed textures, harsh ride patterns, distorted claps 4 to 8 bars; high-intensity repetition punctuated by abrupt dropouts and impact hits
# Detroit Techno Soulful, machine-funk syncopation with loose, unquantized drum machine feel Warm, punchy 909 kick; melodic, funky analog synth basslines Lush sci-fi string pads, bright 909 open hats, jazzy chord stabs, crisp claps 8 to 16 bars; blends mechanical rhythm with expressive, human-played synth phrasing
# Acid Techno Energetic, driving straight 16ths anchored by a squelchy, accented 303 pattern Punchy, mid-heavy kick; low-end space carved out to let the 303 resonance cut through Tweaked TB-303 basslines (cutoff, resonance, accent, slide), raw 909 rides and snares 4 to 8 bars; built around continuous real-time filter and envelope modulation


# Key Takeaways for Techno Loop Design

# • The "Rumble" Factor: Unlike house—which relies on distinct bass notes—many modern techno styles (Peak-Time, Hypnotic, Hard) generate their low-end groove by sending the kick through a short reverb, distortion, and low-pass filter to create a continuous, rolling sub-bass rumble.
# • Timbral over Harmonic: Except for Melodic and Detroit styles, techno loops rarely rely on chord changes. Instead, a 4-bar loop stays engaging through subtle, continuous changes in filter cutoff, decay length, and saturation.
# • Discrete Layering: Hypnotic and Dub techno thrive on minimal, distinct elements—often just a kick/rumble, one off-beat hat, a polyrhythmic percussion hit, and a single modulated synth voice—leaving massive room for reverb tails to breathe.
# Would you like to explore:
# How to build a techno kick-rumble chain in Ableton LivePolyrhythmic sequencer setups (3-over-4 or 5-over-4 patterns for hypnotic loops)Automated loop-slicing adjustments for handling kick-rumble tails without seam clicks


@dataclass
class LoopSliceResult:
    """Data container holding an extracted audio loop and its rhythmic metadata.

    Attributes:
        audio_slice: The sliced waveform array. Shape is `(frames,)` for mono
            or `(frames, channels)` for stereo/multi-channel audio.
        detected_bpm: Global tempo estimate across the full source audio reported
            by `librosa.beat.beat_track`, rounded to 2 decimal places.
        clip_bpm: Exact tempo in beats per minute calculated directly from the
            sliced loop's final sample duration, rounded to 2 decimal places
            (matches DAW Auto-Warp Seg. BPM, such as in Ableton Live).
        bars: The requested loop length in musical bars (e.g., 4, 8, or 16).
        start_sample: The exact sample index in the original audio where the loop begins.
        end_sample: The exact sample index in the original audio where the loop ends.
        start_time_sec: Start timestamp in seconds, rounded to 4 decimal places.
        end_time_sec: End timestamp in seconds, rounded to 4 decimal places.
    """

    audio_slice: np.ndarray
    detected_bpm: float
    clip_bpm: float
    bars: int
    start_sample: int
    end_sample: int
    start_time_sec: float
    end_time_sec: float


def find_nearest_zero_crossing(
    audio: np.ndarray,
    target_sample: int,
    search_window: int = 512,
) -> int:
    """Finds the sample index closest to `target_sample` where amplitude crosses zero.

    Cutting an audio waveform at a non-zero amplitude creates a sudden vertical
    step in speaker cone displacement, which is heard as an audible click or pop.
    This function searches a small window around the rhythmic grid boundary to
    find a quiet zero-crossing point.

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` audio array.
        target_sample: The ideal sample index calculated from the beat grid.
        search_window: Number of samples to search before and after `target_sample`.
            Defaults to 512 samples (~11.6 ms at 44.1 kHz).

    Returns:
        The integer sample index of the closest zero-crossing, or the clamped
        `target_sample` if no zero-crossing exists inside the search window.
    """
    # If stereo/multi-channel (2D), average across channels (axis = 1) into a 1D mono
    # signal so we evaluate phase safety across both left and right channels together.
    eval_signal: np.ndarray = (
        np.mean(a = audio, axis = 1) if audio.ndim > 1 else audio
    )

    total_samples: int = len(eval_signal)

    # Define safe search boundaries so we never index outside the array
    start_idx: int = max(0, target_sample - search_window)
    end_idx: int = min(total_samples - 1, target_sample + search_window)

    # Guardrail: If the search window is invalid or empty, return a safe clamped index
    if start_idx >= end_idx:
        clamped_fallback: int = int(
            np.clip(a = target_sample, a_min = 0, a_max = total_samples - 1)
        )
        return clamped_fallback

    # Extract the local neighborhood around our target cut point
    window: np.ndarray = eval_signal[start_idx:end_idx]

    # librosa.zero_crossings returns a boolean array; np.where(...)[0] extracts the
    # 1D integer indices where the waveform changes sign (+ to - or - to +).
    crossing_mask: np.ndarray = librosa.zero_crossings(y = window, pad = False)
    zero_crossings: np.ndarray = np.where(crossing_mask)[0]

    # If the section is completely silent or DC-offset with no crossings, return target
    if len(zero_crossings) == 0:
        clamped_target: int = int(
            np.clip(a = target_sample, a_min = 0, a_max = total_samples - 1)
        )
        return clamped_target

    # Convert local window indices back into global audio sample indices
    global_crossings: np.ndarray = zero_crossings + start_idx

    # Compute distance from every zero-crossing to our ideal grid sample,
    # then pick the index with the smallest absolute distance.
    distances: np.ndarray = np.abs(global_crossings - target_sample)
    nearest_position: int = int(np.argmin(a = distances))
    closest_idx: int = int(global_crossings[nearest_position])

    return closest_idx


def _estimate_downbeat_offset(
    onset_env: np.ndarray,
    beat_frames: np.ndarray,
    beats_per_bar: int = 4,
) -> int:
    """Identifies which beat index (0, 1, 2, or 3) corresponds to Beat 1 (the downbeat).

    `librosa.beat.beat_track` detects quarter-note pulses, not bar lines.
    In 4/4 dance and pop music, Beat 1 typically carries stronger percussive
    energy (kick + crash/bass) than Beats 2, 3, or 4. By testing all 4 possible
    starting offsets and summing their onset strengths across the track, we
    align the loop to Beat 1 rather than starting mid-bar on Beat 3.

    Args:
        onset_env: 1D array representing percussive onset strength over time frames.
        beat_frames: 1D array of frame indices where individual beats occur.
        beats_per_bar: Time signature numerator (default 4 for 4/4 time).

    Returns:
        An integer offset (`0` through `beats_per_bar - 1`) pointing to the first
        detected downbeat in `beat_frames`.
    """
    if len(beat_frames) < beats_per_bar:
        return 0

    # Look up the transient energy score at every detected beat frame
    beat_strengths: np.ndarray = onset_env[beat_frames]

    # Slice every Nth beat starting at each phase (0, 1, 2, 3) and sum its energy
    phase_scores: list[float] = [
        float(np.sum(beat_strengths[phase::beats_per_bar]))
        for phase in range(beats_per_bar)
    ]

    best_phase: int = int(np.argmax(a = phase_scores))
    return best_phase


def apply_edge_micro_fade(
    audio: np.ndarray,
    sample_rate: int,
    apply_fade: bool = True,
    fade_ms: float = 3.0,
) -> np.ndarray:
    """Applies a symmetric cosine (S-curve) micro-fade to the start and end edges.

    Even when cuts are snapped to zero-crossings, stereo channels may not cross
    zero at the exact same sample, or a steep waveform slope at the boundary can
    still produce a subtle click when the loop wraps around. A 2–5 ms cosine fade
    anchors both ends smoothly to 0.0 without dulling the initial Beat 1 transient.

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` floating-point NumPy array.
        sample_rate: Sample rate of `audio` in Hz (e.g., 44100).
        apply_fade: If False, returns an unmodified copy of `audio`. Defaults to True.
        fade_ms: Duration of the fade-in and fade-out in milliseconds. Defaults to 3.0.

    Returns:
        A new NumPy array with the same shape and dtype as `audio`, with smooth
        zero-anchored edges when `apply_fade` is True.

    Raises:
        ValueError: If `audio` is not 1D or 2D, `sample_rate <= 0`, or `fade_ms < 0`.
    """
    # Key Design Details
    # • Mono & Stereo Broadcasting: Checking faded.ndim == 2 reshapes the 1D fade envelope (fade_samples,) into (fade_samples, 1) so NumPy automatically multiplies both Left and Right (or any N) channels simultaneously.
    # • Cosine S-Curve Envelope: Unlike a linear ramp (which has a sharp corner where the slope changes), \(0.5 \cdot (1 - \cos(\theta))\) starts and ends with a flat zero derivative, preventing subtle high-frequency artifacts on sub-bass transients.
    # • Dtype & Immutability Safety: Copies the buffer before modifying and casts back to audio.dtype (so float32 buffers stay float32 instead of silently upcasting to float64).
    # • Short-Clip Guardrail: Clamps fade_samples to num_samples // 2 so even tiny test slices won't crash or overlap their fade regions.

    if audio.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D (mono) or 2D (multi-channel) audio array, got shape {audio.shape}."
        )
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
    if fade_ms < 0:
        raise ValueError(f"fade_ms must be non-negative, got {fade_ms}.")

    # Work on a copy so caller buffers are never mutated in place
    faded: np.ndarray = audio.copy()

    if not apply_fade or fade_ms == 0.0 or faded.shape[0] == 0:
        return faded

    num_samples: int = int(faded.shape[0])
    raw_fade_samples: int = round((fade_ms / 1000.0) * sample_rate)

    # Guardrail: Clamp fade length to half the clip so fade-in and fade-out never overlap
    fade_samples: int = min(raw_fade_samples, num_samples // 2)
    if fade_samples < 2:
        return faded

    # Generate a half-cosine S-curve: 0.5 * (1 - cos(theta)) ramps smoothly from 0.0 -> 1.0
    # with zero slope (flat derivative) at both ends, avoiding high-frequency clicks.
    phase: np.ndarray = np.linspace(
        start = 0.0,
        stop = np.pi,
        num = fade_samples,
        dtype = np.float64,
    )
    fade_in: np.ndarray = 0.5 * (1.0 - np.cos(phase))
    fade_out: np.ndarray = fade_in[::-1]

    # If audio is 2D (frames, channels), reshape 1D envelope (N,) -> (N, 1) so NumPy
    # broadcasts the fade across all channels simultaneously.
    if faded.ndim == 2:
        fade_in = fade_in[:, np.newaxis]
        fade_out = fade_out[:, np.newaxis]

    # Multiply edges and cast back to original dtype (e.g., float32 stays float32)
    orig_dtype: Any = faded.dtype
    faded[:fade_samples] = (faded[:fade_samples] * fade_in).astype(orig_dtype)
    faded[-fade_samples:] = (faded[-fade_samples:] * fade_out).astype(orig_dtype)

    return faded


def extract_clean_loop(
    audio: np.ndarray,
    sr: int,
    bars: int = 8,
    start_time_sec: float | None = None,
    beats_per_bar: int = 4,
    prefer_high_energy: bool = True,
    analysis_sr: int | None = 22050,
    apply_micro_fade: bool = True,
    micro_fade_ms: float = 3.0,
) -> LoopSliceResult:
    """Analyzes tempo and beat grid, extracts a clean loop, and smooths its edges.

    Workflow:
        1. Downmixes stereo to mono (and optionally downsamples to `analysis_sr`)
           for fast tempo and onset analysis.
        2. Tracks beats and aligns them to Beat 1 downbeats.
        3. Scans candidate N-bar windows to pick the highest-energy section (or
           the first full bar if `prefer_high_energy` is False).
        4. Maps boundaries back to native `sr` and snaps to nearest zero-crossings.
        5. Slices the native audio and applies a symmetric micro-fade at both ends.

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` floating-point NumPy array.
        sr: Native sample rate of `audio` in Hz (e.g., 44100 or 48000).
        bars: Desired loop length in bars. Must be `4`, `8`, or `16`. Defaults to `8`.
        start_time_sec: Optional start time in seconds for the loop. Defaults to None 
            and a high-energy section is selected.
        beats_per_bar: Time signature numerator. Defaults to `4` (4/4 time).
        prefer_high_energy: If True, picks the loudest RMS section (typically the
            drop or main groove) rather than the quiet intro. Defaults to True.
        analysis_sr: Optional lower sample rate (e.g., `22050`) for ~2.5x faster
            beat tracking. Pass None to analyze at full native sr. Final slicing
            always occurs at full native sr. Defaults to 22050.
            apply_micro_fade: Whether to apply an edge cosine micro-fade to eliminate
            any residual seam-wrap clicks. Defaults to True.
            micro_fade_ms: Duration of the edge micro-fade in milliseconds. Defaults to 3.0.
    Returns:
        A LoopSliceResult dataclass containing the sliced audio and timing metadata.

    Raises:
        ValueError: If bars is not 4, 8, or 16, or if the audio is too short to
        contain the requested number of bars.
    """
    if bars not in (4, 8, 16):
        raise ValueError("Loop length bars must be 4, 8, or 16.")

    # Convert stereo (frames, channels) to 1D mono (frames,) for librosa analysis
    mono_audio: np.ndarray = (
        np.mean(a = audio, axis = 1) if audio.ndim > 1 else audio
    )

    # Optional speed optimization: downsample only the temporary analysis buffer
    work_audio: np.ndarray
    work_sr: int
    sr_scale: float

    if analysis_sr is not None and analysis_sr < sr:
        work_audio = librosa.resample(
            y = mono_audio,
            orig_sr = sr,
            target_sr = analysis_sr,
        )
        work_sr = analysis_sr
        sr_scale = sr / analysis_sr
    else:
        work_audio = mono_audio
        work_sr = sr
        sr_scale = 1.0

    # 1. Compute percussive onset envelope and track quarter-note beat positions
    onset_env: np.ndarray = librosa.onset.onset_strength(
        y = work_audio,
        sr = work_sr,
    )

    tempo_result: np.ndarray | float
    beat_frames: np.ndarray
    tempo_result, beat_frames = librosa.beat.beat_track(
        onset_envelope = onset_env,
        sr = work_sr,
    )

    # librosa >= 0.10 may return tempo as a 1-element ndarray or a scalar float
    detected_bpm: float = (
        float(tempo_result[0])
        if isinstance(tempo_result, np.ndarray)
        else float(tempo_result)
    )


    # 2. Align quarter-note beats to the downbeat grid (Beat 1 of every bar)
    downbeat_phase: int = _estimate_downbeat_offset(
        onset_env = onset_env,
        beat_frames = beat_frames,
        beats_per_bar = beats_per_bar,
    )

    downbeat_frames: np.ndarray = beat_frames[downbeat_phase::beats_per_bar]
    downbeat_work_samples: np.ndarray = librosa.frames_to_samples(
        frames = downbeat_frames
    )

    if len(downbeat_work_samples) <= bars:
        raise ValueError(
            f"Audio is too short to extract a {bars}-bar loop "
            f"(only {len(downbeat_work_samples)} downbeats detected)."
        )

    # 3. Select the starting downbeat bar index
    max_start_bar_idx: int = len(downbeat_work_samples) - bars - 1
    start_bar_idx: int = 0

    if start_time_sec is not None:
        if start_time_sec < 0.0:
            raise ValueError(f"start_time_sec must be non-negative, got {start_time_sec}.")

        # Convert target timestamp into work_sr samples and snap to nearest downbeat
        target_work_sample: float = start_time_sec * work_sr
        distances: np.ndarray = np.abs(downbeat_work_samples - target_work_sample)
        nearest_bar_idx: int = int(np.argmin(a = distances))
        start_bar_idx = min(nearest_bar_idx, max(0, max_start_bar_idx))

    elif prefer_high_energy and max_start_bar_idx > 0:
        best_bar_idx: int = 0
        highest_rms: float = -1.0

        for i in range(max_start_bar_idx + 1):
            cand_start: int = int(downbeat_work_samples[i])
            cand_end: int = int(downbeat_work_samples[i + bars])
            segment: np.ndarray = work_audio[cand_start:cand_end]
            rms: float = float(np.sqrt(np.mean(segment ** 2)))

            if rms > highest_rms:
                highest_rms = rms
                best_bar_idx = i

        start_bar_idx = best_bar_idx
    else:
        start_bar_idx = 1 if max_start_bar_idx >= 1 else 0

    # Scale sample positions from work_sr back up to native sr
    raw_start_sample: int = round(number = float(downbeat_work_samples[start_bar_idx]) * sr_scale)
    raw_end_sample: int = round(number = float(downbeat_work_samples[start_bar_idx + bars]) * sr_scale)

    # 4. Snap cut points to nearest zero-crossings within a ~12 ms search window
    snap_window: int = int(sr * 0.012)
    clean_start: int = find_nearest_zero_crossing(
        audio = audio,
        target_sample = raw_start_sample,
        search_window = snap_window,
    )
    clean_end: int = find_nearest_zero_crossing(
        audio = audio,
        target_sample = raw_end_sample,
        search_window = snap_window,
    )

    # 5. Slice the native audio buffer (preserving stereo channels if 2D)
    raw_slice: np.ndarray = audio[clean_start:clean_end]

    # 6. Apply symmetric edge micro-fades to guarantee a click-free loop seam
    sliced_audio: np.ndarray = apply_edge_micro_fade(
        audio = raw_slice,
        sample_rate = sr,
        apply_fade = apply_micro_fade,
        fade_ms = micro_fade_ms,
    )

    loop_samples: int = clean_end - clean_start
    loop_duration_sec: float = loop_samples / sr
    total_beats: int = bars * beats_per_bar
    clip_bpm: float = (
        (total_beats * 60.0) / loop_duration_sec
        if loop_duration_sec > 0.0
        else 0.0
    )

    return LoopSliceResult(
        audio_slice = sliced_audio,
        detected_bpm = round(number = detected_bpm, ndigits = 2),
        clip_bpm = round(number = clip_bpm, ndigits = 2),
        bars = bars,
        start_sample = clean_start,
        end_sample = clean_end,
        start_time_sec = round(number = clean_start / sr, ndigits = 4),
        end_time_sec = round(number = clean_end / sr, ndigits = 4),
    )


if __name__ == "__main__":
    import sys

    from core.audio_io import load_audio, save_audio, select_audio_file
    from core.cli_progress import TerminalSpinner

    # --- User-Configurable Loop Parameters (Defaults) ---
    target_bars: int = 8
    target_start_sec: float | None = None  # e.g., 165.65 to lock near 2:45.65, or None for auto-drop

    filepath: Path | None = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else select_audio_file()
    )
    if not filepath:
        print("No file selected.")
        sys.exit(0)

    y: np.ndarray
    sr: int
    with TerminalSpinner(message = f"Loading '{filepath.name}'"):
        y, sr = load_audio(file_path = filepath, mono = False)

    result: LoopSliceResult
    with TerminalSpinner(message = f"Extracting {target_bars}-bar loop"):
        result = extract_clean_loop(
            audio = y,
            sr = sr,
            bars = target_bars,
            start_time_sec = target_start_sec,
            analysis_sr = 22050,
        )

    rounded_clip_bpm: int = round(number = result.clip_bpm)
    export_name: str = f"{filepath.stem}_{result.bars}bar_{rounded_clip_bpm}bpm.wav"
    export_path: Path = Path("exports") / export_name
    save_audio(file_path = export_path, audio = result.audio_slice, sr = sr)

    print(f"Detected BPM (full track): {result.detected_bpm}")
    print(f"Clip BPM (exact loop):     {result.clip_bpm}")
    print(f"Extracted {result.bars}-bar loop: {result.start_time_sec}s -> {result.end_time_sec}s")
    print(f"Slice shape: {result.audio_slice.shape}, dtype: {result.audio_slice.dtype}")
    print(f"Saved loop to: {export_path.resolve()}")