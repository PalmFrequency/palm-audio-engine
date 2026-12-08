"""Exploratory waveform scanner for exhaustive N-bar loop discovery and scoring.

Architecture:
    - Stage 1 (`analyze_track_grid`): Runs ONCE per track or slice. Downmixes to
      mono, tracks beats/downbeats and Constant-Q chroma at fast `analysis_sr=22050`,
      and precomputes full-spectrum 1D spectral power, centroid, and onset arrays
      ONCE at native `sr` (Option B: zero spectral compromise, < 2 MB RAM).
    - Stage 2 (`scan_loop_candidates`): Slides an N-bar window across every valid
      complete downbeat without copying stereo buffers, slices precomputed feature
      arrays in microseconds, builds a linear macro `harmonic_timeline`, and
      returns a JSON-serializable `ScanReport`.

References:
    - Ellis, D. P. W. (2007). "Beat Tracking by Dynamic Programming." *Journal of
      New Music Research*, 36(1), 51–60. (Underlying `librosa.beat.beat_track`.)
    - McFee, B., et al. (2015). "librosa: Audio and Music Signal Analysis in
      Python." *Proceedings of the 14th Python in Science Conference (SciPy)*.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import librosa
import numpy as np

from loop_scanner.dsp_utils import (
    estimate_downbeat_offset,
    estimate_key_from_chroma,
    find_nearest_zero_crossing,
)
from loop_scanner.genre_scoring import score_genre_fit
from loop_scanner.models import (
    EnergyMetrics,
    KeyEstimate,
    LoopCandidateReport,
    ScanReport,
    SeamMetrics,
    TrackGrid,
)


def analyze_track_grid(
    audio: np.ndarray,
    sr: int,
    slice_start_sec: float = 0.0,
    slice_end_sec: float | None = None,
    beats_per_bar: int = 4,
    analysis_sr: int | None = 22050,
    tonal_threshold: float = 0.55,
) -> TrackGrid:
    """Computes tempo, downbeats, chromagram, and native-rate spectral frames once.

    Caveats:
        - Tempo Octave Errors: `librosa.beat.beat_track` can occasionally lock
          onto half-time (e.g., 63 BPM) or double-time (e.g., 252 BPM) on sparse
          ambient intros or heavily syncopated breaks. If `detected_bpm` looks
          halved/doubled, slice directly into a rhythmic section using
          `slice_start_sec` / `slice_end_sec`.
        - Option B Hybrid Resolution: Beat tracking and `chroma_cqt` run at
          `analysis_sr=22050` (~2.5x faster, full pitch accuracy up to 11 kHz),
          while STFT power, spectral centroid, and onset detection run ONCE at
          full native `sr` so high-frequency "air" (11–20 kHz) is never truncated.

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` floating-point array.
        sr: Native sample rate of `audio` in Hz (e.g., `44100` or `48000`).
        slice_start_sec: Optional start time in seconds. Defaults to `0.0`.
        slice_end_sec: Optional end time in seconds. Defaults to `None` (end).
        beats_per_bar: Time signature numerator (default `4` for 4/4 time).
        analysis_sr: Optional lower sample rate for beat tracking and CQT.
            Pass `None` to run everything at native `sr`. Defaults to `22050`.
        tonal_threshold: Minimum Pearson correlation to classify `detected_key`
            as tonal rather than percussive/atonal. Defaults to `0.55`.

    Returns:
        A `TrackGrid` containing global native downbeats, `detected_key`, cached
        `chroma_cqt`, and precomputed 1D native-rate spectral/onset arrays.

    Raises:
        ValueError: If `slice_start_sec >= slice_end_sec` after clamping.
    """
    total_samples: int = int(audio.shape[0])
    start_sample: int = max(0, round(slice_start_sec * sr))
    end_sample: int = (
        min(total_samples, round(slice_end_sec * sr))
        if slice_end_sec is not None
        else total_samples
    )
    if start_sample >= end_sample:
        raise ValueError(
            f"Invalid slice boundaries: start_sample ({start_sample}) >= end_sample ({end_sample})."
        )

    region: np.ndarray = audio[start_sample:end_sample]
    mono: np.ndarray = np.mean(a=region, axis=1) if region.ndim > 1 else region

    work_audio: np.ndarray
    work_sr: int
    sr_scale: float

    if analysis_sr is not None and analysis_sr < sr:
        work_audio = librosa.resample(y=mono, orig_sr=sr, target_sr=analysis_sr)
        work_sr = analysis_sr
        sr_scale = sr / analysis_sr
    else:
        work_audio = mono
        work_sr = sr
        sr_scale = 1.0

    # 1. Beat tracking & downbeat alignment (at fast work_sr).
    onset_env: np.ndarray = librosa.onset.onset_strength(y=work_audio, sr=work_sr)
    tempo_result: np.ndarray | float
    beat_frames: np.ndarray
    tempo_result, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=work_sr,
    )

    # librosa >= 0.10 may return tempo as a 1-element ndarray or scalar float.
    detected_bpm: float = (
        float(tempo_result[0])
        if isinstance(tempo_result, np.ndarray)
        else float(tempo_result)
    )

    phase: int
    confidence: float
    phase, confidence = estimate_downbeat_offset(
        onset_env=onset_env,
        beat_frames=beat_frames,
        beats_per_bar=beats_per_bar,
    )
    downbeat_frames: np.ndarray = beat_frames[phase::beats_per_bar]
    downbeat_work_samples: np.ndarray = librosa.frames_to_samples(frames=downbeat_frames)
    downbeat_native: np.ndarray = (
        np.round(downbeat_work_samples * sr_scale).astype(int) + start_sample
    )

    # 2. Constant-Q chromagram for Global & Clip Key (at fast work_sr).
    #    CQT uses logarithmically spaced bins for sharp low-end bass pitch resolution.
    chroma_cqt: np.ndarray = librosa.feature.chroma_cqt(y=work_audio, sr=work_sr)
    detected_key: KeyEstimate = estimate_key_from_chroma(
        chroma=chroma_cqt,
        tonal_threshold=tonal_threshold,
    )

    # 3. Option B: Precompute full-spectrum STFT, centroid, and onsets ONCE at native sr.
    #    Collapsing the 2D STFT power matrix immediately into three 1D per-frame
    #    arrays frees the 2D buffer right away (< 2 MB retained in RAM) while
    #    preserving 100% full-spectrum native-rate accuracy.
    native_hop: int = 512
    n_fft: int = 2048
    mag_native: np.ndarray = np.abs(
        librosa.stft(y=mono, n_fft=n_fft, hop_length=native_hop)
    )
    freqs_native: np.ndarray = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    power_native: np.ndarray = mag_native**2

    # Total power and <= 120 Hz sub-bass power per STFT frame.
    total_power_frames: np.ndarray = np.sum(power_native, axis=0)
    sub_power_frames: np.ndarray = np.sum(
        power_native[freqs_native <= 120.0, :], axis=0
    )

    # Spectral centroid (Hz) computed directly from the precomputed magnitude STFT.
    centroid_frames: np.ndarray = librosa.feature.spectral_centroid(
        S=mag_native, sr=sr
    )[0]

    # Global onset detection prevents quiet breakdowns from artificially boosting
    # their noise floor to look percussively "busy" compared to full drops.
    onset_frames_native: np.ndarray = librosa.onset.onset_detect(
        y=mono, sr=sr, hop_length=native_hop
    )

    # 4. Explicitly measure any leftover partial-bar tail at the end of the slice.
    excluded_tail_sec: float = (
        round((end_sample - int(downbeat_native[-1])) / sr, 4)
        if len(downbeat_native) > 0
        else round((end_sample - start_sample) / sr, 4)
    )

    return TrackGrid(
        detected_bpm=round(detected_bpm, 2),
        downbeat_confidence=confidence,
        downbeat_samples_native=downbeat_native,
        detected_key=detected_key,
        chroma_cqt=chroma_cqt,
        work_sr=work_sr,
        total_power_frames=total_power_frames,
        sub_power_frames=sub_power_frames,
        centroid_frames=centroid_frames,
        onset_frames_native=onset_frames_native,
        native_hop_length=native_hop,
        slice_start_sample=start_sample,
        slice_end_sample=end_sample,
        excluded_tail_sec=max(0.0, excluded_tail_sec),
        sample_rate=sr,
    )


def _compute_energy_metrics_fast(
    segment_mono: np.ndarray,
    grid: TrackGrid,
    clean_start: int,
    clean_end: int,
) -> EnergyMetrics:
    """Computes loudness, punch, sub-bass weight, brightness, and onset density.

    Uses exact native-sample waveforms for RMS and Crest Factor, and slices
    precomputed 1D native-rate STFT/centroid/onset arrays from `TrackGrid` in
    microseconds per candidate.

    Args:
        segment_mono: 1D mono waveform slice for the candidate loop.
        grid: Precomputed `TrackGrid` containing cached 1D spectral/onset arrays.
        clean_start: Global native start sample index of the candidate loop.
        clean_end: Global native end sample index of the candidate loop.

    Returns:
        An `EnergyMetrics` dataclass populated for the candidate window.
    """
    sr: int = grid.sample_rate

    # -------------------------------------------------------------------------
    # 1. LOUDNESS (RMS dBFS) & TRANSIENT PUNCH (CREST FACTOR dB)
    # -------------------------------------------------------------------------
    # Adding epsilon (1e-12) prevents log10(0) [-inf / undefined] on silence.
    # Typical modern club drops sit around -12 to -6 dBFS; analog/vintage
    # masters sit lower (-20 to -14 dBFS) with higher crest factors (14–18 dB).
    rms: float = float(np.sqrt(np.mean(segment_mono**2))) + 1e-12
    peak: float = float(np.max(np.abs(segment_mono))) + 1e-12
    rms_db: float = round(float(20.0 * np.log10(rms)), 2)
    crest_db: float = round(float(20.0 * np.log10(peak / rms)), 2)

    # -------------------------------------------------------------------------
    # 2. MAP GLOBAL NATIVE SAMPLES -> LOCAL STFT FRAME INDICES
    # -------------------------------------------------------------------------
    # Frame-edge quantization is at most half a hop (~5.8 ms at 44.1 kHz / 512),
    # which is < 0.05% of an 8-bar loop and statistically negligible.
    local_start: int = max(0, clean_start - grid.slice_start_sample)
    local_end: int = max(local_start + 1, clean_end - grid.slice_start_sample)
    f_start: int = int(
        librosa.samples_to_frames(local_start, hop_length=grid.native_hop_length)
    )
    f_end: int = max(
        f_start + 1,
        int(librosa.samples_to_frames(local_end, hop_length=grid.native_hop_length)),
    )

    # -------------------------------------------------------------------------
    # 3. SUB-BASS WEIGHT (<= 120 Hz) & PERCEIVED BRIGHTNESS (CENTROID Hz)
    # -------------------------------------------------------------------------
    total_energy: float = float(np.sum(grid.total_power_frames[f_start:f_end])) + 1e-12
    sub_energy: float = float(np.sum(grid.sub_power_frames[f_start:f_end]))
    sub_ratio: float = round(sub_energy / total_energy, 3)

    centroid_slice: np.ndarray = grid.centroid_frames[f_start:f_end]
    centroid: float = (
        round(float(np.mean(centroid_slice)), 1) if centroid_slice.size > 0 else 0.0
    )

    # -------------------------------------------------------------------------
    # 4. RHYTHMIC BUSYNESS (O(log N) ONSET COUNT / LOOP DURATION)
    # -------------------------------------------------------------------------
    # `np.searchsorted` counts how many precomputed onset frames fall inside
    # [f_start, f_end) in logarithmic time.
    onset_count: int = int(
        np.searchsorted(grid.onset_frames_native, f_end, side="left")
        - np.searchsorted(grid.onset_frames_native, f_start, side="left")
    )
    duration_sec: float = len(segment_mono) / sr
    onset_density: float = (
        round(onset_count / duration_sec, 2) if duration_sec > 0.0 else 0.0
    )

    return EnergyMetrics(
        rms_db=rms_db,
        crest_factor_db=crest_db,
        sub_bass_ratio=sub_ratio,
        spectral_centroid_hz=centroid,
        onset_density=onset_density,
    )


def build_harmonic_timeline(
    candidates: list[LoopCandidateReport],
) -> list[dict[str, Any]]:
    """Compresses chronological clip keys into a linear run-length encoded timeline.

    Consecutive candidate windows sharing the same tonal key (or consecutive
    atonal windows) are merged into a single segment so producers and students
    can see macro harmonic shifts, key modulations, and section-level tonal
    gravity across the track at a glance.

    Caveats:
        - Macro Tonal Center vs. Beat-by-Beat Chords: Because each candidate is
          an N-bar window (e.g., 8 bars) scored with Krumhansl-Schmuckler, this
          timeline surfaces *macro harmonic shifts* (e.g., 16-bar modulations or
          relative major/minor breakdowns), NOT individual 1-bar chord changes.
        - Bar Indices: `start_bar` and `end_bar` represent the first and last
          *starting bar index* of consecutive candidate windows sharing that key.

    Args:
        candidates: List of `LoopCandidateReport` objects (any ordering).

    Returns:
        List of JSON-serializable dicts ordered chronologically, each containing
        `start_bar`, `end_bar`, `bar_count`, `start_time_sec`, `end_time_sec`,
        `key`, and `camelot`.
    """
    if not candidates:
        return []

    chronological: list[LoopCandidateReport] = sorted(
        candidates, key=lambda c: c.bar_index
    )
    timeline: list[dict[str, Any]] = []

    for c in chronological:
        key_label: str = c.clip_key.key if c.clip_key.is_tonal else "Atonal"
        camelot: str = c.clip_key.camelot if c.clip_key.is_tonal else "--"

        if timeline and timeline[-1]["key"] == key_label:
            timeline[-1]["end_bar"] = c.bar_index
            timeline[-1]["end_time_sec"] = c.end_time_sec
            timeline[-1]["bar_count"] += 1
        else:
            timeline.append(
                {
                    "start_bar": c.bar_index,
                    "end_bar": c.bar_index,
                    "bar_count": 1,
                    "start_time_sec": c.start_time_sec,
                    "end_time_sec": c.end_time_sec,
                    "key": key_label,
                    "camelot": camelot,
                }
            )

    return timeline


def _compute_seam_metrics(
    audio: np.ndarray,
    sr: int,
    raw_start: int,
    raw_end: int,
    clean_start: int,
    clean_end: int,
) -> SeamMetrics:
    """Evaluates boundary offset, wrap-around click risk, and harmonic continuity.

    Caveats:
        - Reverb/Rumble Tails: In Techno tracks with continuous low-pass kick
          rumbles or long reverb tails, `wrap_amplitude_jump` measures sample-level
          click risk, NOT whether a lingering vocal/reverb tail sounds abruptly cut.
          `harmonic_continuity` helps catch tonal mismatches, but ear-checking in
          Ableton/Marimo remains the final arbiter.
    """
    start_offset_ms: float = round(abs(clean_start - raw_start) / sr * 1000.0, 2)
    end_offset_ms: float = round(abs(clean_end - raw_end) / sr * 1000.0, 2)

    wrap_jump: float = round(
        float(np.max(np.abs(audio[clean_end - 1] - audio[clean_start]))),
        4,
    )

    # Harmonic continuity: compare the 12-bin pitch-class (chroma) profile of the
    # first 0.5s against the last 0.5s using cosine similarity (0.0 to 1.0).
    edge_samples: int = min(int(0.5 * sr), (clean_end - clean_start) // 2)
    seg_mono: np.ndarray = (
        np.mean(a=audio[clean_start:clean_end], axis=1)
        if audio.ndim > 1
        else audio[clean_start:clean_end]
    )
    c_start: np.ndarray = np.mean(
        librosa.feature.chroma_stft(y=seg_mono[:edge_samples], sr=sr),
        axis=1,
    )
    c_end: np.ndarray = np.mean(
        librosa.feature.chroma_stft(y=seg_mono[-edge_samples:], sr=sr),
        axis=1,
    )
    denom: float = float(np.linalg.norm(c_start) * np.linalg.norm(c_end)) + 1e-12
    harmonic_cont: float = round(float(np.dot(c_start, c_end) / denom), 3)

    rec_fade_ms: float = (
        5.0 if wrap_jump > 0.05 else (3.0 if wrap_jump > 0.01 else 1.5)
    )

    return SeamMetrics(
        start_offset_ms=start_offset_ms,
        end_offset_ms=end_offset_ms,
        wrap_amplitude_jump=wrap_jump,
        harmonic_continuity=harmonic_cont,
        recommended_fade_ms=rec_fade_ms,
    )


def scan_loop_candidates(
    audio: np.ndarray,
    sr: int,
    source_name: str,
    bars: int = 8,
    stride_bars: int = 1,
    slice_start_sec: float = 0.0,
    slice_end_sec: float | None = None,
    beats_per_bar: int = 4,
    sort_by: str = "score",
    tonal_threshold: float = 0.55,
    on_progress: Callable[[int, int], None] | None = None,
) -> ScanReport:
    """Exhaustively scans all complete N-bar windows in the track or specified slice.

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` floating-point array.
        sr: Native sample rate of `audio` in Hz.
        source_name: Filename or label stored in `ScanReport.metadata`.
        bars: Desired loop length in musical bars (e.g., `4`, `8`, or `16`).
        stride_bars: Step size in bars between consecutive windows (`1` = exhaustive
            every-bar scan; `4` = 4-bar phrase-aligned scan).
        slice_start_sec: Optional start time in seconds. Defaults to `0.0`.
        slice_end_sec: Optional end time in seconds. Defaults to `None` (full track).
        beats_per_bar: Time signature numerator. Defaults to `4`.
        sort_by: Output ordering: `"score"` (best first) or `"bar"` (chronological).
        tonal_threshold: Minimum Pearson correlation to classify a track or clip
            as tonal rather than percussive/atonal. Defaults to `0.55`.
        on_progress: Optional progress hook called as `on_progress(current, total)`
            at the start of candidate evaluation (`current=0`) and after each
            candidate window finishes (`current=1..total`). Defaults to `None`.

    Returns:
        A JSON-serializable `ScanReport` containing metadata (including
        `harmonic_timeline`) and all scored candidates.

    Raises:
        ValueError: If `stride_bars < 1`, `sort_by` is invalid, or the slice is
            too short to contain at least one complete N-bar loop.
    """
    if stride_bars < 1:
        raise ValueError(f"stride_bars must be >= 1, got {stride_bars}.")
    if sort_by not in ("score", "bar"):
        raise ValueError(f"sort_by must be 'score' or 'bar', got '{sort_by}'.")

    # Stage 1: Compute global beat grid, downbeats, chromagram, and native spectral frames once.
    grid: TrackGrid = analyze_track_grid(
        audio=audio,
        sr=sr,
        slice_start_sec=slice_start_sec,
        slice_end_sec=slice_end_sec,
        beats_per_bar=beats_per_bar,
        tonal_threshold=tonal_threshold,
    )

    downbeats: np.ndarray = grid.downbeat_samples_native

    # Guardrail: Stop at the last downbeat that forms a full N-bar window.
    # Incomplete bars at the tail are excluded cleanly and logged in metadata.
    max_start_idx: int = len(downbeats) - bars - 1
    if max_start_idx < 0:
        raise ValueError(
            f"Slice is too short for a {bars}-bar loop "
            f"(only {len(downbeats)} downbeats detected)."
        )

    candidate_starts: list[int] = list(range(0, max_start_idx + 1, stride_bars))
    total_candidates: int = len(candidate_starts)
    if on_progress is not None:
        on_progress(0, total_candidates)

    snap_window: int = int(sr * 0.012)
    candidates: list[LoopCandidateReport] = []

    # Stage 2: Slide across every valid starting bar without copying stereo audio.
    for idx, bar_idx in enumerate(candidate_starts, start=1):
        try:
            raw_start: int = int(downbeats[bar_idx])
            raw_end: int = int(downbeats[bar_idx + bars])
            clean_start: int = find_nearest_zero_crossing(
                audio=audio,
                target_sample=raw_start,
                search_window=snap_window,
            )
            clean_end: int = find_nearest_zero_crossing(
                audio=audio,
                target_sample=raw_end,
                search_window=snap_window,
            )
            if clean_end <= clean_start:
                continue

            duration_sec: float = (clean_end - clean_start) / sr
            clip_bpm: float = round((bars * beats_per_bar * 60.0) / duration_sec, 2)
            seg_mono: np.ndarray = (
                np.mean(a=audio[clean_start:clean_end], axis=1)
                if audio.ndim > 1
                else audio[clean_start:clean_end]
            )

            # Slice precomputed chroma_cqt in microseconds for local Clip Key.
            local_start_work: int = round(
                (clean_start - grid.slice_start_sample) * (grid.work_sr / sr)
            )
            local_end_work: int = round(
                (clean_end - grid.slice_start_sample) * (grid.work_sr / sr)
            )
            f_start: int = int(librosa.samples_to_frames(local_start_work))
            f_end: int = max(f_start + 1, int(librosa.samples_to_frames(local_end_work)))
            clip_key: KeyEstimate = estimate_key_from_chroma(
                chroma=grid.chroma_cqt[:, f_start:f_end],
                tonal_threshold=tonal_threshold,
            )

            seam: SeamMetrics = _compute_seam_metrics(
                audio=audio,
                sr=sr,
                raw_start=raw_start,
                raw_end=raw_end,
                clean_start=clean_start,
                clean_end=clean_end,
            )
            energy: EnergyMetrics = _compute_energy_metrics_fast(
                segment_mono=seg_mono,
                grid=grid,
                clean_start=clean_start,
                clean_end=clean_end,
            )
            genre_fit = score_genre_fit(clip_bpm=clip_bpm, bars=bars, energy=energy)

            # Composite overall score (0-100) v0.1 heuristic:
            #   - 40% Energy (maps -30 dBFS..-6 dBFS linearly onto 0..100)
            #   - 35% Seam quality (60% harmonic continuity + 40% low wrap-around jump)
            #   - 25% Best sub-genre compatibility score
            energy_norm: float = (
                float(np.clip((energy.rms_db + 30.0) / 24.0, 0.0, 1.0)) * 100.0
            )
            seam_norm: float = (
                seam.harmonic_continuity * 0.6
                + max(0.0, 1.0 - seam.wrap_amplitude_jump * 5.0) * 0.4
            ) * 100.0
            best_genre_score: float = max(g.overall_score for g in genre_fit.values())

            overall_score: float = round(
                0.40 * energy_norm + 0.35 * seam_norm + 0.25 * best_genre_score,
                1,
            )

            candidates.append(
                LoopCandidateReport(
                    bar_index=bar_idx,
                    bars=bars,
                    start_sample=clean_start,
                    end_sample=clean_end,
                    start_time_sec=round(clean_start / sr, 4),
                    end_time_sec=round(clean_end / sr, 4),
                    clip_bpm=clip_bpm,
                    clip_key=clip_key,
                    overall_score=overall_score,
                    seam=seam,
                    energy=energy,
                    genre_fit=genre_fit,
                )
            )
        finally:
            if on_progress is not None:
                on_progress(idx, total_candidates)

    ranked: list[LoopCandidateReport] = sorted(
        candidates,
        key=lambda c: c.overall_score,
        reverse=True,
    )
    for rank_idx, candidate in enumerate(ranked, start=1):
        candidate.rank = rank_idx

    final_candidates: list[LoopCandidateReport] = (
        ranked
        if sort_by == "score"
        else sorted(candidates, key=lambda c: c.bar_index)
    )

    metadata: dict[str, Any] = {
        "source_file": source_name,
        "sample_rate": sr,
        "slice_start_sec": round(grid.slice_start_sample / sr, 4),
        "slice_end_sec": round(grid.slice_end_sample / sr, 4),
        "requested_bars": bars,
        "stride_bars": stride_bars,
        "detected_bpm": grid.detected_bpm,
        "downbeat_confidence": grid.downbeat_confidence,
        "detected_key": asdict(grid.detected_key),
        "total_complete_bars": max(0, len(downbeats) - 1),
        "total_candidates": len(final_candidates),
        "excluded_tail_sec": grid.excluded_tail_sec,
        "harmonic_timeline": build_harmonic_timeline(candidates),
    }

    return ScanReport(metadata=metadata, candidates=final_candidates)