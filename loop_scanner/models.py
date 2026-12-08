"""Core data contracts for the exploratory loop scanner and extractor pipeline.

Design Notes:
    - Separation of Concerns: Keeping pure dataclasses isolated in `models.py`
      prevents circular imports between DSP utilities, genre heuristics, the
      scanner, and downstream consumers (e.g., Marimo notebooks, FastMCP tools,
      or Ableton-OSC bridges).
    - JSON Serialization Safety: `ScanReport` and all of its nested dataclasses
      (`LoopCandidateReport`, `SeamMetrics`, `EnergyMetrics`, `KeyEstimate`,
      `GenreScoreBreakdown`) contain only native Python primitives so
      `dataclasses.asdict()` serializes cleanly to JSON without custom encoders.
      Heavy NumPy arrays live exclusively in `TrackGrid` and `LoopSliceResult`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KeyEstimate:
    """Structured musical key estimation and static music-theory metadata.

    Attributes:
        key: Combined key label (e.g., `"F minor"`, or `"Unknown"` if atonal).
        tonic: Home pitch class (e.g., `"F"`, `"C# / Db"`, or `"Unknown"`).
        mode: Scale quality (`"major"`, `"minor"`, or `"Unknown"`).
        camelot: DJ Camelot Wheel code for harmonic mixing (e.g., `"4A"`, or `"--"`).
        confidence: Pearson correlation score in `[0.0, 1.0]` against the best
            Krumhansl-Schmuckler tonal profile.
        is_tonal: `True` if `confidence >= tonal_threshold`. `False` indicates a
            percussive, atonal, or ambiguous segment.
        scale_notes: Ordered 7-note scale degrees with transparent enharmonic
            equivalents where applicable (e.g., `"G# / Ab"`). Empty if atonal.
        scale_formula: Interval degree formula relative to the major scale
            (e.g., `"1 - 2 - b3 - 4 - 5 - b6 - b7"` for Natural Minor).
        key_signature: Standard circle-of-fifths sharp/flat count description
            (including enharmonic equivalent signatures where relevant).
        relative_key: Paired major/minor key sharing the exact same 7 notes.
        parallel_key: Opposite mode sharing the exact same tonic root note.
        diatonic_triads: Built-in 3-note chords for scale degrees 1 through 7,
            annotated with Roman numeral function and quality.
        diatonic_7ths: Built-in 4-note seventh chords for scale degrees 1 through 7.
        sub_bass_hz: Fundamental frequency (Hz) of the tonic in Octave 1
            (MIDI notes 24–35, assuming standard A4 = 440 Hz tuning) for
            tuning kicks and sub-bass layers. `None` if atonal.
        beginner_summary: Plain-English explanation of the key's home note,
            enharmonic note spellings, and harmonic character.
    """

    key: str
    camelot: str
    confidence: float
    is_tonal: bool
    tonic: str = "Unknown"
    mode: str = "Unknown"
    scale_notes: tuple[str, ...] = ()
    scale_formula: str = ""
    key_signature: str = ""
    relative_key: str = ""
    parallel_key: str = ""
    diatonic_triads: tuple[str, ...] = ()
    diatonic_7ths: tuple[str, ...] = ()
    sub_bass_hz: float | None = None
    beginner_summary: str = ""


@dataclass
class TrackGrid:
    """Global rhythmic, harmonic, and spectral analysis extracted once per slice.

    Caching precomputed 1D spectral and onset arrays here (Option B) eliminates
    redundant STFT/onset recomputation across overlapping loop windows (~35x
    speedup) while keeping RAM overhead under ~2 MB and preserving 100%
    native-rate spectral accuracy.

    Attributes:
        detected_bpm: Global tempo estimate across the analyzed region reported
            by `librosa.beat.beat_track`, rounded to 2 decimal places.
        downbeat_confidence: Heuristic confidence score (`0.0` to `1.0`) measuring
            how clearly Beat 1 stands out above the 2nd-strongest beat phase.
            Values below ~0.15 warn of ambiguous downbeats (e.g., loud claps on
            beats 2 & 4 or long beatless breakdowns).
        downbeat_samples_native: 1D integer array of Beat 1 sample indices mapped
            back to the *global* native sample rate of the original audio file.
        detected_key: `KeyEstimate` computed across the entire analyzed region.
            Serves as the authoritative harmonic anchor when individual short
            clips are ambiguous.
        chroma_cqt: Precomputed 2D Constant-Q chromagram of shape `(12, frames)`
            at `work_sr`. Cached so `scanner.py` can slice local clip keys in
            microseconds without recomputing CQT per candidate.
        work_sr: Sample rate (Hz) used for the cached `chroma_cqt` and beat grid
            (typically `22050` for ~2.5x faster analysis).
        total_power_frames: 1D array of total STFT acoustic power (`sum(mag**2)`)
            per frame at native `sample_rate`.
        sub_power_frames: 1D array of low-end STFT power (`<= 120 Hz`) per frame
            at native `sample_rate`.
        centroid_frames: 1D array of spectral centroid (Hz) per frame at native
            `sample_rate` (full-spectrum brightness up to Nyquist `sr / 2`).
        onset_frames_native: Sorted 1D integer array of detected percussive onset
            frame indices at native `sample_rate` for `O(log N)` binary-search
            onset counting per candidate.
        native_hop_length: STFT hop length in samples (default `512`) used to
            index `total_power_frames`, `sub_power_frames`, `centroid_frames`,
            and `onset_frames_native`.
        slice_start_sample: Global starting sample index of the analyzed region.
        slice_end_sample: Global ending sample index of the analyzed region.
        excluded_tail_sec: Duration in seconds of leftover audio *after* the final
            detected downbeat that cannot form a complete musical bar.
        sample_rate: Native sample rate of the original audio in Hz (e.g., `44100`).
    """

    detected_bpm: float
    downbeat_confidence: float
    downbeat_samples_native: np.ndarray
    detected_key: KeyEstimate
    chroma_cqt: np.ndarray
    work_sr: int
    total_power_frames: np.ndarray
    sub_power_frames: np.ndarray
    centroid_frames: np.ndarray
    onset_frames_native: np.ndarray
    native_hop_length: int
    slice_start_sample: int
    slice_end_sample: int
    excluded_tail_sec: float
    sample_rate: int


@dataclass
class SeamMetrics:
    """Quantifies loop boundary cleanliness and wrap-around continuity.

    Attributes:
        start_offset_ms: Absolute distance (ms) between the ideal rhythmic
            downbeat and the snapped zero-crossing at the loop start.
        end_offset_ms: Absolute distance (ms) between the ideal rhythmic
            downbeat and the snapped zero-crossing at the loop end.
        wrap_amplitude_jump: Worst-case absolute amplitude step across all audio
            channels when wrapping from the final sample back to the first sample
            (`max(|end - start|)`). Higher values indicate higher click/pop risk.
        harmonic_continuity: Cosine similarity (`0.0` to `1.0`) between the mean
            12-bin chroma vector of the first 0.5s and last 0.5s of the loop.
            Values near `1.0` suggest smooth harmonic wrap-around.
        recommended_fade_ms: Suggested symmetric cosine micro-fade duration (ms)
            scaled to `wrap_amplitude_jump` severity (`1.5`, `3.0`, or `5.0` ms).
    """

    start_offset_ms: float
    end_offset_ms: float
    wrap_amplitude_jump: float
    harmonic_continuity: float
    recommended_fade_ms: float


@dataclass
class EnergyMetrics:
    """Quantifies loudness, transient punch, low-end weight, and rhythmic busyness.

    Attributes:
        rms_db: Root-Mean-Square loudness in decibels relative to full scale (dBFS).
        crest_factor_db: Peak-to-RMS ratio in dB (`20 * log10(peak / rms)`),
            quantifying dynamic transient "punch" vs. heavy limiting.
        sub_bass_ratio: Fraction (`0.0` to `1.0`) of total STFT power concentrated
            at or below 120 Hz (standard club subwoofer crossover boundary).
        spectral_centroid_hz: Mean spectral "center of mass" in Hz; standard MIR
            proxy for perceived brightness.
        onset_density: Average detected percussive transients per second.
    """

    rms_db: float
    crest_factor_db: float
    sub_bass_ratio: float
    spectral_centroid_hz: float
    onset_density: float


@dataclass
class GenreScoreBreakdown:
    """Transparent, rule-based compatibility breakdown for a single sub-genre (0-100).

    Exposes every individual DSP component score alongside the weighted composite
    score so producers, students, and DSP engineers can audit *why* a loop scored
    high or low for a given style.

    Attributes:
        overall_score: Weighted composite score (`0.0` to `100.0`).
        bpm_score: Fit against the sub-genre's tempo window (`0.0` to `100.0`).
        bar_length_score: Fit against typical phrase length (`0.0` to `100.0`).
        sub_bass_score: Fit against target <=120 Hz energy ratio (`0.0` to `100.0`).
        brightness_score: Fit against target spectral centroid (`0.0` to `100.0`).
        rhythmic_density_score: Fit against target onset density (`0.0` to `100.0`).
    """

    overall_score: float
    bpm_score: float
    bar_length_score: float
    sub_bass_score: float
    brightness_score: float
    rhythmic_density_score: float


@dataclass
class LoopCandidateReport:
    """Complete exploratory analysis for a single candidate N-bar loop window.

    Attributes:
        bar_index: Zero-based downbeat index within the analyzed slice.
        bars: Length of the loop in musical bars (e.g., `4`, `8`, or `16`).
        start_sample: Exact global sample index in native `sr` where the loop begins.
        end_sample: Exact global sample index in native `sr` where the loop ends.
        start_time_sec: Global start timestamp in seconds, rounded to 4 decimals.
        end_time_sec: Global end timestamp in seconds, rounded to 4 decimals.
        clip_bpm: Exact tempo derived from the loop's final sample duration
            (matches Ableton Live's Auto-Warp Seg. BPM).
        clip_key: Local `KeyEstimate` sliced from the cached `TrackGrid.chroma_cqt`.
            Interpret alongside `metadata["detected_key"]` and `clip_key.is_tonal`.
        overall_score: Composite loop quality score (`0.0` to `100.0`).
        seam: Detailed `SeamMetrics` for boundary quality.
        energy: Detailed `EnergyMetrics` for loudness, punch, and density.
        genre_fit: Mapping of sub-genre keys to transparent `GenreScoreBreakdown`.
        rank: 1-based rank ordered by `overall_score` descending (`1` = best).
    """

    bar_index: int
    bars: int
    start_sample: int
    end_sample: int
    start_time_sec: float
    end_time_sec: float
    clip_bpm: float
    clip_key: KeyEstimate
    overall_score: float
    seam: SeamMetrics
    energy: EnergyMetrics
    genre_fit: dict[str, GenreScoreBreakdown]
    rank: int = 0


@dataclass
class ScanReport:
    """Top-level JSON-serializable report for an entire waveform or slice scan.

    Attributes:
        metadata: Global scan parameters, tempo, `detected_key`, `downbeat_confidence`,
            `excluded_tail_sec`, `harmonic_timeline`, and candidate counts.
        candidates: Ordered list of `LoopCandidateReport` objects.
    """

    metadata: dict[str, Any]
    candidates: list[LoopCandidateReport]

    def to_dict(self) -> dict[str, Any]:
        """Recursively converts the report and all nested dataclasses to a JSON-ready dict."""
        return {
            "metadata": self.metadata,
            "candidates": [asdict(candidate) for candidate in self.candidates],
        }


@dataclass
class LoopSliceResult:
    """Extracted audio buffer and rhythmic/harmonic metadata for a finalized loop.

    Attributes:
        audio_slice: Sliced waveform array: `(frames,)` for mono or
            `(frames, channels)` for stereo/multi-channel audio.
        detected_bpm: Global tempo estimate across the analyzed source audio.
        clip_bpm: Exact tempo calculated from the sliced loop's sample duration.
        detected_key: Global musical key string + Camelot code (e.g., `"G# minor (1A)"`).
        clip_key: Local clip key string + Camelot code, or `"Atonal / Percussive"`.
        bars: Requested loop length in musical bars.
        start_sample: Global sample index in original audio where the loop starts.
        end_sample: Global sample index in original audio where the loop ends.
        start_time_sec: Global start timestamp in seconds.
        end_time_sec: Global end timestamp in seconds.
    """

    audio_slice: np.ndarray
    detected_bpm: float
    clip_bpm: float
    detected_key: str
    clip_key: str
    bars: int
    start_sample: int
    end_sample: int
    start_time_sec: float
    end_time_sec: float