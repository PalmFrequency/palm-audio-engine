"""Low-level waveform and MIR DSP primitives for loop slicing and tonal analysis.

References:
    - Krumhansl, C. L. (1990). *Cognitive Foundations of Musical Pitch*. Oxford
      University Press. (Source of the 12-tone Major/Minor probe-tone profiles.)
    - Temperley, D. (1999). "What's Key for Key? The Krumhansl-Schmuckler
      Key-Finding Algorithm Reconsidered." *Music Perception*, 17(1), 65–100.
    - Müller, M. (2015). *Fundamentals of Music Processing*. Springer.
      (Chroma features, onset detection, and beat/downbeat tracking foundations.)
    - Easy Mix / Mixed In Key Camelot Wheel Standard (1A–12A minor, 1B–12B major).
"""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np

from loop_scanner.models import KeyEstimate

# -----------------------------------------------------------------------------
# Krumhansl-Schmuckler (1990) Cognitive Tonal Hierarchy Profiles (C-rooted).
# Indices map to pitch classes: [C, C#, D, D#, E, F, F#, G, G#, A, A#, B].
# Higher weights represent more tonally stable scale degrees (e.g., tonic C=6.35,
# dominant G=5.19 in Major; tonic C=6.33, minor third D#=5.38 in Minor).
# -----------------------------------------------------------------------------
_MAJOR_PROFILE: np.ndarray = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE: np.ndarray = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Canonical internal pitch-class keys (indices 0..11, C=0 through B=11).
_PITCH_CLASSES: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)

# Transparent dual enharmonic labels for beginner education.
# DAW piano rolls (like Ableton Live) typically display sharps (#) across all
# black keys, whereas traditional music theory and sheet music spell keys
# according to circle-of-fifths conventions (using flats 'b' where appropriate).
# Showing both side-by-side prevents confusion when beginners cross-reference
# DAW MIDI grids with theory books or chord charts.
_ENHARMONIC_DISPLAY: dict[str, str] = {
    "C": "C",
    "C#": "C# / Db",
    "D": "D",
    "D#": "D# / Eb",
    "E": "E",
    "F": "F",
    "F#": "F# / Gb",
    "G": "G",
    "G#": "G# / Ab",
    "A": "A",
    "A#": "A# / Bb",
    "B": "B",
}

# Standard DJ Camelot Wheel mapping for harmonic mixing in Ableton / Rekordbox.
_CAMELOT_MAP: dict[str, str] = {
    "C major": "8B", "C# major": "3B", "D major": "10B", "D# major": "5B",
    "E major": "12B", "F major": "7B", "F# major": "2B", "G major": "9B",
    "G# major": "4B", "A major": "11B", "A# major": "6B", "B major": "1B",
    "C minor": "5A", "C# minor": "12A", "D minor": "7A", "D# minor": "2A",
    "E minor": "9A", "F minor": "4A", "F# minor": "11A", "G minor": "6A",
    "G# minor": "1A", "A minor": "8A", "A# minor": "3A", "B minor": "10A",
}

# Semitone step offsets from the tonic (0) for standard 7-note diatonic scales.
_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),  # Ionian: W - W - H - W - W - W - H
    "minor": (0, 2, 3, 5, 7, 8, 10),  # Aeolian (Natural Minor): W - H - W - W - H - W - W
}

# Scale degree formulas relative to the major scale.
_SCALE_FORMULAS: dict[str, str] = {
    "major": "1 - 2 - 3 - 4 - 5 - 6 - 7",
    "minor": "1 - 2 - b3 - 4 - 5 - b6 - b7",
}

# Diatonic triad templates: (Roman numeral, chord suffix, plain-English quality).
_DIATONIC_TRIAD_TEMPLATES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "major": (
        ("I", "maj", "Major"),
        ("ii", "min", "Minor"),
        ("iii", "min", "Minor"),
        ("IV", "maj", "Major"),
        ("V", "maj", "Major"),
        ("vi", "min", "Minor"),
        ("vii°", "dim", "Diminished"),
    ),
    "minor": (
        ("i", "min", "Minor"),
        ("ii°", "dim", "Diminished"),
        ("bIII", "maj", "Major"),
        ("iv", "min", "Minor"),
        ("v", "min", "Minor"),
        ("bVI", "maj", "Major"),
        ("bVII", "maj", "Major"),
    ),
}

# Diatonic seventh-chord templates: (Roman numeral, chord suffix).
_DIATONIC_7TH_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "major": (
        ("Imaj7", "maj7"),
        ("ii7", "m7"),
        ("iii7", "m7"),
        ("IVmaj7", "maj7"),
        ("V7", "7"),
        ("vi7", "m7"),
        ("viiø7", "m7b5"),
    ),
    "minor": (
        ("i7", "m7"),
        ("iiø7", "m7b5"),
        ("bIIImaj7", "maj7"),
        ("iv7", "m7"),
        ("v7", "m7"),
        ("bVImaj7", "maj7"),
        ("bVII7", "7"),
    ),
}

# Circle-of-fifths key signatures, explicitly noting enharmonic key pairs
# where theory textbooks and DAW piano rolls commonly diverge.
_KEY_SIGNATURES: dict[str, str] = {
    "C major": "0 sharps / 0 flats (all white keys on piano)",
    "G major": "1 sharp (F#)",
    "D major": "2 sharps (F#, C#)",
    "A major": "3 sharps (F#, C#, G#)",
    "E major": "4 sharps (F#, C#, G#, D#)",
    "B major": "5 sharps (F#, C#, G#, D#, A#) [enharmonic to Cb major: 7 flats]",
    "F# major": "6 sharps (F#, C#, G#, D#, A#, E#) / Gb major: 6 flats (Bb, Eb, Ab, Db, Gb, Cb)",
    "C# major": "7 sharps (all sharp) / Db major: 5 flats (Bb, Eb, Ab, Db, Gb — preferred in sheet music)",
    "G# major": "8 sharps (theoretical) / Ab major: 4 flats (Bb, Eb, Ab, Db — standard spelling)",
    "D# major": "9 sharps (theoretical) / Eb major: 3 flats (Bb, Eb, Ab — standard spelling)",
    "A# major": "10 sharps (theoretical) / Bb major: 2 flats (Bb, Eb — standard spelling)",
    "F major": "1 flat (Bb)",
    "A minor": "0 sharps / 0 flats (all white keys on piano)",
    "E minor": "1 sharp (F#)",
    "B minor": "2 sharps (F#, C#)",
    "F# minor": "3 sharps (F#, C#, G#)",
    "C# minor": "4 sharps (F#, C#, G#, D#)",
    "G# minor": "5 sharps (F#, C#, G#, D#, A#) / Ab minor: 7 flats",
    "D# minor": "6 sharps (F#, C#, G#, D#, A#, E#) / Eb minor: 6 flats (Bb, Eb, Ab, Db, Gb, Cb)",
    "A# minor": "7 sharps / Bb minor: 5 flats (Bb, Eb, Ab, Db, Gb — preferred in sheet music)",
    "F minor": "4 flats (Bb, Eb, Ab, Db) [DAW piano rolls display sharps: A#, D#, G#, C#]",
    "C minor": "3 flats (Bb, Eb, Ab) [DAW piano rolls display sharps: A#, D#, G#]",
    "G minor": "2 flats (Bb, Eb) [DAW piano rolls display sharps: A#, D#]",
    "D minor": "1 flat (Bb) [DAW piano rolls display sharp: A#]",
}


def find_nearest_zero_crossing(
    audio: np.ndarray,
    target_sample: int,
    search_window: int = 512,
) -> int:
    """Finds the sample index closest to `target_sample` where amplitude crosses zero.

    Cutting an audio waveform at a non-zero amplitude creates a sudden vertical
    step in speaker cone displacement, which produces an audible click or pop.
    This function searches a small neighborhood around the rhythmic grid boundary
    to find a quiet zero-crossing point.

    Caveats:
        - Stereo Phase Mismatch: In 2D stereo audio, the Left and Right channels
          rarely cross zero on the exact same sample. Averaging to mono (`axis=1`)
          finds a compromise point, which is why `apply_edge_micro_fade()` should
          still be used afterward to eliminate residual per-channel steps.
        - Timing Drift: Larger `search_window` values find cleaner crossings at
          the cost of pulling the cut further off the rhythmic grid. Keeping the
          window <= 12 ms (~529 samples at 44.1 kHz) stays below the Haas/flam
          perception threshold for most dance percussion.

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` audio array.
        target_sample: Ideal sample index calculated from the beat grid.
        search_window: Samples to search before and after `target_sample`.
            Defaults to 512 samples (~11.6 ms at 44.1 kHz).

    Returns:
        Integer sample index of the closest zero-crossing, or the clamped
        `target_sample` if no zero-crossing exists inside the search window.
    """
    eval_signal: np.ndarray = (
        np.mean(a=audio, axis=1) if audio.ndim > 1 else audio
    )
    total_samples: int = len(eval_signal)

    start_idx: int = max(0, target_sample - search_window)
    end_idx: int = min(total_samples - 1, target_sample + search_window)

    if start_idx >= end_idx:
        return int(np.clip(a=target_sample, a_min=0, a_max=total_samples - 1))

    window: np.ndarray = eval_signal[start_idx:end_idx]

    # librosa.zero_crossings returns a boolean mask where sign changes (+ <-> -).
    crossing_mask: np.ndarray = librosa.zero_crossings(y=window, pad=False)
    zero_crossings: np.ndarray = np.where(crossing_mask)[0]

    # Guardrail: Completely silent or DC-offset segments have no zero-crossings.
    if len(zero_crossings) == 0:
        return int(np.clip(a=target_sample, a_min=0, a_max=total_samples - 1))

    global_crossings: np.ndarray = zero_crossings + start_idx
    distances: np.ndarray = np.abs(global_crossings - target_sample)
    nearest_position: int = int(np.argmin(a=distances))
    return int(global_crossings[nearest_position])


def apply_edge_micro_fade(
    audio: np.ndarray,
    sample_rate: int,
    apply_fade: bool = True,
    fade_ms: float = 3.0,
) -> np.ndarray:
    """Applies a symmetric cosine (S-curve) micro-fade to the start and end edges.

    Even when cuts are snapped to zero-crossings, stereo channels may not cross
    zero simultaneously, or a steep waveform slope (derivative discontinuity) at
    the boundary can still produce a faint click when the loop wraps around.

    Design & Caveats:
        - Cosine S-Curve vs. Linear Ramp: `0.5 * (1 - cos(theta))` has a flat
          zero derivative at both endpoints, avoiding the high-frequency "corner"
          artifacts caused by linear fades on sub-bass transients.
        - Transient Preservation: Keep `fade_ms` between 1.5 ms and 5.0 ms.
          Fades longer than ~8–10 ms can noticeably soften the initial click/punch
          of a Beat 1 kick drum.
        - Immutability & Dtype Safety: Always operates on a copy and preserves
          the input dtype (e.g., `float32` remains `float32`).

    Args:
        audio: 1D `(frames,)` or 2D `(frames, channels)` floating-point array.
        sample_rate: Sample rate of `audio` in Hz (e.g., 44100).
        apply_fade: If False, returns an unmodified copy. Defaults to True.
        fade_ms: Duration of fade-in and fade-out in milliseconds. Defaults to 3.0.

    Returns:
        A new NumPy array with the same shape and dtype as `audio`.

    Raises:
        ValueError: If `audio` is not 1D/2D, `sample_rate <= 0`, or `fade_ms < 0`.
    """
    if audio.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D (mono) or 2D (multi-channel) audio array, got shape {audio.shape}."
        )
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
    if fade_ms < 0:
        raise ValueError(f"fade_ms must be non-negative, got {fade_ms}.")

    faded: np.ndarray = audio.copy()
    if not apply_fade or fade_ms == 0.0 or faded.shape[0] == 0:
        return faded

    num_samples: int = int(faded.shape[0])
    raw_fade_samples: int = round((fade_ms / 1000.0) * sample_rate)

    # Guardrail: Clamp to half the clip length so fade-in and fade-out never overlap.
    fade_samples: int = min(raw_fade_samples, num_samples // 2)
    if fade_samples < 2:
        return faded

    phase: np.ndarray = np.linspace(
        start=0.0,
        stop=np.pi,
        num=fade_samples,
        dtype=np.float64,
    )
    fade_in: np.ndarray = 0.5 * (1.0 - np.cos(phase))
    fade_out: np.ndarray = fade_in[::-1]

    # Reshape 1D envelope (N,) -> (N, 1) to broadcast cleanly across stereo channels.
    if faded.ndim == 2:
        fade_in = fade_in[:, np.newaxis]
        fade_out = fade_out[:, np.newaxis]

    orig_dtype: Any = faded.dtype
    faded[:fade_samples] = (faded[:fade_samples] * fade_in).astype(orig_dtype)
    faded[-fade_samples:] = (faded[-fade_samples:] * fade_out).astype(orig_dtype)

    return faded


def estimate_downbeat_offset(
    onset_env: np.ndarray,
    beat_frames: np.ndarray,
    beats_per_bar: int = 4,
) -> tuple[int, float]:
    """Identifies which beat phase (`0..beats_per_bar-1`) corresponds to Beat 1.

    `librosa.beat.beat_track` detects quarter-note pulses, not bar lines. This
    heuristic sums percussive onset strength across every Nth beat for each
    possible phase and selects the phase with the highest cumulative energy.

    Caveats:
        - Backbeat Traps: In house/techno tracks with loud claps/snares on Beats
          2 & 4 (and minimal crash/bass accents on Beat 1), Beats 2 or 4 can
          outscore Beat 1. Always inspect the returned `confidence` score—values
          below ~0.15 signal that you should verify Beat 1 by ear or in Marimo.
        - Meter Changes & Beatless Breakdowns: Assumes a constant 4/4 grid across
          the analyzed slice. Long unmeasured breakdowns can cause `beat_track`
          to drift out of phase before re-locking at the drop.

    Args:
        onset_env: 1D percussive onset strength envelope over time frames.
        beat_frames: 1D array of frame indices where individual beats occur.
        beats_per_bar: Time signature numerator (default `4` for 4/4 time).

    Returns:
        `(best_phase, confidence)` where `best_phase` is an int in
        `0..beats_per_bar-1` and `confidence` is a float in `[0.0, 1.0]`.
    """
    if len(beat_frames) < beats_per_bar:
        return 0, 0.0

    beat_strengths: np.ndarray = onset_env[beat_frames]
    phase_scores: list[float] = [
        float(np.sum(beat_strengths[phase::beats_per_bar]))
        for phase in range(beats_per_bar)
    ]

    best_phase: int = int(np.argmax(a=phase_scores))

    # Confidence = relative margin between #1 phase and #2 phase.
    # Identical 4-on-the-floor kicks with no downbeat accent yield confidence ~0.0.
    sorted_scores: list[float] = sorted(phase_scores, reverse=True)
    top_score: float = sorted_scores[0]
    runner_up: float = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    confidence: float = (
        round((top_score - runner_up) / top_score, 3) if top_score > 0.0 else 0.0
    )
    return best_phase, confidence


def build_key_theory_metadata(tonic: str, mode: str) -> dict[str, Any]:
    """Derives static, beginner-friendly music theory properties for a key.

    Separating static music-theory derivation from signal processing keeps DSP
    routines focused on waveform math while exposing rich harmonic context for
    musicians, producers, and students.

    Pedagogical Design (Dual Enharmonic Transparency):
        - Beginner musicians frequently encounter conflicting note names for the
          exact same pitch: DAW piano rolls (e.g., Ableton Live) typically label
          all black keys with sharps (`C#`, `D#`, `F#`, `G#`, `A#`), whereas sheet
          music and theory textbooks use flats (`Db`, `Eb`, `Gb`, `Ab`, `Bb`) so
          every letter name (A–G) appears once per scale.
        - Every accidental pitch in `scale_notes`, `diatonic_triads`, and
          `diatonic_7ths` is formatted with both spellings (e.g., `"G# / Ab"`)
          so learners immediately recognize that both labels point to the same
          physical key on a keyboard.

    Music Theory & Physics Formulas:
        - Scale Construction: Steps through the 12-tone chromatic circle from
          `root_idx` using Ionian `(0, 2, 4, 5, 7, 9, 11)` or Aeolian
          `(0, 2, 3, 5, 7, 8, 10)` semitone offsets.
        - Relative Key: Shares the exact same 7 notes. A major key's relative
          minor sits 3 semitones down (`(root_idx - 3) % 12`); a minor key's
          relative major sits 3 semitones up (`(root_idx + 3) % 12`).
        - Parallel Key: Shares the exact same tonic root (`root_idx`) with the
          opposite mode (`major <-> minor`).
        - Octave 1 Sub-Bass Frequency: Maps `root_idx` (`0..11`) to MIDI note
          `24..35` (`C1` through `B1`) and computes equal-tempered frequency via
          `f = 440.0 * 2 ** ((midi_note - 69) / 12)`.

    Args:
        tonic: Canonical root pitch class from `_PITCH_CLASSES` (e.g., `"F"`, `"G#"`).
        mode: Scale mode, either `"major"` or `"minor"`.

    Returns:
        Dictionary containing `tonic_display`, `scale_notes`, `scale_formula`,
        `key_signature`, `relative_key`, `parallel_key`, `diatonic_triads`,
        `diatonic_7ths`, `sub_bass_hz`, and `beginner_summary`.

    Raises:
        ValueError: If `tonic` is not in `_PITCH_CLASSES` or `mode` is not
            `"major"` or `"minor"`.
    """
    if tonic not in _PITCH_CLASSES:
        raise ValueError(
            f"Unsupported tonic '{tonic}'. Expected one of {_PITCH_CLASSES}."
        )
    if mode not in _SCALE_INTERVALS:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'major' or 'minor'.")

    root_idx: int = _PITCH_CLASSES.index(tonic)
    tonic_display: str = _ENHARMONIC_DISPLAY[tonic]
    canonical_key: str = f"{tonic} {mode}"

    # 1. Build the 7-note scale with dual sharp/flat labels for black keys.
    intervals: tuple[int, ...] = _SCALE_INTERVALS[mode]
    raw_scale_roots: list[str] = [
        _PITCH_CLASSES[(root_idx + step) % 12] for step in intervals
    ]
    scale_notes: tuple[str, ...] = tuple(
        _ENHARMONIC_DISPLAY[note] for note in raw_scale_roots
    )

    # 2. Build diatonic triads and 7th chords anchored to Roman numeral degrees.
    triad_templates = _DIATONIC_TRIAD_TEMPLATES[mode]
    diatonic_triads: tuple[str, ...] = tuple(
        f"{roman}: {_ENHARMONIC_DISPLAY[note]} {quality}"
        for note, (roman, _suffix, quality) in zip(
            raw_scale_roots, triad_templates, strict=True
        )
    )

    seventh_templates = _DIATONIC_7TH_TEMPLATES[mode]
    diatonic_7ths: tuple[str, ...] = tuple(
        f"{roman}: {_ENHARMONIC_DISPLAY[note]} ({suffix})"
        for note, (roman, suffix) in zip(
            raw_scale_roots, seventh_templates, strict=True
        )
    )

    # 3. Compute Relative and Parallel key relationships.
    if mode == "major":
        rel_idx: int = (root_idx - 3) % 12
        rel_mode: str = "minor"
        par_mode: str = "minor"
        mode_desc: str = "Ionian (Major) — generally brighter, stable, and resolved"
    else:
        rel_idx = (root_idx + 3) % 12
        rel_mode = "major"
        par_mode = "major"
        mode_desc = "Aeolian (Natural Minor) — generally moodier, deeper, and introspective"

    rel_display: str = _ENHARMONIC_DISPLAY[_PITCH_CLASSES[rel_idx]]
    relative_key: str = f"{rel_display} {rel_mode}"
    parallel_key: str = f"{tonic_display} {par_mode}"

    # 4. Calculate Octave 1 sub-bass fundamental frequency (MIDI 24 = C1 .. 35 = B1).
    midi_octave_1: int = 24 + root_idx
    sub_bass_hz: float = round(440.0 * (2.0 ** ((midi_octave_1 - 69) / 12.0)), 2)

    # 5. Construct a concise plain-English summary for learners.
    has_enharmonics: bool = any("/" in note for note in scale_notes)
    enharmonic_note: str = (
        " Notes with '/' show equivalent names (e.g., G# and Ab are the exact "
        "same key on a piano—DAWs usually show sharps '#', while sheet music "
        "often uses flats 'b')."
        if has_enharmonics
        else " All 7 notes in this scale use natural white keys without sharps or flats."
    )
    beginner_summary: str = (
        f"Home base (tonic) is {tonic_display} in {mode_desc}. "
        f"Its 7-note scale is [{', '.join(scale_notes)}]. "
        f"It shares the exact same notes as its relative key ({relative_key}), "
        f"and its Octave 1 sub-bass root sits at {sub_bass_hz} Hz.{enharmonic_note}"
    )

    return {
        "tonic_display": tonic_display,
        "scale_notes": scale_notes,
        "scale_formula": _SCALE_FORMULAS[mode],
        "key_signature": _KEY_SIGNATURES.get(canonical_key, ""),
        "relative_key": relative_key,
        "parallel_key": parallel_key,
        "diatonic_triads": diatonic_triads,
        "diatonic_7ths": diatonic_7ths,
        "sub_bass_hz": sub_bass_hz,
        "beginner_summary": beginner_summary,
    }


def estimate_key_from_chroma(
    chroma: np.ndarray,
    tonal_threshold: float = 0.55,
) -> KeyEstimate:
    """Estimates musical key from a 12-bin chromagram using Krumhansl-Schmuckler.

    Algorithm:
        1. Collapses the `(12, frames)` Constant-Q chromagram over time into a
           single 12-element pitch-class energy profile.
        2. Computes the Pearson correlation against all 24 circularly shifted
           Major and Minor Krumhansl-Schmuckler (1990) cognitive profiles.
        3. Selects the highest-correlating `(tonic, mode)` pair, maps it to
           Camelot notation, and enriches the result with static music-theory
           metadata (`build_key_theory_metadata`) when tonal confidence meets
           `tonal_threshold`.

    Caveats (Critical for Electronic Music & Short Clips):
        - Relative Major/Minor Ambiguity: Relative pairs (e.g., A minor `8A` vs.
          C major `8B`) share the exact same 7 notes. On short 4-bar loops or
          chord-light tracks, the algorithm may flip between relative major/minor.
        - Single-Note Basslines & Short Clips: Many Tech House and Techno loops
          sit on a single root bass note (pedal tone) without a full scale.
          Without 3rds/5ths/7ths present, correlation drops and mode guesses are
          less reliable—always cross-check `clip_key` against `detected_key`.
        - Percussive / Atonal Loops: Pure drum loops still produce weak broadband
          chroma energy. The `tonal_threshold` (default `0.55`) flags low-confidence
          results with `is_tonal=False` and omits harmonic chord metadata so
          beginners are not misled by chord suggestions on drum breaks.
        - Modal Electronic Music: Krumhansl-Schmuckler only models Ionian (Major)
          and Aeolian (Minor). Phrygian or Dorian grooves (common in Dark/Melodic
          Techno) will snap to the closest standard Minor key.
        - Non-A440 Tuning: Assumes standard A4 = 440 Hz tuning. Vinyl rips or
          pitched DJ sets shifted by +/- 50 cents can degrade chroma accuracy.

    Args:
        chroma: 2D array of shape `(12, frames)` from `librosa.feature.chroma_cqt`.
        tonal_threshold: Minimum Pearson correlation to classify the segment as
            clearly tonal rather than percussive/atonal. Defaults to `0.55`.

    Returns:
        A `KeyEstimate` dataclass with `key`, `tonic`, `mode`, `camelot`,
        `confidence`, `is_tonal`, and beginner-friendly static theory metadata.
    """
    if chroma.size == 0:
        return KeyEstimate(
            key="Unknown",
            tonic="Unknown",
            mode="Unknown",
            camelot="--",
            confidence=0.0,
            is_tonal=False,
            beginner_summary="Audio segment is empty; no tonal center detected.",
        )

    chroma_mean: np.ndarray = np.mean(chroma, axis=1)

    # Guardrail: Constant or silent chroma vectors have zero standard deviation,
    # which would cause np.corrcoef to divide by zero and return NaN.
    if float(np.std(chroma_mean)) < 1e-12:
        return KeyEstimate(
            key="Unknown",
            tonic="Unknown",
            mode="Unknown",
            camelot="--",
            confidence=0.0,
            is_tonal=False,
            beginner_summary="Audio segment is silent or flat-spectrum; no pitch center detected.",
        )

    best_tonic: str = "Unknown"
    best_mode: str = "Unknown"
    best_corr: float = -1.0

    for root_idx, note in enumerate(_PITCH_CLASSES):
        maj_profile: np.ndarray = np.roll(_MAJOR_PROFILE, shift=root_idx)
        min_profile: np.ndarray = np.roll(_MINOR_PROFILE, shift=root_idx)

        maj_corr: float = float(np.corrcoef(chroma_mean, maj_profile)[0, 1])
        min_corr: float = float(np.corrcoef(chroma_mean, min_profile)[0, 1])

        if maj_corr > best_corr:
            best_corr = maj_corr
            best_tonic = note
            best_mode = "major"
        if min_corr > best_corr:
            best_corr = min_corr
            best_tonic = note
            best_mode = "minor"

    confidence: float = round(max(0.0, best_corr), 3)
    is_tonal: bool = confidence >= tonal_threshold
    canonical_key: str = f"{best_tonic} {best_mode}"
    theory: dict[str, Any] = build_key_theory_metadata(tonic=best_tonic, mode=best_mode)

    # Format display key transparently if the tonic itself is an enharmonic pitch
    # (e.g., "G# / Ab minor") while preserving canonical lookup for Camelot.
    display_key: str = f"{theory['tonic_display']} {best_mode}"

    if not is_tonal:
        return KeyEstimate(
            key=display_key,
            tonic=theory["tonic_display"],
            mode=best_mode,
            camelot=_CAMELOT_MAP.get(canonical_key, "--"),
            confidence=confidence,
            is_tonal=False,
            beginner_summary=(
                f"Low tonal confidence ({confidence} < {tonal_threshold}). "
                f"This loop appears mostly percussive or atonal, so scale and "
                f"chord suggestions are omitted (closest weak match: {display_key})."
            ),
        )

    return KeyEstimate(
        key=display_key,
        tonic=theory["tonic_display"],
        mode=best_mode,
        camelot=_CAMELOT_MAP.get(canonical_key, "--"),
        confidence=confidence,
        is_tonal=True,
        scale_notes=theory["scale_notes"],
        scale_formula=theory["scale_formula"],
        key_signature=theory["key_signature"],
        relative_key=theory["relative_key"],
        parallel_key=theory["parallel_key"],
        diatonic_triads=theory["diatonic_triads"],
        diatonic_7ths=theory["diatonic_7ths"],
        sub_bass_hz=theory["sub_bass_hz"],
        beginner_summary=theory["beginner_summary"],
    )