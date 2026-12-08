"""Candidate loop extractor, CLI summary renderer, and JSON/WAV exporter.

Workflow:
    1. Loads native stereo audio via `core.audio_io.load_audio`.
    2. Runs `scan_loop_candidates()` across the full track or specified slice.
    3. Prints a scannable CLI summary table, a full Global Harmonic Theory
       Breakdown, an optional Linear Harmonic Timeline, and the Rank #1 clip's
       harmonic breakdown if it modulates from the global key.
    4. Exports the complete `ScanReport` to JSON for visual inspection (Marimo)
       or DAW integration (Ableton-OSC).
    5. Slices and exports the Rank #1 candidate as a click-free `.wav` file
       tagged with bar index, length, exact clip BPM, and Camelot key.

Usage (from project root):
    uv run python -m loop_scanner.extractor <path/to/your_track.wav>
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from core.audio_io import load_audio, save_audio
from core.cli_progress import TerminalSpinner
from core.file_dialog import pick_audio_file
from loop_scanner.dsp_utils import apply_edge_micro_fade
from loop_scanner.models import LoopCandidateReport, LoopSliceResult, ScanReport
from loop_scanner.scanner import scan_loop_candidates


def extract_loop_from_candidate(
    audio: np.ndarray,
    sr: int,
    candidate: LoopCandidateReport,
    metadata: dict[str, Any],
    apply_micro_fade: bool = True,
    override_fade_ms: float | None = None,
) -> LoopSliceResult:
    """Slices native audio for a chosen LoopCandidateReport and applies micro-fades.

    Args:
        audio: Full native 1D `(frames,)` or 2D `(frames, channels)` audio buffer.
        sr: Native sample rate of `audio` in Hz.
        candidate: Selected `LoopCandidateReport` from a `ScanReport`.
        metadata: `ScanReport.metadata` dictionary (provides `detected_bpm` and
            `detected_key`).
        apply_micro_fade: Whether to apply a symmetric cosine micro-fade at both
            ends. Defaults to `True`.
        override_fade_ms: Optional manual fade duration in ms. If `None`, uses
            the candidate's `seam.recommended_fade_ms`. Defaults to `None`.

    Returns:
        A `LoopSliceResult` containing the click-free audio slice and metadata.
    """
    raw_slice: np.ndarray = audio[candidate.start_sample : candidate.end_sample]

    fade_ms: float = (
        override_fade_ms
        if override_fade_ms is not None
        else candidate.seam.recommended_fade_ms
    )

    sliced_audio: np.ndarray = apply_edge_micro_fade(
        audio=raw_slice,
        sample_rate=sr,
        apply_fade=apply_micro_fade,
        fade_ms=fade_ms,
    )

    dk: dict[str, Any] = metadata.get("detected_key", {})
    detected_key_label: str = (
        f"{dk.get('key', 'Unknown')} ({dk.get('camelot', '--')})"
        if dk.get("is_tonal", False)
        else "Atonal / Percussive"
    )
    clip_key_label: str = (
        f"{candidate.clip_key.key} ({candidate.clip_key.camelot})"
        if candidate.clip_key.is_tonal
        else "Atonal / Percussive"
    )

    return LoopSliceResult(
        audio_slice=sliced_audio,
        detected_bpm=float(metadata.get("detected_bpm", 0.0)),
        clip_bpm=candidate.clip_bpm,
        detected_key=detected_key_label,
        clip_key=clip_key_label,
        bars=candidate.bars,
        start_sample=candidate.start_sample,
        end_sample=candidate.end_sample,
        start_time_sec=candidate.start_time_sec,
        end_time_sec=candidate.end_time_sec,
    )


def _print_harmonic_profile(label: str, key_data: dict[str, Any]) -> None:
    """Prints the rich static music-theory breakdown for a KeyEstimate dict.

    Args:
        label: Section header text (e.g., `"GLOBAL HARMONIC PROFILE"`).
        key_data: Dictionary serialized from a `KeyEstimate` dataclass.
    """
    print(f"\n--- {label} ---")
    if not key_data.get("is_tonal", False):
        print(f"Summary:         {key_data.get('beginner_summary', 'Atonal / Percussive')}")
        return

    scale_notes: list[str] | tuple[str, ...] = key_data.get("scale_notes", ())
    triads: list[str] | tuple[str, ...] = key_data.get("diatonic_triads", ())
    sevenths: list[str] | tuple[str, ...] = key_data.get("diatonic_7ths", ())

    print(
        f"Key / Camelot:   {key_data['key']} ({key_data['camelot']}) "
        f"[conf={key_data['confidence']:.3f}]"
    )
    print(f"Scale Notes:     {', '.join(scale_notes)}")
    print(f"Scale Formula:   {key_data.get('scale_formula', '')}")
    print(f"Key Signature:   {key_data.get('key_signature', '')}")
    print(
        f"Relationships:   Relative = {key_data.get('relative_key', '')} | "
        f"Parallel = {key_data.get('parallel_key', '')}"
    )
    print(f"Sub-Bass (Oct1): {key_data.get('sub_bass_hz')} Hz")
    print(f"Diatonic Triads: {' | '.join(triads)}")
    print(f"Diatonic 7ths:   {' | '.join(sevenths)}")
    print(f"Beginner Note:   {key_data.get('beginner_summary', '')}")


def print_cli_summary(
    report: ScanReport,
    top_n: int = 10,
    show_harmonic_timeline: bool = True,
) -> None:
    """Prints track-level metadata, harmonic theory breakdown, and top/first N loops.

    Args:
        report: Completed `ScanReport` from `scan_loop_candidates()`.
        top_n: Maximum number of candidate rows to display. Defaults to `10`.
        show_harmonic_timeline: Whether to print the run-length encoded linear
            harmonic timeline. Defaults to `True`.
    """
    meta: dict[str, Any] = report.metadata
    dk: dict[str, Any] = meta["detected_key"]
    db_conf: float = float(meta["downbeat_confidence"])

    print("\n=== TRACK SCAN SUMMARY ===")
    print(f"Source:              {meta['source_file']}")
    print(f"Detected BPM:        {meta['detected_bpm']} BPM")
    print(
        f"Detected Key:        {dk['key']} ({dk['camelot']}) "
        f"[conf={dk['confidence']:.2f}, tonal={dk['is_tonal']}]"
    )
    conf_warn: str = " [!] Low confidence — verify Beat 1 by ear" if db_conf < 0.15 else ""
    print(f"Downbeat Confidence: {db_conf:.3f}{conf_warn}")
    print(
        f"Complete Bars:       {meta['total_complete_bars']} "
        f"(excluded tail: {meta['excluded_tail_sec']:.2f}s)"
    )

    # Print rich music-theory breakdown for the global track key.
    _print_harmonic_profile("GLOBAL HARMONIC PROFILE", dk)

    # Optional linear macro-harmonic timeline (run-length encoded by starting bar).
    if show_harmonic_timeline and meta.get("harmonic_timeline"):
        print("\n--- HARMONIC TIMELINE (Linear) ---")
        for seg in meta["harmonic_timeline"]:
            bars_str: str = (
                f"Bar {seg['start_bar']}"
                if seg["start_bar"] == seg["end_bar"]
                else f"Bars {seg['start_bar']}–{seg['end_bar']}"
            )
            cam: str = f" ({seg['camelot']})" if seg["camelot"] != "--" else ""
            print(
                f"  {bars_str:<13} [{seg['start_time_sec']:>6.1f}s – {seg['end_time_sec']:>6.1f}s]  "
                f"{seg['key']}{cam}"
            )

    # Widened Key column (<18) to cleanly fit dual enharmonic names (e.g. "1A G# / Ab minor").
    header: str = (
        f"{'Rank':<5} {'Bar':<5} {'Start(s)':<9} {'BPM':<7} {'Key':<18} "
        f"{'Score':<6} {'RMS(dB)':<8} {'Fade':<6} {'Top Sub-Genre'}"
    )
    print("\n" + header)
    print("-" * len(header))

    for candidate in report.candidates[:top_n]:
        top_genre, breakdown = max(
            candidate.genre_fit.items(),
            key=lambda item: item[1].overall_score,
        )
        key_col: str = (
            f"{candidate.clip_key.camelot} {candidate.clip_key.key}"
            if candidate.clip_key.is_tonal
            else "Atonal"
        )
        print(
            f"{candidate.rank:<5} "
            f"{candidate.bar_index:<5} "
            f"{candidate.start_time_sec:<9.2f} "
            f"{candidate.clip_bpm:<7.2f} "
            f"{key_col:<18} "
            f"{candidate.overall_score:<6.1f} "
            f"{candidate.energy.rms_db:<8.1f} "
            f"{candidate.seam.recommended_fade_ms:<6.1f} "
            f"{top_genre} ({breakdown.overall_score:.0f}%)"
        )

    # If Rank #1 has a different tonal key than the global track key, print its breakdown too.
    if report.candidates:
        winner = min(report.candidates, key=lambda c: c.rank)
        if winner.clip_key.is_tonal and winner.clip_key.key != dk.get("key"):
            _print_harmonic_profile(
                f"RANK #1 CLIP HARMONIC PROFILE (Bar {winner.bar_index})",
                asdict(winner.clip_key),
            )


if __name__ == "__main__":
    # --- User-Configurable Scan Parameters ---
    target_bars: int = 8                 # Desired loop length in bars (e.g., 2, 4, 8, 16)
    stride_bars: int = 1                 # 1 = exhaustive every-bar; 4 = 4-bar phrases
    slice_start_sec: float = 0.0         # Start of analyzed window in seconds
    slice_end_sec: float | None = None   # None = scan through end of track
    sort_by: str = "score"               # "score" (best first) or "bar" (chronological)
    tonal_threshold: float = 0.42        # Lowered from 0.55 for analog/percussive dance tracks
    show_harmonic_timeline: bool = True  # Toggle linear harmonic timeline in terminal output
    top_n_display: int = 10              # Rows printed in terminal summary table

    filepath: Path | None = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else pick_audio_file()
    )
    if not filepath:
        print("No file selected.")
        sys.exit(0)

    y: np.ndarray
    sr: int
    with TerminalSpinner(message=f"Loading '{filepath.name}'"):
        y, sr = load_audio(file_path=filepath, mono=False)

    report: ScanReport
    with TerminalSpinner(
        message=f"Scanning all {target_bars}-bar candidates"
    ) as spinner:
        report = scan_loop_candidates(
            audio=y,
            sr=sr,
            source_name=filepath.name,
            bars=target_bars,
            stride_bars=stride_bars,
            slice_start_sec=slice_start_sec,
            slice_end_sec=slice_end_sec,
            sort_by=sort_by,
            tonal_threshold=tonal_threshold,
            on_progress=spinner.update,
        )

    # 1. Print immediate terminal feedback + harmonic theory breakdown.
    print_cli_summary(
        report=report,
        top_n=top_n_display,
        show_harmonic_timeline=show_harmonic_timeline,
    )

    # 2. Export the complete JSON report for Marimo visualization or Ableton-OSC.
    export_dir: Path = Path("exports")
    export_dir.mkdir(exist_ok=True)
    json_path: Path = export_dir / f"{filepath.stem}_{target_bars}bar_scan.json"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2),
        encoding="utf-8",
    )
    print(
        f"\nSaved full JSON report ({len(report.candidates)} candidates) to: "
        f"{json_path.resolve()}"
    )

    if not report.candidates:
        print("No valid loop candidates found to export.")
        sys.exit(0)

    # 3. Export the #1 ranked candidate as a click-free WAV clip tagged with BPM & Key.
    winner: LoopCandidateReport = min(report.candidates, key=lambda c: c.rank)
    result: LoopSliceResult = extract_loop_from_candidate(
        audio=y,
        sr=sr,
        candidate=winner,
        metadata=report.metadata,
    )

    rounded_clip_bpm: int = round(result.clip_bpm)
    key_tag: str = (
        winner.clip_key.camelot if winner.clip_key.is_tonal else "Atonal"
    )
    wav_name: str = (
        f"{filepath.stem}_bar{winner.bar_index}_{result.bars}bar_"
        f"{rounded_clip_bpm}bpm_{key_tag}.wav"
    )
    wav_path: Path = export_dir / wav_name
    save_audio(file_path=wav_path, audio=result.audio_slice, sr=sr)
    print(
        f"Exported Rank #1 clip (Bar {winner.bar_index}, {result.clip_key}) to: "
        f"{wav_path.resolve()}"
    )