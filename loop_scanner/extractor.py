"""Candidate loop extractor, CLI summary renderer, and JSON/WAV exporter.

Workflow:
    1. Loads native stereo audio via `core.audio_io.load_audio`.
    2. Runs `scan_loop_candidates()` across the full track or specified slice.
    3. Prints a scannable CLI summary table (including Detected Key, Downbeat
       Confidence warning, and per-candidate Clip Key / Top Sub-Genre).
    4. Exports the complete `ScanReport` to JSON for visual inspection (Marimo)
       or DAW integration (Ableton-OSC).
    5. Slices and exports the Rank #1 candidate as a click-free `.wav` file
       tagged with bar index, length, exact clip BPM, and Camelot key.
"""

# TO RUN FROM PROJ ROOT: 
# uv run python -m loop_scanner.extractor <path/to/your_track.wav>

from __future__ import annotations

import json
import sys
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


def print_cli_summary(report: ScanReport, top_n: int = 10) -> None:
    """Prints track-level metadata and a scannable CLI table of top/first N loops.

    Args:
        report: Completed `ScanReport` from `scan_loop_candidates()`.
        top_n: Maximum number of candidate rows to display. Defaults to `10`.
    """
    meta: dict[str, Any] = report.metadata
    gk: dict[str, Any] = meta["detected_key"]
    db_conf: float = float(meta["downbeat_confidence"])

    print("\n=== TRACK SCAN SUMMARY ===")
    print(f"Source:              {meta['source_file']}")
    print(f"Detected BPM:        {meta['detected_bpm']} BPM")
    print(
        f"Detected Key:        {gk['key']} ({gk['camelot']}) "
        f"[conf={gk['confidence']:.2f}, tonal={gk['is_tonal']}]"
    )
    conf_warn: str = " [!] Low confidence — verify Beat 1 by ear" if db_conf < 0.15 else ""
    print(f"Downbeat Confidence: {db_conf:.3f}{conf_warn}")
    print(
        f"Complete Bars:       {meta['total_complete_bars']} "
        f"(excluded tail: {meta['excluded_tail_sec']:.2f}s)"
    )

    header: str = (
        f"{'Rank':<5} {'Bar':<5} {'Start(s)':<9} {'BPM':<7} {'Key':<12} "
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
            f"{key_col:<12} "
            f"{candidate.overall_score:<6.1f} "
            f"{candidate.energy.rms_db:<8.1f} "
            f"{candidate.seam.recommended_fade_ms:<6.1f} "
            f"{top_genre} ({breakdown.overall_score:.0f}%)"
        )


if __name__ == "__main__":
    # --- User-Configurable Scan Parameters ---
    target_bars: int = 4
    stride_bars: int = 1                # 1 = exhaustive every-bar; 4 = 4-bar phrases
    slice_start_sec: float = 0.0        # Start of analyzed window in seconds
    slice_end_sec: float | None = None  # None = scan through end of track
    sort_by: str = "score"              # "score" (best first) or "bar" (chronological)
    top_n_display: int = 10             # Rows printed in terminal summary table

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

    # Run loop candidate scanning inside a context-managed TerminalSpinner.
    # Passing `spinner.update` injects a thread-safe `(current, total) -> None`
    # callback into `scan_loop_candidates()`:
    #   - Phase 1 (Beat/Downbeat detection): Displays elapsed timer `[0.8s]`.
    #   - Phase 2 (Candidate scoring loop): Transitions to `45.0% (90/200) [2.1s]`.
    #   - Exit: Replaces the line with `✓ Scanning all 8-bar candidates (4.35s)`.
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
            on_progress=spinner.update,
        )


    # 1. Print immediate terminal feedback.
    print_cli_summary(report=report, top_n=top_n_display)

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
    print(f"Exported Rank #1 clip (Bar {winner.bar_index}, {result.clip_key}) to: {wav_path.resolve()}")