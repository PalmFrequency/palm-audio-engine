"""Transparent, rule-based sub-genre compatibility scoring for electronic loops.

Methodology, Authoritative Citations & Caveats:
    1. Feature Selection (Established MIR Standard):
       Tempo (BPM), spectral centroid (perceived brightness), onset density
       (rhythmic activity), and sub-band energy ratio (<= 120 Hz) follow standard
       Music Information Retrieval (MIR) practices for EDM sub-genre analysis:
         - McKinney, M. F., & Breebaart, J. (2003). "Features for Audio and
           Music Classification." *ISMIR 2003*.
         - Collins, N. (2012). "Influence in Early Electronic Dance Music: An
           Audio Content Analysis Investigation." *ISMIR 2012*.
         - Müller, M. (2015). *Fundamentals of Music Processing*. Springer.
    2. Tempo & Phrasing Priors (Industry Consensus):
       BPM ranges reflect Beatport / Traxsource / club DJ conventions for 4/4
       House & Techno. Bar-length priors reflect standard electronic phrasing
       (see DeSantis, D., *Making Music: 74 Creative Strategies for Electronic
       Music Producers*, Ableton).
    3. 120 Hz Sub-Bass Crossover (Audio Engineering Standard):
       Aligned with standard club PA subwoofer crossovers and mono-compatibility
       guidelines (see Katz, B., *Mastering Audio: The Art and the Science*).
    4. Exact Thresholds & Weights (v0.1 Empirical Heuristic Caveat):
       There is NO universal scientific standard for exact spectral centroid Hz
       bounds, sub-bass ratios, or linear feature weights in EDM. Mastering
       chains, EQ curves, and STFT windowing shift these values. The numeric
       ranges and 30/20/20/15/15 weights below are transparent, interpretable
       v0.1 starting priors—NOT ground-truth constants. Every component score is
       exposed via `GenreScoreBreakdown` so users can audit and recalibrate them
       against their own reference track library.
"""

from __future__ import annotations

from dataclasses import dataclass

from loop_scanner.models import EnergyMetrics, GenreScoreBreakdown


@dataclass(frozen=True)
class SubGenreProfile:
    """Target DSP ranges defining the sonic fingerprint of an electronic sub-genre.

    Attributes:
        name: Machine-readable identifier for the sub-genre.
        bpm_range: Typical `(min_bpm, max_bpm)` tempo window.
        ideal_bars: Preferred loop phrase lengths in musical bars.
        sub_bass_range: Target `(min_ratio, max_ratio)` of STFT power <= 120 Hz.
        centroid_hz_range: Target `(min_hz, max_hz)` spectral centroid (brightness).
        onset_density_range: Target `(min_onsets_per_sec, max_onsets_per_sec)`.
    """

    name: str
    bpm_range: tuple[float, float]
    ideal_bars: tuple[int, ...]
    sub_bass_range: tuple[float, float]
    centroid_hz_range: tuple[float, float]
    onset_density_range: tuple[float, float]


# Core 5-genre v0.1 baseline profiles for House & Techno ear-training.
# Note: Sub-genres overlap heavily around 124–126 BPM; bar length, spectral
# brightness, and onset density act as the primary tie-breakers.
CORE_GENRE_PROFILES: dict[str, SubGenreProfile] = {
    "deep_house": SubGenreProfile(
        name="deep_house",
        bpm_range=(118.0, 124.0),
        ideal_bars=(8, 16),
        sub_bass_range=(0.35, 0.65),
        centroid_hz_range=(900.0, 2200.0),   # Warm, filtered chords; darker top end
        onset_density_range=(2.5, 4.8),      # Laid-back, hypnotic pocket
    ),
    "tech_house": SubGenreProfile(
        name="tech_house",
        bpm_range=(124.0, 130.0),
        ideal_bars=(4, 8),
        sub_bass_range=(0.30, 0.60),
        centroid_hz_range=(1500.0, 3200.0),  # Dry hats, snappy claps, vocal chops
        onset_density_range=(4.5, 7.5),      # Busy, syncopated 16th-note percussion
    ),
    "progressive_house": SubGenreProfile(
        name="progressive_house",
        bpm_range=(120.0, 128.0),            # Covers deeper organic (120) to driving peak (128)
        ideal_bars=(16,),
        sub_bass_range=(0.25, 0.50),
        centroid_hz_range=(1600.0, 3500.0),  # Wide arps, atmospheric pads, crisp hats
        onset_density_range=(3.5, 5.8),      # Steady, driving forward momentum
    ),
    "minimal_dub_techno": SubGenreProfile(
        name="minimal_dub_techno",
        bpm_range=(122.0, 130.0),
        ideal_bars=(8, 16),
        sub_bass_range=(0.35, 0.70),
        centroid_hz_range=(700.0, 1900.0),   # Dark, spacious, filtered dub chords
        onset_density_range=(2.0, 4.2),      # Sparse micro-grooves with negative space
    ),
    "melodic_techno": SubGenreProfile(
        name="melodic_techno",
        bpm_range=(122.0, 128.0),
        ideal_bars=(16,),
        sub_bass_range=(0.25, 0.55),
        centroid_hz_range=(1800.0, 4000.0),  # Bright saw/FM leads and emotive synths
        onset_density_range=(3.8, 6.2),      # Driving 16th-note pulse
    ),
}


def _range_fit_score(
    value: float,
    low: float,
    high: float,
    falloff: float,
) -> float:
    """Scores how well `value` fits inside `[low, high]` on a 0.0 to 100.0 scale.

    Values inside `[low, high]` receive a perfect `100.0`. Values outside decay
    linearly to `0.0` over a distance equal to `falloff`.

    Args:
        value: Measured DSP metric value.
        low: Lower bound of the ideal target range.
        high: Upper bound of the ideal target range.
        falloff: Distance outside `[low, high]` at which the score reaches `0.0`.

    Returns:
        Float score between `0.0` and `100.0`, rounded to 1 decimal place.
    """
    if low <= value <= high:
        return 100.0

    distance: float = (low - value) if value < low else (value - high)
    normalized_score: float = max(0.0, 100.0 * (1.0 - (distance / falloff)))
    return round(normalized_score, 1)


def score_genre_fit(
    clip_bpm: float,
    bars: int,
    energy: EnergyMetrics,
) -> dict[str, GenreScoreBreakdown]:
    """Scores a candidate loop against all core sub-genre profiles transparently.

    Weighted Formula (v0.1 Empirical Baseline):
        - 30% BPM fit (strongest single discriminator in MIR EDM literature)
        - 20% Sub-bass ratio fit (separates heavy low-end grooves from thin/bright loops)
        - 20% Rhythmic density fit (separates sparse minimal from busy syncopation)
        - 15% Bar length fit (penalizes phrase-length mismatches gently at 65.0)
        - 15% Brightness / spectral centroid fit (separates dark/filtered vs. airy/bright)

    Caveats:
        - Breakdown False Positives: A beatless breakdown loop with low onset
          density and low sub-bass may accidentally score moderately well for
          sparse genres if viewed in isolation—always check `energy.rms_db` and
          `energy.sub_bass_ratio` alongside `genre_fit`.
        - Double/Half-Time Octave Errors: If `librosa.beat.beat_track` detects
          63 BPM instead of 126 BPM, all `bpm_score` values will drop to 0.0.

    Args:
        clip_bpm: Exact tempo of the candidate loop in BPM.
        bars: Loop length in musical bars.
        energy: Computed `EnergyMetrics` for the candidate loop.

    Returns:
        Dictionary mapping each sub-genre name to its `GenreScoreBreakdown`.
    """
    results: dict[str, GenreScoreBreakdown] = {}

    for key, profile in CORE_GENRE_PROFILES.items():
        bpm_s: float = _range_fit_score(
            value=clip_bpm,
            low=profile.bpm_range[0],
            high=profile.bpm_range[1],
            falloff=12.0,  # 12 BPM outside range -> 0.0
        )
        bar_s: float = 100.0 if bars in profile.ideal_bars else 65.0
        sub_s: float = _range_fit_score(
            value=energy.sub_bass_ratio,
            low=profile.sub_bass_range[0],
            high=profile.sub_bass_range[1],
            falloff=0.35,
        )
        bright_s: float = _range_fit_score(
            value=energy.spectral_centroid_hz,
            low=profile.centroid_hz_range[0],
            high=profile.centroid_hz_range[1],
            falloff=2000.0,
        )
        rhythm_s: float = _range_fit_score(
            value=energy.onset_density,
            low=profile.onset_density_range[0],
            high=profile.onset_density_range[1],
            falloff=3.5,
        )

        overall: float = round(
            0.30 * bpm_s
            + 0.15 * bar_s
            + 0.20 * sub_s
            + 0.15 * bright_s
            + 0.20 * rhythm_s,
            1,
        )

        results[key] = GenreScoreBreakdown(
            overall_score=overall,
            bpm_score=bpm_s,
            bar_length_score=bar_s,
            sub_bass_score=sub_s,
            brightness_score=bright_s,
            rhythmic_density_score=rhythm_s,
        )

    return results