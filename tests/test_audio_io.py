from pathlib import Path

import numpy as np
import pytest

from core.audio_io import load_and_slice_audio


def test_load_full_mono_default(make_test_wav) -> None:
    wav_path = make_test_wav(
        duration_sec = 2.0, 
        sample_rate = 44100, 
        channels = 2)

    data, sr = load_and_slice_audio(file_path = wav_path)

    assert sr == 44100
    assert data.shape == (88200,)
    assert data.dtype == np.float32


def test_load_stereo_preserves_channels(make_test_wav) -> None:
    wav_path = make_test_wav(
        duration_sec = 1.0, 
        sample_rate = 48000, 
        channels = 2)

    data, sr = load_and_slice_audio(
        file_path = wav_path, 
        mono = False)

    assert sr == 48000
    assert data.shape == (48000, 2)
    assert data.dtype == np.float32


def test_seek_slice_matches_exact_sample_values(make_test_wav) -> None:
    sr = 44100
    wav_path = make_test_wav(
        duration_sec = 3.0, 
        sample_rate = sr, 
        channels = 1)

    # Slice from 1.0s to 2.0s
    sliced, out_sr = load_and_slice_audio(
        file_path = wav_path, 
        start_sec = 1.0, 
        end_sec = 2.0, 
        mono = True)
    full, _ = load_and_slice_audio(
        file_path = wav_path, 
        mono = True)

    assert out_sr == sr
    assert sliced.shape == (44100,)
    np.testing.assert_allclose(
        actual = sliced, 
        desired = full[44100:88200], 
        atol = 1e-6)


def test_out_of_bounds_clamping(make_test_wav) -> None:
    wav_path = make_test_wav(
        duration_sec = 1.0, 
        sample_rate = 44100, 
        channels = 2)

    # Negative start and end beyond file duration should clamp cleanly
    # It tests your defensive boundary clamping to make sure accidental 
    # negative timestamps don't cause an error or read from the end of 
    # the file (like standard Python negative list indexing arr[-5:] would).
    data, sr = load_and_slice_audio(
        file_path = wav_path, 
        start_sec = -5.0, 
        end_sec = 10.0)

    assert sr == 44100
    assert data.shape == (44100,)


def test_inverted_or_past_end_range_returns_empty_array(make_test_wav) -> None:
    wav_path = make_test_wav(
        duration_sec = 1.0, 
        sample_rate = 44100, 
        channels = 2)

    # Start beyond total duration
    data, sr = load_and_slice_audio(
        file_path = wav_path, 
        start_sec = 5.0, 
        end_sec = 6.0)

    assert sr == 44100
    assert data.shape == (0,)
    assert data.dtype == np.float32

# In Python's pathlib.Path module, the / operator is overloaded to join file 
# paths safely across operating systems. For example, on your Windows machine, 
# tmp_path / "does_not_exist.wav" evaluates to a WindowsPath like:
# C:\Users\dev\AppData\Local\Temp\pytest-of-dev\...\does_not_exist.wav
def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing_path: Path = tmp_path / "does_not_exist.wav"

    with pytest.raises(expected_exception = FileNotFoundError):
        load_and_slice_audio(file_path = missing_path)
