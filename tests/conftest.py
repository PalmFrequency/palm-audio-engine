from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# conftest.py is automatically loaded by pytest. Putting reusable synthetic audio builders 
# here keeps your actual test files short and readable, and will also serve your future 
# FFT/BPM/key tests.

# Reusable Pattern: Whenever you build new modules in analyzers/ or 
# generators/, you can reuse make_test_wav in tests/conftest.py and add 
# matching test_<module>.py files to tests/.

# PS C:\Users\dev\Documents\VS_Code_Projects_LOCAL\palm-audio-engine> uv run pytest
# ===================================== test session starts =====================================
# platform win32 -- Python 3.13.16, pytest-9.2.0, pluggy-1.7.0
# rootdir: C:\Users\dev\Documents\VS_Code_Projects_LOCAL\palm-audio-engine
# configfile: pyproject.toml
# testpaths: tests
# collected 6 items                                                                              

# tests\test_audio_io.py ......                                                            [100%]

# ====================================== 6 passed in 0.43s ======================================
# PS C:\Users\dev\Documents\VS_Code_Projects_LOCAL\palm-audio-engine> 

@pytest.fixture
def make_test_wav(tmp_path: Path) -> Callable[..., Path]:
    """
    Factory fixture that writes a synthetic WAV file with known frequencies
    and exact sample values to pytest's automatic temporary directory.
    """
    def _create(
        filename: str = "test.wav",
        duration_sec: float = 2.0,
        sample_rate: int = 44100,
        channels: int = 2,
    ) -> Path:
        num_frames = int(duration_sec * sample_rate)
        t = np.linspace(
            start = 0.0, 
            stop = duration_sec, 
            num = num_frames, 
            endpoint = False, 
            dtype = np.float32)
        if channels == 1:
            # 440 Hz sine wave (A4)
            audio = 0.5 * np.sin(2 * np.pi * 440.0 * t)
        else:
            # Stereo: Left = 440 Hz (amp 0.5), Right = 880 Hz (amp 0.25)
            left = 0.5 * np.sin(2 * np.pi * 440.0 * t)
            right = 0.25 * np.sin(2 * np.pi * 880.0 * t)
            audio = np.column_stack(tup = (left, right))

        file_path: Path = tmp_path / filename
        sf.write(
            file = file_path, 
            data = audio, 
            samplerate = sample_rate, 
            subtype = "FLOAT")
        return file_path

    return _create