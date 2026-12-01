from pathlib import Path
from tkinter import Tk, filedialog

import numpy as np
import soundfile as sf

# To run this module standalone, use the following command from your project root:

# uv run python -m core.audio_io

# (audio_io.py lives inside the core package and uses a if __name__ == "__main__": block. 
# Running it as a module from your project root enables Python to resolve the package 
# paths properly.)

# Example Execution and Output:
# PS C:\Users\dev\Documents\VS_Code_Projects_LOCAL\palm-audio-engine> uv run python -m core.audio_io
# File: Michael Jackson - Wanna Be Startin' Somethin' (Single Version).wav
# Sample Rate: 44100 Hz | Shape: (441000,) | Dtype: float32
# load_and_slice_audio  (Seek Read): 19.141 ms

# • The number 441000: This is the total count of audio frames (samples) in your slice. 
#   Because your sample rate is 44,100 Hz (44,100 samples per second) and your test script 
#   sliced the first 10.0 seconds, 44,100 × 10 = 441,000 samples.
# • The trailing comma (441000,): In Python, a single value inside parentheses needs a 
#   trailing comma to indicate a 1-element tuple rather than a plain integer. This confirms your 
#   array is 1D (mono) because mono=True averaged the left and right channels together.
# • What it would look like in stereo: If you passed mono=False, the shape would be a 
#   2D tuple: (441000, 2), representing 441,000 rows (time frames) by 2 columns (left and right 
#   audio channels).


def select_audio_file() -> Path | None:
    """Opens a native, cross-platform file dialog to pick an audio file."""
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True) # Keep the file dialog on top of other windows
    file_path: str = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[("Audio Files", "*.wav *.mp3 *.aiff *.aif"), ("All Files", "*.*")],
    )
    root.destroy()
    return Path(file_path) if file_path else None


def load_and_slice_audio(
    file_path: str | Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Loads a .wav, .mp3, or .aiff file into a standard float32 NumPy array
    by seeking directly to the requested time window (in seconds) without
    loading the entire file into memory.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    with sf.SoundFile(file = path, mode = "r") as f:
        sample_rate: int = f.samplerate
        total_frames: int = f.frames

        # Calculate exact frame bounds, clamped to valid file boundaries
        start_idx: int = min(max(0, round(number = start_sec * sample_rate)), total_frames)
        if end_sec is not None:
            end_idx: int = min(max(start_idx, round(number = end_sec * sample_rate)), total_frames)
        else:
            end_idx: int = total_frames

        frames_to_read: int = end_idx - start_idx

        # Seek directly to start_idx and read only the required frames
        f.seek(frames = start_idx)
        # Load directly as 32-bit float (shape: [frames, channels] or [frames])
        data: np.ndarray = f.read(
            frames = frames_to_read,
            dtype = "float32",
            always_2d = True,
        )
        # always_2d=True + np.mean(..., axis=1): Guarantees consistent behavior 
        # whether you load a mono synth stem or a stereo master track, returning 
        # a clean 1D float32 array ready for FFT/BPM/key analysis (or keeping 
        # stereo if mono=False).

    # Convert to mono by averaging channels if requested
    if mono:
        data = np.mean(a = data, axis = 1, dtype = np.float32)

    return data, sample_rate



def load_audio(
    file_path: str | Path,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Convenience wrapper to load an entire audio file into a float32 NumPy array.
    Returns (samples, sample_rate) where samples has shape (frames,) if mono=True
    or (frames, channels) if mono=False.
    """
    return load_and_slice_audio(
        file_path = file_path,
        start_sec = 0.0,
        end_sec = None,
        mono = mono,
    )



def save_audio(
    file_path: str | Path,
    audio: np.ndarray,
    sr: int,
    subtype: str = "PCM_24",
) -> Path:
    """
    Writes a 1D (frames,) or 2D (frames, channels) NumPy audio array to disk.
    Defaults to 24-bit PCM WAV, ideal for dropping directly into Ableton Live.
    """
    out_path = Path(file_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    sf.write(file = out_path, data = audio, samplerate = sr, subtype = subtype)
    return out_path


if __name__ == "__main__":
    import time

    chosen_file: Path | None = select_audio_file()
    if chosen_file:
        start_time = 0.0
        end_time = 10.0

        # Optional Benchmark (seek + partial read. Note: There is no warm-up pass, 
        # so the first read may be slower due to OS disk caching.
        t0: float = time.perf_counter()
        samples, sr = load_and_slice_audio(
            file_path = chosen_file, 
            start_sec = start_time, 
            end_sec = end_time
        )
        t1: float = time.perf_counter()
        ms_elapsed: float = (t1 - t0) * 1000

        print(f"File: {chosen_file.name}")
        print(f"Sample Rate: {sr} Hz | Shape: {samples.shape} | Dtype: {samples.dtype}")
        print(f"load_and_slice_audio  (Seek Read): {ms_elapsed:.3f} ms")
    else:
        print("No file selected.")

