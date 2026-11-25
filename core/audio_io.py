from pathlib import Path
from tkinter import Tk, filedialog

import numpy as np
import soundfile as sf


def select_audio_file() -> Path | None:
    """Opens a native, cross-platform file dialog to pick an audio file."""
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True) # Keep the file dialog on top of other windows
    file_path = filedialog.askopenfilename(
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
    and slices it by time (in seconds).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Load directly as 32-bit float (shape: [frames, channels] or [frames])
    data, sample_rate = \
        sf.read(path, dtype="float32", always_2d=True)
    # always_2d=True + np.mean(..., axis=1): Guarantees consistent behavior 
    # whether you load a mono synth stem or a stereo master track, returning 
    # a clean 1D float32 array ready for FFT/BPM/key analysis (or keeping 
    # stereo if mono=False).

    # Convert to mono by averaging channels if requested
    if mono:
        data = np.mean(data, axis=1)

    # Convert time bounds (seconds) to sample indices and slice
    start_idx = max(0, int(start_sec * sample_rate))
    end_idx = int(end_sec * sample_rate) if end_sec is not None else len(data)
    sliced_data = data[start_idx:end_idx]

    return sliced_data, sample_rate


if __name__ == "__main__":
    # Quick standalone test: pops up file picker and slices the first 5 seconds
    chosen_file = select_audio_file()
    if chosen_file:
        samples, sr = load_and_slice_audio(chosen_file, start_sec=0.0, end_sec=5.0)
        print(f"Loaded: {chosen_file.name}")
        print(f"Sample Rate: {sr} Hz | Shape: {samples.shape} | Dtype: {samples.dtype}")
    else:
        print("No file selected.")
