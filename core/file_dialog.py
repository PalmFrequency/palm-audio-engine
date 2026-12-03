"""Cross-platform native file selection dialog utility for audio workflows.

This module isolates GUI toolkit (`tkinter`) lifecycle management behind a single,
blocking function call. It is designed so CLI-first scripts can optionally invoke
a native OS file picker when no command-line path is supplied, or omit the
import entirely when running in headless/automated environments.

Why `tkinter`?
    `tkinter` ships in the Python standard library on Windows, macOS, and most
    desktop Linux distributions, requiring zero third-party GUI dependencies.
    However, calling `filedialog` directly without initializing and hiding a
    root `Tk()` window causes an unwanted blank grey window to appear, and on
    Windows/macOS the dialog often spawns behind the terminal unless explicitly
    promoted to the foreground.

Example Usage:
    # 1. One-line integration with CLI argument fallback:
    filepath = Path(sys.argv[1]) if len(sys.argv) > 1 else pick_audio_file()

    # 2. Standalone interactive prompt:
    selected = pick_audio_file(title="Select Master Stem")
    if selected is None:
        sys.exit(0)
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog

# Audio extensions broadly supported by `soundfile` (libsndfile) and standard
# digital audio workstations. Note: Windows uses semicolon-separated patterns
# inside a single string (e.g., "*.wav;*.flac"), whereas macOS/Linux accept
# space-separated or repeated tuple entries. Tkinter handles space-separated
# patterns cross-platform automatically.
SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (
    "*.wav",
    "*.wave",
    "*.aiff",
    "*.aif",
    "*.flac",
    "*.mp3",
    "*.ogg",
    "*.oga",
    "*.opus",
    "*.m4a",
    "*.aac",
    "*.wma",
    "*.caf",
)


def pick_audio_file(
    title: str = "Select an Audio File",
    initial_dir: Path | str | None = None,
    extra_extensions: tuple[str, ...] = (),
) -> Path | None:
    """Opens a native, platform-independent file dialog filtered for audio files.

    Lifecycle & Window Management:
        1. Instantiates a `tk.Tk()` root object to initialize the OS GUI event loop.
        2. Immediately calls `root.withdraw()` so no blank application window is
           drawn on screen.
        3. Sets `-topmost` to `True` and calls `lift()` / `focus_force()` so the
           file picker appears in front of the active terminal or IDE (such as
           VS Code or PowerShell) rather than hiding behind it.
        4. Runs the modal `filedialog.askopenfilename(...)` call, which blocks
           execution until the user selects a file or cancels.
        5. Guarantees `root.destroy()` runs in a `finally` block so background GUI
           handles are cleanly released even if an interrupt occurs.

    Args:
        title: Window title displayed at the top of the OS file picker.
            Defaults to `"Select an Audio File"`.
        initial_dir: Optional directory path where the dialog should open first.
            If `None`, the OS defaults to the current working directory or last
            visited folder. Defaults to `None`.
        extra_extensions: Optional additional glob patterns (e.g., `("*.rex",)`
            or `("*.sd2",)`) merged into the primary `"Audio Files"` filter.

    Returns:
        A resolved `pathlib.Path` pointing to the chosen file, or `None` if the
        user closed/canceled the dialog or if no graphical display is available.
    """
    # Combine default audio patterns with any caller-supplied extensions,
    # preserving order while deduplicating.
    combined_patterns: tuple[str, ...] = tuple(
        dict.fromkeys((*SUPPORTED_AUDIO_EXTENSIONS, *extra_extensions))
    )
    pattern_string: str = " ".join(combined_patterns)

    # Filetype tuples follow tkinter's `(label, pattern_string)` convention.
    # Including an "All Files" fallback ensures users can still select files
    # with non-standard or uppercase extensions on case-sensitive filesystems.
    filetypes: list[tuple[str, str]] = [
        ("Compatible Audio Files", pattern_string),
        ("WAV / AIFF (Uncompressed)", "*.wav *.wave *.aiff *.aif"),
        ("FLAC / OGG (Lossless & Open)", "*.flac *.ogg *.oga *.opus"),
        ("MP3 / AAC (Compressed)", "*.mp3 *.m4a *.aac"),
        ("All Files", "*.*"),
    ]

    # Resolve initial directory safely to a string if provided.
    resolved_initial_dir: str | None = (
        str(Path(initial_dir).expanduser().resolve())
        if initial_dir is not None
        else None
    )

    root: tk.Tk | None = None
    try:
        # Initialize the underlying Tcl/Tk interpreter. On headless Linux servers
        # without an X11/Wayland display, this raises `tk.TclError`.
        root = tk.Tk()

        # Hide the default empty root window before it ever renders.
        root.withdraw()

        # Force the dialog to float above terminals/IDEs on Windows and macOS.
        root.attributes("-topmost", True)
        root.lift()
        root.focus_force()

        # Open the native OS modal file dialog. Returns "" (empty string) or ()
        # if the user clicks Cancel or presses Escape.
        selected_path: str = filedialog.askopenfilename(
            parent=root,
            title=title,
            initialdir=resolved_initial_dir,
            filetypes=filetypes,
        )

        if not selected_path:
            return None

        return Path(selected_path).resolve()

    except tk.TclError:
        # Gracefully return None if invoked in a headless SSH/Docker environment
        # where no display server exists.
        return None

    finally:
        # Always tear down the Tcl/Tk interpreter so subsequent audio processing
        # or multithreading doesn't collide with an idle GUI event loop.
        if root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass
