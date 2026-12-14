"""Audio preparation: hand the model 16 kHz mono, whatever the client sent."""

from __future__ import annotations

import os
import shutil
import subprocess


def ffmpeg_bin() -> str:
    return os.environ.get("MLX_ASR_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"


def to_wav16k(data: bytes, workdir: str, name: str = "in") -> str:
    """Write `data` to `workdir` and return a 16 kHz mono WAV path.

    Clients send whatever their recorder produced (m4a from iOS, webm from a
    browser, 48 kHz wav from a Mac app). If ffmpeg is missing or fails we return
    the original bytes untouched and let the model deal with it.
    """
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, name + ".bin")
    with open(src, "wb") as f:
        f.write(data)

    dst = os.path.join(workdir, name + ".16k.wav")
    try:
        proc = subprocess.run(
            [ffmpeg_bin(), "-y", "-loglevel", "error", "-i", src,
             "-ar", "16000", "-ac", "1", dst],
            capture_output=True, timeout=120, check=False,
        )
        if proc.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 44:
            return dst
    except (OSError, subprocess.SubprocessError):
        pass
    return src
