"""Portable audio-visual diarization, word-level ASR, and bilingual rendering package."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

if sys.platform == "win32":
    extra_dirs = [p.strip() for p in os.environ.get("EXTRA_CUDA_DLL_DIRS", "").split(os.pathsep) if p.strip()]
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.is_dir():
        for ver in sorted(cuda_root.glob("v12.*"), reverse=True):
            bin_dir = ver / "bin"
            if bin_dir.is_dir():
                extra_dirs.append(str(bin_dir))
    for dll_dir in extra_dirs:
        if os.path.isdir(dll_dir):
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(dll_dir)
            except OSError:
                pass
