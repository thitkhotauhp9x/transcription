"""Read-only runtime dependency diagnostics."""
from __future__ import annotations

import importlib
import importlib.util
import shutil
from typing import Any


MODULES = {
    "soundfile": "soundfile",
    "numpy": "numpy",
    "torch": "torch",
    "torchaudio": "torchaudio",
    "silero-vad": "silero_vad",
    "onnxruntime": "onnxruntime",
    "faster-whisper": "faster_whisper",
    "transformers": "transformers",
}


def environment_report() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for executable in ("ffmpeg", "ffprobe"):
        checks[executable] = {"available": shutil.which(executable) is not None,
                              "path": shutil.which(executable)}
    for package, module_name in MODULES.items():
        available = importlib.util.find_spec(module_name) is not None
        version = None
        if available:
            try:
                module = importlib.import_module(module_name)
                version = getattr(module, "__version__", None)
                if version is None and package in {"torch", "torchaudio"}:
                    version = getattr(module, "version", None)
                    version = getattr(version, "__version__", None)
            except Exception as exc:
                checks[package] = {"available": False, "error": str(exc)}
                continue
        checks[package] = {"available": available, "version": version}

    torch_version = checks.get("torch", {}).get("version")
    audio_version = checks.get("torchaudio", {}).get("version")
    compatible = None
    if torch_version and audio_version:
        torch_mm = ".".join(str(torch_version).split("+")[0].split(".")[:2])
        audio_mm = ".".join(str(audio_version).split("+")[0].split(".")[:2])
        compatible = torch_mm == audio_mm
    checks["torch_torchaudio_compatibility"] = {
        "compatible_major_minor": compatible,
        "torch": torch_version,
        "torchaudio": audio_version,
    }
    required = ("ffmpeg", "ffprobe", "soundfile", "numpy", "torch",
                "silero-vad", "onnxruntime", "faster-whisper", "transformers")
    return {"ready_for_full_pipeline": all(
        checks.get(name, {}).get("available", False) for name in required
    ), "checks": checks}
