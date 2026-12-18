"""Run a real Silero ONNX initialization and inference smoke test."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from video_transcription_agent.vad.silero import detect_speech


def main() -> None:
    with TemporaryDirectory() as directory:
        audio_path = Path(directory) / "silence.wav"
        sf.write(
            audio_path,
            np.zeros(16_000, dtype=np.float32),
            16_000,
            subtype="PCM_16",
        )
        result = detect_speech(audio_path)
        if not isinstance(result, list):
            raise RuntimeError("Silero VAD returned an invalid result type.")

    print("Silero VAD ONNX smoke test: PASS")


if __name__ == "__main__":
    main()
