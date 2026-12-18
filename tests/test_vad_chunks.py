from pathlib import Path

import numpy as np
import soundfile as sf

from video_transcription_agent.models import SpeechSegment
from video_transcription_agent.vad.silero import write_speech_chunks


def test_write_chunks_preserves_source_offsets_and_audio(tmp_path: Path):
    source = tmp_path / "source.wav"
    samples = np.linspace(-0.2, 0.2, 16000, dtype=np.float32)
    sf.write(source, samples, 16000, subtype="PCM_16")

    chunks = write_speech_chunks(source, [SpeechSegment(0.25, 0.75)], tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].start == 0.25
    assert chunks[0].end == 0.75
    assert Path(chunks[0].audio_path).is_file()
    chunk_audio, sample_rate = sf.read(chunks[0].audio_path)
    assert sample_rate == 16000
    assert len(chunk_audio) == 8000
