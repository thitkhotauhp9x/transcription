import sys
from types import ModuleType, SimpleNamespace

from video_transcription_agent.asr.whisper import transcribe_chunks
from video_transcription_agent.models import SpeechSegment


def test_asr_shifts_chunk_timestamps_to_source_timeline(monkeypatch, tmp_path):
    class FakeWhisperModel:
        def __init__(self, *_args, **_kwargs):
            pass

        def transcribe(self, *_args, **_kwargs):
            word = SimpleNamespace(word=" chào", start=0.2, end=0.7, probability=0.9)
            segment = SimpleNamespace(
                start=0.1, end=0.8, text=" chào", words=[word],
                avg_logprob=-0.2, no_speech_prob=0.01,
            )
            return iter([segment]), SimpleNamespace(language="vi")

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    chunk = tmp_path / "chunk.wav"
    chunk.write_bytes(b"test")

    segments, metadata = transcribe_chunks(
        [SpeechSegment(12.0, 13.0, str(chunk))], model_size="tiny"
    )

    assert segments[0].start == 12.1
    assert segments[0].end == 12.8
    assert segments[0].words[0].start == 12.2
    assert segments[0].words[0].end == 12.7
    assert metadata["language"] == "vi"
