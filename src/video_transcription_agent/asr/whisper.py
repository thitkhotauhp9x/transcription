"""Local faster-whisper transcription adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from video_transcription_agent.errors import VTAError
from video_transcription_agent.models import SpeechSegment, TranscriptSegment, Word


class ASRError(VTAError):
    """Raised when local ASR fails."""


def transcribe_chunks(
    chunks: list[SpeechSegment], *, model_size: str = "small", language: str = "vi",
    device: str = "cpu", compute_type: str = "int8", beam_size: int = 5,
) -> tuple[list[TranscriptSegment], dict[str, Any]]:
    """Transcribe VAD chunks. Returned timestamps are shifted to source timeline."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ASRError(
            "Thiếu faster-whisper. Cài bằng: poetry install --with asr "
            "(hoặc pip install faster-whisper)."
        ) from exc

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        raise ASRError(f"Không khởi tạo được faster-whisper ({model_size}/{device}): {exc}") from exc

    results: list[TranscriptSegment] = []
    segment_id = 1
    for chunk in chunks:
        if not chunk.audio_path:
            raise ASRError("Speech chunk thiếu audio_path.")
        try:
            iterator, info = model.transcribe(
                str(Path(chunk.audio_path)), language=language, beam_size=beam_size,
                word_timestamps=True, vad_filter=False, condition_on_previous_text=False,
            )
            for item in iterator:
                words = [
                    Word(
                        text=(word.word or "").strip(),
                        start=round(chunk.start + float(word.start), 3),
                        end=round(chunk.start + float(word.end), 3),
                        confidence=float(word.probability) if word.probability is not None else None,
                    )
                    for word in (item.words or [])
                ]
                results.append(TranscriptSegment(
                    id=segment_id,
                    start=round(chunk.start + float(item.start), 3),
                    end=round(chunk.start + float(item.end), 3),
                    text=item.text.strip(), words=words,
                    language=getattr(info, "language", language) or language,
                    avg_logprob=getattr(item, "avg_logprob", None),
                    no_speech_prob=getattr(item, "no_speech_prob", None),
                ))
                segment_id += 1
        except Exception as exc:
            raise ASRError(f"ASR thất bại tại đoạn {chunk.start:.2f}-{chunk.end:.2f}s: {exc}") from exc
    return results, {
        "model_size": model_size, "device": device,
        "compute_type": compute_type, "language": language,
    }
