"""End-to-end local video transcription pipeline (M1–M6)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from video_transcription_agent.asr.whisper import transcribe_chunks
from video_transcription_agent.alignment.ctc import align_segments
from video_transcription_agent.errors import OutputExistsError, VTAError
from video_transcription_agent.export.writers import export_document
from video_transcription_agent.media.extractor import extract_audio
from video_transcription_agent.media.probe import probe_media
from video_transcription_agent.models import TranscriptDocument
from video_transcription_agent.vad.silero import detect_speech, write_speech_chunks
from video_transcription_agent.validation.transcript import validate_segments


def run_pipeline(
    input_path: Path,
    *,
    output_dir: Path | None = None,
    model_size: str = "small",
    language: str = "vi",
    device: str = "cpu",
    compute_type: str = "int8",
    vad_threshold: float = 0.5,
    align: bool = True,
    aligner_model: str = "nguyenvulebinh/wav2vec2-base-vietnamese-250h",
) -> dict[str, Any]:
    """Run M1–M6 sequentially; publish persistent outputs only after processing succeeds."""
    source = input_path.expanduser().resolve()
    if not source.is_file():
        raise VTAError(f"Không tìm thấy file đầu vào: {source}")
    destination_dir = (output_dir or source.parent).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    audio_path = destination_dir / f"{source.stem}.16k-mono.wav"
    output_prefix = destination_dir / f"{source.stem}.transcript"
    export_paths = [Path(f"{output_prefix}.{extension}") for extension in ("json", "txt", "srt", "vtt")]
    existing = [path for path in [audio_path, *export_paths] if path.exists()]
    if existing:
        raise OutputExistsError(
            "Đầu ra đã tồn tại, không ghi đè: " + ", ".join(str(path) for path in existing)
        )
    if source == audio_path:
        raise OutputExistsError("Đường dẫn audio đầu ra trùng file nguồn.")

    with tempfile.TemporaryDirectory(prefix=".vta-work-", dir=destination_dir) as work_dir:
        work_path = Path(work_dir)
        temporary_audio = work_path / f"{source.stem}.16k-mono.wav"

        # M1: extract into a temporary workspace. Failed later stages leave no stale WAV.
        audio_result = extract_audio(source, temporary_audio)
        audio_metadata = probe_media(temporary_audio)
        audio_duration = float(audio_metadata.get("format", {}).get("duration", 0.0))
        if audio_duration <= 0:
            raise VTAError("Không xác định được thời lượng audio sau M1.")

        # M2: VAD and chunk extraction; temporary chunks are cleaned on exit.
        speech_segments = detect_speech(temporary_audio, threshold=vad_threshold)
        if not speech_segments:
            raise VTAError("VAD không phát hiện vùng giọng nói nào trong audio.")
        chunks = write_speech_chunks(temporary_audio, speech_segments, work_path / "chunks")
        if not chunks:
            raise VTAError("Không tạo được audio chunks từ kết quả VAD.")

        # M3: local ASR.
        transcript_segments, asr_metadata = transcribe_chunks(
            chunks, model_size=model_size, language=language,
            device=device, compute_type=compute_type,
        )
        if not transcript_segments:
            raise VTAError("ASR không tạo ra transcript.")

        # M4: structural validation; source text is preserved, never silently corrected.
        validation = validate_segments(transcript_segments, audio_duration)
        if not validation["valid"]:
            raise VTAError(f"Transcript validation thất bại: {validation['issues']}")

        # M5: CTC forced alignment. It can be disabled explicitly for a faster ASR-only run.
        alignment_metadata: dict[str, Any] = {"enabled": False}
        if align:
            transcript_segments, alignment_metadata = align_segments(
                temporary_audio, transcript_segments, model_id=aligner_model
            )
            post_alignment_validation = validate_segments(transcript_segments, audio_duration)
            if not post_alignment_validation["valid"]:
                raise VTAError(f"Alignment tạo timestamp không hợp lệ: {post_alignment_validation['issues']}")
            validation = post_alignment_validation

        # M6: prepare transcript exports; metadata points to the final published WAV path.
        audio_result = {**audio_result, "output": str(audio_path)}
        document = TranscriptDocument(
            source=str(source), audio=str(audio_path), language=language,
            duration_seconds=audio_duration, model=f"faster-whisper:{model_size}",
            segments=transcript_segments,
            metadata={
                "audio_extraction": audio_result,
                "vad": {"engine": "silero-vad", "threshold": vad_threshold,
                        "speech_segments": len(speech_segments)},
                "asr": asr_metadata,
                "validation": validation,
                "alignment": alignment_metadata,
                "pipeline_stages": ["M1", "M2", "M3", "M4"] + (["M5"] if align else []) + ["M6"],
            },
        )
        exports = export_document(document, output_prefix)
        try:
            # Atomic no-overwrite publication on the same filesystem.
            os.link(temporary_audio, audio_path)
        except Exception:
            for exported_path in exports.values():
                Path(exported_path).unlink(missing_ok=True)
            raise

    return {
        "source": str(source), "audio": str(audio_path),
        "duration_seconds": audio_duration,
        "speech_segments": len(speech_segments),
        "transcript_segments": len(transcript_segments),
        "word_count": validation["word_count"],
        "validation": validation,
        "alignment": alignment_metadata,
        "exports": exports,
    }
