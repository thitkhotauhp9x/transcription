import json
from pathlib import Path

import pytest

from video_transcription_agent.errors import OutputExistsError
from video_transcription_agent.export.writers import export_document, render_srt, render_vtt
from video_transcription_agent.models import TranscriptDocument, TranscriptSegment, Word


def _document() -> TranscriptDocument:
    return TranscriptDocument(
        source="input.mp4", audio="input.wav", language="vi", duration_seconds=2.0,
        model="test", segments=[TranscriptSegment(1, 0.25, 1.5, "Xin chào", [
            Word("Xin", 0.25, 0.7), Word("chào", 0.7, 1.5)
        ])]
    )


def test_export_all_formats(tmp_path: Path):
    result = export_document(_document(), tmp_path / "sample.transcript")
    assert set(result) == {"json", "txt", "srt", "vtt"}
    assert json.loads(Path(result["json"]).read_text(encoding="utf-8"))["language"] == "vi"
    assert "Xin chào" in Path(result["txt"]).read_text(encoding="utf-8")
    assert "00:00:00,250 --> 00:00:01,500" in Path(result["srt"]).read_text(encoding="utf-8")
    assert "WEBVTT" in Path(result["vtt"]).read_text(encoding="utf-8")


def test_export_refuses_overwrite(tmp_path: Path):
    existing = tmp_path / "sample.transcript.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(OutputExistsError):
        export_document(_document(), tmp_path / "sample.transcript")
    assert existing.read_text(encoding="utf-8") == "keep"


def test_renderers_handle_empty_segments():
    assert render_srt([]) == ""
    assert render_vtt([]) == "WEBVTT\n"
