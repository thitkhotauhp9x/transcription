"""Write transcript documents to JSON, TXT, SRT, and WebVTT."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from video_transcription_agent.errors import OutputExistsError
from video_transcription_agent.models import TranscriptDocument, TranscriptSegment


def _timestamp(seconds: float, separator: str = ",") -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def _write_new(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise OutputExistsError(f"Không ghi đè file kết quả đã tồn tại: {path}") from exc
    return path


def render_txt(segments: Iterable[TranscriptSegment]) -> str:
    return "\n".join(item.text.strip() for item in segments if item.text.strip()) + "\n"


def render_srt(segments: Iterable[TranscriptSegment]) -> str:
    blocks = []
    for index, item in enumerate(segments, start=1):
        blocks.append(f"{index}\n{_timestamp(item.start)} --> {_timestamp(item.end)}\n{item.text.strip()}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(segments: Iterable[TranscriptSegment]) -> str:
    blocks = ["WEBVTT", ""]
    for item in segments:
        blocks.append(f"{_timestamp(item.start, '.') } --> {_timestamp(item.end, '.')}")
        blocks.append(item.text.strip())
        blocks.append("")
    return "\n".join(blocks)


def export_document(document: TranscriptDocument, output_prefix: Path) -> dict[str, str]:
    """Export all formats atomically per file, refusing to overwrite existing files."""
    payload = json.dumps(document.to_dict(), ensure_ascii=False, indent=2) + "\n"
    outputs = {
        "json": Path(f"{output_prefix}.json"),
        "txt": Path(f"{output_prefix}.txt"),
        "srt": Path(f"{output_prefix}.srt"),
        "vtt": Path(f"{output_prefix}.vtt"),
    }
    contents = {
        "json": payload,
        "txt": render_txt(document.segments),
        "srt": render_srt(document.segments),
        "vtt": render_vtt(document.segments),
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise OutputExistsError("Các file đầu ra đã tồn tại, không ghi đè: " + ", ".join(existing))
    written: list[Path] = []
    try:
        for kind, path in outputs.items():
            _write_new(path, contents[kind])
            written.append(path)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return {kind: str(path) for kind, path in outputs.items()}
