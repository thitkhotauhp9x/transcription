"""Non-destructive transcript validation; never silently rewrites recognized words."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from video_transcription_agent.models import TranscriptSegment


def normalize_for_comparison(text: str) -> str:
    """Normalize Unicode and whitespace for comparison without removing diacritics."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).strip()).casefold()


def validate_segments(segments: list[TranscriptSegment], duration: float) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    previous_start = -1.0
    for index, segment in enumerate(segments):
        if not segment.text.strip():
            issues.append({"code": "EMPTY_TEXT", "segment_id": segment.id})
        if segment.start < 0 or segment.end <= segment.start or segment.end > duration + 0.5:
            issues.append({"code": "INVALID_SEGMENT_TIME", "segment_id": segment.id,
                           "start": segment.start, "end": segment.end, "duration": duration})
        if segment.start < previous_start:
            issues.append({"code": "NON_MONOTONIC_SEGMENTS", "segment_id": segment.id})
        previous_start = segment.start
        previous_word_end = segment.start
        for word_index, word in enumerate(segment.words):
            if word.end <= word.start or word.start < segment.start - 0.5 or word.end > segment.end + 0.5:
                issues.append({
                    "code": "INVALID_WORD_TIME",
                    "segment_id": segment.id,
                    "word_index": word_index,
                    "word_start": word.start,
                    "word_end": word.end,
                    "segment_start": segment.start,
                    "segment_end": segment.end,
                    "allowed_start_min": segment.start - 0.5,
                    "allowed_end_max": segment.end + 0.5,
                })
            if word.start < previous_word_end - 0.1:
                issues.append({
                    "code": "OVERLAPPING_WORDS", "segment_id": segment.id,
                    "word_index": word_index,
                })
            previous_word_end = max(previous_word_end, word.end)
    return {
        "valid": not issues,
        "segment_count": len(segments),
        "word_count": sum(len(item.words) for item in segments),
        "issues": issues,
        "normalization": "Unicode NFC + whitespace only; Vietnamese diacritics preserved",
    }
