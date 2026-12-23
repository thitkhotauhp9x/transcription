"""Regression tests for language-neutral timestamp validation fixtures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from video_transcription_agent.models import TranscriptSegment, Word
from video_transcription_agent.validation.transcript import validate_segments


FIXTURES = Path(__file__).parent / "fixtures" / "transcripts"


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def to_segments(data: dict[str, Any]) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(
            id=item["id"],
            start=item["start"],
            end=item["end"],
            text=item["text"],
            words=[Word(**word) for word in item["words"]],
            language=data["language"],
        )
        for item in data["segments"]
    ]


@pytest.mark.parametrize(
    "filename",
    ["zh_valid.json", "vi_valid.json"],
)
def test_valid_multilingual_fixtures_pass(filename: str) -> None:
    fixture = load_fixture(filename)
    result = validate_segments(to_segments(fixture), fixture["duration_seconds"])

    assert result["valid"] is fixture["expected_valid"]
    assert [issue["code"] for issue in result["issues"]] == fixture["expected_issue_codes"]


def test_chinese_invalid_word_times_are_reproduced() -> None:
    fixture = load_fixture("zh_invalid_word_times.json")
    result = validate_segments(to_segments(fixture), fixture["duration_seconds"])

    assert result["valid"] is False
    assert [issue["code"] for issue in result["issues"]] == fixture["expected_issue_codes"]
    assert [issue["word_index"] for issue in result["issues"]] == [1, 1]
    invalid_time = result["issues"][0]
    assert invalid_time["word_start"] == 9.2
    assert invalid_time["segment_start"] == 10.0
    assert invalid_time["allowed_start_min"] == 9.5


def test_fixture_directory_contains_no_media_payloads() -> None:
    forbidden = {".mp4", ".mov", ".mkv", ".avi", ".wav", ".mp3", ".m4a"}
    found = [
        path.relative_to(FIXTURES).as_posix()
        for path in FIXTURES.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden
    ]
    assert found == [], f"Media files must not be committed as transcript fixtures: {found}"
