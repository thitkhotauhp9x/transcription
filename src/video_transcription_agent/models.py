"""Shared typed data models for the transcription pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SpeechSegment:
    start: float
    end: float
    audio_path: str | None = None
    speech_probability: float | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid speech segment: {self.start}..{self.end}")


@dataclass(slots=True)
class Word:
    text: str
    start: float
    end: float
    confidence: float | None = None
    alignment_score: float | None = None


@dataclass(slots=True)
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    language: str = "vi"
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


@dataclass(slots=True)
class TranscriptDocument:
    source: str
    audio: str
    language: str
    duration_seconds: float
    model: str
    segments: list[TranscriptSegment]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
