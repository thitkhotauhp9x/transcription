from video_transcription_agent.models import TranscriptSegment, Word
from video_transcription_agent.validation.transcript import normalize_for_comparison, validate_segments


def test_normalization_preserves_vietnamese_diacritics():
    assert normalize_for_comparison("  XIN   CHÀO ") == "xin chào"
    assert normalize_for_comparison("ma") != normalize_for_comparison("má")


def test_validate_valid_transcript():
    segments = [TranscriptSegment(1, 0.2, 1.0, "Xin chào", [
        Word("Xin", 0.2, 0.5), Word("chào", 0.5, 1.0)
    ])]
    result = validate_segments(segments, 2.0)
    assert result["valid"] is True
    assert result["word_count"] == 2


def test_validate_rejects_invalid_timestamp():
    segments = [TranscriptSegment(1, 0.2, 3.0, "Xin chào", [])]
    result = validate_segments(segments, 2.0)
    assert result["valid"] is False
    assert result["issues"][0]["code"] == "INVALID_SEGMENT_TIME"
