"""CTC forced alignment for character-token Wav2Vec2 models.

A local Viterbi dynamic program is used instead of the removed
``torchaudio.functional.forced_align`` API. Input windows are kept below 10 seconds
because that is the duration recommended by the selected Vietnamese model card.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from video_transcription_agent.errors import VTAError
from video_transcription_agent.models import TranscriptSegment, Word


class AlignmentError(VTAError):
    """Raised when CTC alignment cannot be computed safely."""


def _viterbi_states(log_probs: np.ndarray, targets: list[int], blank_id: int) -> tuple[list[int], float]:
    """Return expanded-target state indexes and mean log score for the best CTC path."""
    frames = len(log_probs)
    if not targets:
        raise AlignmentError("Transcript không tạo ra token alignment.")
    if frames < len(targets):
        raise AlignmentError(f"Audio quá ngắn: {frames} frame cho {len(targets)} token.")
    extended = [blank_id]
    for token in targets:
        extended.extend((token, blank_id))
    states = len(extended)
    neg_inf = -1.0e30
    score = np.full((frames, states), neg_inf, dtype=np.float32)
    back = np.full((frames, states), -1, dtype=np.int32)
    score[0, 0] = log_probs[0, blank_id]
    score[0, 1] = log_probs[0, extended[1]]

    for frame in range(1, frames):
        for state, token in enumerate(extended):
            candidates = [(score[frame - 1, state], state)]
            if state > 0:
                candidates.append((score[frame - 1, state - 1], state - 1))
            if state > 1 and token != blank_id and token != extended[state - 2]:
                candidates.append((score[frame - 1, state - 2], state - 2))
            best_score, previous_state = max(candidates, key=lambda item: item[0])
            score[frame, state] = best_score + log_probs[frame, token]
            back[frame, state] = previous_state

    final_state = states - 1 if score[-1, states - 1] >= score[-1, states - 2] else states - 2
    if score[-1, final_state] <= neg_inf / 2:
        raise AlignmentError("Không tìm được đường CTC hợp lệ cho transcript.")
    path = [final_state]
    state = final_state
    for frame in range(frames - 1, 0, -1):
        state = int(back[frame, state])
        if state < 0:
            raise AlignmentError("Không thể truy vết CTC state.")
        path.append(state)
    path.reverse()
    return path, float(score[-1, final_state] / frames)


def _group_words(words: list[Word], max_window_seconds: float = 8.5) -> list[list[Word]]:
    """Group Whisper words into bounded CTC windows without splitting a word."""
    groups: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        if not word.text.strip() or not re.search(r"\w", word.text, flags=re.UNICODE):
            continue
        proposed_start = current[0].start if current else word.start
        if current and word.end - proposed_start > max_window_seconds:
            groups.append(current)
            current = []
        if word.end - word.start > max_window_seconds:
            raise AlignmentError(f"Từ quá dài để alignment an toàn: {word.text!r}")
        current.append(word)
    if current:
        groups.append(current)
    return groups


def _align_text_window(
    clip: np.ndarray,
    clip_start: float,
    sample_rate: int,
    text: str,
    processor: Any,
    model: Any,
    blank_id: int,
    vocab: dict[str, int],
    segment_id: int,
) -> tuple[list[tuple[str, float, float]], float]:
    transcript = unicodedata.normalize("NFC", text.lower().strip())
    transcript_for_alignment = re.sub(r"[^\w\s]", " ", transcript, flags=re.UNICODE)
    token_text = re.sub(r"\s+", "|", transcript_for_alignment.strip())
    if not token_text:
        raise AlignmentError(f"Segment {segment_id} không còn ký tự sau chuẩn hóa.")
    unknown = sorted(set(char for char in token_text if char not in vocab))
    if unknown:
        raise AlignmentError(f"Ký tự transcript không có trong vocab: {unknown!r}; segment={segment_id}")
    targets = [vocab[char] for char in token_text]
    if len(clip) < 400:
        raise AlignmentError(f"Audio window quá ngắn ở segment {segment_id}.")
    inputs = processor(clip, sampling_rate=sample_rate, return_tensors="pt", padding=True)
    import torch
    with torch.inference_mode():
        logits = model(inputs.input_values).logits[0]
        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    state_path, mean_score = _viterbi_states(log_probs, targets, blank_id)
    frame_seconds = (len(clip) / sample_rate) / max(1, len(log_probs))

    char_spans: list[tuple[float, float]] = []
    for target_index in range(len(targets)):
        positions = [frame for frame, state in enumerate(state_path) if state == target_index * 2 + 1]
        if not positions:
            raise AlignmentError(f"Token {target_index} không được align ở segment {segment_id}.")
        char_spans.append((clip_start + positions[0] * frame_seconds,
                           clip_start + (positions[-1] + 1) * frame_seconds))

    word_spans: list[tuple[str, float, float]] = []
    current_chars: list[str] = []
    current_times: list[tuple[float, float]] = []
    for char, times in zip(token_text, char_spans, strict=True):
        if char == "|":
            if current_chars:
                word_spans.append(("".join(current_chars), current_times[0][0], current_times[-1][1]))
                current_chars, current_times = [], []
        else:
            current_chars.append(char)
            current_times.append(times)
    if current_chars:
        word_spans.append(("".join(current_chars), current_times[0][0], current_times[-1][1]))
    return word_spans, mean_score


def align_segments(
    audio_path: Path,
    segments: list[TranscriptSegment],
    *,
    model_id: str = "nguyenvulebinh/wav2vec2-base-vietnamese-250h",
) -> tuple[list[TranscriptSegment], dict[str, Any]]:
    """Align ASR word timestamps with CTC; each model input window is under 10 seconds."""
    try:
        import soundfile as sf
        from transformers import AutoModelForCTC, AutoProcessor
    except ImportError as exc:
        raise AlignmentError(
            "Thiếu dependency alignment. Cài bằng: poetry install --with alignment "
            "(hoặc pip install transformers torch)."
        ) from exc

    try:
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForCTC.from_pretrained(model_id)
        model.eval()
    except Exception as exc:
        raise AlignmentError(f"Không tải/khởi tạo được model alignment {model_id}: {exc}") from exc

    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    waveform = audio.mean(axis=1)
    if sample_rate != 16000:
        raise AlignmentError(f"Alignment yêu cầu audio 16 kHz, nhận {sample_rate} Hz.")
    vocab = processor.tokenizer.get_vocab()
    blank_id = processor.tokenizer.pad_token_id
    if blank_id is None:
        raise AlignmentError("Tokenizer không khai báo pad_token_id/CTC blank.")
    if "|" not in vocab:
        raise AlignmentError("Tokenizer không có token phân tách từ '|'.")

    aligned: list[TranscriptSegment] = []
    for segment in segments:
        if not segment.words:
            raise AlignmentError(f"Segment {segment.id} không có word timestamps từ ASR.")
        aligned_words: list[Word] = []
        for group in _group_words(segment.words):
            group_text = " ".join(word.text.strip() for word in group)
            clip_start = max(0.0, group[0].start - 0.15)
            clip_end = min(len(waveform) / sample_rate, group[-1].end + 0.15)
            if clip_end - clip_start >= 9.8:
                raise AlignmentError("Window alignment vượt giới hạn an toàn 9.8 giây.")
            start_sample = int(round(clip_start * sample_rate))
            end_sample = min(len(waveform), int(round(clip_end * sample_rate)))
            clip = waveform[start_sample:end_sample]
            spans, score = _align_text_window(
                clip, clip_start, sample_rate, group_text, processor, model,
                int(blank_id), vocab, segment.id,
            )
            if len(spans) != len(group):
                raise AlignmentError(
                    f"Số từ sau CTC không khớp ASR ở segment {segment.id}: "
                    f"ASR={len(group)}, CTC={len(spans)}."
                )
            for original, (aligned_text, start, end) in zip(group, spans, strict=True):
                aligned_words.append(Word(
                    text=original.text.strip(), start=round(start, 3), end=round(end, 3),
                    confidence=original.confidence, alignment_score=score,
                ))
        aligned.append(TranscriptSegment(
            segment.id, segment.start, segment.end, segment.text, aligned_words,
            segment.language, segment.avg_logprob, segment.no_speech_prob,
        ))
    return aligned, {
        "model_id": model_id,
        "method": "CTC Viterbi",
        "timestamp_unit": "model frame",
        "max_input_window_seconds": 9.8,
        "note": "Frame-level approximate boundaries; verify against manually annotated audio.",
    }
