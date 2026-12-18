from types import SimpleNamespace

import numpy as np
import torch

from video_transcription_agent.alignment.ctc import _align_text_window


class FakeProcessor:
    def __call__(self, _clip, **_kwargs):
        return SimpleNamespace(input_values=torch.ones((1, 10), dtype=torch.float32))


class FakeModel:
    def __call__(self, _input_values):
        target_path = [0, 1, 0, 2, 0, 3, 0]
        logits = torch.full((1, len(target_path), 4), -10.0)
        for frame, token in enumerate(target_path):
            logits[0, frame, token] = 10.0
        return SimpleNamespace(logits=logits)


def test_align_text_window_groups_characters_into_words():
    spans, score = _align_text_window(
        np.zeros(16000, dtype=np.float32), 2.0, 16000, "a b",
        FakeProcessor(), FakeModel(), 0, {"a": 1, "|": 2, "b": 3}, 1,
    )
    assert [item[0] for item in spans] == ["a", "b"]
    assert spans[0][1] < spans[1][1]
    assert score <= 0
