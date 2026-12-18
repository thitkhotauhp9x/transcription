import numpy as np

from video_transcription_agent.alignment.ctc import _group_words, _viterbi_states
from video_transcription_agent.models import Word


def test_ctc_viterbi_aligns_simple_target():
    probabilities = np.full((3, 3), -8.0, dtype=np.float32)
    probabilities[0, 0] = 0.0
    probabilities[1, 1] = 0.0
    probabilities[2, 0] = 0.0

    state_path, score = _viterbi_states(probabilities, [1], blank_id=0)

    assert state_path == [0, 1, 2]
    assert score <= 0


def test_ctc_viterbi_supports_repeated_characters_with_blank_between():
    probabilities = np.full((5, 2), -9.0, dtype=np.float32)
    probabilities[0, 0] = 0.0
    probabilities[1, 1] = 0.0
    probabilities[2, 0] = 0.0
    probabilities[3, 1] = 0.0
    probabilities[4, 0] = 0.0
    states, _ = _viterbi_states(probabilities, [1, 1], blank_id=0)
    assert states == [0, 1, 2, 3, 4]


def test_alignment_groups_words_below_maximum_window():
    words = [Word("một", 0.0, 1.0), Word("hai", 1.0, 2.0), Word("ba", 9.0, 10.0)]
    groups = _group_words(words, max_window_seconds=8.5)
    assert [[word.text for word in group] for group in groups] == [["một", "hai"], ["ba"]]
