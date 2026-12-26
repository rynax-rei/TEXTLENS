"""Regression tests for the detector's non-model scoring contracts.

These tests intentionally avoid loading neural weights. Model quality requires
separate, held-out benchmark evaluation; unit tests cannot establish accuracy.
"""
import pytest

from app.ai_detector import DEFAULT_CONFIG, ScoringConfig, _scale, split_sentences


def test_default_scoring_weights_sum_to_one():
    weights = (
        DEFAULT_CONFIG.weight_perplexity
        + DEFAULT_CONFIG.weight_burstiness
        + DEFAULT_CONFIG.weight_length_burstiness
        + DEFAULT_CONFIG.weight_repetition
        + DEFAULT_CONFIG.weight_diversity
    )
    assert weights == pytest.approx(1.0)


def test_invalid_scoring_weight_total_is_rejected():
    with pytest.raises(ValueError, match="sum to 1.0"):
        ScoringConfig(
            weight_perplexity=0.5,
            weight_burstiness=0.5,
            weight_length_burstiness=0.5,
            weight_repetition=0.5,
            weight_diversity=0.5,
        )


@pytest.mark.parametrize(
    ("value", "floor", "invert", "expected"),
    [
        (0.0, 60.0, True, 100.0),
        (60.0, 60.0, True, 0.0),
        (120.0, 60.0, True, 0.0),
        (30.0, 60.0, True, 50.0),
        (30.0, 60.0, False, 50.0),
        (120.0, 60.0, False, 100.0),
        (-10.0, 60.0, False, 0.0),
    ],
)
def test_scale_is_bounded_and_monotonic(value, floor, invert, expected):
    assert _scale(value, floor, invert=invert) == pytest.approx(expected)


def test_sentence_split_keeps_common_abbreviations_with_sentence():
    sentences = split_sentences("Dr. Rao reviewed the draft. It was clear.")
    assert sentences == ["Dr. Rao reviewed the draft.", "It was clear."]


def test_sentence_split_handles_empty_and_whitespace():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_sentence_split_preserves_final_unpunctuated_fragment():
    assert split_sentences("First sentence. final fragment") == [
        "First sentence.",
        "final fragment",
    ]
