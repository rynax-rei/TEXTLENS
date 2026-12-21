from app.ai_detector import (
    ngram_repetition,
    sentence_lexical_diversity,
    sentence_starter_repetition,
)


def test_ngram_repetition_detects_repeated_phrases():
    assert ngram_repetition("red blue green red blue green", n=3) > 0


def test_ngram_repetition_handles_short_text():
    assert ngram_repetition("one two", n=3) == 0.0


def test_sentence_lexical_diversity_is_bounded():
    score = sentence_lexical_diversity(["red blue red", "green yellow"])
    assert 0.0 < score <= 1.0


def test_sentence_starter_repetition_detects_reused_openings():
    score = sentence_starter_repetition(
        ["The first example works.", "The second example works.", "Another example."]
    )
    assert score == 2 / 3


def test_sentence_starter_repetition_handles_single_sentence():
    assert sentence_starter_repetition(["Only one sentence."]) == 0.0
