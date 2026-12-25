from app.ai_detector import (
    lexical_diversity,
    ngram_repetition,
    repetition_score,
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



def test_sentence_lexical_diversity_counts_words():
    assert sentence_lexical_diversity(["red blue red", "green yellow"]) == 0.8333333333333333


def test_ngram_repetition_counts_repeated_trigrams():
    assert ngram_repetition("red blue green red blue green", n=3) == 0.25


def test_lexical_diversity_and_repetition_use_word_tokens():
    text = "Cats chase mice. Cats chase birds."
    assert lexical_diversity(text) == 4 / 6
    assert repetition_score(text) == 4 / 6



def test_classifier_fields_are_optional_when_not_configured():
    from app.schemas import AIDetectResponse

    response = AIDetectResponse(
        ai_likelihood=50.0,
        avg_perplexity=80.0,
        burstiness=10.0,
        sentence_scores=[80.0],
        sentences=["A sample sentence."],
    )
    assert response.classifier_ai_score is None
    assert response.classifier_model is None
