from app.ai_classifier import AIClassifierError, _token_windows, _window_coverage_weights, resolve_ai_label_index


def test_ai_label_index_uses_semantic_model_labels():
    assert resolve_ai_label_index({0: "human", 1: "AI-generated"}) == 1
    assert resolve_ai_label_index({0: "AI", 1: "human"}) == 0


def test_ai_label_index_supports_explicit_override():
    assert resolve_ai_label_index({0: "LABEL_0", 1: "LABEL_1"}, "0") == 0


def test_ai_label_index_rejects_invalid_override():
    try:
        resolve_ai_label_index({0: "LABEL_0", 1: "LABEL_1"}, "4")
    except AIClassifierError:
        pass
    else:
        raise AssertionError("Expected invalid label index to fail.")


def test_token_windows_cover_long_text_with_overlap():
    windows = _token_windows(list(range(10)), window_size=4, overlap=1)
    assert windows == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]


def test_token_windows_handle_empty_input():
    assert _token_windows([], window_size=4, overlap=1) == []


def test_token_windows_cover_each_token_without_gaps():
    tokens = list(range(37))
    windows = _token_windows(tokens, window_size=9, overlap=3)
    reconstructed = windows[0] + [token for window in windows[1:] for token in window[3:]]
    assert reconstructed == tokens



def test_default_classifier_is_modernbert(monkeypatch):
    monkeypatch.delenv("TEXTLENS_AI_CLASSIFIER_MODEL", raising=False)
    from app.ai_classifier import configured_model_name

    assert configured_model_name() == "rasbt/ai-text-detector-modernbert"


def test_classifier_can_be_disabled(monkeypatch):
    monkeypatch.setenv("TEXTLENS_AI_CLASSIFIER_MODEL", "off")
    from app.ai_classifier import configured_model_name

    assert configured_model_name() is None



def test_window_coverage_weights_count_overlapping_tokens_once():
    windows = _token_windows(list(range(10)), window_size=4, overlap=1)
    weights = _window_coverage_weights(windows, overlap=1)
    assert weights == [4, 3, 3]
    assert sum(weights) == 10


def test_window_coverage_weights_handle_short_final_chunk():
    windows = _token_windows(list(range(11)), window_size=4, overlap=1)
    weights = _window_coverage_weights(windows, overlap=1)
    assert weights == [4, 3, 3, 1]
    assert sum(weights) == 11


def test_window_coverage_weights_empty_input():
    assert _window_coverage_weights([], overlap=1) == []
