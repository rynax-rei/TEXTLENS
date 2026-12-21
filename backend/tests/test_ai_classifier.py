from app.ai_classifier import AIClassifierError, _token_windows, resolve_ai_label_index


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
