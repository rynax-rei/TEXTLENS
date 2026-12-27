import pytest

from scripts.evaluate_detector import evaluate, to_binary_label


def test_label_mapping_recognizes_human_markers():
    assert to_binary_label("human") == 0
    assert to_binary_label("written_by_human") == 0
    assert to_binary_label("GPT-4") == 1


def test_label_mapping_supports_exact_human_label_override():
    assert to_binary_label("person", human_label="person") == 0
    assert to_binary_label("machine", human_label="person") == 1


def test_evaluation_returns_metrics_and_confusion_matrix():
    report = evaluate([0, 0, 1, 1], [10.0, 80.0, 70.0, 90.0], threshold=50.0)
    assert report["sample_count"] == 4
    assert report["accuracy"] == pytest.approx(0.75)
    assert report["roc_auc"] == pytest.approx(0.75)
    assert report["specificity_human"] == pytest.approx(0.5)
    assert report["false_positive_rate_human"] == pytest.approx(0.5)
    assert report["confusion_matrix"]["rows_actual_human_ai"] == [[1, 1], [0, 2]]
    assert report["score_percentiles"]["median"] == pytest.approx(75.0)


def test_evaluation_rejects_invalid_scores():
    with pytest.raises(ValueError, match="between 0 and 100"):
        evaluate([0, 1], [-1.0, 80.0])


@pytest.mark.parametrize("threshold", [-1.0, 101.0, float("nan")])
def test_evaluation_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="Threshold"):
        evaluate([0, 1], [10.0, 90.0], threshold=threshold)


def test_evaluation_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="only 0"):
        evaluate([0, 2], [10.0, 90.0])


def test_evaluation_rejects_empty_input():
    with pytest.raises(ValueError, match="non-empty"):
        evaluate([], [])
