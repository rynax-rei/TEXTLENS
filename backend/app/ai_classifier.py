"""Optional Hugging Face sequence-classifier adapter for AI-text analysis.

The model is opt-in. Its raw output is reported separately from the legacy
heuristic score; it is not calibrated and must not be interpreted as proof.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MAX_LENGTH = 512
_CHUNK_OVERLAP = 64
_BATCH_SIZE = 16


class AIClassifierError(RuntimeError):
    """Raised when an explicitly configured classifier cannot be used."""


def configured_model_name() -> str | None:
    value = os.getenv("TEXTLENS_AI_CLASSIFIER_MODEL", "").strip()
    return value or None


def resolve_ai_label_index(id2label: dict, override: str | None = None) -> int:
    """Resolve the AI class from model labels, or an explicit index override."""
    if override is not None and override.strip():
        try:
            index = int(override)
        except ValueError as exc:
            raise AIClassifierError("TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX must be an integer.") from exc
        if index < 0 or index >= len(id2label):
            raise AIClassifierError("Configured AI label index is outside the model's class range.")
        return index

    labels = {int(index): str(label).strip().lower() for index, label in id2label.items()}
    ai_terms = ("ai", "chatgpt", "generated", "machine", "synthetic")
    human_terms = ("human", "real", "organic")
    for index, label in labels.items():
        if any(term in label for term in ai_terms) and not any(term in label for term in human_terms):
            return index

    human_indices = [
        index for index, label in labels.items()
        if any(term in label for term in human_terms)
    ]
    if len(labels) == 2 and len(human_indices) == 1:
        return next(index for index in labels if index != human_indices[0])

    if len(labels) == 2:
        return 1
    raise AIClassifierError(
        "Could not identify the AI class. Set TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX."
    )


@lru_cache(maxsize=2)
def _load_classifier(model_name: str):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(_DEVICE)
        model.eval()
        return tokenizer, model
    except Exception as exc:  # noqa: BLE001 - wrap third-party model errors
        logger.exception("Unable to load configured AI classifier: %s", model_name)
        raise AIClassifierError(
            f"Could not load configured AI classifier '{model_name}': {exc}"
        ) from exc


def _token_windows(token_ids: list[int], window_size: int, overlap: int) -> list[list[int]]:
    if window_size <= 0 or overlap < 0 or overlap >= window_size:
        raise ValueError("Invalid token window or overlap.")
    if not token_ids:
        return []
    stride = window_size - overlap
    windows = [token_ids[start:start + window_size] for start in range(0, len(token_ids), stride)]
    return windows


def classify_ai_text(text: str) -> dict | None:
    """Score overlapping document windows with an optional sequence classifier."""
    model_name = configured_model_name()
    if not model_name:
        return None

    tokenizer, model = _load_classifier(model_name)
    label_index = resolve_ai_label_index(
        model.config.id2label,
        os.getenv("TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX"),
    )
    max_length = min(
        int(getattr(tokenizer, "model_max_length", _MAX_LENGTH)),
        _MAX_LENGTH,
    )
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    window_size = max_length - special_tokens
    if window_size <= _CHUNK_OVERLAP:
        raise AIClassifierError("Configured classifier tokenizer has an unsupported context length.")

    token_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    windows = _token_windows(token_ids, window_size, min(_CHUNK_OVERLAP, window_size - 1))
    if not windows:
        raise AIClassifierError("The classifier could not tokenize the supplied text.")

    weighted_score = 0.0
    total_weight = 0
    with torch.inference_mode():
        for start in range(0, len(windows), _BATCH_SIZE):
            batch_windows = windows[start:start + _BATCH_SIZE]
            features = [
                tokenizer.prepare_for_model(
                    window,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                )
                for window in batch_windows
            ]
            batch = tokenizer.pad(features, padding=True, return_tensors="pt")
            batch = {key: value.to(_DEVICE) for key, value in batch.items()}
            probabilities = torch.softmax(model(**batch).logits, dim=-1)[:, label_index]
            for window, probability in zip(batch_windows, probabilities):
                weight = len(window)
                weighted_score += float(probability.item()) * weight
                total_weight += weight

    return {
        "ai_score": (weighted_score / total_weight) * 100.0,
        "model": model_name,
        "chunks": len(windows),
    }
