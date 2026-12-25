"""Optional Hugging Face sequence-classifier adapter for AI-text analysis.

The model is opt-in. Its raw output is reported separately from the legacy
heuristic score; it is not calibrated and must not be interpreted as proof.
"""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache

from huggingface_hub import hf_hub_download

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DEFAULT_MODEL = "rasbt/ai-text-detector-modernbert"
_DEFAULT_MAX_LENGTH = 512
_CHUNK_OVERLAP = 64
_BATCH_SIZE = max(1, min(8, int(os.getenv("TEXTLENS_AI_BATCH_SIZE", "4"))))


class AIClassifierError(RuntimeError):
    """Raised when an explicitly configured classifier cannot be used."""


def configured_model_name() -> str | None:
    value = os.getenv("TEXTLENS_AI_CLASSIFIER_MODEL", _DEFAULT_MODEL).strip()
    return None if value.lower() in {"", "off", "none", "disabled"} else value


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
        metadata = {}
        try:
            metadata_path = hf_hub_download(
                repo_id=model_name,
                filename="detector-config.json",
            )
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except Exception:
            # Generic sequence classifiers need not publish detector metadata.
            logger.info("No detector-config.json found for %s; using model config defaults.", model_name)
        return tokenizer, model, metadata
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
    windows: list[list[int]] = []
    start = 0
    while start < len(token_ids):
        windows.append(token_ids[start:start + window_size])
        if start + window_size >= len(token_ids):
            break
        start += stride
    return windows



def _window_coverage_weights(windows: list[list[int]], overlap: int) -> list[int]:
    """Assign each token to one window so overlap is not double-counted."""
    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")
    if not windows:
        return []
    weights = [len(windows[0])]
    for window in windows[1:]:
        weights.append(max(1, len(window) - overlap))
    return weights


def classify_ai_sentences(sentences: list[str]) -> list[float] | None:
    """Return independent per-sentence AI-class scores (percent), if enabled."""
    model_name = configured_model_name()
    if not model_name:
        return None
    if not sentences:
        return []

    tokenizer, model, metadata = _load_classifier(model_name)
    label_mapping = metadata.get("label_mapping", {})
    configured_ai_index = label_mapping.get("ai")
    label_index = (
        int(configured_ai_index)
        if configured_ai_index is not None
        else resolve_ai_label_index(
            model.config.id2label,
            os.getenv("TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX"),
        )
    )
    tokenizer_limit = int(getattr(tokenizer, "model_max_length", _DEFAULT_MAX_LENGTH))
    max_length = min(int(metadata.get("max_length", tokenizer_limit)), tokenizer_limit)
    temperature = float(metadata.get("temperature", 1.0))
    if temperature <= 0:
        raise AIClassifierError("Classifier temperature must be greater than zero.")

    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(sentences), _BATCH_SIZE):
            batch_text = sentences[start:start + _BATCH_SIZE]
            encoded = tokenizer(
                batch_text,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(_DEVICE) for key, value in encoded.items()}
            logits = model(**encoded).logits.float() / temperature
            probabilities = torch.softmax(logits, dim=-1)[:, label_index]
            scores.extend(float(value.item()) * 100.0 for value in probabilities)
    return scores


def classify_ai_text(text: str) -> dict | None:
    """Score overlapping document windows with an optional sequence classifier."""
    model_name = configured_model_name()
    if not model_name:
        return None

    tokenizer, model, metadata = _load_classifier(model_name)
    label_mapping = metadata.get("label_mapping", {})
    configured_ai_index = label_mapping.get("ai")
    label_index = (
        int(configured_ai_index)
        if configured_ai_index is not None
        else resolve_ai_label_index(
            model.config.id2label,
            os.getenv("TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX"),
        )
    )
    tokenizer_limit = int(getattr(tokenizer, "model_max_length", _DEFAULT_MAX_LENGTH))
    metadata_limit = int(metadata.get("max_length", tokenizer_limit))
    max_length = min(tokenizer_limit, metadata_limit)
    temperature = float(metadata.get("temperature", 1.0))
    if temperature <= 0:
        raise AIClassifierError("Classifier temperature must be greater than zero.")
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
    coverage_weights = _window_coverage_weights(windows, min(_CHUNK_OVERLAP, window_size - 1))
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
            logits = model(**batch).logits.float() / temperature
            probabilities = torch.softmax(logits, dim=-1)[:, label_index]
            batch_weights = coverage_weights[start:start + len(batch_windows)]
            for window, probability, weight in zip(batch_windows, probabilities, batch_weights):
                # Count overlap only once when averaging document-level evidence.
                weighted_score += float(probability.item()) * weight
                total_weight += weight

    return {
        "ai_score": (weighted_score / total_weight) * 100.0,
        "model": model_name,
        "chunks": len(windows),
    }
