# Neural AI-text classifier

TextLens can optionally run a second, transformer-based sequence classifier in
addition to its existing DistilGPT-2 perplexity and writing-pattern heuristic.

## Enable locally

1. Choose a Hugging Face sequence-classification model trained for human-vs-AI
   text classification and review its model card, dataset, license, and intended
   domain before using it.
2. Set `TEXTLENS_AI_CLASSIFIER_MODEL=owner/model-name` in the backend environment.
3. If the model uses generic class names, set
   `TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX=1` (or the correct class index).
4. Start the backend normally. Model weights are downloaded and cached on first
   use; no model download happens when the setting is blank.

The classifier tokenizes long documents into overlapping windows, runs batched
inference, and combines window probabilities weighted by token count. The API
returns `classifier_ai_score`, `classifier_model`, and `classifier_chunks`
separately from `ai_likelihood`. These are raw, uncalibrated outputs. They are
not averaged together because doing so without benchmark-derived calibration
would create a misleading score.

## Benchmark before trusting it

Prepare a CSV with exactly these columns:

```csv
text,label
"An example passage long enough to score ...",human
"An independently generated passage long enough to score ...",ai
```

Use samples from the intended genres, multiple LLM families and versions,
human authors with varied proficiency, edited AI text, paraphrases, and mixed
authorship. Split by author, source document, and generation session before
running the benchmark; near-duplicates must not cross splits.

Run:

```bash
cd backend
python scripts/evaluate_ai_detector.py path/to/held-out.csv --score-column classifier_ai_score
```

The report includes precision, recall, F1, false-positive rate, ROC-AUC, and a
confusion matrix. Keep a validation set for threshold selection and reserve the
held-out test set for final reporting. Never publish an accuracy claim from a
small or contaminated sample.

## Important limitations

- A classifier can be confidently wrong on unfamiliar domains or newer models.
- Scores are not proof of authorship and should not be used as sole evidence in
  academic or employment decisions.
- A model trained on one generator or one genre may not generalize to others.
- Mixed human/AI authorship is not reliably resolved by a document-level score.
