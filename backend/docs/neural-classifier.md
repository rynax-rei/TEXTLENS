# Neural AI-text classifier

TextLens now includes a transformer classifier in addition
to its existing DistilGPT-2 perplexity and writing-pattern heuristic. The default
model is `rasbt/ai-text-detector-modernbert` (Apache-2.0), a roughly 0.1B-parameter
English binary classifier with an 8,192-token context window. Its model card reports
99.71% best validation accuracy on its own dataset; that is not an independent
TextLens benchmark and must not be presented as TextLens accuracy.

## Enable locally

1. The default model is `rasbt/ai-text-detector-modernbert`. It is downloaded and
   cached on first analysis. Set `TEXTLENS_AI_CLASSIFIER_MODEL=off` to disable it.
2. To test another Hugging Face sequence-classification model, set
   `TEXTLENS_AI_CLASSIFIER_MODEL=owner/model-name` and review its model card,
   dataset, license, labels, and intended domain first.
3. If a replacement model uses generic class names, set
   `TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX=1` (or the correct class index).
4. Models publishing `detector-config.json` can supply `max_length`, `temperature`,
   and `label_mapping.ai`; TextLens applies these values during inference.

The classifier tokenizes long documents into overlapping windows, runs batched
inference, and combines window probabilities weighted by token count. The API
returns `classifier_ai_score`, `classifier_model`, and `classifier_chunks`
separately from `ai_likelihood`. These are model outputs; any calibration supplied by the source model has not
been independently validated on TextLens target data. They are not averaged
together because doing so without benchmark-derived calibration would create a
misleading score.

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
