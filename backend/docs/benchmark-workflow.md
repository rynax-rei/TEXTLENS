# TextLens detector benchmark workflow

TextLens includes a reproducible evaluation script for the configured neural classifier. It computes accuracy, balanced accuracy, AI precision/recall/F1, human specificity, false-positive rate, ROC-AUC, Brier score, score distribution, and a confusion matrix from labeled CSV rows. The evaluator validates thresholds, labels, and model outputs before writing a report.

## Dataset

Use the [RAID benchmark](https://github.com/liamdugan/raid) or another dataset whose licensing and labels you have reviewed. RAID is intentionally large and includes multiple generators, genres, and adversarial transformations. Download a labeled split to your local machine; do not commit dataset files or model weights to this repository.

RAID's common fields include `generation` (text) and `model` (source/generator label). The script treats labels containing `human`, `written_by_human`, or `real` as human and all other labels as AI. Check the dataset's label semantics first; for custom data, use `--human-label` to specify the exact human class.

## Run

From the `backend` directory, install the backend requirements and configure the classifier environment variable if needed:

```bash
# Small smoke run
python scripts/evaluate_detector.py --csv data/raid_sample.csv --limit 100 --output reports/smoke.json

# Full selected split
python scripts/evaluate_detector.py --csv data/raid_test.csv --output reports/raid-test.json

# If your exact human label is "human-written"
python scripts/evaluate_detector.py --csv data/custom.csv --human-label human-written
```

The output report is JSON and contains the model identifier, sample count, threshold, metrics, human false-positive diagnostics, score distribution, and confusion matrix. It creates the output directory if needed. The script scores rows sequentially using TextLens's current document classifier; this is deliberately simple and may take substantial time on a large split.

## Evaluation protocol

1. Separate training, validation, and final test sources/authors/generation sessions to reduce leakage.
2. Tune model choices and thresholds only on training/validation data.
3. Freeze model, preprocessing, and threshold before final held-out evaluation.
4. Report results by genre, generator, language, text length, and attack type when those metadata are available.
5. Inspect false positives on human-written work and false negatives on generated work.
6. Re-evaluate after every model/preprocessing update.

ROC-AUC evaluates ranking; Brier score reflects probability quality. The current classifier's output is not necessarily calibrated, so Brier score should be treated as a diagnostic. Do not claim detector accuracy from unit tests, a tiny smoke sample, or the training split. The benchmark script evaluates the current model; it does not fine-tune weights. Training requires a separately designed, source-aware training pipeline and careful held-out testing.

## Known limitations

- The classifier output is not a validated probability of authorship.
- Dataset label inference is heuristic unless `--human-label` is specified.
- A dataset's labels may include edited, mixed-authorship, or non-human non-AI classes; inspect them before interpreting metrics.
- Results do not establish performance on every current language model or commercial detector.
