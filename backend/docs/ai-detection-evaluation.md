# AI Detection: Evaluation and Calibration

TextLens reports an experimental AI-likelihood score from writing-pattern signals. It is **not** a probability, plagiarism verdict, or proof of authorship. Short passages, technical writing, non-native English, and heavily edited text can produce misleading scores.

## Signal families currently used

- Language-model perplexity (document and sentence-level)
- Sentence-to-sentence perplexity variation (burstiness)
- Sentence length variation
- Lexical diversity
- Repeated-word frequency

These signals are correlated and can be influenced by topic, genre, and writing proficiency. A composite score should not be presented as calibrated confidence.

## Calibration protocol

Before claiming improved detection quality:

1. Assemble a held-out, licensed dataset with human-written and model-generated samples across genres (academic, conversational, technical, and creative).
2. Include mixed authorship and edited/paraphrased samples as separate strata; do not label them simply as pure AI or pure human.
3. Split by source/author and generation session to avoid leakage. Keep the test set untouched during threshold tuning.
4. Report ROC-AUC, precision, recall, F1, false-positive rate, and calibration error, with confidence intervals and per-genre breakdowns.
5. Choose thresholds against an explicit false-positive cost. For consequential use, abstain when evidence is weak.
6. Re-run evaluation whenever the model, preprocessing, or scoring weights change.

## Product behavior principles

- Describe results as heuristic estimates, never certainty.
- Keep the warning visible alongside the score.
- Avoid declaring an individual sentence definitively AI-written.
- Return an insufficient-evidence state for short or low-signal inputs rather than overconfident labels.
- Do not claim that paraphrasing or “humanizing” can be reliably detected without dedicated benchmark evidence.

## Next engineering step

Add feature-level diagnostic output and a benchmark runner over a versioned dataset. Tune weights only from validation data, then publish metrics from a separate held-out test set. No accuracy claim should be made until this process is completed.
