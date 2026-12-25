# TextLens Backend

FastAPI service for document extraction, experimental writing-pattern analysis, pairwise text comparison, and optional AI-assisted revision.

## Setup

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 8000
```

On macOS/Linux, activate with `source .venv/bin/activate` and copy `.env.example` to `.env`.

## Configuration

- `TEXTLENS_CORS_ORIGINS`: comma-separated frontend origins. Use exact production origins.
- `TEXTLENS_AI_CLASSIFIER_MODEL`: Hugging Face sequence-classifier ID; defaults to `rasbt/ai-text-detector-modernbert`. Set to `off` to disable neural classification.
- `TEXTLENS_AI_CLASSIFIER_AI_LABEL_INDEX`: optional explicit index for the model's AI class when its labels cannot be resolved automatically.
- `TEXTLENS_AI_BATCH_SIZE`: classifier inference batch size (clamped to 1–8; default 4).
- `OPENAI_API_KEY`: optional; enables `POST /writing/revise`.
- `OPENAI_MODEL`: optional; defaults to `gpt-4o-mini`.
- `OPENAI_BASE_URL`: optional OpenAI-compatible API base URL.

Keep keys in backend environment variables; do not expose them through Next.js public variables. Neural model scores are estimates and must not be treated as proof of authorship. Performance and calibration depend on the evaluated corpus.

## Endpoints

- `GET /` and `GET /health` — health checks.
- `POST /documents/extract` — PDF, DOCX, TXT, MD extraction (15 MB maximum).
- `POST /analyze/ai` — experimental writing-pattern signals; at least 100 words.
- `POST /analyze/similarity` — compares two supplied texts only.
- `POST /writing/revise` — optional AI editing; requires a server-side API key.

Swagger docs: `http://localhost:8000/docs`.

## Tests

Install test dependencies with `pip install -r requirements-dev.txt`, then run `pytest -q`.

## Labeled evaluation

Run the benchmark from the `backend` directory against a CSV with `text,label` headers; labels must be `human` or `ai`:

```bash
python scripts/evaluate_ai_detector.py path/to/held-out.csv --score-column classifier_ai_score --threshold 50
```

Use source/author-separated held-out samples, include both classes, and report false-positive rate alongside accuracy, precision, recall, F1, ROC-AUC, Brier score, and calibration error. Do not tune thresholds on the held-out test set. No benchmark metrics should be claimed until this is run on a representative labeled dataset.
