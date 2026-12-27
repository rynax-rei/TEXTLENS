# TEXTLENS

TEXTLENS is an experimental writing-analysis workspace built with Next.js and FastAPI. It provides probabilistic AI-writing signals, pairwise text similarity, PDF/DOCX/TXT/Markdown extraction, and optional AI-assisted editing.

> **Important:** detector outputs are unvalidated estimates—not calibrated probabilities, proof of authorship, or plagiarism verdicts. Similarity compares only the two texts supplied; it does not search the web or academic databases. Editing preserves intent and does not promise detector evasion.

## Features

- Next.js 14 / React / TypeScript interface
- FastAPI analysis API
- DistilGPT-2 perplexity and writing-pattern signals
- Optional Hugging Face sequence classifier (default: `rasbt/ai-text-detector-modernbert`); raw classifier score is exposed separately and is not independently benchmarked
- Pairwise TF-IDF similarity and exact phrase overlap
- PDF, DOCX, TXT, and Markdown extraction (15 MB upload cap; scanned PDFs need OCR)
- Optional OpenAI-compatible writing revision endpoint with clarity, grammar, concise, academic, and natural-voice goals
- **New:** labeled-dataset evaluation CLI reporting accuracy, balanced accuracy, AI precision/recall/F1, human specificity, false-positive rate, ROC-AUC, Brier score, score distribution, and confusion matrix

## Local setup

### Backend (Python 3.11 recommended)

```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Open http://localhost:3000. The local frontend defaults to the API at http://localhost:8000.

For optional revision, configure backend environment variables `OPENAI_API_KEY`, `OPENAI_MODEL` (default `gpt-4o-mini`), and `OPENAI_BASE_URL` (default `https://api.openai.com/v1`). Never expose provider keys through `NEXT_PUBLIC_*` variables.

## Benchmark evaluation

The repository now contains an evaluation script and runbook:

- Script: `backend/scripts/evaluate_detector.py`
- Guide: `backend/docs/benchmark-workflow.md`
- Tests: `backend/tests/test_evaluation_pipeline.py`

Use a labeled CSV split from a reviewed dataset such as [RAID](https://github.com/liamdugan/raid). From `backend/`:

```bash
python scripts/evaluate_detector.py --csv data/raid_sample.csv --limit 100 --output reports/smoke.json
python scripts/evaluate_detector.py --csv data/raid_test.csv --output reports/raid-test.json
```

Default fields are `generation` (text) and `model` (label); custom fields can be passed with `--text-column` and `--label-column`. Use `--human-label` when your dataset's human class is not identified by the script's common human markers. Dataset files are not committed to this repository. This evaluates the configured classifier; it does not train or fine-tune it. Keep final test data untouched while choosing models and thresholds.

## Deployment

- **Frontend:** deploy the `frontend` directory as a Next.js project on Vercel.
- **Backend:** deploy the FastAPI service using the root `render.yaml` Blueprint on Render.
- Set Vercel's `NEXT_PUBLIC_API_URL` to the public FastAPI service origin (no trailing slash), then redeploy the frontend.
- Set backend `TEXTLENS_CORS_ORIGINS` to the exact Vercel frontend origin.
- Set `OPENAI_API_KEY` on the backend only if enabling AI revision.

A Vercel frontend deployment by itself does not deploy the API. In production, if `NEXT_PUBLIC_API_URL` is absent, the app now displays an explicit API configuration error rather than attempting to call a visitor's localhost.

## API

- `GET /health` — health check
- `POST /analyze/ai` — AI-writing signal analysis (minimum 100 words)
- `POST /analyze/similarity` — compares supplied texts
- `POST /documents/extract` — extract document text
- `POST /writing/revise` — optional AI-assisted revision

## Validation and limitations

The detector has not been independently benchmarked on a held-out TEXTLENS dataset. Do not advertise accuracy or use its score as sole evidence in academic, employment, or other consequential decisions. Proper calibration requires a licensed, representative dataset, source/author-separated splits, held-out metrics, and explicit false-positive analysis. See `backend/docs/ai-detection-evaluation.md`, `backend/docs/neural-classifier.md`, and `backend/docs/benchmark-workflow.md`.

The similarity engine is pairwise TF-IDF—not web-wide plagiarism detection. This release has no OCR, account system, or persistent document history.

## License

MIT.
