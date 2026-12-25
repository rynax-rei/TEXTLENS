# TextLens Frontend

Next.js + TypeScript + Tailwind UI for TextLens.

## Setup

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Visit `http://localhost:3000`. Make sure the backend is running at the URL
set in `.env.local` (defaults to `http://localhost:8000`).

## Deploy

1. Import the repository into Vercel and set **Root Directory** to `frontend`.
2. Set `NEXT_PUBLIC_API_URL` to the deployed TextLens API URL (no trailing slash).
3. Deploy the API from the root Render Blueprint and allow the exact Vercel origin with `TEXTLENS_CORS_ORIGINS`.

The repository includes a static-export configuration and a GitHub Pages workflow. On GitHub Pages, add the repository variable `TEXTLENS_API_URL` with the deployed backend origin; the previous `PROOFLINE_API_URL` variable remains a supported fallback. Vercel remains an alternative: import the repo, set Root Directory to `frontend`, and set `NEXT_PUBLIC_API_URL`.
