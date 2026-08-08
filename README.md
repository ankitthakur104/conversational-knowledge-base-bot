# Atlas Knowledge Assistant

A portfolio-ready, full-stack knowledge assistant. The frontend asks a FastAPI API for grounded answers, shows the sources used, and keeps a short session history. The backend retrieves from a small example knowledge base and uses OpenAI when an API key is configured.

## What is implemented

- Responsive, accessible chat interface with safe DOM rendering
- `POST /api/chat` with input limits, bounded in-memory sessions, source citations, and a fallback when the knowledge base has no answer
- Transparent lexical retrieval starter that can later be replaced by Pinecone, pgvector, or another vector store
- Optional OpenAI generation that is constrained to the retrieved context
- `GET /api/health` for deployment checks and configurable CORS origins

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the API schema. To serve the frontend locally, in a second terminal run:

```bash
python -m http.server 8080 --directory docs
```

Then set `window.KB_API_URL = "http://localhost:8000"` before `docs/index.html`'s main script, or deploy the frontend and API behind the same origin.

## Deploying GitHub Pages + API

GitHub Pages hosts static files only; it cannot run FastAPI. Keep `docs/` on GitHub Pages and deploy `main.py` to a Python host such as Render, Railway, or Fly.io. Add the Pages URL to `CORS_ORIGINS`, then set `window.KB_API_URL` to the API origin in `docs/index.html`.

## Production next steps

Replace the example documents and lexical retrieval with your document ingestion pipeline and vector store. Add authentication, rate limiting, persistent session storage, observability, and evaluation before exposing internal knowledge to real users.
