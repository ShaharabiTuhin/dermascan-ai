# DermaScan — preliminary skin lesion screening

Upload a close-up photo of a mole or spot and a **Vision Transformer**
ranks it against the **7 standard lesion categories** (the HAM10000
taxonomy), most likely first, with a confidence bar for each — plus a
plain-English explanation of what the top result means and what to do
about it.

Built around one honest principle: a screening tool's job is to help
someone decide *"should a doctor look at this?"* — never to pretend
to be the doctor. The disclaimer is on the page, in every API
response, and in this README.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/backend-Flask%203-black)
![Model](https://img.shields.io/badge/model-Vision%20Transformer%20(Hugging%20Face)-yellow)
![Tests](https://img.shields.io/badge/tests-7%20passing-success)

---

## Features

- **Drag-and-drop upload** with preview, client- and server-side
  validation (type, size, and actual image bytes)
- **Ranked differential diagnosis** — all 7 categories with animated
  confidence bars, a risk badge (low / medium / high), a plain-English
  note and a concrete next step for the top result
- **Real model or demo engine** — plug in any Hugging Face
  image-classification model via `.env`; without one, a clearly
  labelled demo engine keeps the whole product runnable and testable
- **Scan history** stored locally in SQLite — results only,
  **the photo itself is never stored** (only its SHA-256)
- **Sub-second responses** once the model is warm; the model loads
  lazily on first request and is cached, with GPU/CPU handled by
  the Hugging Face pipeline
- **Security built in, not bolted on** — see below

## Quick start (demo engine, ~1 minute)

```bash
cd dermascan-ai
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Open <http://127.0.0.1:5000>. Out of the box the app runs on the
**demo engine**: a deterministic heuristic that scores images from
colour/texture statistics so every screen and endpoint works. The
header badge and every result state this plainly. **Demo output is
not a medical prediction.**

## Using the real Vision Transformer

```bash
pip install -r requirements-ml.txt     # transformers + PyTorch (~800 MB)
cp .env.example .env                   # then set MODEL_ID in .env
python run.py
```

Set `MODEL_ID` to any Hugging Face image-classification model whose
labels cover the 7 HAM10000 categories (`akiec, bcc, bkl, df, mel,
nv, vasc`). The first prediction downloads and loads the model
(locally cached afterwards); if loading fails for any reason the
app logs why and falls back to the demo engine instead of crashing.
No API key is needed for public models.

## API

| Endpoint | Description |
|---|---|
| `GET /` | The screening page |
| `GET /health` | `{status, engine, model_id}` |
| `POST /api/predict` | multipart field `image` → ranked results, engine, timestamp, disclaimer |
| `GET /api/history` | Recent scans on this server (results only) |
| `DELETE /api/history` | Clear that history |

## Security & privacy decisions

- Uploads are validated **three ways**: extension allow-list,
  8 MB size cap, and Pillow `verify()` on the actual bytes — a
  renamed file cannot sneak through
- Images are processed **in memory only**; history stores a hash,
  never the photo
- Rate limit: 20 predictions per IP per hour (in-memory)
- Security headers on every response: `nosniff`, `X-Frame-Options:
  DENY`, a restrictive Content-Security-Policy, `no-referrer`
- Secrets live in `.env` (see `.env.example`); the Flask debugger is
  off unless `FLASK_DEBUG=1` is set locally
- Errors are JSON with a human message — no stack traces leak

## Running the tests

```bash
pip install pytest
python -m pytest tests/ -q     # 7 passed
```

The suite runs end-to-end through the Flask test client in demo
mode: page rendering, health, a full prediction (7 results, ranked,
confidences summing to 1), determinism, history write/clear,
rejection of missing/disguised uploads, and security headers.

## Project structure

```
dermascan-ai/
├── run.py                  # entry point
├── app/
│   ├── __init__.py         # app factory: routes, rate limit, headers
│   ├── model_service.py    # ViT via HF pipeline (lazy, cached) + demo engine
│   ├── labels.py           # the 7 categories: names, risk, notes, next steps
│   └── history.py          # SQLite history (hash only, never the photo)
├── templates/index.html
├── static/css/style.css    # hand-written medical light theme
├── static/js/main.js       # drag-and-drop, fetch, animated bars
├── tests/test_app.py
├── requirements.txt        # core app
├── requirements-ml.txt     # optional heavy ML stack
└── .env.example
```

## Design decisions worth talking about in an interview

1. **Two engines, one interface.** `model_service.predict()` returns
   the same ranked structure whether a real ViT or the demo engine
   answered — and says which. That keeps the product demoable on any
   laptop, keeps CI fast (no 800 MB PyTorch download), and keeps the
   demo honest instead of dressing a heuristic up as AI.
2. **Lazy model loading.** Loading a transformer at import time
   would make boot slow and fragile; loading on first request with a
   lock and caching means the server starts instantly and pays the
   cost exactly once.
3. **Labels as data.** Names, risk levels, explanations and next
   steps for all 7 categories live in one table (`labels.py`) read
   by backend, API and tests alike — the UI can never disagree with
   the API about what "mel" means.
4. **Privacy by architecture, not by promise.** The photo is never
   written to disk anywhere in the codebase, so there is nothing to
   leak. History stores a SHA-256 so duplicates are recognisable
   without retention.

## Roadmap / known limits

- A fine-tuned ViT checkpoint + an evaluation report (accuracy,
  per-class recall — melanoma recall matters most) would turn the
  demo into a defensible research artefact
- Grad-CAM overlays showing *where* the model looked
- Optional accounts (Firebase Auth) for cross-device history —
  deliberately left out: for a health tool, local-only is a feature

## What this project demonstrates

Python · Flask · REST API design · Hugging Face Transformers /
Vision Transformers · Pillow image handling · SQLite · security
headers, rate limiting and upload hardening · pytest · honest
ML product design (limitations surfaced, not hidden)

---

*Part of a six-project portfolio series, each project in a different
stack and a different visual identity. Not a medical device.*
# dermascan-ai
