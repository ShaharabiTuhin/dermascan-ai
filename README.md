# DermaScan — preliminary skin lesion screening

Upload a close-up photo for optional, **non-diagnostic visual
observations** from Gemini, or configure a Hugging Face image model
to see its scores for the 7 HAM10000 categories. Neither output is a
diagnosis or a substitute for clinical evaluation.

Built around one honest principle: a screening tool's job is to help
someone decide *"should a doctor look at this?"* — never to pretend
to be the doctor. The disclaimer is on the page, in every API
response, and in this README.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/backend-Flask%203-black)
![Model](https://img.shields.io/badge/model-Vision%20Transformer%20(Hugging%20Face)-yellow)
![Tests](https://img.shields.io/badge/tests-17%20passing-success)

---

## Features

- **Drag-and-drop upload** with preview, client- and server-side
  validation (type, size, and actual image bytes)
- **Model scores** — a configured Hugging Face image-classification
  model can rank the 7 labels; scores are model outputs, not calibrated
  probabilities or a diagnosis
- **Opt-in Gemini observations** — Gemini describes visible image
  features only; it does not name conditions or estimate risk
- **Safe unconfigured mode** — without a model, the demo engine returns
  no lesion classifications or medical probabilities
- **Scan history** stored locally in SQLite — results only,
  **the photo itself is never stored** (only its SHA-256)
- **Sub-second responses** once the model is warm; the model loads
  lazily on first request and is cached, with GPU/CPU handled by
  the Hugging Face pipeline
- **Security built in, not bolted on** — see below

## Quick start (no model configured, ~1 minute)

```bash
cd dermascan-ai
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Open <http://127.0.0.1:5000>. Without a model, the app clearly
reports that no real analysis is configured and does not display
simulated lesion rankings.

## Gemini visual observations

Gemini is optional and is used only for a short, non-diagnostic
description of visible image features. To enable it:

1. Create a Gemini API key in Google AI Studio.
2. Set `GEMINI_API_KEY` in `.env` (and optionally `GEMINI_MODEL`).
3. Restart the app and explicitly select the Gemini consent checkbox
   before submitting a photo.

When selected, the image is sent to Google for processing. The app
does not store the image or Gemini text in scan history. For Vercel,
add these variables in the project's Environment Variables settings;
never commit the API key. Gemini output is not medical advice.

## Using the real Vision Transformer

```bash
pip install -r requirements-ml.txt     # transformers + PyTorch (~800 MB)
cp .env.example .env                   # then set MODEL_ID in .env
python run.py
```

Set `MODEL_ID` to a Hugging Face image-classification model whose
labels cover the 7 HAM10000 categories (`akiec, bcc, bkl, df, mel,
nv, vasc`). The first prediction downloads and loads the model
(locally cached afterwards). If loading or inference fails, the app
logs the issue and the API returns no lesion classifications. Scores
are not calibrated clinical probabilities. No API key is needed for
public models.

## API

| Endpoint | Description |
|---|---|
| `GET /` | The screening page |
| `GET /health` | `{status, engine, model_id, gemini_available}` |
| `POST /api/predict` | multipart `image`; optional `analysis_mode=gemini` and `gemini_consent=1` → model scores or non-diagnostic observations |
| `GET /api/history` | Recent scans on this server (results only) |
| `DELETE /api/history` | Clear that history |

## Security & privacy decisions

- Uploads are validated **three ways**: extension allow-list,
  8 MB size cap, and Pillow `verify()` on the actual bytes — a
  renamed file cannot sneak through
- Images are processed **in memory only**; history stores a hash,
  never the photo. If Gemini is selected, the image is sent to Google
  for processing only after explicit consent
- Rate limit: 20 predictions per IP per hour (in-memory)
- Security headers on every response: `nosniff`, `X-Frame-Options:
  DENY`, a restrictive Content-Security-Policy, `no-referrer`
- Secrets live in `.env` (see `.env.example`); the Flask debugger is
  off unless `FLASK_DEBUG=1` is set locally
- Errors are JSON with a human message — no stack traces leak

## Running the tests

```bash
pip install pytest
python -m pytest tests/ -q     # 17 passed
```

The suite runs end-to-end through the Flask test client: page
rendering, health, hidden demo classifications, ranked configured
model results, Gemini consent and request handling, history
write/clear, upload validation, image quality warnings, and security
headers.

## Project structure

```
dermascan-ai/
├── run.py                  # entry point
├── app/
│   ├── __init__.py         # app factory: routes, rate limit, headers
│   ├── model_service.py    # HF classification and opt-in Gemini observations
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

1. **No fabricated fallback.** If the classifier is missing or fails,
   the API returns no lesion labels or scores. Gemini is separately
   opt-in and limited to non-diagnostic visual observations.
2. **Lazy model loading.** Loading a transformer at import time
   would make boot slow and fragile; loading on first request with a
   lock and caching means the server starts instantly and pays the
   cost exactly once.
3. **Labels as data.** Names, risk levels, explanations and next
   steps for all 7 categories live in one table (`labels.py`) read
   by backend, API and tests alike — the UI can never disagree with
   the API about what "mel" means.
4. **Privacy by design.** The app does not write photos to disk.
   History stores a SHA-256 instead of an image. Gemini receives a
   photo only after the user opts in; Google's processing is subject
   to Google's API terms.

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

## Changelog

### 2026-12-30 — Reel bundle update

Skeleton handoff while analysing, error shake, success check, confidence count-up, staggered result bars, preview aspect-ratio (no layout shift), reduced-motion support. Security: quality warnings now rendered with textContent (no innerHTML injection); upload type/size/byte validation rechecked (already server-side). Skipped: Redis/load balancer/circuit breaker/scaling/Brotli (host-handled), confetti/glitch/magnetic (medical UI, frequent use).

### 2026-12-31 — Audit fix bundle

Developer info in footer (Gazi Shaharabi Anwar Tuhin, AI Engineer,
portfolio/GitHub/LinkedIn, no phone). Clearly labelled demo sample
result (illustrative numbers, never saved, works with no model/key).
Privacy/security: scan history is now scoped per browser via an
httpOnly signed cookie (only its hash is stored) — visitors can no
longer list or clear each other's scans; no hard-coded fallback
SECRET_KEY; Gemini uploads are EXIF-transposed, metadata-stripped and
size-bounded before leaving the server; decompression-bomb pixel cap;
EXIF orientation honoured for the classifier; stronger CSP/
Permissions-Policy/HSTS headers; /health no longer leaks MODEL_ID.
Fixes: docker-compose port mapping (5000:7860), .dockerignore so
.env/data never enter the image, preview object-URL cleanup, fetch
non-JSON guard, history-clear confirmation, focus-visible + mobile
history layout. Tests: 21 passed.
Skipped with reason: Redis/load balancer/circuit breaker/scaling
(single-instance free hosting), Brotli (host-handled), CAPTCHA
(patient friction), confetti/glitch/magnetic (medical UI).

### 2026-12-31 — Vercel 500 FUNCTION_INVOCATION_FAILED fix

Root causes: (1) pyproject.toml (added for the Flask entrypoint)
shadows requirements.txt on Vercel but declared no dependencies, so
the function could start without Flask/Pillow — runtime deps now
declared in [project] with [tool.uv] package = false; (2) scan
history defaulted to data/history.sqlite3 under the project
directory, which is read-only on Vercel serverless (only /tmp is
writable) and create_app() runs at import time — history now
defaults to /tmp/dermascan/history.sqlite3 when VERCEL is set, and
History falls back to the temp dir on any unwritable path instead
of crashing. Session cookie defaults Secure on Vercel. History on
Vercel is ephemeral per instance (convenience only, as documented).
Set SECRET_KEY in Vercel env so sessions survive across instances.
