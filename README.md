# LandRecord AI

AI-assisted digitization and validation of legacy land records (scans, photos, PDFs): OCR, field extraction,
business-rule validation, confidence scoring, human review, audit trail, dashboards and integration APIs.

This is a **working MVP skeleton** meant to be extended. It runs locally with no external services.

## Quick start

```bash
# 1. System dependency: Tesseract OCR (+ language packs for your records)
#    Ubuntu:  sudo apt install tesseract-ocr tesseract-ocr-kan tesseract-ocr-hin
#    macOS:   brew install tesseract tesseract-lang
#    Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and add to PATH

# 2. Python deps
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then edit secrets

# 3. Run
uvicorn app.main:app --reload
# open http://localhost:8000   (API docs: http://localhost:8000/docs)
```

Demo logins (created on first start; passwords in `.env`): `admin`, `verifier`, `operator`, `auditor`.
**Change them before any real use.**

Try it: `python scripts/make_sample.py sample.png --skew --noisy`, then upload `sample.png` in the UI.
Tests: `pytest -q`. Docker: `docker compose up --build`.

## How it works

```
upload (type + readability check) -> preprocess (OpenCV: grayscale/denoise/CLAHE/deskew)
       -> OCR (Tesseract / PaddleOCR + optional TrOCR handwriting refinement) or PDF text layer
       -> rule-based extraction (labels in config/schema.yaml: en/hi/kn)
       -> optional vision-LLM fallback for missing fields (needs ANTHROPIC_API_KEY)
       -> gazetteer auto-correction (learns approved village/taluk/district names)
       -> validation (config/rules/<state>.yaml, unit consistency, duplicates, dates, area ranges)
       -> per-field confidence -> status: validated | needs_review
       -> human review UI (React.js + Tailwind CSS: scan highlight, edit, correction history, approve/reject)
       -> searchable database (SQLite / PostgreSQL) + CSV/JSON export + evaluation metrics + LRMS API
```

| Path | Purpose |
|---|---|
| `app/pipeline/` | preprocess, ocr (Tesseract/PaddleOCR/TrOCR), extract, areas, validate, confidence, llm, runner |
| `app/api.py` | REST API (auth, documents, field search, CSV/JSON export, review, history, dashboard, audit, learning, integration) |
| `app/integration.py` | LRMS / GIS adapter stubs and export payload, **replace the mocks** |
| `app/static/index.html` | React.js + Tailwind CSS UI (served directly by FastAPI, zero build step) |
| `config/schema.yaml` | Fields and multilingual labels. Add fields here, no code changes |
| `config/rules/*.yaml` | Per-state validation rules (Karnataka example included) |
| `scripts/make_sample.py` | Synthetic record generator for testing |

## Roles

| Role | Can do |
|---|---|
| operator | upload, view |
| verifier | + edit fields, approve, reject, reprocess |
| auditor | view, audit trail, verify hash chain |
| admin | everything, create users, export learning data |

## API highlights

`POST /api/auth/login` · `POST /api/documents` · `GET /api/documents?q=...` · `GET /api/documents/export?format=csv|json` ·
`GET /api/documents/{id}` · `GET /api/documents/{id}/history` · `PUT /api/documents/{id}/fields` ·
`POST /api/documents/{id}/approve` · `GET /api/dashboard` · `GET /api/audit/verify` · `GET /api/learning/export` ·
`GET /api/integration/records` (header `X-API-Key`).

Optional handwriting & ML engines: `pip install -r requirements-ml.txt` and set `OCR_ENGINE=hybrid` (or `ENABLE_TROCR=true`) in `.env`.
PostgreSQL with Docker: `docker compose --profile postgres up --build`.

## Improving it (suggested order)

1. **Handwriting.** Add an engine in `app/pipeline/ocr.py` (docTR / IIT Bombay HTR models / TrOCR / PaddleOCR) and
   route low-confidence lines to it. This is the biggest accuracy lever.
2. **Real data.** Collect real RTC / Pahani / Khasra / 7-12 samples per state, label ~50, and measure field accuracy.
   Add that state's labels to `config/schema.yaml` and rules to `config/rules/`.
3. **Learning loop.** `GET /api/learning/export` gives every human correction as JSONL. Use it to fine-tune OCR,
   tune thresholds, and extend label lists. Approved place names already auto-correct future OCR output.
4. **Table / layout parsing.** Many records are tables (mutation history, owner lists). Add layout detection and
   multi-row extraction (new fields or a child table).
5. **GIS.** Implement `GISAdapter.lookup_parcel` against PostGIS / WFS and add overlap checks in `validate.py`.
6. **LRMS / DILRMP.** Implement `LRMSAdapter.push` to the target system's real spec.
7. **Scale + production hardening.** Postgres (PostGIS) via `DATABASE_URL`, Celery/Redis instead of FastAPI
   background tasks, object storage (S3/MinIO), Alembic migrations, HTTPS, secrets management, rate limiting,
   SSO (Keycloak), refresh tokens, upload malware scanning.

## Known limitations

- Tesseract is weak on handwriting and faded Indic scripts; expect many fields to land in review until you add HTR.
- Extraction is label-based, so it fits form-style records. Free-form deeds need an NLP/LLM extractor.
- Background processing runs in-process (fine for demos, not for heavy load).
- Demo auth only: single-secret JWT, seeded default users, no password reset or lockout.
- The LLM fallback is untested without an API key. Review its output like any other field.
- Land records are sensitive personal data. Check legal and DPDP Act requirements before using real records.
