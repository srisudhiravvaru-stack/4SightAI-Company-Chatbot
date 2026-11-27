# 4SightAI v2.3 — Scientific PDF Extraction and Visual Review

This service is integrated with the Node NASA research tools and the React PDF Lab. It extracts **candidates** for tables, equations and figures, stores page-level provenance, exposes per-page progress, and requires a reviewer to open the original PDF page before marking an item visually verified.

## Capabilities

- SHA-256 document identity and duplicate upload handling
- Fast text/layout triage before invoking more expensive table detection
- Structured table candidates with rows/cells and PDF page references
- Equation-like text-line candidates with original text and PDF page references
- Figure-caption and nearby image-region candidates
- Background extraction jobs with stage, current page, percent and candidate counts
- Cached result JSON and extraction manifest
- Original PDF page rendering for visual review
- Explicit `verified_by_user` status only after the review UI posts confirmation
- Optional OCR for scanned pages; OCR is off by default to avoid spending hours on mostly digital PDFs

## Windows setup

Use the single v2.3 reliability installer from the project root. It preserves `.env`, `.venv`, `node_modules`, uploaded PDFs and local data directories. It does not bundle PDF datasets or API keys.

The service requires Python 3.10+ and dependencies from `requirements.txt`. Use the project's `scientific-pdf-service\.venv` if it already exists.

Start the service:

```powershell
cd "C:\Users\HP\company-chatbot\scientific-pdf-service"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8100
```

Health endpoint: `http://127.0.0.1:8100/health`

Start the Node backend and React client in their normal terminals. The client defaults to `http://localhost:8100` for the PDF service and can be overridden with `VITE_PDF_API_URL`. The Node tool defaults to `http://127.0.0.1:8100` and can be overridden with `PDF_SERVICE_URL`.

## Extraction workflow

1. Open **PDF extraction** in the chatbot header.
2. Upload one or more original PDFs. Uploading performs a quick PDF inventory/scan and starts the background candidate extraction job.
3. Watch the progress bar; the job reports the current extraction stage and processed PDF page.
4. Select Tables, Equations or Figures and load the candidate list.
5. Open each candidate's original page image. Check the entire table grid, headings, symbols, equation marks, captions and figure region against the source.
6. Only then select **Mark visually verified**. Unreviewed candidates remain pending.

The PDF service has these principal routes:

- `POST /documents/analyze` — upload and inspect PDF
- `POST /documents/{document_id}/extract` — queue extraction
- `GET /extraction-jobs/{job_id}` — live job progress
- `GET /documents/{document_id}/assets?kind=tables|equations|figures|manifest` — extracted candidates and audit manifest
- `POST /documents/{document_id}/assets/{kind}/{asset_id}/verify` — record explicit visual verification
- `GET /documents/{document_id}/pages/{page_index}/image` — render original page for review

## Accuracy contract

- Detected items are candidates, not ground truth.
- Table cells are never fabricated by the LLM. If structure cannot be recovered, the service reports a candidate/diagnostic instead of inventing rows.
- Equation extraction is formula-like text-line detection, not symbolic equation reconstruction or proof of mathematical correctness.
- Figure extraction associates captions with likely nearby image/drawing regions; a human must check that the region is the actual figure.
- `page_index` is zero-based; `pdf_page_number` and requested `page_start`/`page_end` are one-based and inclusive.
- `printed_page_number` is a best-effort label and is distinct from the PDF page number.
- OCR is optional and disabled by default. Image-only pages are reported for targeted OCR/manual review.
- A visually verified status is meaningful only after the original page preview is inspected.

The extraction pipeline is designed to avoid the old full-cost table-finder stack on every page. It performs a cheap page scan and escalates only when a page shows caption or ruling-line evidence. Very large PDFs still require page review for every candidate; extraction speed does not replace visual verification.
