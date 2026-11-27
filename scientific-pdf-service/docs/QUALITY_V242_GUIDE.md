# 4SightAI v2.4.2 – extraction quality and evidence-safe review

## What this release adds

- **Shadow quality audit:** reads source-registered PDFs and writes separate, SHA-256-bound reports under `scientific-pdf-service/data/results/quality-audits-v242/`. It does not overwrite v2.3.9 metadata, MongoDB chunks or `asset-extractions` files. It analyzes the PDF in 20-page disposable worker windows to limit native renderer memory; timed-out windows are recursively split, and a page that still fails is explicitly reported as failed and queued for review.
- **Table recovery:** uses OpenCV raster rules, PyMuPDF/pdfplumber candidates and caption-adjacent native word geometry. Empty cells are retained. Duplicate overlapping candidates are collapsed with their alternative matrices preserved. Adjacent `Continued`/`Concluded` pages are linked into a continuation group; page-level matrices are deliberately not blindly concatenated.
- **Selective OCR:** renders a low-resolution prefilter first, skips near-blank pages, and invokes Tesseract only for low-text or corruption-flagged pages. OCR text is retained as a lower-confidence candidate, never silently substituted for native text. The installer installs the Python Pillow and pytesseract wrappers into the existing service virtual environment. The Tesseract executable remains an optional external Windows application; the service reports when it is unavailable. Configure `TESSERACT_CMD` if it is not on PATH.
- **Equation candidates:** preserve native PDF span text, font, flags, baselines and bounding boxes. Table-contained math is excluded from standalone equation detection. OCR equation lines are separated from adjacent text columns; OCR math remains low-confidence and no LaTeX or missing symbols are synthesized.
- **Figure localization:** associates captions with vector/image/raster regions using page geometry. Multi-panel components may be grouped where their geometry supports it. Weak or ambiguous caption/region associations stay in the targeted queue.
- **Confidence triage:** scores are heuristic ranking values, not calibrated probabilities. Uncertain candidates enter the targeted review queue; higher-ranked machine candidates may stay out of that queue but remain evidence-blocked until a human review is recorded.
- **Evidence safeguard:** all machine-generated candidates have `humanVerified=false` and `evidenceEligible=false`. The chat orchestrator labels native extraction-tool output as unverified. Only a human `verified` or `corrected` review can make a candidate evidence-eligible; a `rejected` review never does.
- **Review persistence:** manual reviews are append-only and survive subsequent quality audits of the same source PDF SHA-256. The existing previously verified 1994 Table 1 cells are matched using page, caption-prefix and overlapping table geometry and can be merged without replacing original assets.

## Endpoints

- `GET /quality-audits/health` – quality engine version, OCR availability, geometry support and evidence policy.
- `POST /quality-audits/run` – start a comprehensive audit. Optional JSON: `{"profile":"comprehensive","ocr_mode":"auto"}`. `ocr_mode` may be `auto`, `on`, or `off`; `on` returns an error if Tesseract is unavailable. Optional `source_filenames` selects exact registered filenames.
- `GET /quality-audits/{audit_id}` – live progress, current document, current page, stage and collection-wide percentage.
- `GET /quality-audits/{audit_id}/summary` – collection counts and source hashes.
- `GET /quality-audits/{audit_id}/documents/{document_id}` – page-level and asset-level QA detail.
- `GET /quality-audits/{audit_id}/review-queue?kind=tables|equations|figures|pages` – targeted uncertain items only.
- `POST /quality-audits/{audit_id}/review` – append a human review. Requires `page_image_reviewed:true`, `decision` of `verified`, `corrected`, or `rejected`, plus document ID, kind and asset ID. Corrected equations require `reviewed_text`; corrected tables require `cell_corrections` with row/column indices and exact corrected cell values; corrected figures require `reviewed_text` or `corrected_bbox`.

## Suggested PowerShell workflow

```powershell
$base = "http://127.0.0.1:8100"
Invoke-RestMethod "$base/quality-audits/health"

$job = Invoke-RestMethod -Method Post -Uri "$base/quality-audits/run" `
  -ContentType "application/json" -Body '{"profile":"comprehensive","ocr_mode":"auto"}'

while ($true) {
  Start-Sleep -Seconds 2
  $s = Invoke-RestMethod "$base/quality-audits/$($job.audit_id)"
  Write-Progress -Activity "4SightAI Quality Audit" `
    -Status "$($s.current_document) | $($s.current_stage) | page $($s.current_pdf_page)" `
    -PercentComplete ([math]::Min(100,[math]::Max(0,[double]$s.percent)))
  if ($s.status -notin @("queued", "running")) { break }
}
Write-Progress -Activity "4SightAI Quality Audit" -Completed
Invoke-RestMethod "$base/quality-audits/$($job.audit_id)/summary" |
  ConvertTo-Json -Depth 40 |
  Set-Content "$env:USERPROFILE\Desktop\4SightAI-v242-quality-summary.json" -Encoding UTF8
```

## Accuracy limits

A completed automated audit is **not** a claim that every asset is visually correct or complete. The engine generates candidates, source hashes, region geometry, OCR alternatives and confidence ranks. It cannot infer a missing mathematical glyph or prove every empty table cell is truly empty. High-confidence machine candidates remain evidence-blocked, and the audit reports low-text/blank pages for review. Human confirmation must compare the candidate with the original physical PDF page/crop.

The comprehensive profile can take longer than the earlier fast audit because it includes raster geometry and all-page candidate scans. Each 20-page worker is bounded by a 90-second timeout; timed-out windows split into smaller ranges down to one page. Worker processes flush their JSON report before exiting so native-library shutdown hooks cannot block the collection. The API exposes page and worker-window progress. If a physical page still cannot be analyzed, it is recorded as `processing_failed`, included in the page review queue, and counted in `failed_page_count`; it is never treated as an empty page.
