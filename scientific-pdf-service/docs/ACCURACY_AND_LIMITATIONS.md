# Accuracy and limitations

## Supported now
- Digital PDF text extraction and page inventory.
- Page classification using text density and embedded-image presence.
- Native text/vector table extraction using PyMuPDF and pdfplumber.
- Structured rows, columns, cells, bounding boxes where available.
- Table caption candidates.
- Equation-like text candidates.
- Figure caption candidates.
- Original page rendering for human/vision verification.
- Optional Tesseract OCR.

## Not claimed as solved
- Reliable mathematical OCR for scanned equations.
- Perfect table recognition for complex merged headers, rotated tables, nested tables or multi-page continuation.
- Reliable semantic association of every footnote to a cell.
- Graph digitization into exact numeric datasets.
- Fully automated scientific validation of extracted values.
- Direct Node/React/MongoDB integration.

These require specialized models, page-image review and corpus-specific evaluation. The service marks uncertain output for review rather than making up values.

## Benchmark protocol for NASA SP-194 Table 1.1.3b
1. Locate the table page using the page inventory and caption candidate.
2. Extract candidate tables from that exact PDF page.
3. Compare every row and cell against the source page image.
4. Confirm all six process rows and the loss values:
   - Nonuniform mixture ratio distribution (stream tubes): 0 to 5
   - Incomplete energy release: 1 to 5
   - Multi-phase flow (solid particles): Not treated here
   - Two-dimensional flow (curvature and divergence): 0.1 to 3
   - Finite reaction rates (kinetics): 0.1 to 10
   - Boundary layer (friction and heat transfer): 0.5 to 5
5. Verify printed page label separately from the PDF page index.
6. Do not accept the table as validated if any row, value, unit, note or header is missing or altered.

The values above are the supplied benchmark reference, not a claim that this service has already extracted them from the user's local PDF.
