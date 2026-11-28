4SightAI OCR row reconstruction patch

Purpose:
- Retains low-confidence OCR words so the first table value is not silently dropped.
- Groups left-column wrapped text lines and assigns each line to the nearest value-row anchor.
- Keeps the existing PyMuPDF -> pdfplumber -> OCR -> caption-only extraction order unchanged.
- Keeps OCR results marked as requiring visual verification.

Install:
1. Stop the Scientific PDF service (Ctrl+C in its Uvicorn terminal).
2. Extract this ZIP.
3. Run in PowerShell:
   cd "C:\Users\HP\company-chatbot\scientific-pdf-service"
   Set-ExecutionPolicy -Scope Process Bypass
   .\apply-ocr-row-reconstruction-patch.ps1
4. Restart Uvicorn using the same command and environment variables as before.
5. Test the known page:
   $doc = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"
   $result = Invoke-RestMethod "http://127.0.0.1:8100/documents/$doc/tables?page_index=33"
   $result.tables | ConvertTo-Json -Depth 30

Important:
- The patch changes only app/extract.py.
- It does not modify MongoDB, indexed documents, embeddings, or the Node backend.
- OCR output remains a candidate and must be checked against the page image.
- A timestamped backup is created before replacing the file.
