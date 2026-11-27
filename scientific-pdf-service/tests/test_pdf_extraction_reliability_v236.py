from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

from app import config
from app.extract import extract_equations, extract_tables, printed_page_candidate_from_page, sha256_file
from app import main as pdf_main

DOCUMENT_ID = "d894be521139ffb479f0167260b35a606326f5167c9d8052ecf8722c0caa2967"
SOURCE_NAME = "19940018573.pdf"


def _registered_1994_pdf() -> Path:
    return Path(config.UPLOAD_DIR) / f"{DOCUMENT_ID}.pdf"


def test_1994_table1_has_four_formula_transcriptions_and_printed_page_92():
    pdf = _registered_1994_pdf()
    if not pdf.exists():
        pytest.skip("The original 1994 source PDF is not registered in this test environment.")
    assert sha256_file(pdf) == DOCUMENT_ID

    tables = extract_tables(pdf, DOCUMENT_ID, page_index=4)
    assert len(tables) == 1
    table = tables[0]

    assert table["caption"] == "Table 1: Summary of Typical Vaporization Models"
    assert table["pdf_page_number"] == 5
    assert table["printed_page_number"] == "92"
    assert table["printed_page_number_source"] in ("footer_ocr_candidate", "footer_embedded_text")
    assert table["headers"] == ["Model", "Vaporization", "Heat Transfer"]
    assert len(table["rows"]) == 2
    assert table["rows"][0][0] == "Priem-Heidmann"
    assert table["rows"][1][0] == "Abramzon-Sirignano"
    assert len(table["formula_transcriptions"]) == 4

    expected_fragments = (
        r"\dot{m}_{\mathrm{vap}}",
        r"\bar{c}_{p,v}",
        r"Sh^*",
        r"B_T",
    )
    formulas = [entry["math_expression_latex"] for entry in table["formula_transcriptions"]]
    assert all(fragment in " ".join(formulas) for fragment in expected_fragments)
    assert table["rows"][1][2].strip()  # previously blank; now a source-image transcription candidate

    # Original PDF text and OCR remain available alongside the transcription.
    cells = {(cell["row_index"], cell["column_index"]): cell for cell in table["cells"]}
    assert cells[(2, 2)]["source_text"] == ""
    assert cells[(2, 2)]["math_transcription_status"] == "visually_verified_by_user_supplied_crops"
    assert cells[(2, 2)]["verification_status"] == "visually_verified_by_user_supplied_crops"
    assert cells[(2, 2)]["text_source"] == "high_resolution_source_cell_visual_transcription"
    assert all(entry["status"] == "visually_verified_by_user_supplied_crops"
               for entry in table["formula_transcriptions"])
    assert table["status"] == "visually_verified"
    assert table.get("visual_verification", {}).get("status") == "verified_from_user_supplied_page_and_cell_images"
    assert table["table_region"]["caption_position"] == "below"
    assert "Figure 1" not in table["raw_text"]


def test_footer_page_number_ocr_is_narrow_and_page_local():
    pdf = _registered_1994_pdf()
    if not pdf.exists():
        pytest.skip("The original 1994 source PDF is not registered in this test environment.")
    with fitz.open(pdf) as doc:
        number, source, confidence = printed_page_candidate_from_page(doc[4], doc[4].get_text("text"), allow_ocr=True)
    assert number == "92"
    assert source in ("footer_ocr_candidate", "footer_embedded_text")
    if source == "footer_ocr_candidate":
        assert confidence is not None and confidence >= 45


def test_equation_candidates_include_geometry_and_original_page_provenance(tmp_path):
    pdf = tmp_path / "equation.pdf"
    doc = fitz.open()
    page = doc.new_page(width=610, height=792)
    page.insert_text((90, 140), "q = 0.5 rho U^2", fontsize=13)
    page.insert_text((520, 140), "(1)", fontsize=10)
    doc.save(pdf)
    doc.close()

    rows = extract_equations(pdf, "a" * 64, page_index=0)
    assert rows
    assert rows[0]["bbox"] is not None
    assert rows[0]["extraction_method"] == "pymupdf-structured-line-with-bbox"
    assert rows[0]["pdf_page_number"] == 1


def test_tables_api_returns_original_filename_and_cell_crop_endpoint(tmp_path, monkeypatch):
    source = _registered_1994_pdf()
    if not source.exists():
        pytest.skip("The original 1994 source PDF is not registered in this test environment.")
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    image_dir = tmp_path / "images"
    uploads.mkdir()
    results.mkdir()
    image_dir.mkdir()
    shutil.copy2(source, uploads / f"{DOCUMENT_ID}.pdf")
    (results / f"{DOCUMENT_ID}.json").write_text(
        '{"document_id":"' + DOCUMENT_ID + '","page_count":5,"original_filename":"' + SOURCE_NAME + '"}',
        encoding="utf-8",
    )

    monkeypatch.setattr(pdf_main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(pdf_main, "RESULT_DIR", results)
    monkeypatch.setattr(pdf_main, "IMAGE_DIR", image_dir)

    client = TestClient(pdf_main.app)
    response = client.get(f"/documents/{DOCUMENT_ID}/tables?page_index=4")
    assert response.status_code == 200
    body = response.json()
    assert body["source_filename"] == SOURCE_NAME
    table = body["tables"][0]
    assert table["filename"] == SOURCE_NAME
    assert table["page_image_path"] == f"/documents/{DOCUMENT_ID}/pages/4/image"
    math_cell = next(cell for cell in table["cells"] if cell.get("math_expression_latex"))
    assert math_cell["cell_image_path"].startswith(f"/documents/{DOCUMENT_ID}/pages/4/crop?")

    crop_response = client.get(math_cell["cell_image_path"])
    assert crop_response.status_code == 200
    assert crop_response.headers["content-type"].startswith("image/png")
    assert crop_response.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_crop_endpoint_rejects_out_of_page_coordinates(tmp_path, monkeypatch):
    pdf = tmp_path / "crop.pdf"
    doc = fitz.open()
    doc.new_page(width=200, height=200)
    doc.save(pdf)
    doc.close()
    doc_id = hashlib.sha256(pdf.read_bytes()).hexdigest()
    uploads = tmp_path / "uploads2"
    results = tmp_path / "results2"
    uploads.mkdir()
    results.mkdir()
    shutil.copy2(pdf, uploads / f"{doc_id}.pdf")
    (results / f"{doc_id}.json").write_text(
        '{"document_id":"' + doc_id + '","page_count":1,"original_filename":"crop.pdf"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(pdf_main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(pdf_main, "RESULT_DIR", results)
    monkeypatch.setattr(pdf_main, "IMAGE_DIR", tmp_path / "images2")

    response = TestClient(pdf_main.app).get(
        f"/documents/{doc_id}/pages/0/crop?bbox=10,10,250,250&scale=2"
    )
    assert response.status_code == 400
