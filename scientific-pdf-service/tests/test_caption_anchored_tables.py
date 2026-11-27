from __future__ import annotations

import hashlib
from pathlib import Path

import fitz
import pytest

from app import config
from app.extract import extract_tables, sha256_file


def _synthetic_caption_below_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=610, height=792)
    # Three-column scientific table, two data rows, and a caption below it.
    page.insert_text((150, 32), "Model", fontsize=11)
    page.insert_text((260, 32), "Vaporization", fontsize=11)
    page.insert_text((390, 32), "Heat Transfer", fontsize=11)
    page.insert_text((122, 60), "Priem-Heidmann", fontsize=10)
    page.insert_text((218, 60), "mdot_vap = rd_D Sh ln[x]", fontsize=9)
    page.insert_text((364, 60), "qv = mdot Cp (Tg-Ta)", fontsize=9)
    page.insert_text((122, 92), "Abramzon-Sirignano", fontsize=10)
    page.insert_text((218, 92), "mdot_vap = rd_D Sh* ln[1+BM]", fontsize=9)
    page.insert_text((196, 126), "Table 1: Summary of Typical Vaporization Models", fontsize=9)
    # Figures/plots below the caption must not be absorbed into the table.
    page.insert_text((110, 170), "Figure 1: Pressure fluctuation vs time", fontsize=9)
    page.insert_text((110, 220), "0.0 0.25 0.50 0.75 1.0", fontsize=9)
    doc.save(path)
    doc.close()


def test_caption_below_two_row_table_is_scoped_and_figure_text_is_excluded(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TABLE_CELL_OCR_ENABLED", False, raising=False)
    pdf = tmp_path / "caption-below.pdf"
    _synthetic_caption_below_pdf(pdf)

    tables = extract_tables(pdf, "a" * 64, page_index=0)

    assert len(tables) == 1
    table = tables[0]
    assert table["extraction_method"] == "pymupdf-caption-adjacent-word-grid+cell-ocr"
    assert table["caption"] == "Table 1: Summary of Typical Vaporization Models"
    assert len(table["headers"]) == 3
    assert len(table["rows"]) == 2
    assert table["rows"][0][0] == "Priem-Heidmann"
    assert table["rows"][1][0] == "Abramzon-Sirignano"
    assert table["table_region"]["caption_position"] == "below"
    assert table["bbox"][3] < 110  # the figure starts after the caption at y=126
    assert "Figure 1" not in table["raw_text"]
    assert table["status"] == "candidate_requires_visual_verification"
    assert all(cell.get("bbox") for cell in table["cells"])


def test_real_1994_page_five_regression_when_registered(monkeypatch):
    """Use the user's registered 1994 PDF as a permanent local regression fixture."""
    monkeypatch.setattr(config, "TABLE_CELL_OCR_ENABLED", False, raising=False)
    document_id = "d894be521139ffb479f0167260b35a606326f5167c9d8052ecf8722c0caa2967"
    pdf = Path(config.UPLOAD_DIR) / f"{document_id}.pdf"
    if not pdf.exists():
        pytest.skip("19940018573.pdf is not registered in this test environment.")

    digest = sha256_file(pdf)
    assert digest == document_id
    tables = extract_tables(pdf, document_id, page_index=4)

    assert len(tables) == 1
    table = tables[0]
    assert table["pdf_page_number"] == 5
    assert table["caption"] == "Table 1: Summary of Typical Vaporization Models"
    assert table["headers"][0] == "Model"
    assert table["headers"][1] == "Vaporization"
    assert "Heat" in table["headers"][2]
    assert len(table["rows"]) == 2
    assert table["rows"][0][0] == "Priem-Heidmann"
    assert table["rows"][1][0] == "Abramzon-Sirignano"
    assert table["rows"][1][2].strip()  # visual transcription candidate fills the source-image formula
    formula_cell = next(cell for cell in table["cells"] if cell.get("row_index") == 2 and cell.get("column_index") == 2)
    assert formula_cell["source_text"] == ""  # original PDF text layer remains explicitly empty
    assert formula_cell["math_transcription_status"] == "visually_verified_by_user_supplied_crops"
    assert formula_cell["verification_status"] == "visually_verified_by_user_supplied_crops"
    assert table["table_region"]["caption_position"] == "below"
    assert table["bbox"][2] - table["bbox"][0] < 610 * 0.7
    assert table["bbox"][3] - table["bbox"][1] < 792 * 0.2
    assert table["status"] == "visually_verified"
    assert table["visual_verification"]["page_image_reviewed"] is True
    assert len(table["formula_transcriptions"]) == 4
    assert all(row["status"] == "visually_verified_by_user_supplied_crops" for row in table["formula_transcriptions"])
    assert "Figure 1" not in table["raw_text"]


def test_tables_api_exposes_source_page_image_and_pending_review(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import main as pdf_main

    monkeypatch.setattr(config, "TABLE_CELL_OCR_ENABLED", False, raising=False)
    pdf = tmp_path / "caption-below.pdf"
    _synthetic_caption_below_pdf(pdf)
    document_id = hashlib.sha256(pdf.read_bytes()).hexdigest()
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    uploads.mkdir()
    results.mkdir()
    (uploads / f"{document_id}.pdf").write_bytes(pdf.read_bytes())
    (results / f"{document_id}.json").write_text(
        '{"document_id":"' + document_id + '","page_count":1,"original_filename":"caption-below.pdf"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(pdf_main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(pdf_main, "RESULT_DIR", results)

    response = TestClient(pdf_main.app).get(f"/documents/{document_id}/tables?page_index=0")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["tables"]) == 1
    table = payload["tables"][0]
    assert table["page_image_path"] == f"/documents/{document_id}/pages/0/image"
    assert table["visual_verification"]["status"] == "pending"
    assert table["visual_verification"]["page_image_reviewed"] is False
    assert pdf_main.health()["version"] == "2.3.9"


def test_657_page_volume_stays_fast_and_keeps_prior_visual_audits_if_registered():
    """The large NASA SP-194 remains page-triaged and preserves prior verified tables."""
    import time

    document_id = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"
    pdf = Path(config.UPLOAD_DIR) / f"{document_id}.pdf"
    if not pdf.exists():
        pytest.skip("657-page NASA SP-194 is not registered in this test environment.")

    started = time.perf_counter()
    tables = extract_tables(pdf, document_id)
    elapsed = time.perf_counter() - started

    assert elapsed < 90, f"657-page table pass took {elapsed:.1f}s (expected under 90s)."
    assert 0 < len(tables) < 100, "A page-wide fallback may be generating excessive false tables."
    verified_pages = {
        table["pdf_page_number"] for table in tables
        if table.get("status") == "visually_verified"
    }
    assert {34, 155}.issubset(verified_pages)
