from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from app import main


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=610, height=792)
    page.insert_text((100, 35), "Model", fontsize=10)
    page.insert_text((250, 35), "Vaporization", fontsize=10)
    page.insert_text((390, 35), "Heat Transfer", fontsize=10)
    page.insert_text((105, 65), "Model-A", fontsize=10)
    page.insert_text((220, 65), "mdot = pi d D Sh ln[x]", fontsize=9)
    page.insert_text((375, 65), "qv = mdot Cp (Tg-Td)", fontsize=9)
    page.insert_text((105, 95), "Model-B", fontsize=10)
    page.insert_text((220, 95), "mdot = pi d D Sh* ln[1+BM]", fontsize=9)
    page.insert_text((190, 125), "Table 1: Synthetic Verification Table", fontsize=9)
    page.insert_text((100, 180), "Equation (1): x = a + b", fontsize=10)
    page.insert_text((100, 250), "Figure 1: A synthetic pressure plot", fontsize=9)
    page.draw_rect(fitz.Rect(100, 270, 300, 380), color=(0, 0, 0), width=0.8)
    doc.save(path)
    doc.close()


def _client_for(tmp_path: Path, monkeypatch):
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    images = tmp_path / "images"
    for folder in (uploads, results, images):
        folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(main, "RESULT_DIR", results)
    monkeypatch.setattr(main, "IMAGE_DIR", images)
    return TestClient(main.app), uploads, results


def _wait_audit(client: TestClient, audit_id: str):
    latest = None
    for _ in range(800):
        response = client.get(f"/collection-audits/{audit_id}")
        assert response.status_code == 200
        latest = response.json()
        if latest.get("status") in ("completed", "failed"):
            return latest
        time.sleep(0.025)
    raise AssertionError(f"Collection audit did not finish: {latest}")


def test_table_review_is_persisted_and_survives_reextraction(tmp_path, monkeypatch):
    client, uploads, results = _client_for(tmp_path, monkeypatch)
    pdf_path = tmp_path / "review-table.pdf"
    _make_pdf(pdf_path)
    pdf_bytes = pdf_path.read_bytes()

    with client:
        registration = client.post(
            "/documents/analyze",
            files={"file": ("review-table.pdf", pdf_bytes, "application/pdf")},
        )
        assert registration.status_code == 200, registration.text
        document_id = registration.json()["document_id"]

        response = client.get(f"/documents/{document_id}/tables?page_index=0")
        assert response.status_code == 200, response.text
        table = response.json()["tables"][0]
        table_id = table["table_id"]
        assert (results / "asset-extractions" / document_id / "tables.json").exists()

        review = client.post(
            f"/documents/{document_id}/tables/{table_id}/verify",
            json={
                "verified": True,
                "page_image_reviewed": True,
                "verify_table_structure": True,
                "notes": "Synthetic fixture: page, caption, rows, columns and cell crop inspected.",
                "reference": "test fixture source page",
                "cells": [{
                    "row_index": 1, "column_index": 1, "verified": True,
                    "math_expression_latex": r"\\dot{m}_{vap}=\\pi d D Sh \\ln(x)",
                    "notes": "Synthetic formula crop checked.",
                }],
            },
        )
        assert review.status_code == 200, review.text
        review_data = review.json()
        assert review_data["formula_cells_total"] == 1
        assert review_data["formula_cells_verified"] == 1
        assert review_data["status"] == "visually_verified"

        saved_path = results / "asset-extractions" / document_id / "tables.json"
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        saved_table = next(row for row in saved["items"] if row["table_id"] == table_id)
        saved_cell = next(cell for cell in saved_table["cells"] if cell["row_index"] == 1 and cell["column_index"] == 1)
        assert saved_cell["math_transcription_status"] == "verified_by_user"
        assert saved_cell["math_expression_latex"] == r"\\dot{m}_{vap}=\\pi d D Sh \\ln(x)"

        # A new extraction must retain the same table ID and reviewer decisions.
        second = client.get(f"/documents/{document_id}/tables?page_index=0")
        assert second.status_code == 200
        table_after = second.json()["tables"][0]
        assert table_after["table_id"] == table_id
        cell_after = next(cell for cell in table_after["cells"] if cell["row_index"] == 1 and cell["column_index"] == 1)
        assert cell_after["math_transcription_status"] == "verified_by_user"
        assert cell_after["math_expression_latex"] == r"\\dot{m}_{vap}=\\pi d D Sh \\ln(x)"

        manifest = client.get(f"/documents/{document_id}/assets?kind=manifest").json()
        assert manifest["formula_transcriptions_verified"] == 1
        assert manifest["formula_transcriptions_pending"] == 0


def test_collection_audit_reports_structural_coverage_and_keeps_items_pending(tmp_path, monkeypatch):
    client, _, results = _client_for(tmp_path, monkeypatch)
    pdf_path = tmp_path / "collection-audit.pdf"
    _make_pdf(pdf_path)
    with client:
        registration = client.post(
            "/documents/analyze",
            files={"file": ("collection-audit.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
        assert registration.status_code == 200, registration.text
        document_id = registration.json()["document_id"]

        started = client.post("/collection-audits/run", json={"expected_filenames": ["collection-audit.pdf"]})
        assert started.status_code == 202, started.text
        audit = _wait_audit(client, started.json()["audit_id"])
        assert audit["status"] == "completed", audit
        assert audit["registered_document_count"] == 1
        assert audit["missing_registration_count"] == 0
        assert audit["human_visual_verification_completed"] is False
        assert audit["pending_visual_review"] >= 0

        row = audit["documents"][0]
        assert row["document_id"] == document_id
        assert row["page_count"] == 1
        assert set(row["extractions"]) == {"tables", "equations", "figures"}
        assert set(row["review_queue"]) == {"tables", "equations", "figures"}
        assert set(row["review_queue_counts"]) == {"tables", "equations", "figures"}
        tables = json.loads((results / "asset-extractions" / document_id / "tables.json").read_text(encoding="utf-8"))
        assert tables["candidate_count"] >= 1
        assert all(item["visual_verification"]["status"] == "pending" for item in tables["items"])

        latest = client.get("/collection-audits/latest")
        assert latest.status_code == 200
        assert latest.json()["audit_id"] == audit["audit_id"]


def test_collection_audit_lists_missing_expected_papers_without_substitution(tmp_path, monkeypatch):
    client, _, _ = _client_for(tmp_path, monkeypatch)
    with client:
        started = client.post("/collection-audits/run", json={"expected_filenames": ["not-registered.pdf"]})
        assert started.status_code == 202
        audit = _wait_audit(client, started.json()["audit_id"])
        assert audit["status"] == "completed"
        assert audit["missing_registration_count"] == 1
        assert audit["documents"][0]["status"] == "missing_registration"


def test_1994_user_confirmed_formulas_are_counted_as_verified(tmp_path, monkeypatch):
    from app import config
    from app.extract import extract_tables, sha256_file

    document_id = "d894be521139ffb479f0167260b35a606326f5167c9d8052ecf8722c0caa2967"
    pdf = Path(config.UPLOAD_DIR) / f"{document_id}.pdf"
    if not pdf.exists():
        import pytest
        pytest.skip("Original 1994 source PDF is not registered in this test environment.")
    assert sha256_file(pdf) == document_id
    table = extract_tables(pdf, document_id, page_index=4)[0]
    assert table["status"] == "visually_verified"
    assert table["visual_verification"]["page_image_reviewed"] is True
    formulas = [cell for cell in table["cells"] if cell.get("math_expression_latex")]
    assert len(formulas) == 4
    assert all(cell["verification_status"] == "visually_verified_by_user_supplied_crops" for cell in formulas)
    first = next(cell for cell in formulas if cell["row_index"] == 1 and cell["column_index"] == 1)
    assert r"p_{v,l}" in first["math_expression_latex"]
    assert any(r"p_{v,s}" in value for value in first["math_alternative_expressions_latex"])


def test_collection_audit_fast_table_scan_skips_pdfplumber(tmp_path, monkeypatch):
    from app import extract
    pdf_path = tmp_path / "fast-audit.pdf"
    _make_pdf(pdf_path)

    def fail_pdfplumber(*args, **kwargs):
        raise AssertionError("pdfplumber must not be opened during the collection-wide fast audit")

    monkeypatch.setattr(extract.pdfplumber, "open", fail_pdfplumber)
    rows = extract.extract_tables(
        pdf_path, "f" * 64, include_uncaptioned_deep_scan=False
    )
    assert rows
    assert all(row.get("status") != "candidate_requires_visual_verification" or row.get("bbox") for row in rows)


def test_quality_summary_does_not_call_full_page_text_figure_caption_contamination():
    summary = main._quality_summary("tables", [{
        "caption": "Table 1: Example",
        "status": "candidate_requires_visual_verification",
        "bbox": [10, 10, 200, 100],
        "raw_text": "Table 1: Example\\nFigure 1: adjacent graph caption",
        "cells": [{"row_index": 0, "column_index": 0, "text": "Header", "bbox": [10, 10, 30, 20]}],
        "rows": [["Header"]],
    }], 1)
    assert summary["figure_caption_contamination_count"] == 0
    assert summary["with_bounded_region_count"] == 1
    assert summary["structured_candidate_count"] == 1


def test_quality_summary_requires_actual_visual_region_not_caption_bbox():
    summary = main._quality_summary("figures", [{
        "caption": "Figure 1: Example",
        "bbox": [10, 10, 100, 100],
        "caption_bbox": [10, 10, 100, 120],
        "visual_region_kind": None,
    }], 1)
    assert summary["with_visual_region_count"] == 0
    assert summary["caption_bbox_count"] == 1


def test_prior_visually_audited_table_is_not_downgraded_by_collection_audit():
    item = {
        "status": "visually_verified",
        "verification_reference": "Existing user-reviewed source image, PDF page 34.",
        "cells": [{"row_index": 0, "column_index": 0, "text": "Model", "verification_status": "visually_verified"}],
    }
    normalized = main._retain_source_review_state(item, "tables")
    assert normalized["visual_verification"]["status"] == "verified_from_source_audit"
    assert normalized["visual_verification"]["page_image_reviewed"] is True
    assert normalized["table_structure_verification_status"] == "verified_from_source_audit"
    assert normalized["cells"][0]["verification_status"] == "verified_from_source_audit"


def test_asset_upsert_returns_canonical_deduplicated_items(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    images = tmp_path / "images"
    for folder in (uploads, results, images):
        folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(main, "RESULT_DIR", results)
    monkeypatch.setattr(main, "IMAGE_DIR", images)
    document_id = "b" * 64
    duplicate = {
        "page_index": 0, "pdf_page_number": 1, "caption": "Figure 1: duplicate caption",
        "bbox": [10, 10, 100, 100], "visual_region_kind": None, "status": "caption_candidate_visual_region_not_located",
    }
    canonical = main._upsert_asset_items(document_id, "figures", [duplicate, dict(duplicate)], "dup.pdf", 1, replace_all=True)
    saved = json.loads((results / "asset-extractions" / document_id / "figures.json").read_text(encoding="utf-8"))
    assert len(canonical) == 1
    assert saved["candidate_count"] == 1
    assert len(saved["items"]) == 1


def test_captioned_table_scan_respects_global_ocr_disabled_flag(tmp_path, monkeypatch):
    from app import extract

    pdf_path = tmp_path / "ocr-disabled-captioned-table.pdf"
    _make_pdf(pdf_path)
    monkeypatch.setattr(extract, "OCR_ENABLED", False)
    observed = []
    original = extract.printed_page_candidate_from_page

    def record_ocr_gate(page, text, allow_ocr=False):
        observed.append(bool(allow_ocr))
        return original(page, text, allow_ocr=allow_ocr)

    monkeypatch.setattr(extract, "printed_page_candidate_from_page", record_ocr_gate)
    extract.extract_tables(pdf_path, "c" * 64, include_uncaptioned_deep_scan=False)

    assert observed == [False]
