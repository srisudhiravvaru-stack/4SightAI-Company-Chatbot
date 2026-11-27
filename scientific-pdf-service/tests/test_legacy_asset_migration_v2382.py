from __future__ import annotations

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


def _patch_paths(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    images = tmp_path / "images"
    for folder in (uploads, results, images):
        folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(main, "RESULT_DIR", results)
    monkeypatch.setattr(main, "IMAGE_DIR", images)
    return uploads, results, images


def test_legacy_list_asset_json_is_migrated_and_formula_review_is_preserved(tmp_path, monkeypatch):
    _, results, _ = _patch_paths(tmp_path, monkeypatch)
    document_id = "a" * 64
    bbox = [100.0, 40.0, 400.0, 130.0]
    old = {
        "table_id": "legacy-random-table-id",
        "page_index": 4,
        "pdf_page_number": 5,
        "caption": "Table 1: Summary of Typical Vaporization Models",
        "bbox": bbox,
        "status": "visually_verified",
        "verification_reference": "User inspected the complete original page and four formula crops.",
        "cells": [
            {"row_index": 0, "column_index": 0, "text": "Model"},
            {
                "row_index": 1,
                "column_index": 1,
                "text": r"\dot{m}_{vap}=\pi dDSh\ln(x)",
                "math_expression_latex": r"\dot{m}_{vap}=\pi dDSh\ln(x)",
                "math_transcription_status": "verified_by_user",
                "verification_status": "verified_by_user",
                "review_notes": "Formula crop visually checked.",
                "math_alternative_expressions_latex": [r"\dot{m}_{vap}=\pi dDSh\ln(y)"],
            },
        ],
        "visual_verification": {
            "status": "verified_by_user",
            "page_image_reviewed": True,
            "notes": "All formula crops reviewed.",
        },
    }
    asset_path = results / "asset-extractions" / document_id / "tables.json"
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    asset_path.write_text(json.dumps([old]), encoding="utf-8")

    fresh = {
        "table_id": "new-transient-id",
        "page_index": 4,
        "pdf_page_number": 5,
        "caption": old["caption"],
        "bbox": bbox,
        "status": "candidate_requires_visual_verification",
        "cells": [
            {"row_index": 0, "column_index": 0, "text": "Model"},
            {
                "row_index": 1,
                "column_index": 1,
                "text": "native OCR text",
                "math_expression_latex": r"\dot{m}_{vap}=\pi dDSh\ln(uncertain)",
                "math_transcription_status": "ocr_candidate_requires_visual_review",
            },
        ],
    }
    saved = main._upsert_asset_items(
        document_id, "tables", [fresh], "19940018573.pdf", 5, replace_all=True
    )
    persisted = json.loads(asset_path.read_text(encoding="utf-8"))

    assert isinstance(persisted, dict)
    assert persisted["legacy_format_migrated"] is True
    assert persisted["candidate_count"] == 1
    assert len(saved) == 1
    assert saved[0]["table_id"] != "legacy-random-table-id"
    assert saved[0]["legacy_asset_id"] == "legacy-random-table-id"
    assert saved[0]["visual_verification"]["status"] == "verified_by_user"
    formula = next(cell for cell in saved[0]["cells"] if cell.get("row_index") == 1)
    assert formula["math_transcription_status"] == "verified_by_user"
    assert formula["math_expression_latex"] == old["cells"][1]["math_expression_latex"]
    assert formula["review_notes"] == "Formula crop visually checked."


def test_legacy_equation_and_figure_lists_are_migrated(tmp_path, monkeypatch):
    _, results, _ = _patch_paths(tmp_path, monkeypatch)
    document_id = "b" * 64
    base_dir = results / "asset-extractions" / document_id
    base_dir.mkdir(parents=True, exist_ok=True)

    legacy_equation = {
        "equation_id": "legacy-equation-id", "page_index": 2,
        "raw_text": "x = a + b", "equation_number": "1",
        "status": "visually_verified",
        "visual_verification": {"status": "verified_by_user", "page_image_reviewed": True},
    }
    legacy_figure = {
        "figure_id": "legacy-figure-id", "page_index": 3,
        "caption": "Figure 2: Pressure history", "bbox": [10, 10, 100, 100],
        "status": "visually_verified",
        "visual_verification": {"status": "verified_by_user", "page_image_reviewed": True},
    }
    (base_dir / "equations.json").write_text(json.dumps([legacy_equation]), encoding="utf-8")
    (base_dir / "figures.json").write_text(json.dumps([legacy_figure]), encoding="utf-8")

    equations = main._upsert_asset_items(document_id, "equations", [legacy_equation], "legacy.pdf", 4, replace_all=True)
    figures = main._upsert_asset_items(document_id, "figures", [legacy_figure], "legacy.pdf", 4, replace_all=True)

    for kind, rows in (("equations", equations), ("figures", figures)):
        payload = json.loads((base_dir / f"{kind}.json").read_text(encoding="utf-8"))
        assert isinstance(payload, dict)
        assert payload["legacy_format_migrated"] is True
        assert len(rows) == 1
        assert rows[0]["visual_verification"]["status"] == "verified_by_user"


def test_live_collection_audit_migrates_legacy_assets_instead_of_failing(tmp_path, monkeypatch):
    uploads, results, images = _patch_paths(tmp_path, monkeypatch)
    client = TestClient(main.app)
    pdf_path = tmp_path / "legacy-audit.pdf"
    _make_pdf(pdf_path)

    with client:
        registration = client.post(
            "/documents/analyze",
            files={"file": ("legacy-audit.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
        assert registration.status_code == 200, registration.text
        document_id = registration.json()["document_id"]
        asset_dir = results / "asset-extractions" / document_id
        asset_dir.mkdir(parents=True, exist_ok=True)

        for kind, id_field, item in (
            ("tables", "table_id", {"page_index": 0, "caption": "Table 1: legacy candidate", "bbox": [1, 1, 10, 10], "cells": []}),
            ("equations", "equation_id", {"page_index": 0, "raw_text": "x = a + b"}),
            ("figures", "figure_id", {"page_index": 0, "caption": "Figure 1: legacy candidate", "bbox": [1, 1, 10, 10]}),
        ):
            item[id_field] = f"legacy-{kind}-id"
            item["status"] = "candidate_requires_visual_verification"
            (asset_dir / f"{kind}.json").write_text(json.dumps([item]), encoding="utf-8")

        started = client.post(
            "/collection-audits/run",
            json={"expected_filenames": ["legacy-audit.pdf"]},
        )
        assert started.status_code == 202, started.text
        audit_id = started.json()["audit_id"]
        audit = None
        for _ in range(600):
            audit = client.get(f"/collection-audits/{audit_id}").json()
            if audit.get("status") in ("completed", "failed"):
                break
            time.sleep(0.02)

        assert audit is not None
        assert audit["status"] == "completed", audit
        assert audit["registered_document_count"] == 1
        assert audit["completed_documents"] == 1
        for kind in ("tables", "equations", "figures"):
            payload = json.loads((asset_dir / f"{kind}.json").read_text(encoding="utf-8"))
            assert isinstance(payload, dict), kind
            assert payload["legacy_format_migrated"] is True, kind
