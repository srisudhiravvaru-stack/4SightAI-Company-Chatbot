from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import fitz
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.quality_api import install_quality_routes


def _make_registered_pdf(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    uploads.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    staged = tmp_path / "candidate.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 80), "TABLE 1. SAMPLE PARAMETERS", fontsize=10)
    page.draw_line((72, 100), (500, 100), color=(0, 0, 0), width=1)
    page.draw_line((72, 150), (500, 150), color=(0, 0, 0), width=1)
    for x in (72, 210, 350, 500):
        page.draw_line((x, 100), (x, 150), color=(0, 0, 0), width=1)
    page.insert_text((85, 120), "Parameter", fontsize=9)
    page.insert_text((225, 120), "Value", fontsize=9)
    page.insert_text((365, 120), "Unit", fontsize=9)
    page.insert_text((85, 140), "Pressure", fontsize=9)
    page.insert_text((225, 140), "40", fontsize=9)
    page.insert_text((365, 140), "atm", fontsize=9)
    page.insert_text((210, 260), "alpha = x^2 + y^2", fontsize=16)
    page.insert_text((72, 500), "FIGURE 1: SAMPLE PRESSURE TRACE", fontsize=10)
    page.draw_rect(fitz.Rect(110, 330, 470, 475), color=(0, 0, 0), width=1)
    page.draw_line((125, 450), (450, 350), color=(0, 0, 0), width=1)
    doc.save(staged)
    doc.close()
    data = staged.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    pdf = uploads / f"{digest}.pdf"
    pdf.write_bytes(data)
    metadata = {
        "document_id": digest,
        "sha256": digest,
        "filename": f"{digest}.pdf",
        "original_filename": "qa-sample.pdf",
        "page_count": 1,
        "pages": [{"pdf_page_number": 1, "page_index": 0, "text_chars": 1000}],
    }
    (results / f"{digest}.json").write_text(json.dumps(metadata), encoding="utf-8")
    return uploads, results, pdf, digest


def _wait_for_job(client: TestClient, audit_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        response = client.get(f"/quality-audits/{audit_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in ("completed", "completed_with_gaps", "failed"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Audit did not finish; last state={last}")


def test_quality_api_runs_shadow_audit_without_mutating_source_or_assets(tmp_path):
    uploads, results, pdf_path, document_id = _make_registered_pdf(tmp_path)
    source_before = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    app = FastAPI()
    install_quality_routes(app, uploads, results)
    with TestClient(app) as client:
        start = client.post("/quality-audits/run", json={"profile": "comprehensive", "ocr_mode": "off", "source_filenames": ["qa-sample.pdf"]})
        assert start.status_code == 202, start.text
        audit_id = start.json()["audit_id"]
        state = _wait_for_job(client, audit_id)
        assert state["status"] == "completed", state
        assert state["completed_documents"] == 1
        assert state["total_pages"] == 1
        assert state["candidate_counts"]["equations"] >= 1
        report = client.get(f"/quality-audits/{audit_id}/documents/{document_id}").json()
        assert report["evidence_policy"]["citation_eligible_without_human_verification"] is False
        assert all(item["human_verified"] is False and item["evidence_eligible"] is False for kind in ("tables", "equations", "figures") for item in report[kind])
        assert (hashlib.sha256(pdf_path.read_bytes()).hexdigest() == source_before)
        assert not (results / "asset-extractions" / document_id).exists()
        summary = client.get(f"/quality-audits/{audit_id}/summary").json()
        assert summary["source_integrity"][0]["sha256"] == document_id


def test_review_requires_page_open_and_removes_resolved_candidate_from_queue(tmp_path):
    uploads, results, _pdf_path, document_id = _make_registered_pdf(tmp_path)
    app = FastAPI()
    install_quality_routes(app, uploads, results)
    with TestClient(app) as client:
        start = client.post("/quality-audits/run", json={"profile": "comprehensive", "ocr_mode": "off", "source_filenames": ["qa-sample.pdf"]})
        assert start.status_code == 202, start.text
        audit_id = start.json()["audit_id"]
        state = _wait_for_job(client, audit_id)
        assert state["status"] == "completed", state
        report = client.get(f"/quality-audits/{audit_id}/documents/{document_id}").json()
        equations = report["equations"]
        assert equations, "synthetic display equation should be detected"
        candidate = equations[0]
        # Promote this machine candidate into the targeted queue for the review
        # API test; ordinary high-band candidates may remain evidence-blocked but
        # need not appear in the uncertainty queue.
        report_path = Path(state["output_directory"]) / f"qa-sample-quality.json"
        report["equations"][0]["review_required"] = True
        report["review_queue"]["equations"] = [report["equations"][0]]
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        queue_before = client.get(f"/quality-audits/{audit_id}/review-queue", params={"kind": "equations"}).json()
        assert queue_before["count"] == 1
        rejected_without_page = client.post(f"/quality-audits/{audit_id}/review", json={
            "document_id": document_id, "kind": "equations", "asset_id": candidate["asset_id"],
            "decision": "verified", "page_image_reviewed": False,
        })
        assert rejected_without_page.status_code == 400
        reviewed = client.post(f"/quality-audits/{audit_id}/review", json={
            "document_id": document_id, "kind": "equations", "asset_id": candidate["asset_id"],
            "decision": "corrected", "page_image_reviewed": True,
            "reviewed_text": "\\alpha = x^2 + y^2", "reviewer": "test_reviewer",
        })
        assert reviewed.status_code == 200, reviewed.text
        assert reviewed.json()["evidence_eligible"] is True
        queue_after = client.get(f"/quality-audits/{audit_id}/review-queue", params={"kind": "equations"}).json()
        assert all(x["asset_id"] != candidate["asset_id"] for x in queue_after["items"]), (queue_after, json.loads(report_path.read_text(encoding="utf-8")).get("review_queue"))
        updated = client.get(f"/quality-audits/{audit_id}/documents/{document_id}").json()
        corrected = next(x for x in updated["equations"] if x["asset_id"] == candidate["asset_id"])
        assert corrected["human_verified"] is True
        assert corrected["evidence_eligible"] is True
        assert corrected["reviewed_text"] == "\\alpha = x^2 + y^2"
        reviews = json.loads((results / "quality-audits-v242" / audit_id / "manual-reviews.json").read_text())
        assert len(reviews) == 1 and reviews[0]["decision"] == "corrected"


def test_ambiguous_registered_filename_is_not_silently_substituted(tmp_path):
    uploads, results, _pdf, _doc_id = _make_registered_pdf(tmp_path)
    # Make a second SHA-valid upload with the same original filename.
    second = tmp_path / "second.pdf"
    doc = fitz.open(); doc.new_page(); doc.save(second); doc.close()
    content = second.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    (uploads / f"{digest}.pdf").write_bytes(content)
    (results / f"{digest}.json").write_text(json.dumps({
        "document_id": digest, "sha256": digest, "original_filename": "qa-sample.pdf", "page_count": 1
    }), encoding="utf-8")
    app = FastAPI(); install_quality_routes(app, uploads, results)
    with TestClient(app) as client:
        response = client.post("/quality-audits/run", json={"source_filenames": ["qa-sample.pdf"], "ocr_mode": "off"})
    assert response.status_code == 409
    assert "ambiguous" in response.text.lower()


def test_review_decision_persists_across_a_new_audit_of_same_pdf(tmp_path):
    uploads, results, _pdf_path, document_id = _make_registered_pdf(tmp_path)
    app = FastAPI()
    install_quality_routes(app, uploads, results)
    with TestClient(app) as client:
        first = client.post("/quality-audits/run", json={"profile":"comprehensive", "ocr_mode":"off", "source_filenames":["qa-sample.pdf"]})
        assert first.status_code == 202, first.text
        first_id = first.json()["audit_id"]
        state = _wait_for_job(client, first_id)
        assert state["status"] == "completed", state
        report = client.get(f"/quality-audits/{first_id}/documents/{document_id}").json()
        equation = report["equations"][0]
        review = client.post(f"/quality-audits/{first_id}/review", json={
            "document_id":document_id,"kind":"equations","asset_id":equation["asset_id"],
            "decision":"corrected","page_image_reviewed":True,
            "reviewed_text":"alpha = x^2 + y^2","reviewer":"persistent-review-test"
        })
        assert review.status_code == 200, review.text

        second = client.post("/quality-audits/run", json={"profile":"comprehensive", "ocr_mode":"off", "source_filenames":["qa-sample.pdf"]})
        assert second.status_code == 202, second.text
        second_id = second.json()["audit_id"]
        second_state = _wait_for_job(client, second_id)
        assert second_state["status"] == "completed", second_state
        new_report = client.get(f"/quality-audits/{second_id}/documents/{document_id}").json()
        same = next(x for x in new_report["equations"] if x["asset_id"] == equation["asset_id"])
        assert same["human_verified"] is True
        assert same["evidence_eligible"] is True
        assert same["reviewed_text"] == "alpha = x^2 + y^2"
        assert same["persisted_quality_review"]["decision"] == "corrected"


def test_rejected_candidate_is_reviewed_but_not_evidence_eligible(tmp_path):
    uploads, results, _pdf_path, document_id = _make_registered_pdf(tmp_path)
    app = FastAPI(); install_quality_routes(app, uploads, results)
    with TestClient(app) as client:
        start = client.post("/quality-audits/run", json={"source_filenames":["qa-sample.pdf"],"ocr_mode":"off"})
        audit_id = start.json()["audit_id"]
        state = _wait_for_job(client, audit_id)
        report = client.get(f"/quality-audits/{audit_id}/documents/{document_id}").json()
        candidate = report["equations"][0]
        response = client.post(f"/quality-audits/{audit_id}/review", json={
            "document_id":document_id,"kind":"equations","asset_id":candidate["asset_id"],
            "decision":"rejected","page_image_reviewed":True
        })
        assert response.status_code == 200
        assert response.json()["evidence_eligible"] is False
        updated = client.get(f"/quality-audits/{audit_id}/documents/{document_id}").json()
        rejected = next(x for x in updated["equations"] if x["asset_id"] == candidate["asset_id"])
        assert rejected["human_reviewed"] is True
        assert rejected["human_verified"] is False
        assert rejected["evidence_eligible"] is False


def test_verified_1994_table_review_matches_truncated_caption_by_page_and_bbox(tmp_path):
    from app.quality_api import _merge_persisted_reviews

    document_id = "a" * 64
    results = tmp_path / "results"
    assets = results / "asset-extractions" / document_id
    assets.mkdir(parents=True, exist_ok=True)
    old_cells = [
        {"row_index": 1, "column_index": 1, "text": r"\dot{m}_{vap}=...", "math_expression_latex": r"\dot{m}_{vap}=...", "math_transcription_status": "verified_by_user"},
        {"row_index": 1, "column_index": 2, "text": r"q_v=...", "math_expression_latex": r"q_v=...", "math_transcription_status": "verified_by_user"},
        {"row_index": 2, "column_index": 1, "text": r"\dot{m}_{vap}=...", "math_expression_latex": r"\dot{m}_{vap}=...", "math_transcription_status": "verified_by_user"},
        {"row_index": 2, "column_index": 2, "text": r"q_v=...", "math_expression_latex": r"q_v=...", "math_transcription_status": "verified_by_user"},
    ]
    old = [{
        "table_id": "previous-table-id", "page_index": 4, "pdf_page_number": 5,
        "caption": "Table 1: Summary of Typical Vaporization Models", "table_number": "1",
        "bbox": [118.0, 21.1, 462.35, 99.25], "status": "visually_verified",
        "visual_verification": {"status": "verified_by_user", "page_image_reviewed": True, "notes": "Original source page and formula crops inspected."},
        "cells": old_cells,
    }]
    (assets / "tables.json").write_text(json.dumps(old), encoding="utf-8")
    candidate_cells = [
        {"row_index": r, "column_index": c, "text": "native candidate"}
        for r in range(3) for c in range(3)
    ]
    report = {
        "document_id": document_id,
        "tables": [{"asset_id":"new-table-id", "pdf_page_number":5,
                    "caption":"Table 1: Summary", "table_number":"1",
                    "bbox":[122.0,23.1,597.67,97.25], "cells":candidate_cells}],
        "equations":[], "figures":[],
    }
    merged = _merge_persisted_reviews(report, results, document_id)
    assert merged["persisted_review_merge"]["tables"] == 1
    assert merged["persisted_review_merge"]["formula_cells"] == 4
    item = report["tables"][0]
    assert item["human_verified"] is True and item["evidence_eligible"] is True
    assert item["persisted_human_review"]["matched_existing_asset_id"] == "previous-table-id"
    assert sum(1 for cell in item["cells"] if cell.get("evidence_eligible") is True) == 4


def test_quality_health_reports_shadow_mode_and_evidence_blocking(tmp_path):
    uploads, results, _, _ = _make_registered_pdf(tmp_path)
    app = FastAPI(); install_quality_routes(app, uploads, results)
    with TestClient(app) as client:
        health = client.get("/quality-audits/health")
        assert health.status_code == 200
        body = health.json()
        assert body["quality_engine_version"] == "2.4.2"
        assert body["mode"] == "shadow_quality_audit"
        assert body["machine_candidates_evidence_eligible"] is False
        assert body["human_review_required_for_evidence"] is True



def test_page_processing_gaps_are_not_reported_as_clean_completion():
    from app.quality_api import _terminal_quality_status

    assert _terminal_quality_status({"failed_page_count": 0}) == (
        "completed", "analysis_complete_review_required"
    )
    assert _terminal_quality_status({"failed_page_count": 3}) == (
        "completed_with_gaps", "analysis_complete_with_page_gaps_review_required"
    )
