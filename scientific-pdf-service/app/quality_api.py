from __future__ import annotations

"""Collection-wide QA API for 4SightAI v2.4.2.

The QA engine reads registered source PDFs and writes its reports under
RESULT_DIR/quality-audits-v242. Asset publication is optional and uses the
PDF service asset-store adapter; it does not mutate original PDFs or MongoDB.
All newly generated machine candidates remain evidence-blocked.
"""

import hashlib
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Body, Query

from .quality_engine import EngineConfig, run_collection, _tesseract_available, _iou


_SHA_RE = re.compile(r"^[a-f0-9]{64}$")
_VERIFIED_STATES = {"verified_by_user", "verified_from_source_audit", "human_verified", "corrected_by_user"}
_JOBS: dict[str, dict] = {}
_LOCK = threading.RLock()
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="4sight-quality-audit")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _canonical_filename(value: str) -> str:
    name = Path(str(value or "")).name.lower()
    return re.sub(r"\s*\(\d+\)(?=\.pdf$)", "", name, flags=re.I)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _registered_documents(upload_dir: Path, result_dir: Path) -> tuple[list[dict], list[dict]]:
    found: dict[str, list[dict]] = {}
    warnings: list[dict] = []
    for meta_path in sorted(result_dir.glob("*.json")):
        if not _SHA_RE.fullmatch(meta_path.stem):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.append({"metadata": meta_path.name, "warning": f"metadata_unreadable: {exc}"})
            continue
        if not isinstance(meta, dict):
            warnings.append({"metadata": meta_path.name, "warning": "metadata_root_not_object"})
            continue
        filename = Path(meta.get("original_filename") or meta.get("filename") or "").name
        if not filename.lower().endswith(".pdf"):
            continue
        document_id = meta_path.stem
        pdf_path = upload_dir / f"{document_id}.pdf"
        if not pdf_path.is_file():
            warnings.append({"source_filename": filename, "document_id": document_id,
                             "warning": "registered_metadata_without_pdf_bytes"})
            continue
        actual_sha = _sha256(pdf_path)
        expected_sha = str(meta.get("sha256") or document_id).lower()
        if actual_sha != document_id or (expected_sha and expected_sha != actual_sha):
            warnings.append({"source_filename": filename, "document_id": document_id,
                             "warning": "pdf_sha256_mismatch", "actual_sha256": actual_sha})
            continue
        row = {"document_id": document_id, "source_filename": filename,
               "canonical_filename": _canonical_filename(filename), "pdf_path": pdf_path,
               "metadata": meta, "page_count": int(meta.get("page_count") or 0),
               "sha256": actual_sha}
        found.setdefault(row["canonical_filename"], []).append(row)
    documents = [rows[0] for rows in found.values() if len(rows) == 1]
    for key, rows in found.items():
        if len(rows) > 1:
            warnings.append({"canonical_filename": key, "warning": "ambiguous_duplicate_documents",
                             "document_ids": [x["document_id"] for x in rows]})
    return documents, warnings


def _load_asset_items(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        items = payload.get("items", [])
        return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []
    return []


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def _human_reviewed(item: dict) -> bool:
    visual = item.get("visual_verification")
    if isinstance(visual, dict):
        return visual.get("status") in _VERIFIED_STATES and visual.get("page_image_reviewed") is True
    return item.get("status") == "visually_verified" and bool(item.get("verification_reference"))


def _match_existing(candidate: dict, old_items: list[dict], kind: str) -> dict | None:
    page = int(candidate.get("pdf_page_number") or 0)
    same_page = [x for x in old_items if int(x.get("pdf_page_number") or (int(x.get("page_index", -1))+1)) == page]
    if kind == "tables":
        cap = _norm(candidate.get("caption"))
        number = _norm(candidate.get("table_number"))
        for old in same_page:
            old_cap = _norm(old.get("caption"))
            old_number = _norm(old.get("table_number"))
            box_iou = _iou(old.get("bbox"), candidate.get("bbox"))
            same_caption_prefix = bool(cap and old_cap and min(len(cap), len(old_cap)) >= 10 and
                                       (cap.startswith(old_cap) or old_cap.startswith(cap)))
            if cap and old_cap and cap == old_cap:
                return old
            if number and old_number and number == old_number and box_iou >= 0.30:
                return old
            # Some extractors truncate captions differently between releases;
            # only use prefix matching when the physical table regions also overlap.
            if same_caption_prefix and box_iou >= 0.35:
                return old
    elif kind == "equations":
        text = _norm(candidate.get("raw_text"))
        for old in same_page:
            if _norm(old.get("raw_text") or old.get("text_preview")) == text and text:
                return old
    else:
        caption = _norm(candidate.get("caption"))
        number = _norm(candidate.get("figure_number"))
        for old in same_page:
            old_caption = _norm(old.get("caption"))
            old_number = _norm(old.get("figure_number"))
            if caption and old_caption == caption:
                return old
            if number and old_number == number and old.get("bbox") and candidate.get("bbox"):
                return old
    return None


def _merge_persisted_reviews(report: dict, result_dir: Path, document_id: str) -> dict:
    """Only exact-page/identity persisted human reviews can unblock evidence."""
    asset_dir = result_dir / "asset-extractions" / document_id
    merged = {"tables": 0, "equations": 0, "figures": 0, "formula_cells": 0}
    for kind in ("tables", "equations", "figures"):
        old_items = _load_asset_items(asset_dir / f"{kind}.json")
        for candidate in report.get(kind, []):
            old = _match_existing(candidate, old_items, kind)
            if not old or not _human_reviewed(old):
                continue
            visual = old.get("visual_verification")
            if not isinstance(visual, dict):
                visual = {"status": "verified_from_source_audit", "page_image_reviewed": True,
                          "notes": old.get("verification_reference", "Legacy verified record")}
            candidate["human_verified"] = True
            candidate["evidence_eligible"] = True
            candidate["review_required"] = False
            candidate["verification_status"] = visual.get("status")
            candidate["persisted_human_review"] = {
                "status": visual.get("status"),
                "page_image_reviewed": True,
                "verified_at": visual.get("verified_at"),
                "notes": str(visual.get("notes") or "")[:1000],
                "matched_existing_asset_id": old.get("table_id") or old.get("equation_id") or old.get("figure_id"),
            }
            merged[kind] += 1
            if kind == "tables":
                old_cells = {(int(c.get("row_index", -1)), int(c.get("column_index", -1))): c
                             for c in (old.get("cells") or []) if isinstance(c, dict)}
                for cell in candidate.get("cells") or []:
                    prior = old_cells.get((int(cell.get("row_index", -1)), int(cell.get("column_index", -1))))
                    if not prior:
                        continue
                    status = prior.get("math_transcription_status") or prior.get("verification_status")
                    math_review = prior.get("math_verification")
                    confirmed = status in _VERIFIED_STATES or (isinstance(math_review, dict) and math_review.get("status") in _VERIFIED_STATES)
                    if not confirmed:
                        continue
                    for field in ("text", "math_expression_latex", "math_alternative_expressions_latex",
                                  "math_transcription_status", "verification_status", "review_notes", "math_verification"):
                        if field in prior:
                            cell[field] = prior[field]
                    cell["human_verified"] = True
                    cell["evidence_eligible"] = True
                    merged["formula_cells"] += 1
    report["persisted_review_merge"] = merged
    return report


def _merge_quality_review_history(report: dict, quality_root: Path) -> dict:
    """Reapply prior human decisions from earlier shadow audits of the same SHA-256 PDF."""
    document_id = str(report.get("document_id") or report.get("source_sha256") or "")
    if not _SHA_RE.fullmatch(document_id) or not quality_root.is_dir():
        return report
    records = []
    for log_path in quality_root.glob("*/manual-reviews.json"):
        try:
            log_rows = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(log_rows, list):
            continue
        for row in log_rows:
            if isinstance(row, dict) and row.get("document_id") == document_id:
                row = dict(row)
                row["audit_log_path"] = str(log_path)
                records.append(row)
    by_asset = {}
    for row in sorted(records, key=lambda x: str(x.get("reviewed_at") or "")):
        key = (str(row.get("kind") or ""), str(row.get("asset_id") or ""))
        if key[0] in ("tables", "equations", "figures") and key[1]:
            by_asset[key] = row
    counts = {"tables": 0, "equations": 0, "figures": 0}
    for kind in counts:
        for candidate in report.get(kind, []):
            review = by_asset.get((kind, str(candidate.get("asset_id") or "")))
            if not review:
                continue
            decision = str(review.get("decision") or "").lower()
            if decision not in ("verified", "corrected", "rejected"):
                continue
            candidate["human_reviewed"] = True
            candidate["human_verified"] = decision in ("verified", "corrected")
            candidate["evidence_eligible"] = decision in ("verified", "corrected")
            candidate["verification_status"] = {
                "verified": "verified_by_user", "corrected": "corrected_by_user", "rejected": "rejected_by_user"
            }[decision]
            candidate["review_outcome"] = decision
            candidate["review_required"] = False
            candidate["persisted_quality_review"] = {
                "review_id": review.get("review_id"), "audit_id": review.get("audit_id"),
                "decision": decision, "reviewed_at": review.get("reviewed_at"),
                "reviewer": review.get("reviewer"), "notes": review.get("notes"),
            }
            if kind == "equations" and decision == "corrected":
                candidate["reviewed_text"] = review.get("reviewed_text")
            if kind == "tables" and decision == "corrected":
                by_cell = {(int(x.get("row_index", -1)), int(x.get("column_index", -1))): x
                           for x in review.get("cell_corrections", []) if isinstance(x, dict)}
                for cell in candidate.get("cells", []):
                    if not isinstance(cell, dict):
                        continue
                    correction = by_cell.get((int(cell.get("row_index", -1)), int(cell.get("column_index", -1))))
                    if correction is not None:
                        cell["reviewed_text"] = str(correction.get("text") or "")[:4000]
                        cell["human_verified"] = True
                        cell["evidence_eligible"] = True
                        cell["verification_status"] = "corrected_by_user"
            if kind == "figures" and decision == "corrected":
                if review.get("reviewed_text"):
                    candidate["reviewed_caption"] = review["reviewed_text"]
                if isinstance(review.get("corrected_bbox"), list):
                    candidate["reviewed_bbox"] = review["corrected_bbox"]
            counts[kind] += 1
    report["persisted_quality_review_history"] = counts
    return report


def _summary_from_job(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("pdf_paths", "output_dir")}


def _terminal_quality_status(summary: dict) -> tuple[str, str]:
    failed = int(summary.get("failed_page_count") or 0)
    analysis = ("analysis_complete_with_page_gaps_review_required"
                if failed else "analysis_complete_review_required")
    return ("completed_with_gaps" if failed else "completed", analysis)


def _run_audit(audit_id: str, records: list[dict], output_dir: Path, config: EngineConfig,
               result_dir: Path, *, publish_assets: bool = False, asset_publisher=None) -> None:
    started = time.monotonic()
    pdf_paths = [r["pdf_path"] for r in records]
    def progress(state: dict) -> None:
        # Convert per-document callbacks into a collection-wide page progress bar.
        with _LOCK:
            job = _JOBS.get(audit_id)
            if job is None:
                return
            if state.get("completed_documents") is not None:
                job["completed_documents"] = int(state.get("completed_documents") or 0)
            if state.get("total_documents") is not None:
                job["total_documents"] = int(state.get("total_documents") or len(records))
            current_name = state.get("document") or state.get("current_document")
            if current_name:
                job["current_document"] = str(current_name)
            stage = state.get("stage") or state.get("status")
            if stage:
                job["current_stage"] = str(stage)
            if state.get("stage") == "page_analysis":
                page_done = int(state.get("completed") or 0)
                page_total = int(state.get("total") or 0)
                current_record = next((r for r in records if r["source_filename"] == current_name), None)
                prefix_pages = 0
                if current_record:
                    for r in records:
                        if r is current_record:
                            break
                        prefix_pages += int(r.get("page_count") or 0)
                job["current_pdf_page"] = page_done
                job["current_document_page"] = page_done
                job["current_document_total_pages"] = page_total
                job["document_percent"] = state.get("percent")
                job["completed_pages"] = min(int(job.get("total_pages") or 0), prefix_pages + page_done)
                total_pages = max(1, int(job.get("total_pages") or 0))
                job["percent"] = round(100.0 * job["completed_pages"] / total_pages, 2)
            job["updated_at"] = _now()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = run_collection(pdf_paths, output_dir, config=config, progress=progress)
        # Add source IDs and strict reviewer-history merges to the shadow reports.
        for record, doc_summary in zip(records, summary.get("documents", [])):
            doc_report_path = output_dir / doc_summary["file"]
            data = json.loads(doc_report_path.read_text(encoding="utf-8"))
            data["document_id"] = record["document_id"]
            data["registered_source_filename"] = record["source_filename"]
            data = _merge_persisted_reviews(data, result_dir, record["document_id"])
            data = _merge_quality_review_history(data, result_dir / "quality-audits-v242")
            _write_json(doc_report_path, data)
            doc_summary["document_id"] = record["document_id"]
            doc_summary["persisted_review_merge"] = data.get("persisted_review_merge", {})
            doc_summary["persisted_quality_review_history"] = data.get("persisted_quality_review_history", {})
            if publish_assets:
                if not callable(asset_publisher):
                    raise RuntimeError("Asset publication was requested but the PDF service asset publisher is unavailable.")
                published = asset_publisher(data, record)
                doc_summary["published_asset_counts"] = published.get("candidate_counts", {})
                doc_summary["stored_asset_counts"] = published.get("stored_counts", {})
        # Recompute collection summary after review merge.
        summary["persisted_review_merge"] = {
            k: sum(int(d.get("persisted_review_merge", {}).get(k, 0)) for d in summary["documents"])
            for k in ("tables", "equations", "figures", "formula_cells")
        }
        summary["persisted_quality_review_history"] = {
            k: sum(int(d.get("persisted_quality_review_history", {}).get(k, 0)) for d in summary["documents"])
            for k in ("tables", "equations", "figures")
        }
        if publish_assets:
            summary["published_asset_counts"] = {
                k: sum(int(d.get("published_asset_counts", {}).get(k, 0)) for d in summary["documents"])
                for k in ("tables", "equations", "figures")
            }
            summary["stored_asset_counts"] = {
                k: sum(int(d.get("stored_asset_counts", {}).get(k, 0)) for d in summary["documents"])
                for k in ("tables", "equations", "figures")
            }
        summary["assets_published_to_chatbot_store"] = bool(publish_assets)
        summary["source_integrity"] = [{"source_filename": r["source_filename"], "document_id": r["document_id"],
                                        "sha256": r["sha256"], "page_count": r["page_count"]} for r in records]
        summary["profile"] = "comprehensive"
        failed_page_count = int(summary.get("failed_page_count") or 0)
        # Do not mark a run fully completed when one or more physical pages
        # failed. The report still exists and carries explicit failed-page rows.
        terminal_status, analysis_status = _terminal_quality_status(summary)
        summary["status"] = analysis_status
        summary["human_visual_verification_completed"] = False
        summary["evidence_policy"] = {
            "machine_candidates_are_established_evidence": False,
            "citation_eligible_without_human_review": False,
            "persisted_human_review_only_unblocks_exact_matched_assets": True,
        }
        summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
        _write_json(output_dir / "collection-quality-summary.json", summary)
        with _LOCK:
            job = _JOBS[audit_id]
            job.update({"status": terminal_status, "analysis_status": summary["status"],
                        "stage": terminal_status, "current_stage": terminal_status,
                        "percent": 100.0, "completed_documents": len(records), "total_documents": len(records),
                        "total_pages": summary.get("total_pages", 0),
                        "analyzed_pages": summary.get("analyzed_pages", 0),
                        "failed_page_count": failed_page_count,
                        "candidate_counts": summary.get("total_candidates", {}),
                        "review_queue_counts": summary.get("manual_review_queue", {}),
                        "persisted_review_merge": summary.get("persisted_review_merge", {}),
                        "published_asset_counts": summary.get("published_asset_counts", {}),
                        "stored_asset_counts": summary.get("stored_asset_counts", {}),
                        "assets_published_to_chatbot_store": bool(publish_assets),
                        "elapsed_seconds": summary["elapsed_seconds"], "summary_file": str(output_dir / "collection-quality-summary.json"),
                        "finished_at": _now(), "updated_at": _now()})
            _write_json(output_dir / "job-status.json", _summary_from_job(job))
    except Exception as exc:
        with _LOCK:
            job = _JOBS.get(audit_id, {})
            job.update({"status": "failed", "error": str(exc), "error_type": type(exc).__name__,
                        "finished_at": _now(), "updated_at": _now()})
            _write_json(output_dir / "job-status.json", _summary_from_job(job))


def install_quality_routes(app, upload_dir: Path, result_dir: Path, legacy_ocr_enabled: bool = False,
                           asset_publisher=None) -> None:
    """Attach collection-wide QA and optional asset-publication routes."""
    if getattr(app.state, "quality_v242_installed", False):
        return
    router = APIRouter()
    upload_dir = Path(upload_dir)
    result_dir = Path(result_dir)
    root_out = result_dir / "quality-audits-v242"

    @router.get("/quality-audits/health")
    def quality_engine_health():
        available, detail = _tesseract_available(os.getenv("TESSERACT_CMD") or None)
        return {
            "ok": True,
            "quality_engine_version": "2.4.2",
            "mode": "shadow_quality_audit",
            "publish_assets_supported": callable(asset_publisher),
            "legacy_extraction_ocr_enabled": bool(legacy_ocr_enabled),
            "ocr_available": bool(available),
            "ocr_detail": detail if not available else None,
            "geometry_engine": "OpenCV" if __import__("app.quality_engine", fromlist=["cv2"]).cv2 is not None else "unavailable",
            "machine_candidates_evidence_eligible": False,
            "human_review_required_for_evidence": True,
        }

    @router.post("/quality-audits/run", status_code=202)
    def start_quality_audit(payload: dict = Body(default_factory=dict)):
        profile = str(payload.get("profile") or "comprehensive").lower()
        if profile != "comprehensive":
            raise HTTPException(400, "This QA build currently accepts profile='comprehensive' only.")
        requested = payload.get("source_filenames") or payload.get("expected_filenames")
        if requested is not None and (not isinstance(requested, list) or not requested or len(requested) > 20):
            raise HTTPException(400, "source_filenames must be a non-empty array of up to 20 exact PDF filenames.")
        records, registry_warnings = _registered_documents(upload_dir, result_dir)
        by_canonical = {r["canonical_filename"]: r for r in records}
        if requested:
            selected=[]; missing=[]
            for name in requested:
                if Path(str(name)).name != str(name) or not str(name).lower().endswith(".pdf"):
                    raise HTTPException(400, f"Invalid PDF source filename: {name}")
                match=by_canonical.get(_canonical_filename(str(name)))
                if not match:
                    missing.append(str(name))
                else:
                    selected.append(match)
            if missing:
                raise HTTPException(409, {"message":"One or more exact source PDFs are missing or ambiguous; no substitution was made.","missing_or_ambiguous":missing,"registry_warnings":registry_warnings})
            if len({r["document_id"] for r in selected}) != len(selected):
                raise HTTPException(409, "Duplicate source filename resolves to the same registered PDF.")
            records=selected
        if not records:
            raise HTTPException(409, {"message":"No unambiguous registered PDFs were found.","registry_warnings":registry_warnings})
        ocr_mode = str(payload.get("ocr_mode") or "auto").lower()
        if ocr_mode not in ("auto", "on", "off"):
            raise HTTPException(400, "ocr_mode must be auto, on or off.")
        publish_assets = payload.get("publish_assets", False)
        if not isinstance(publish_assets, bool):
            raise HTTPException(400, "publish_assets must be a boolean.")
        if publish_assets and not callable(asset_publisher):
            raise HTTPException(503, "This service build does not expose the compatible asset publisher.")
        tesseract_cmd = str(payload.get("tesseract_cmd") or os.getenv("TESSERACT_CMD") or "").strip() or None
        available, tess_info = _tesseract_available(tesseract_cmd)
        if ocr_mode == "on" and not available:
            raise HTTPException(503, {"message":"OCR was explicitly requested but Tesseract is unavailable.","detail":tess_info})
        ocr_enabled = (ocr_mode != "off" and available)
        cfg = EngineConfig(render_dpi=180, ocr_dpi=250, ocr_enabled=ocr_enabled, tesseract_cmd=tesseract_cmd)
        audit_id = str(uuid.uuid4())
        output_dir = root_out / audit_id
        now = _now()
        job = {"audit_id":audit_id,"quality_engine_version":"2.4.2","status":"queued","profile":profile,"ocr_mode":ocr_mode,
               "ocr_enabled":ocr_enabled,"publish_assets":publish_assets,"assets_published_to_chatbot_store":False,
               "tesseract":tess_info if available else None,
               "expected_filenames":[r["source_filename"] for r in records],
               "total_documents":len(records),"completed_documents":0,"total_pages":sum(r["page_count"] for r in records),
               "completed_pages":0,"current_document":None,"current_pdf_page":None,"current_stage":"queued",
               "percent":0.0,"candidate_counts":{},"review_queue_counts":{},"registry_warnings":registry_warnings,
               "output_directory":str(output_dir),"created_at":now,"updated_at":now}
        with _LOCK:
            _JOBS[audit_id] = job
        _POOL.submit(_run_audit,audit_id,records,output_dir,cfg,result_dir,
                     publish_assets=publish_assets,asset_publisher=asset_publisher)
        return _summary_from_job(job)

    @router.get("/quality-audits/{audit_id}")
    def quality_audit_status(audit_id: str):
        if not re.fullmatch(r"[a-f0-9-]{36}", audit_id):
            raise HTTPException(400, "Invalid audit ID.")
        with _LOCK:
            job = _JOBS.get(audit_id)
            if job is None:
                status_path = root_out / audit_id / "job-status.json"
                if status_path.exists():
                    return json.loads(status_path.read_text(encoding="utf-8"))
                raise HTTPException(404, "Quality audit not found in this service process.")
            return _summary_from_job(job)

    @router.get("/quality-audits/{audit_id}/summary")
    def quality_audit_summary(audit_id: str):
        if not re.fullmatch(r"[a-f0-9-]{36}", audit_id):
            raise HTTPException(400, "Invalid audit ID.")
        path = root_out / audit_id / "collection-quality-summary.json"
        if not path.is_file():
            raise HTTPException(404, "Quality audit summary is not ready.")
        return json.loads(path.read_text(encoding="utf-8"))

    @router.get("/quality-audits/{audit_id}/documents/{document_id}")
    def quality_document_report(audit_id: str, document_id: str):
        if not re.fullmatch(r"[a-f0-9-]{36}", audit_id):
            raise HTTPException(400, "Invalid audit ID.")
        if not _SHA_RE.fullmatch(document_id):
            raise HTTPException(400, "Invalid document ID.")
        folder = root_out / audit_id
        for path in folder.glob("*-quality.json"):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if report.get("document_id") == document_id:
                return report
        raise HTTPException(404, "Document quality report not found.")

    @router.get("/quality-audits/{audit_id}/review-queue")
    def quality_review_queue(audit_id: str, kind: str | None = Query(default=None)):
        if not re.fullmatch(r"[a-f0-9-]{36}", audit_id):
            raise HTTPException(400, "Invalid audit ID.")
        if kind and kind not in ("tables", "equations", "figures", "pages"):
            raise HTTPException(400, "kind must be tables, equations, figures or pages.")
        output=[]
        folder=root_out/audit_id
        if not folder.is_dir():
            raise HTTPException(404, "Quality audit not found.")
        reviewed_ids = set()
        review_log = folder / "manual-reviews.json"
        if review_log.is_file():
            try:
                reviewed_ids = {str(x.get("asset_id")) for x in json.loads(review_log.read_text(encoding="utf-8"))
                                if isinstance(x, dict) and x.get("asset_id")}
            except Exception:
                reviewed_ids = set()
        for path in folder.glob("*-quality.json"):
            report=json.loads(path.read_text(encoding="utf-8"))
            for group in ([kind] if kind else ("tables","equations","figures","pages")):
                output.extend({"source_filename":report.get("source_filename"),
                               "document_id":report.get("document_id"), **item}
                              for item in report.get("review_queue",{}).get(group,[])
                              if str(item.get("asset_id") or "") not in reviewed_ids)
        return {"audit_id":audit_id,"count":len(output),"items":output}

    @router.post("/quality-audits/{audit_id}/review")
    def persist_quality_review(audit_id: str, payload: dict = Body(default_factory=dict)):
        if payload.get("page_image_reviewed") is not True:
            raise HTTPException(400, "page_image_reviewed=true is required before a human verification decision can be saved.")
        decision=str(payload.get("decision") or "").lower()
        if decision not in ("verified", "corrected", "rejected"):
            raise HTTPException(400, "decision must be verified, corrected or rejected.")
        asset_id=str(payload.get("asset_id") or "")
        document_id=str(payload.get("document_id") or "")
        kind=str(payload.get("kind") or "")
        if not asset_id or not _SHA_RE.fullmatch(document_id) or kind not in ("tables","equations","figures"):
            raise HTTPException(400, "Provide valid document_id, kind and asset_id.")
        doc = quality_document_report(audit_id,document_id)
        group = doc.get(kind,[])
        candidate=next((x for x in group if x.get("asset_id")==asset_id),None)
        if candidate is None:
            raise HTTPException(404, "Candidate not found in this audit report.")
        if decision == "corrected" and kind == "equations" and not str(payload.get("reviewed_text") or "").strip():
            raise HTTPException(400, "A corrected equation requires reviewed_text.")
        if decision == "corrected" and kind == "tables" and not isinstance(payload.get("cell_corrections"), list):
            raise HTTPException(400, "Corrected tables require cell_corrections, including row_index, column_index and corrected text.")
        if decision == "corrected" and kind == "figures":
            corrected_bbox = payload.get("corrected_bbox")
            if not str(payload.get("reviewed_text") or "").strip() and not (isinstance(corrected_bbox, list) and len(corrected_bbox) == 4):
                raise HTTPException(400, "Corrected figures require reviewed_text (caption) or a four-number corrected_bbox.")
            if isinstance(corrected_bbox, list):
                try:
                    values = [float(x) for x in corrected_bbox]
                    if not all(map(__import__("math").isfinite, values)) or values[0] >= values[2] or values[1] >= values[3]:
                        raise ValueError
                except Exception:
                    raise HTTPException(400, "corrected_bbox must contain finite x0,y0,x1,y1 values with positive area.")
        if decision == "corrected" and kind == "tables":
            valid_cells = {(int(c.get("row_index", -1)), int(c.get("column_index", -1))) for c in candidate.get("cells", []) if isinstance(c, dict)}
            for correction in payload.get("cell_corrections") or []:
                if not isinstance(correction, dict) or not isinstance(correction.get("row_index"), int) or not isinstance(correction.get("column_index"), int) or (correction["row_index"], correction["column_index"]) not in valid_cells or not isinstance(correction.get("text"), str):
                    raise HTTPException(400, "Each cell correction must reference an existing row/column and provide text.")
        record={"review_id":str(uuid.uuid4()),"audit_id":audit_id,"document_id":document_id,"asset_id":asset_id,
                "kind":kind,"decision":decision,"page_image_reviewed":True,"reviewer":str(payload.get("reviewer") or "local_reviewer")[:120],
                "notes":str(payload.get("notes") or "")[:2000],"reviewed_text":str(payload.get("reviewed_text") or "")[:12000],
                "cell_corrections":payload.get("cell_corrections") or [],
                "corrected_bbox":payload.get("corrected_bbox"),"reviewed_at":_now()}
        log_path=root_out/audit_id/"manual-reviews.json"
        prior=json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
        prior.append(record); _write_json(log_path,prior)
        candidate["human_reviewed"] = True
        candidate["human_verified"] = decision in ("verified", "corrected")
        candidate["verification_status"] = "verified_by_user" if decision == "verified" else "corrected_by_user" if decision == "corrected" else "rejected_by_user"
        candidate["review_outcome"] = decision
        candidate["evidence_eligible"] = decision in ("verified", "corrected")
        candidate["review_required"] = False
        candidate["manual_review"] = record
        # Remove resolved candidates from the targeted queue; the append-only
        # manual-reviews.json remains the audit trail for every decision.
        queue = doc.setdefault("review_queue", {}).setdefault(kind, [])
        doc["review_queue"][kind] = [x for x in queue if x.get("asset_id") != asset_id]
        doc["review_queue_counts"] = {k: len(v) for k, v in doc.get("review_queue", {}).items() if isinstance(v, list)}
        doc.setdefault("review_summary", {})["human_reviewed"] = int(doc.get("review_summary", {}).get("human_reviewed", 0)) + 1
        if kind == "equations" and decision == "corrected":
            candidate["reviewed_text"] = record["reviewed_text"]
        if kind == "figures" and decision == "corrected":
            if record.get("reviewed_text"):
                candidate["reviewed_caption"] = record["reviewed_text"]
            if isinstance(record.get("corrected_bbox"), list):
                candidate["reviewed_bbox"] = record["corrected_bbox"]
        if kind == "tables" and decision == "corrected":
            for correction in record["cell_corrections"]:
                ri,ci=int(correction["row_index"]),int(correction["column_index"])
                for cell in candidate.get("cells",[]):
                    if int(cell.get("row_index",-1))==ri and int(cell.get("column_index",-1))==ci:
                        cell["reviewed_text"]=str(correction.get("text") or "")[:4000]
                        cell["human_verified"]=True
                        cell["evidence_eligible"]=True
                        cell["verification_status"]="corrected_by_user"
        file_path=next(p for p in (root_out/audit_id).glob("*-quality.json") if json.loads(p.read_text(encoding="utf-8")).get("document_id")==document_id)
        _write_json(file_path,doc)
        return {"ok":True,"review":record,"evidence_eligible":candidate["evidence_eligible"]}

    app.include_router(router)
    app.state.quality_v242_installed = True
