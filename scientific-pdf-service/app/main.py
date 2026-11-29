from __future__ import annotations
import hashlib, json, re, uuid, threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Body
from fastapi.responses import FileResponse
from .config import UPLOAD_DIR, RESULT_DIR, MAX_UPLOAD_MB, IMAGE_DIR, OCR_ENABLED
from .extract import (
    sha256_file, inspect_pdf, extract_tables, extract_equations,
    extract_figures, render_page, ocr_page
)
from .quality_publish import convert_quality_report
import fitz
import math
import traceback

app = FastAPI(title="4SightAI Scientific PDF Intelligence", version="2.3.9")
_EXTRACTION_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="4sight-pdf")
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_AUDIT_JOBS: dict[str, dict] = {}
_AUDIT_LOCK = threading.Lock()
_EXTRACTION_KINDS = ("tables", "equations", "figures")
_DEFAULT_COLLECTION_FILES = (
    "19720026079.pdf", "19740023268.pdf", "19940018573.pdf",
    "20040085915.pdf", "20150016318.pdf", "20160008013.pdf",
    "20170000439.pdf",
)
_VERIFIED_REVIEW_STATES = {
    "verified_by_user", "verified_from_source_audit",
    "verified_from_user_supplied_cell_crop",
    "verified_from_user_supplied_page_and_cell_images",
    "visually_verified_by_user_supplied_crops", "visually_verified",
}

def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise HTTPException(400, "Invalid document id.")
    return value

def _paths(document_id: str):
    _safe_id(document_id)
    meta = RESULT_DIR / f"{document_id}.json"
    pdf = UPLOAD_DIR / f"{document_id}.pdf"
    if not meta.exists() or not pdf.exists():
        raise HTTPException(404, "Document not found in Phase 2 service.")
    return pdf, meta

def _read_meta(meta_path: Path):
    return json.loads(meta_path.read_text(encoding="utf-8"))

def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _assets_dir(document_id: str) -> Path:
    return RESULT_DIR / "asset-extractions" / _safe_id(document_id)


def _update_job(job_id: str, **updates):
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(updates)
            _JOBS[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()


def _canonical_filename(value: str) -> str:
    name = Path(str(value or "")).name
    return re.sub(r"\s*\(\d+\)(?=\.pdf$)", "", name, flags=re.I).lower()


def _stable_asset_id(document_id: str, kind: str, item: dict) -> str:
    """Use a repeatable ID so reviewer decisions survive extraction reruns."""
    page = int(item.get("page_index", -1))
    if kind == "tables":
        bbox = item.get("bbox") or []
        identity = [round(float(v), 1) for v in bbox] if len(bbox) == 4 else []
        signature = f"{page}|{re.sub(r'\s+', ' ', str(item.get('caption') or '')).strip().lower()}|{identity}"
    elif kind == "equations":
        signature = f"{page}|{re.sub(r'\s+', ' ', str(item.get('raw_text') or '')).strip()}|{item.get('equation_number') or ''}"
    else:
        bbox = item.get("bbox") or []
        identity = [round(float(v), 1) for v in bbox] if len(bbox) == 4 else []
        signature = f"{page}|{str(item.get('caption') or '').strip()}|{identity}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"4sightai:{document_id}:{kind}:{signature}"))


def _merge_review_state(candidate: dict, existing: dict | None, kind: str) -> dict:
    """Merge persisted reviewer decisions into a newly extracted candidate."""
    if not isinstance(existing, dict):
        return candidate
    if existing.get("legacy_asset_id"):
        candidate.setdefault("legacy_asset_id", existing["legacy_asset_id"])
    for legacy_key in ("table_id", "equation_id", "figure_id"):
        legacy_id = existing.get(legacy_key)
        if legacy_id and legacy_id != candidate.get(legacy_key):
            candidate.setdefault("legacy_asset_id", legacy_id)

    old_visual = existing.get("visual_verification")
    if not isinstance(old_visual, dict):
        old_visual = {}
    old_status = old_visual.get("status") or existing.get("verification_status") or existing.get("status")
    is_old_verified = old_status in _VERIFIED_REVIEW_STATES or old_status == "visually_verified"
    if is_old_verified:
        preserved_visual = dict(old_visual)
        preserved_visual.setdefault("status", "verified_from_source_audit")
        preserved_visual.setdefault("page_image_reviewed", True)
        preserved_visual.setdefault("notes", existing.get("verification_reference") or "Legacy reviewer verification retained during asset migration.")
        candidate["visual_verification"] = preserved_visual
        candidate["status"] = existing.get("status", candidate.get("status"))
        candidate["verification_status"] = existing.get("verification_status", candidate.get("verification_status"))
        if existing.get("verification_reference"):
            candidate["verification_reference"] = existing["verification_reference"]

    if kind == "tables":
        old_cells = {
            (cell.get("row_index"), cell.get("column_index")): cell
            for cell in (existing.get("cells") or []) if isinstance(cell, dict)
        }
        for cell in candidate.get("cells") or []:
            old = old_cells.get((cell.get("row_index"), cell.get("column_index")))
            if not old:
                continue
            for field in (
                "verification_status", "math_verification", "math_transcription_status",
                "math_transcription_notes", "math_transcription_confidence",
                "math_expression_latex", "math_alternative_expressions_latex",
                "text_source", "review_notes",
            ):
                if field in old and old.get(field) is not None:
                    # Preserve reviewer-confirmed expression text and its audit trail.
                    old_math_status = old.get("math_transcription_status") or old.get("verification_status")
                    if field == "math_expression_latex" and old_math_status not in _VERIFIED_REVIEW_STATES:
                        continue
                    cell[field] = old[field]
            old_math_verification = old.get("math_verification")
            if isinstance(old_math_verification, dict) and old_math_verification.get("status") in _VERIFIED_REVIEW_STATES:
                cell["text"] = old.get("text", cell.get("text"))
                cell["math_verification"] = old_math_verification
        old_transcriptions = {
            (row.get("row_index"), row.get("column_index")): row
            for row in (existing.get("formula_transcriptions") or []) if isinstance(row, dict)
        }
        for row in candidate.get("formula_transcriptions") or []:
            old = old_transcriptions.get((row.get("row_index"), row.get("column_index")))
            if old and old.get("status") in _VERIFIED_REVIEW_STATES:
                row.update({k: v for k, v in old.items() if k not in ("cell_image_path",)})
        if is_old_verified:
            candidate["visual_verification"] = preserved_visual
    return candidate


def _asset_review_key(kind: str, item: dict) -> str:
    """Fallback identity for legacy candidates whose old UUID/bbox changed."""
    page = int(item.get("page_index", -1))
    if kind == "tables":
        caption = re.sub(r"\s+", " ", str(item.get("caption") or "")).strip().lower()
        if caption:
            return f"{kind}|{page}|caption|{caption}"
        bbox = item.get("bbox") or []
        box = [round(float(v), 1) for v in bbox] if len(bbox) == 4 else []
        return f"{kind}|{page}|bbox|{box}"
    if kind == "equations":
        text = re.sub(r"\s+", " ", str(item.get("raw_text") or "")).strip().lower()
        number = str(item.get("equation_number") or "")
        return f"{kind}|{page}|{number}|{text}"
    caption = re.sub(r"\s+", " ", str(item.get("caption") or "")).strip().lower()
    bbox = item.get("bbox") or []
    box = [round(float(v), 1) for v in bbox] if len(bbox) == 4 else []
    return f"{kind}|{page}|{caption}|{box}"


def _assets_path(document_id: str, kind: str) -> Path:
    return _assets_dir(document_id) / f"{kind}.json"


def _upsert_asset_items(document_id: str, kind: str, items: list[dict], source_filename: str,
                        page_count: int, *, replace_all: bool = False) -> list[dict]:
    """Persist canonical assets while migrating legacy list-shaped JSON safely.

    Versions before the collection-audit patch wrote each asset file as a bare
    JSON array. Newer versions write {items:[...]}. Both formats are accepted;
    reviewer decisions and legacy records are retained during migration.
    """
    output_dir = _assets_dir(document_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    asset_path = _assets_path(document_id, kind)
    raw_existing = json.loads(asset_path.read_text(encoding="utf-8")) if asset_path.exists() else {}
    migrated_legacy_list = isinstance(raw_existing, list)
    if migrated_legacy_list:
        existing_items = raw_existing
        existing_doc = {"items": existing_items, "legacy_format_migrated": True}
    elif isinstance(raw_existing, dict):
        existing_doc = raw_existing
        existing_items = existing_doc.get("items", [])
        if not isinstance(existing_items, list):
            raise ValueError(f"Invalid {kind} asset file {asset_path}: 'items' must be a JSON array.")
    else:
        raise ValueError(f"Invalid {kind} asset file {asset_path}: expected a JSON object or legacy JSON array.")

    id_field = {"tables":"table_id", "equations":"equation_id", "figures":"figure_id"}[kind]
    existing_by_id: dict[str, dict] = {}
    existing_by_review_key: dict[str, dict] = {}
    ignored_legacy_rows = 0
    for raw_row in existing_items:
        if not isinstance(raw_row, dict):
            ignored_legacy_rows += 1
            continue
        old = dict(raw_row)
        old_id = old.get(id_field)
        try:
            stable_id = _stable_asset_id(document_id, kind, old)
        except Exception:
            ignored_legacy_rows += 1
            continue
        if old_id and old_id != stable_id:
            old.setdefault("legacy_asset_id", old_id)
        old[id_field] = stable_id
        if replace_all:
            # A rescan must not silently erase earlier candidates that a newer
            # detector did not rediscover. Keep them, but label their provenance
            # so aggregate counts cannot be mistaken for fresh detections.
            old["latest_scan_match"] = False
            old["retention_reason"] = "preserved_prior_candidate_not_redetected"
        if old.get("status") == "visually_verified" and not isinstance(old.get("visual_verification"), dict):
            old = _retain_source_review_state(old, kind)
        existing_by_id[stable_id] = old
        existing_by_review_key[_asset_review_key(kind, old)] = old

    # Preserve prior candidates on every rescan, not only during the one-time
    # bare-array migration. A detector upgrade can change candidate IDs or
    # suppress noisy text; silently dropping those prior review records would
    # destroy provenance and any reviewer work. Mark them as historical unless
    # the current pass rediscovers them below.
    current_by_id = dict(existing_by_id)

    for raw in items:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        item[id_field] = _stable_asset_id(document_id, kind, item)
        item["filename"] = source_filename
        item["source_filename"] = source_filename
        item["latest_scan_match"] = True
        item.pop("retention_reason", None)
        item.setdefault("visual_verification", {
            "status": "pending", "verified_at": None,
            "notes": "Open the original page/cell crop before confirming this asset.",
            "page_image_reviewed": False,
        })
        old = existing_by_id.get(item[id_field]) or existing_by_review_key.get(_asset_review_key(kind, item))
        item = _merge_review_state(item, old, kind)
        current_by_id[item[id_field]] = item

    merged_items = sorted(current_by_id.values(), key=lambda row: (int(row.get("page_index", -1)), row.get(id_field, "")))
    payload = {
        "document_id": document_id,
        "source_filename": source_filename,
        "kind": kind,
        "page_count": int(page_count),
        "candidate_count": len(merged_items),
        "visual_verification_required": True,
        "items": merged_items,
        "legacy_format_migrated": migrated_legacy_list,
        "ignored_legacy_rows": ignored_legacy_rows,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(asset_path, payload)
    _refresh_document_manifest(document_id, source_filename, page_count)
    return merged_items


def _refresh_document_manifest(document_id: str, source_filename: str, page_count: int) -> dict:
    output_dir = _assets_dir(document_id)
    old_path = output_dir / "manifest.json"
    manifest = json.loads(old_path.read_text(encoding="utf-8")) if old_path.exists() else {}
    candidate_counts = {}
    verified_counts = {}
    formula_total = 0
    formula_verified = 0
    review_queue_counts = {}
    for kind in _EXTRACTION_KINDS:
        path = _assets_path(document_id, kind)
        raw_asset = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if isinstance(raw_asset, list):
            rows = [row for row in raw_asset if isinstance(row, dict)]
        elif isinstance(raw_asset, dict):
            raw_rows = raw_asset.get("items", [])
            rows = [row for row in raw_rows if isinstance(row, dict)] if isinstance(raw_rows, list) else []
        else:
            rows = []
        candidate_counts[kind] = len(rows)
        verified_counts[kind] = sum(
            1 for row in rows
            if (row.get("visual_verification") or {}).get("status") in _VERIFIED_REVIEW_STATES
            or row.get("status") == "visually_verified"
        )
        review_queue_counts[kind] = max(0, candidate_counts[kind] - verified_counts[kind])
        if kind == "tables":
            for table in rows:
                for cell in table.get("cells") or []:
                    if not isinstance(cell, dict):
                        continue
                    if cell.get("math_expression_latex"):
                        formula_total += 1
                        state = cell.get("verification_status") or cell.get("math_transcription_status")
                        if state in _VERIFIED_REVIEW_STATES:
                            formula_verified += 1
    manifest.update({
        "document_id": document_id,
        "source_filename": source_filename,
        "page_count": int(page_count),
        "candidate_counts": candidate_counts,
        "visually_verified_counts": verified_counts,
        "formula_transcriptions_total": formula_total,
        "formula_transcriptions_verified": formula_verified,
        "formula_transcriptions_pending": max(0, formula_total - formula_verified),
        "review_queue_counts": review_queue_counts,
        "pending_visual_verification": (
            any(review_queue_counts.values()) or formula_verified < formula_total
            or (sum(candidate_counts.values()) == 0 and int(page_count) > 0 and manifest.get("pending_visual_verification", True))
        ),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    _write_json(old_path, manifest)
    return manifest


def _retain_source_review_state(item: dict, kind: str) -> dict:
    """Normalize exact-page visual audit corrections without downgrading them."""
    verified = (item.get("status") == "visually_verified"
                or item.get("verification_status") in _VERIFIED_REVIEW_STATES
                or (item.get("visual_verification") or {}).get("status") in _VERIFIED_REVIEW_STATES)
    if not verified:
        item.setdefault("visual_verification", {
            "status": "pending", "page_image_reviewed": False,
            "notes": "Human review required.",
        })
        return item
    reference = item.get("verification_reference") or item.get("visual_verification", {}).get("reference") or item.get("visual_verification", {}).get("notes") or "Retained prior page-image review from the supplied source audit."
    item["visual_verification"] = {
        "status": "verified_from_source_audit",
        "verified_at": (item.get("visual_verification") or {}).get("verified_at"),
        "page_image_reviewed": True,
        "notes": reference,
        "reference": reference,
    }
    if kind == "tables":
        item["table_structure_verification_status"] = "verified_from_source_audit"
        for cell in item.get("cells") or []:
            if cell.get("verification_status") in _VERIFIED_REVIEW_STATES or cell.get("math_transcription_status") in _VERIFIED_REVIEW_STATES:
                cell["verification_status"] = "verified_from_source_audit"
                if cell.get("math_expression_latex"):
                    cell["math_transcription_status"] = "verified_from_source_audit"
                cell.setdefault("math_verification", {
                    "status": "verified_from_source_audit", "page_image_reviewed": True,
                    "reference": reference,
                })
    return item


def _quality_summary(kind: str, items: list[dict], page_count: int) -> dict:
    total = len(items)
    verified = sum(1 for item in items if (item.get("visual_verification") or {}).get("status") in _VERIFIED_REVIEW_STATES
                   or item.get("status") == "visually_verified")
    fresh_items = [item for item in items if item.get("latest_scan_match") is True]
    historical_items = [item for item in items if item.get("retention_reason")]
    result = {"candidate_count": total, "verified_count": verified, "pending_review_count": total - verified,
              "latest_scan_candidate_count": len(fresh_items),
              "preserved_prior_candidate_count": len(historical_items),
              "candidate_pages": sorted({int(item.get("pdf_page_number", int(item.get("page_index", -1)) + 1)) for item in items})}
    if kind == "tables":
        cell_total = sum(len(item.get("cells") or []) for item in items)
        cell_bbox = sum(1 for item in items for cell in (item.get("cells") or []) if cell.get("bbox"))
        formula_total = sum(1 for item in items for cell in (item.get("cells") or []) if cell.get("math_expression_latex"))
        formula_verified = sum(1 for item in items for cell in (item.get("cells") or [])
                               if cell.get("math_expression_latex") and (cell.get("verification_status") in _VERIFIED_REVIEW_STATES
                               or cell.get("math_transcription_status") in _VERIFIED_REVIEW_STATES))
        structured = [item for item in items if item.get("cells") or item.get("rows")]
        result.update({
            "with_caption_count": sum(bool(item.get("caption")) for item in items),
            "with_bounded_region_count": sum(bool(item.get("bbox") or (item.get("table_region") or {}).get("bbox")) for item in structured),
            "structured_candidate_count": len(structured),
            "caption_only_count": sum(not bool(item.get("cells") or item.get("rows")) for item in items),
            "cell_count": cell_total,
            "cell_bbox_coverage": round(cell_bbox / max(1, cell_total), 4),
            "latest_scan_cell_bbox_coverage": round(
                sum(1 for item in fresh_items for cell in (item.get("cells") or []) if cell.get("bbox"))
                / max(1, sum(len(item.get("cells") or []) for item in fresh_items)), 4),
            "empty_cell_count": sum(1 for item in items for row in (item.get("rows") or []) for value in row if not str(value).strip()),
            "formula_cell_count": formula_total,
            "formula_cells_verified": formula_verified,
            "formula_cells_pending": formula_total - formula_verified,
            # Only count figure-caption leakage inside extracted cell values.
            # raw_text often contains the entire page, including legitimate figures
            # below a correctly bounded table, and is not proof of contamination.
            "figure_caption_contamination_count": sum(
                1 for item in structured
                if re.search(r"(?i)\b(?:figure|fig\.)\s*\d+", " ".join(
                    str(cell.get("text") or "") for cell in (item.get("cells") or [])
                ))
            ),
        })
    elif kind == "equations":
        bbox_count = sum(bool(item.get("bbox")) for item in items)
        fresh_bbox_count = sum(bool(item.get("bbox")) for item in fresh_items)
        result.update({"with_bbox_count": bbox_count, "bbox_coverage": round(bbox_count / max(1, total), 4),
                       "latest_scan_with_bbox_count": fresh_bbox_count,
                       "latest_scan_bbox_coverage": round(fresh_bbox_count / max(1, len(fresh_items)), 4)})
    else:
        # FigureCandidate.bbox can fall back to the caption's own bbox. Count a
        # visual region only when an image/vector region was actually associated.
        visual_count = sum(bool(item.get("visual_region_kind")) for item in items)
        caption_bbox_count = sum(bool(item.get("caption_bbox")) for item in items)
        fresh_visual_count = sum(bool(item.get("visual_region_kind")) for item in fresh_items)
        result.update({"with_visual_region_count": visual_count,
                       "visual_region_coverage": round(visual_count / max(1, total), 4),
                       "latest_scan_with_visual_region_count": fresh_visual_count,
                       "latest_scan_visual_region_coverage": round(fresh_visual_count / max(1, len(fresh_items)), 4),
                       "caption_bbox_count": caption_bbox_count,
                       "captioned_count": sum(bool(item.get("caption")) for item in items)})
    return result


def _run_collection_audit(audit_id: str, expected_filenames: list[str], profile: str = "comprehensive"):
    started = datetime.now(timezone.utc)
    report = {
        "audit_id": audit_id, "status": "running", "started_at": started.isoformat(),
        "expected_filenames": expected_filenames, "documents": [], "completed_documents": 0,
        "total_documents": len(expected_filenames), "percent": 0.0, "profile": profile,
        "geometry_engine": "OpenCV raster-rule and ink-region analysis when opencv-python-headless is installed",
        "ocr_engine": "Tesseract is optional and is used only when separately enabled/configured",
        "visual_verification_policy": "Automated extraction and structural QA only; items remain pending until a human opens the source page/crop and confirms them.",
    }
    try:
        registered = {}
        # Only SHA-256 document metadata files belong at this level. This avoids
        # treating old summaries or arbitrary JSON files as document records.
        for meta_path in RESULT_DIR.glob("*.json"):
            if not re.fullmatch(r"[a-f0-9]{64}", meta_path.stem):
                continue
            try:
                meta = _read_meta(meta_path)
                if not isinstance(meta, dict):
                    continue
                stored_name = Path(meta.get("original_filename") or meta.get("filename") or "").name
                if not stored_name.lower().endswith(".pdf"):
                    continue
                registered.setdefault(_canonical_filename(stored_name), []).append((meta_path, meta))
            except Exception:
                continue
        for doc_index, expected in enumerate(expected_filenames):
            matches = registered.get(_canonical_filename(expected), [])
            if not matches:
                report["documents"].append({"source_filename": expected, "status": "missing_registration"})
                report["completed_documents"] = doc_index + 1
                report["percent"] = round((doc_index + 1) / max(1, len(expected_filenames)) * 100, 1)
                with _AUDIT_LOCK: _AUDIT_JOBS[audit_id] = dict(report)
                continue
            if len(matches) > 1:
                report["documents"].append({"source_filename": expected, "status": "ambiguous_registration",
                                             "matching_document_ids": [m.get("document_id") for _, m in matches]})
                report["completed_documents"] = doc_index + 1
                report["percent"] = round((doc_index + 1) / max(1, len(expected_filenames)) * 100, 1)
                with _AUDIT_LOCK: _AUDIT_JOBS[audit_id] = dict(report)
                continue
            _, metadata = matches[0]
            document_id = metadata.get("document_id")
            pdf, _ = _paths(document_id)
            page_count = int(metadata.get("page_count") or 0)
            raw_page_metadata = metadata.get("pages", [])
            page_metadata = [row for row in raw_page_metadata if isinstance(row, dict)] if isinstance(raw_page_metadata, list) else []
            scanned_pages = [int(row.get("pdf_page_number")) for row in page_metadata if row.get("likely_scanned") and row.get("pdf_page_number") is not None]
            doc_result = {
                "document_id": document_id, "source_filename": expected, "sha256": metadata.get("sha256"),
                "page_count": page_count, "likely_scanned_pages": scanned_pages, "status": "auditing",
                "extractions": {},
            }
            for kind in _EXTRACTION_KINDS:
                stage_started = datetime.now(timezone.utc)
                report.update({"current_document": expected, "current_stage": kind, "current_pdf_page": None})
                with _AUDIT_LOCK:
                    _AUDIT_JOBS[audit_id] = dict(report)
                def progress(state, *, _doc=expected, _kind=kind, _doc_index=doc_index, _stage_index=_EXTRACTION_KINDS.index(kind)):
                    current = dict(report)
                    stage_total = max(1, int(state.get("total", page_count or 1)))
                    stage_done = int(state.get("completed", 0))
                    overall = ((_doc_index * len(_EXTRACTION_KINDS) + _stage_index + stage_done / stage_total)
                               / max(1, len(expected_filenames) * len(_EXTRACTION_KINDS))) * 100
                    current.update({"current_document": _doc, "current_stage": _kind,
                                    "current_pdf_page": int(state.get("page_index", 0)) + 1,
                                    "current_stage_pages_completed": stage_done,
                                    "current_stage_total_pages": stage_total,
                                    "percent": round(overall, 1)})
                    with _AUDIT_LOCK: _AUDIT_JOBS[audit_id] = current
                if kind == "tables":
                    items = extract_tables(pdf, document_id, progress_callback=progress,
                                            include_uncaptioned_deep_scan=(profile == "comprehensive"))
                elif kind == "equations":
                    items = extract_equations(pdf, document_id, progress_callback=progress)
                else:
                    items = extract_figures(pdf, document_id, progress_callback=progress,
                                            include_vector_geometry=(profile == "comprehensive"))
                for item in items:
                    item["filename"] = expected
                    item["source_filename"] = expected
                    # Preserve page-image audits already embedded in exact-source
                    # corrections (e.g. the two previously reviewed 1972 tables).
                    _retain_source_review_state(item, kind)
                    if kind == "tables":
                        item["page_image_path"] = f"/documents/{document_id}/pages/{int(item.get('page_index', 0))}/image"
                        from .extract import _cell_crop_path
                        for cell in item.get("cells") or []:
                            if cell.get("bbox"):
                                cell["cell_image_path"] = cell.get("cell_image_path") or _cell_crop_path(
                                    document_id, int(item.get("page_index", 0)), cell["bbox"]
                                )
                    elif kind == "equations" and item.get("bbox"):
                        from .extract import _cell_crop_path
                        item["crop_image_path"] = item.get("crop_image_path") or _cell_crop_path(document_id, int(item.get("page_index", 0)), item["bbox"])
                    elif kind == "figures" and item.get("bbox"):
                        from .extract import _cell_crop_path
                        item["crop_image_path"] = item.get("crop_image_path") or _cell_crop_path(document_id, int(item.get("page_index", 0)), item["bbox"])
                items = _upsert_asset_items(document_id, kind, items, expected, page_count, replace_all=True)
                doc_result["extractions"][kind] = _quality_summary(kind, items, page_count)
                doc_result["extractions"][kind]["elapsed_seconds"] = round((datetime.now(timezone.utc) - stage_started).total_seconds(), 2)
            # A compact page-level review queue lets the reviewer open the exact
            # source page/crop for unresolved candidates without serializing raw OCR.
            review_queue = {kind: [] for kind in _EXTRACTION_KINDS}
            for kind in _EXTRACTION_KINDS:
                asset_file = _assets_path(document_id, kind)
                asset_doc = json.loads(asset_file.read_text(encoding="utf-8")) if asset_file.exists() else {"items": []}
                id_field = {"tables": "table_id", "equations": "equation_id", "figures": "figure_id"}[kind]
                for item in asset_doc.get("items", []):
                    if (item.get("visual_verification") or {}).get("status") in _VERIFIED_REVIEW_STATES:
                        continue
                    entry = {
                        "asset_id": item.get(id_field),
                        "source_match_status": "current_scan_match" if item.get("latest_scan_match") is True else "preserved_prior_candidate",
                        "retention_reason": item.get("retention_reason"),
                        "pdf_page_number": item.get("pdf_page_number", int(item.get("page_index", -1)) + 1),
                        "caption": item.get("caption"),
                        "status": item.get("status"),
                        "page_image_path": item.get("page_image_path") or f"/documents/{document_id}/pages/{int(item.get('page_index', 0))}/image",
                        "warnings": (item.get("warnings") or [])[:5],
                    }
                    if kind == "tables":
                        entry["bbox"] = item.get("bbox")
                        entry["cell_count"] = len(item.get("cells") or [])
                        entry["formula_cells_pending"] = item.get("formula_cells_pending")
                        entry["formula_preview_paths"] = [cell.get("cell_image_path") for cell in (item.get("cells") or []) if cell.get("math_expression_latex") and cell.get("cell_image_path")]
                    elif kind == "equations":
                        entry["equation_number"] = item.get("equation_number")
                        entry["text_preview"] = str(item.get("raw_text") or "")[:240]
                        entry["crop_image_path"] = item.get("crop_image_path")
                    else:
                        entry["visual_region_kind"] = item.get("visual_region_kind")
                        entry["crop_image_path"] = item.get("crop_image_path")
                    review_queue[kind].append(entry)
            doc_result["review_queue"] = review_queue
            doc_result["review_queue_counts"] = {kind: len(rows) for kind, rows in review_queue.items()}
            total_doc_candidates = sum(doc_result["extractions"][kind]["candidate_count"] for kind in _EXTRACTION_KINDS)
            pending_doc_candidates = sum(doc_result["extractions"][kind]["pending_review_count"] for kind in _EXTRACTION_KINDS)
            doc_result["status"] = (
                "automated_extraction_complete_review_pending" if pending_doc_candidates
                else "automated_extraction_complete_no_candidates" if total_doc_candidates == 0
                else "automated_extraction_complete_reviewed"
            )
            doc_result["human_visual_verification_completed"] = pending_doc_candidates == 0 and total_doc_candidates > 0
            doc_result["registered_page_metadata_count"] = len(page_metadata)
            doc_result["uncaptioned_page_deep_scan"] = (
                "included_in_comprehensive_collection_audit"
                if profile == "comprehensive" else
                "deferred_in_quick_collection_audit; request a comprehensive audit or targeted page table extraction"
            )
            doc_result["page_metadata_mismatch"] = len(metadata.get("pages", [])) != page_count
            report["documents"].append(doc_result)
            report["completed_documents"] = doc_index + 1
            report["percent"] = round((doc_index + 1) / max(1, len(expected_filenames)) * 100, 1)
            with _AUDIT_LOCK: _AUDIT_JOBS[audit_id] = dict(report)
        report["status"] = "completed"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["elapsed_seconds"] = round((datetime.now(timezone.utc) - started).total_seconds(), 2)
        report["registered_document_count"] = sum(1 for row in report["documents"] if row.get("document_id"))
        report["missing_registration_count"] = sum(1 for row in report["documents"] if row.get("status") == "missing_registration")
        report["ambiguous_registration_count"] = sum(1 for row in report["documents"] if row.get("status") == "ambiguous_registration")
        report["total_pages"] = sum(int(row.get("page_count", 0)) for row in report["documents"])
        report["total_candidates"] = {
            kind: sum(int(row.get("extractions", {}).get(kind, {}).get("candidate_count", 0)) for row in report["documents"])
            for kind in _EXTRACTION_KINDS
        }
        report["pending_visual_review"] = sum(
            int(row.get("extractions", {}).get(kind, {}).get("pending_review_count", 0))
            for row in report["documents"] for kind in _EXTRACTION_KINDS
        )
        report["formula_cells_total"] = sum(int(row.get("extractions", {}).get("tables", {}).get("formula_cell_count", 0)) for row in report["documents"])
        report["formula_cells_verified"] = sum(int(row.get("extractions", {}).get("tables", {}).get("formula_cells_verified", 0)) for row in report["documents"])
        report["formula_cells_pending"] = report["formula_cells_total"] - report["formula_cells_verified"]
        report["review_queue_counts"] = {
            kind: sum(int(row.get("review_queue_counts", {}).get(kind, 0)) for row in report["documents"])
            for kind in _EXTRACTION_KINDS
        }
        report["human_visual_verification_completed"] = False
        report["audit_scope_note"] = (
            "Comprehensive mode includes uncaptioned table deep-scan and full figure geometry/raster localization. "
            "Quick mode defers those expensive passes. Neither mode certifies every table, equation, or figure visually; "
            "only explicit persisted reviewer actions count as visually verified."
        )
        audit_dir = RESULT_DIR / "collection-audits"
        audit_dir.mkdir(parents=True, exist_ok=True)
        _write_json(audit_dir / f"{audit_id}.json", report)
        with _AUDIT_LOCK: _AUDIT_JOBS[audit_id] = dict(report)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["error_type"] = type(exc).__name__
        report["failed_document"] = report.get("current_document")
        report["failed_stage"] = report.get("current_stage")
        report["traceback"] = traceback.format_exc()
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        audit_dir = RESULT_DIR / "collection-audits"
        audit_dir.mkdir(parents=True, exist_ok=True)
        _write_json(audit_dir / f"{audit_id}.json", report)
        with _AUDIT_LOCK: _AUDIT_JOBS[audit_id] = dict(report)


def _run_extraction_job(job_id: str, document_id: str, pdf: Path, metadata: dict):
    started = datetime.now(timezone.utc)
    page_count = int(metadata.get("page_count") or 0)
    output_dir = _assets_dir(document_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    try:
        for kind_index, kind in enumerate(_EXTRACTION_KINDS):
            _update_job(job_id, status="running", stage=kind, stage_index=kind_index + 1,
                        message=f"Extracting {kind} candidates", completed_pages=0,
                        total_pages=page_count, percent=round(kind_index / len(_EXTRACTION_KINDS) * 100, 1))

            def progress(state, *, _kind=kind, _index=kind_index):
                completed = int(state.get("completed", 0))
                total = max(1, int(state.get("total", page_count or 1)))
                percent = ((_index + completed / total) / len(_EXTRACTION_KINDS)) * 100
                _update_job(job_id, stage=_kind, completed_pages=completed, total_pages=total,
                            current_pdf_page=int(state.get("page_index", 0)) + 1,
                            candidate_count=int(state.get("items", 0)), percent=round(percent, 1))

            if kind == "tables":
                items = extract_tables(pdf, document_id, progress_callback=progress)
            elif kind == "equations":
                items = extract_equations(pdf, document_id, progress_callback=progress)
            else:
                items = extract_figures(pdf, document_id, progress_callback=progress)

            # Candidates are never silently marked visually correct. The review
            # UI must show the corresponding PDF page before user verification.
            for item in items:
                if item.get("status") == "visually_verified" or item.get("verification_status") == "visually_verified":
                    item["visual_verification"] = {
                        "status": "verified_from_source_audit", "verified_at": None,
                        "notes": item.get("verification_reference") or "Prior page-image audit retained from the supplied source review.",
                        "page_image_reviewed": True,
                    }
                else:
                    item.setdefault("visual_verification", {"status": "pending", "verified_at": None, "notes": ""})
            source_filename = Path(metadata.get("original_filename") or pdf.name).name
            items = _upsert_asset_items(document_id, kind, items, source_filename, page_count, replace_all=True)
            counts[kind] = len(items)
            _update_job(job_id, completed_kinds=kind_index + 1,
                        candidate_counts=counts.copy(), percent=round((kind_index + 1) / len(_EXTRACTION_KINDS) * 100, 1))

        scanned = [page["pdf_page_number"] for page in metadata.get("pages", []) if page.get("likely_scanned")]
        manifest = {
            "document_id": document_id,
            "source_filename": metadata.get("original_filename") or pdf.name,
            "sha256": metadata.get("sha256"), "page_count": page_count,
            "status": "extraction_candidates_ready",
            "candidate_counts": counts,
            "visually_verified_counts": {kind: sum(
                1 for item in json.loads((output_dir / f"{kind}.json").read_text(encoding="utf-8")).get("items", [])
                if item.get("visual_verification", {}).get("status") in ("verified_by_user", "verified_from_source_audit")
            ) for kind in _EXTRACTION_KINDS},
            "pending_visual_verification": True,
            "likely_scanned_pages": scanned,
            "ocr_enabled": OCR_ENABLED,
            "elapsed_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
            "warnings": [
                "Extraction results are candidates, not ground truth.",
                "Tables, equations and figures remain unverified until each page is opened and reviewed.",
                *([f"Image-only pages need OCR or manual review: {scanned[:40]}"] if scanned else []),
            ],
        }
        _write_json(output_dir / "manifest.json", manifest)
        _refresh_document_manifest(document_id, Path(metadata.get("original_filename") or pdf.name).name, page_count)
        _update_job(job_id, status="completed", stage="completed", percent=100,
                    completed_pages=page_count, total_pages=page_count,
                    candidate_counts=counts, manifest=manifest,
                    message="Candidate extraction completed. Open page previews to verify every item.",
                    finished_at=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        _update_job(job_id, status="failed", stage="failed", error=str(exc),
                    message="PDF extraction failed; partial files remain clearly marked and can be rerun.",
                    finished_at=datetime.now(timezone.utc).isoformat())

@app.get("/health")
def health():
    return {"ok": True, "service": "4sightai-scientific-pdf", "version": "2.3.9"}

@app.post("/documents/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a PDF file.")
    target_tmp = UPLOAD_DIR / f"upload-{uuid.uuid4()}.tmp"
    size = 0
    try:
        with target_tmp.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk: break
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"PDF exceeds {MAX_UPLOAD_MB} MB limit.")
                out.write(chunk)
        try:
            with fitz.open(target_tmp) as doc:
                if doc.is_encrypted and not doc.authenticate(""):
                    raise HTTPException(400, "Encrypted PDF is not supported without a password.")
                if len(doc) == 0:
                    raise HTTPException(400, "PDF contains no pages.")
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, f"Invalid PDF: {e}")
        digest = sha256_file(target_tmp)
        document_id = digest
        target = UPLOAD_DIR / f"{document_id}.pdf"
        if target.exists():
            target_tmp.unlink(missing_ok=True)
        else:
            target_tmp.replace(target)
        meta_path = RESULT_DIR / f"{document_id}.json"
        if meta_path.exists():
            return _read_meta(meta_path)
        result = inspect_pdf(target, document_id, digest)
        result["original_filename"] = Path(file.filename).name
        result["bytes"] = size
        _write_json(meta_path, result)
        return result
    finally:
        target_tmp.unlink(missing_ok=True)

@app.get("/documents/by-filename/{filename}")
def document_by_filename(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(400, "Provide a PDF filename only.")
    requested_identity = re.sub(r"\s*\(\d+\)(?=\.pdf$)", "", safe_name, flags=re.I).lower()
    matches = []
    for meta_path in RESULT_DIR.glob("[a-f0-9]*.json"):
        if meta_path.parent.name == "asset-extractions":
            continue
        try:
            meta = _read_meta(meta_path)
            stored = Path(meta.get("original_filename") or meta.get("filename") or "").name
            stored_identity = re.sub(r"\s*\(\d+\)(?=\.pdf$)", "", stored, flags=re.I).lower()
            if stored.lower() == safe_name.lower() or stored_identity == requested_identity:
                matches.append(meta)
        except Exception:
            continue
    if not matches:
        raise HTTPException(404, "This PDF filename has not been registered in the local extraction service.")
    if len(matches) > 1:
        raise HTTPException(409, "More than one uploaded PDF has this filename; use the SHA-256 document ID instead.")
    return matches[0]


@app.post("/documents/{document_id}/extract", status_code=202)
def start_extraction(document_id: str):
    pdf, meta_path = _paths(document_id)
    metadata = _read_meta(meta_path)
    with _JOBS_LOCK:
        active = next((job for job in _JOBS.values()
                       if job.get("document_id") == document_id and job.get("status") in ("queued", "running")), None)
        if active:
            return active
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        job = {"job_id": job_id, "document_id": document_id, "status": "queued",
               "stage": "queued", "stage_index": 0, "completed_kinds": 0,
               "completed_pages": 0, "total_pages": int(metadata.get("page_count") or 0),
               "percent": 0, "candidate_counts": {}, "message": "Queued for extraction",
               "created_at": now, "updated_at": now}
        _JOBS[job_id] = job
    _EXTRACTION_POOL.submit(_run_extraction_job, job_id, document_id, pdf, metadata)
    return job


@app.get("/extraction-jobs/{job_id}")
def extraction_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Extraction job not found in this service process.")
        return dict(job)


@app.get("/documents/{document_id}/assets")
def document_assets(document_id: str, kind: str = Query(default="manifest")):
    _paths(document_id)
    if kind not in (*_EXTRACTION_KINDS, "manifest"):
        raise HTTPException(400, "kind must be tables, equations, figures or manifest.")
    asset_path = _assets_dir(document_id) / f"{kind}.json"
    if not asset_path.exists():
        raise HTTPException(404, "Assets have not been extracted yet. Start POST /documents/{id}/extract.")
    return json.loads(asset_path.read_text(encoding="utf-8"))


@app.post("/documents/{document_id}/assets/{kind}/{asset_id}/verify")
def verify_asset(document_id: str, kind: str, asset_id: str, payload: dict = Body(default_factory=dict)):
    _paths(document_id)
    if kind not in _EXTRACTION_KINDS:
        raise HTTPException(400, "Unknown asset kind.")
    if payload.get("verified") is not True:
        raise HTTPException(400, "Set verified=true only after reviewing the rendered source page.")
    asset_path = _assets_dir(document_id) / f"{kind}.json"
    if not asset_path.exists():
        raise HTTPException(404, "Asset extraction results not found.")
    document_data = json.loads(asset_path.read_text(encoding="utf-8"))
    id_field = {"tables": "table_id", "equations": "equation_id", "figures": "figure_id"}[kind]
    item = next((row for row in document_data.get("items", []) if row.get(id_field) == asset_id), None)
    if item is None:
        raise HTTPException(404, "Asset candidate not found.")
    now = datetime.now(timezone.utc).isoformat()
    item["visual_verification"] = {
        "status": "verified_by_user", "verified_at": now,
        "notes": str(payload.get("notes") or "")[:1000], "page_image_reviewed": True,
    }
    if kind == "tables":
        item["table_structure_verification_status"] = "verified_by_user"
        formula_cells = [cell for cell in (item.get("cells") or []) if cell.get("math_expression_latex")]
        verified_formula_cells = sum(1 for cell in formula_cells
                                     if cell.get("verification_status") in _VERIFIED_REVIEW_STATES
                                     or cell.get("math_transcription_status") in _VERIFIED_REVIEW_STATES)
        item["formula_cells_total"] = len(formula_cells)
        item["formula_cells_verified"] = verified_formula_cells
        item["formula_cells_pending"] = len(formula_cells) - verified_formula_cells
        item["status"] = "visually_verified" if verified_formula_cells == len(formula_cells) else "partially_verified"
    else:
        item["status"] = "visually_verified"
    _write_json(asset_path, document_data)
    meta = _read_meta(_paths(document_id)[1])
    manifest = _refresh_document_manifest(document_id, document_data.get("source_filename") or meta.get("original_filename") or "unknown.pdf",
                                          int(meta.get("page_count") or document_data.get("page_count") or 0))
    return {"ok": True, "asset_id": asset_id, "visual_verification": item["visual_verification"],
            "status": item["status"], "manifest": manifest}


@app.post("/documents/{document_id}/tables/{table_id}/verify")
def verify_table_review(document_id: str, table_id: str, payload: dict = Body(default_factory=dict)):
    """Persist table-structure and per-cell formula review after explicit page-image inspection."""
    _, meta_path = _paths(document_id)
    if payload.get("verified") is not True or payload.get("page_image_reviewed") is not True:
        raise HTTPException(400, "Set verified=true and page_image_reviewed=true only after inspecting the original page and requested cell crops.")
    asset_path = _assets_path(document_id, "tables")
    if not asset_path.exists():
        raise HTTPException(404, "No persisted table candidates. Request /documents/{id}/tables first.")
    data = json.loads(asset_path.read_text(encoding="utf-8"))
    table = next((row for row in data.get("items", []) if row.get("table_id") == table_id), None)
    if table is None:
        raise HTTPException(404, "Table candidate not found in the persisted extraction audit.")
    now = datetime.now(timezone.utc).isoformat()
    cell_reviews = payload.get("cells") or []
    if not isinstance(cell_reviews, list):
        raise HTTPException(400, "cells must be an array of reviewed cell records.")
    for review in cell_reviews:
        if not isinstance(review, dict) or review.get("verified") is not True:
            raise HTTPException(400, "Every submitted cell review must include verified=true.")
        ri, ci = review.get("row_index"), review.get("column_index")
        if not isinstance(ri, int) or not isinstance(ci, int):
            raise HTTPException(400, "Each cell review requires integer row_index and column_index.")
        cell = next((row for row in table.get("cells", []) if row.get("row_index") == ri and row.get("column_index") == ci), None)
        if cell is None:
            raise HTTPException(404, f"Cell ({ri}, {ci}) does not exist in this table.")
        expression = review.get("math_expression_latex")
        if expression is not None:
            expression = str(expression).strip()
            if not expression:
                raise HTTPException(400, "math_expression_latex cannot be empty when supplied.")
            previous = cell.get("math_expression_latex")
            if previous and previous != expression:
                cell.setdefault("previous_math_expressions_latex", []).append(previous)
            cell["math_expression_latex"] = expression
            cell["text"] = expression
            cell["math_transcription_status"] = "verified_by_user"
            cell["math_verified"] = True
        cell["verification_status"] = "verified_by_user"
        cell["math_verification"] = {
            "status": "verified_by_user", "verified_at": now,
            "page_image_reviewed": True,
            "reference": str(review.get("reference") or payload.get("reference") or "Reviewer inspected the original PDF page and cell crop")[:1000],
            "notes": str(review.get("notes") or "")[:1000],
        }
        cell["review_notes"] = str(review.get("notes") or "")[:1000]
    if payload.get("verify_table_structure", True) is True:
        table["visual_verification"] = {
            "status": "verified_by_user", "verified_at": now,
            "page_image_reviewed": True,
            "notes": str(payload.get("notes") or "Table structure, caption, rows, columns and cell boundaries checked against the source page.")[:1000],
            "verification_reference": str(payload.get("reference") or "Reviewer inspected original PDF page")[:1000],
        }
        table["table_structure_verification_status"] = "verified_by_user"
    for transcription in table.get("formula_transcriptions") or []:
        matching = next((cell for cell in table.get("cells", [])
                         if cell.get("row_index") == transcription.get("row_index")
                         and cell.get("column_index") == transcription.get("column_index")), None)
        if matching and matching.get("math_verification", {}).get("status") in _VERIFIED_REVIEW_STATES:
            transcription["math_expression_latex"] = matching.get("math_expression_latex")
            transcription["status"] = "verified_by_user"
            transcription["verification_status"] = "verified_by_user"
            transcription["verified_at"] = matching["math_verification"].get("verified_at")
            transcription["verification_reference"] = matching["math_verification"].get("reference")
    formula_cells = [cell for cell in (table.get("cells") or []) if cell.get("math_expression_latex")]
    formula_cells_verified = sum(1 for cell in formula_cells if cell.get("verification_status") in _VERIFIED_REVIEW_STATES
                                 or cell.get("math_transcription_status") in _VERIFIED_REVIEW_STATES)
    table["formula_cells_total"] = len(formula_cells)
    table["formula_cells_verified"] = formula_cells_verified
    table["formula_cells_pending"] = len(formula_cells) - formula_cells_verified
    if table.get("table_structure_verification_status") in _VERIFIED_REVIEW_STATES and formula_cells_verified == len(formula_cells):
        table["status"] = "visually_verified"
    else:
        table["status"] = "partially_verified"
    _write_json(asset_path, data)
    metadata = _read_meta(meta_path)
    manifest = _refresh_document_manifest(document_id, data.get("source_filename") or metadata.get("original_filename") or "unknown.pdf",
                                          int(metadata.get("page_count") or data.get("page_count") or 0))
    return {"ok": True, "table_id": table_id, "status": table["status"],
            "formula_cells_total": len(formula_cells), "formula_cells_verified": formula_cells_verified,
            "formula_cells_pending": len(formula_cells) - formula_cells_verified,
            "visual_verification": table.get("visual_verification"), "manifest": manifest}


@app.post("/collection-audits/run", status_code=202)
def start_collection_audit(payload: dict = Body(default_factory=dict)):
    expected = payload.get("expected_filenames") or list(_DEFAULT_COLLECTION_FILES)
    if not isinstance(expected, list) or not expected or len(expected) > 30:
        raise HTTPException(400, "expected_filenames must be a non-empty array of at most 30 PDF filenames.")
    clean_names = []
    for value in expected:
        name = Path(str(value)).name
        if name != str(value) or not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"Invalid PDF filename in audit request: {value}")
        if _canonical_filename(name) not in {_canonical_filename(x) for x in clean_names}:
            clean_names.append(name)
    profile = str(payload.get("profile") or "comprehensive").strip().lower()
    if profile not in {"quick", "comprehensive"}:
        raise HTTPException(400, "profile must be 'quick' or 'comprehensive'.")
    audit_id = str(uuid.uuid4())
    job = {"audit_id": audit_id, "status": "queued", "percent": 0.0, "profile": profile,
           "completed_documents": 0, "total_documents": len(clean_names),
           "expected_filenames": clean_names, "created_at": datetime.now(timezone.utc).isoformat()}
    with _AUDIT_LOCK:
        _AUDIT_JOBS[audit_id] = job
    _EXTRACTION_POOL.submit(_run_collection_audit, audit_id, clean_names, profile)
    return job


@app.get("/collection-audits/latest")
def latest_collection_audit():
    audit_dir = RESULT_DIR / "collection-audits"
    files = sorted(audit_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True) if audit_dir.exists() else []
    if not files:
        raise HTTPException(404, "No collection audit has been run yet.")
    return json.loads(files[0].read_text(encoding="utf-8"))


@app.get("/collection-audits/{audit_id}")
def collection_audit_status(audit_id: str):
    with _AUDIT_LOCK:
        job = _AUDIT_JOBS.get(audit_id)
    if job:
        return dict(job)
    report_path = RESULT_DIR / "collection-audits" / f"{audit_id}.json"
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    raise HTTPException(404, "Collection audit ID was not found.")


@app.get("/documents/{document_id}")
def document(document_id: str):
    _, meta = _paths(document_id)
    return _read_meta(meta)

@app.get("/documents/{document_id}/pages")
def pages(document_id: str, scanned_only: bool = False):
    _, meta = _paths(document_id)
    data = _read_meta(meta)
    rows = data["pages"]
    if scanned_only:
        rows = [p for p in rows if p["likely_scanned"]]
    return {"document_id": document_id, "pages": rows}

@app.get("/documents/{document_id}/tables")
def tables(document_id: str, page_index: int | None = Query(default=None, ge=0),
           page_start: int | None = Query(default=None, ge=1), page_end: int | None = Query(default=None, ge=1)):
    pdf, meta_path = _paths(document_id)
    try:
        metadata = _read_meta(meta_path)
        source_filename = Path(metadata.get("original_filename") or pdf.name).name
        tables_found = extract_tables(pdf, document_id, page_index, page_start, page_end)
        with fitz.open(pdf) as preview_doc:
            page_rects = {
                index: preview_doc[index].rect
                for index in sorted({int(row.get("page_index", 0)) for row in tables_found})
                if 0 <= index < len(preview_doc)
            }
        for table in tables_found:
            table["table_id"] = _stable_asset_id(document_id, "tables", table)
            table["filename"] = source_filename
            table["source_filename"] = source_filename
            table["page_image_path"] = (
                f"/documents/{document_id}/pages/{int(table.get('page_index', 0))}/image"
            )
            cell_paths = {}
            cells = table.get("cells", [])
            table_region = table.get("table_region") or {}
            column_bounds = table_region.get("column_boundaries") or []
            header_count = len(table.get("headers") or [])
            for cell in cells:
                measured_bbox = cell.get("bbox")
                if not measured_bbox or len(measured_bbox) != 4:
                    continue
                row_index = cell.get("row_index")
                column_index = cell.get("column_index")
                preview_bbox = list(measured_bbox)
                # Text glyph bounds can be narrower than the actual cell (especially
                # for formulae with weakly encoded trailing glyphs). When the table
                # detector provides column boundaries, preview the whole column
                # segment for that row instead of clipping at the last text glyph.
                if (
                    isinstance(column_index, int)
                    and 0 <= column_index < len(column_bounds) - 1
                    and isinstance(row_index, int)
                ):
                    row_boxes = [
                        other.get("bbox") for other in cells
                        if other.get("row_index") == row_index
                        and isinstance(other.get("bbox"), list)
                        and len(other.get("bbox")) == 4
                    ]
                    if row_boxes:
                        # Extend the source text box to the complete table column,
                        # while retaining content beyond imperfect inferred column
                        # boundaries. Add a small left/right margin and extra right
                        # margin for the final column, whose closing delimiters can
                        # extend beyond the last repeated text anchor.
                        row_top = min(float(box[1]) for box in row_boxes)
                        row_bottom = max(float(box[3]) for box in row_boxes)
                        is_final_column = column_index == len(column_bounds) - 2
                        left_bound = min(float(column_bounds[column_index]), float(measured_bbox[0]))
                        right_bound = max(float(column_bounds[column_index + 1]), float(measured_bbox[2]))
                        left_extra = 2.0
                        right_extra = 12.0 if is_final_column else 2.0
                        page_rect = page_rects.get(int(table.get("page_index", 0)))
                        page_width = float(page_rect.width) if page_rect else float("inf")
                        page_height = float(page_rect.height) if page_rect else float("inf")
                        preview_bbox = [
                            max(0.0, left_bound - left_extra),
                            max(0.0, row_top - 6.0),
                            min(page_width, right_bound + right_extra),
                            min(page_height, row_bottom + 6.0),
                        ]
                bbox_text = ",".join(f"{float(value):.2f}" for value in preview_bbox)
                is_final_column = isinstance(column_index, int) and column_index == len(column_bounds) - 2
                preview_padding = {"left": 2.0, "right": (12.0 if is_final_column else 2.0), "top": 6.0, "bottom": 6.0}
                cell["cell_preview_bbox"] = [round(float(value), 2) for value in preview_bbox]
                cell["cell_preview_padding_points"] = preview_padding
                cell["cell_image_padding_points"] = 0.0
                cell["cell_image_scale"] = 8.0
                cell["cell_image_path"] = (
                    f"/documents/{document_id}/pages/{int(table.get('page_index', 0))}/crop"
                    f"?bbox={bbox_text}&scale=8&padding=0"
                )
                cell_paths[(row_index, column_index)] = cell["cell_image_path"]
            # Keep the top-level transcription references synchronized with the
            # expanded full-cell preview URLs returned by this API response.
            for transcription in table.get("formula_transcriptions", []):
                key = (transcription.get("row_index"), transcription.get("column_index"))
                if key in cell_paths:
                    transcription["cell_image_path"] = cell_paths[key]
            table["cell_crop_padding_points"] = {
                "left_all_columns": 2.0,
                "right_nonfinal_column": 2.0, "right_final_column": 12.0,
                "top": 6.0, "bottom": 6.0,
            }
            table["cell_crop_scale"] = 8.0
            table["cell_crop_geometry"] = "full_table_column_by_row_bounds_plus_asymmetric_padding"
            table.setdefault("visual_verification", {
                "status": "pending",
                "page_image_reviewed": False,
                "notes": "Open the page and cell crop images; confirm every formula and symbol before marking verified.",
            })
        page_count = int(metadata.get("page_count") or 0)
        tables_found = _upsert_asset_items(document_id, "tables", tables_found, source_filename, page_count)
        return {"document_id": document_id, "source_filename": source_filename, "tables": tables_found}
    except Exception as e:
        raise HTTPException(500, f"Table extraction failed: {e}")

@app.get("/documents/{document_id}/equations")
def equations(document_id: str, page_index: int | None = Query(default=None, ge=0),
              page_start: int | None = Query(default=None, ge=1), page_end: int | None = Query(default=None, ge=1)):
    pdf, meta_path = _paths(document_id)
    metadata = _read_meta(meta_path)
    source_filename = Path(metadata.get("original_filename") or pdf.name).name
    items = extract_equations(pdf, document_id, page_index, page_start, page_end)
    for item in items:
        item["equation_id"] = _stable_asset_id(document_id, "equations", item)
        item["filename"] = source_filename
        item["page_image_path"] = f"/documents/{document_id}/pages/{int(item.get('page_index', 0))}/image"
        item.setdefault("visual_verification", {"status": "pending", "page_image_reviewed": False})
    items = _upsert_asset_items(document_id, "equations", items, source_filename, int(metadata.get("page_count") or 0))
    return {"document_id": document_id, "source_filename": source_filename, "equations": items}

@app.get("/documents/{document_id}/figures")
def figures(document_id: str, page_index: int | None = Query(default=None, ge=0),
            page_start: int | None = Query(default=None, ge=1), page_end: int | None = Query(default=None, ge=1),
            include_vector_geometry: bool = Query(default=False)):
    pdf, meta_path = _paths(document_id)
    metadata = _read_meta(meta_path)
    source_filename = Path(metadata.get("original_filename") or pdf.name).name
    items = extract_figures(pdf, document_id, page_index, page_start, page_end,
                            include_vector_geometry=include_vector_geometry)
    for item in items:
        item["figure_id"] = _stable_asset_id(document_id, "figures", item)
        item["filename"] = source_filename
        item.setdefault("visual_verification", {"status": "pending", "page_image_reviewed": False})
    items = _upsert_asset_items(document_id, "figures", items, source_filename, int(metadata.get("page_count") or 0))
    return {"document_id": document_id, "source_filename": source_filename, "figures": items}


@app.get("/documents/{document_id}/pages/{page_index}/crop")
def page_crop(
    document_id: str,
    page_index: int,
    bbox: str = Query(..., description="Original measured PDF coordinate rectangle x0,y0,x1,y1"),
    scale: float = Query(default=8.0, ge=1.0, le=12.0),
    padding: float = Query(default=6.0, ge=0.0, le=36.0, description="Preview-only padding in PDF points; does not alter measured cell bounds"),
):
    """Render a padded source-cell/figure/equation crop for visual audit.

    The supplied bbox remains the measured geometry. Padding is applied only
    to the preview clip and clamped to the page, avoiding clipped glyphs at
    cell boundaries without corrupting source coordinates.
    """
    pdf, _ = _paths(document_id)
    try:
        values = [float(value.strip()) for value in bbox.split(",")]
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            raise ValueError("bbox must contain four finite PDF coordinates")
        with fitz.open(pdf) as doc:
            if page_index < 0 or page_index >= len(doc):
                raise HTTPException(404, "page_index outside document")
            page = doc[page_index]
            rect = fitz.Rect(values)
            if rect.is_empty or rect.width < 2 or rect.height < 2 or not page.rect.contains(rect):
                raise HTTPException(400, "bbox must be a non-empty rectangle inside the PDF page")
            padded = fitz.Rect(
                rect.x0 - padding, rect.y0 - padding,
                rect.x1 + padding, rect.y1 + padding,
            ) & page.rect
            if padded.is_empty:
                raise HTTPException(400, "padded crop does not intersect the PDF page")
            cache_key = (
                ",".join(f"{value:.2f}" for value in values)
                + f"|scale={scale:.2f}|padding={padding:.2f}"
            )
            token = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
            target = IMAGE_DIR / f"{document_id}-page-{page_index}-crop-{token}.png"
            if not target.exists():
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=padded, alpha=False)
                pix.save(target)
        return FileResponse(
            target, media_type="image/png", filename=target.name,
            headers={
                "X-Crop-Padding-Points": f"{padding:.2f}",
                "X-Crop-Scale": f"{scale:.2f}",
            },
        )
    except HTTPException:
        raise
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f"Invalid crop request: {exc}")

@app.get("/documents/{document_id}/pages/{page_index}/image")
def page_image(document_id: str, page_index: int):
    pdf, _ = _paths(document_id)
    try:
        image_path = render_page(pdf, document_id, page_index)
    except IndexError as e:
        raise HTTPException(404, str(e))
    return FileResponse(image_path, media_type="image/png", filename=image_path.name)

@app.get("/documents/{document_id}/pages/{page_index}/ocr")
def page_ocr(document_id: str, page_index: int):
    pdf, _ = _paths(document_id)
    with fitz.open(pdf) as doc:
        if page_index < 0 or page_index >= len(doc):
            raise HTTPException(404, "page_index outside document")
    return {"document_id": document_id, "page_index": page_index, **ocr_page(pdf, page_index)}

def _publish_quality_report_to_assets(report: dict, record: dict) -> dict:
    """Publish v2.4.2 candidates into the asset store consumed by existing APIs.

    The upsert path preserves earlier candidates and human page-image reviews.
    New machine results are never marked verified by this publication step.
    """
    document_id = str(record.get("document_id") or report.get("document_id") or "")
    source_filename = Path(str(record.get("source_filename") or report.get("registered_source_filename") or "unknown.pdf")).name
    page_count = int(record.get("page_count") or report.get("source_page_count") or report.get("page_count") or 0)
    converted = convert_quality_report(report, source_filename, document_id, page_count)
    result = {"candidate_counts": {}, "stored_counts": {}, "preserved_review_state": True}
    for kind in _EXTRACTION_KINDS:
        candidates = converted["items"].get(kind, [])
        stored = _upsert_asset_items(
            document_id, kind, candidates, source_filename, page_count, replace_all=False
        )
        result["candidate_counts"][kind] = len(candidates)
        result["stored_counts"][kind] = len(stored)
    result["manifest"] = _refresh_document_manifest(document_id, source_filename, page_count)
    return result


# FOUR_SIGHT_QUALITY_V242_BEGIN
from .quality_api import install_quality_routes as _install_quality_routes_v242
_install_quality_routes_v242(
    app, UPLOAD_DIR, RESULT_DIR, legacy_ocr_enabled=OCR_ENABLED,
    asset_publisher=_publish_quality_report_to_assets
)
# FOUR_SIGHT_QUALITY_V242_END
