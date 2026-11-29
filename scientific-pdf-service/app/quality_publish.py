from __future__ import annotations

"""Map v2.4.2 quality-engine candidates into the legacy asset-store contract.

The conversion is additive: machine candidates remain unverified, PDF page
numbers remain one-based, and source geometry/provenance is retained. Existing
human review state is preserved by the caller's _upsert_asset_items routine.
"""

from copy import deepcopy
from typing import Any

KINDS = ("tables", "equations", "figures")


def _as_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        box = [round(float(x), 2) for x in value]
    except (TypeError, ValueError):
        return None
    if not all(map(lambda x: x == x and abs(x) != float("inf"), box)):
        return None
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    return box


def _review_state(item: dict) -> tuple[dict, str]:
    verified = item.get("human_verified") is True and item.get("evidence_eligible") is True
    outcome = str(item.get("review_outcome") or "").lower()
    if verified:
        status = "verified_from_source_audit"
        return ({
            "status": status,
            "verified_at": (item.get("persisted_quality_review") or {}).get("reviewed_at"),
            "page_image_reviewed": True,
            "notes": "A human review was persisted against this exact source PDF candidate.",
            "reference": "4SightAI quality-audit review history",
        }, status)
    if outcome == "rejected":
        return ({
            "status": "rejected_by_user",
            "verified_at": (item.get("persisted_quality_review") or {}).get("reviewed_at"),
            "page_image_reviewed": True,
            "notes": "A human reviewer rejected this candidate against the source page.",
        }, "rejected_by_user")
    return ({
        "status": "pending",
        "verified_at": None,
        "page_image_reviewed": False,
        "notes": "Machine candidate from the collection-wide quality engine; inspect the original PDF page/crop before using it as scientific evidence.",
    }, "machine_candidate_unverified")


def _page_paths(document_id: str, page_index: int, bbox: list[float] | None) -> tuple[str, str | None]:
    page_path = f"/documents/{document_id}/pages/{page_index}/image"
    if not bbox:
        return page_path, None
    bbox_text = ",".join(f"{value:.2f}" for value in bbox)
    crop_path = f"/documents/{document_id}/pages/{page_index}/crop?bbox={bbox_text}&scale=8&padding=6"
    return page_path, crop_path


def _convert_equation(raw: dict, document_id: str, filename: str) -> dict | None:
    try:
        page_number = int(raw.get("pdf_page_number"))
    except (TypeError, ValueError):
        return None
    if page_number < 1:
        return None
    page_index = page_number - 1
    bbox = _as_bbox(raw.get("bbox"))
    review, verification_status = _review_state(raw)
    reviewed_text = str(raw.get("reviewed_text") or "").strip()
    original_text = str(raw.get("raw_text") or raw.get("text_preview") or "")
    display_text = reviewed_text if verification_status == "verified_from_source_audit" and reviewed_text else original_text
    page_path, crop_path = _page_paths(document_id, page_index, bbox)
    out = deepcopy(raw)
    out.update({
        "document_id": document_id,
        "filename": filename,
        "source_filename": filename,
        "page_index": page_index,
        "pdf_page_number": page_number,
        "printed_page_number": raw.get("printed_page_number"),
        "raw_text": display_text,
        "source_raw_text": original_text if display_text != original_text else raw.get("source_raw_text"),
        "equation_number": raw.get("equation_number"),
        "bbox": bbox,
        "extraction_method": raw.get("extraction_method") or "quality-engine-v242",
        "confidence": raw.get("confidence"),
        "status": "visually_verified" if verification_status == "verified_from_source_audit" else verification_status,
        "visual_verification": review,
        "verification_status": verification_status,
        "human_verified": verification_status == "verified_from_source_audit",
        "evidence_eligible": verification_status == "verified_from_source_audit",
        "page_image_path": page_path,
        "crop_image_path": crop_path,
        "quality_engine_version": "2.4.2",
    })
    ocr_text = raw.get("ocr_text")
    if ocr_text:
        out["ocr_text"] = ocr_text
    if raw.get("ocr_mean_confidence") is not None:
        out["ocr_confidence"] = raw.get("ocr_mean_confidence")
    return out


def _convert_table(raw: dict, document_id: str, filename: str) -> dict | None:
    try:
        page_number = int(raw.get("pdf_page_number"))
    except (TypeError, ValueError):
        return None
    if page_number < 1:
        return None
    page_index = page_number - 1
    bbox = _as_bbox(raw.get("bbox"))
    caption_bbox = _as_bbox(raw.get("caption_bbox"))
    review, verification_status = _review_state(raw)
    rows = deepcopy(raw.get("rows") or [])
    cells = []
    for raw_cell in raw.get("cells") or []:
        if not isinstance(raw_cell, dict):
            continue
        try:
            row_index = int(raw_cell.get("row_index"))
            column_index = int(raw_cell.get("column_index"))
        except (TypeError, ValueError):
            continue
        source_text = str(raw_cell.get("text") or "")
        reviewed_text = str(raw_cell.get("reviewed_text") or "")
        text = reviewed_text if reviewed_text and raw_cell.get("human_verified") is True else source_text
        cell_bbox = _as_bbox(raw_cell.get("bbox"))
        cell_image_path = None
        if cell_bbox:
            _, cell_image_path = _page_paths(document_id, page_index, cell_bbox)
        cell = {
            **deepcopy(raw_cell),
            "row_index": row_index,
            "column_index": column_index,
            "text": text,
            "source_text": source_text,
            "bbox": cell_bbox,
            "text_source": "quality-engine-v242",
            "verification_status": raw_cell.get("verification_status") or "unverified",
            "cell_image_path": cell_image_path,
        }
        cells.append(cell)
        if reviewed_text and raw_cell.get("human_verified") is True:
            if row_index >= 0 and row_index < len(rows) and isinstance(rows[row_index], list) and 0 <= column_index < len(rows[row_index]):
                rows[row_index][column_index] = reviewed_text
    page_path, crop_path = _page_paths(document_id, page_index, bbox)
    raw_text = "\n".join(" | ".join(str(c or "") for c in row) for row in rows if isinstance(row, list))
    out = deepcopy(raw)
    out.update({
        "document_id": document_id,
        "filename": filename,
        "source_filename": filename,
        "page_index": page_index,
        "pdf_page_number": page_number,
        "printed_page_number": raw.get("printed_page_number"),
        "table_number": raw.get("table_number"),
        "caption": str(raw.get("caption") or ""),
        "caption_bbox": caption_bbox,
        "bbox": bbox,
        "headers": [],
        "rows": rows,
        "cells": cells,
        "footnotes": [],
        "raw_text": raw_text,
        "row_count": int(raw.get("row_count") or len(rows)),
        "column_count": int(raw.get("column_count") or max((len(r) for r in rows if isinstance(r, list)), default=0)),
        "cell_count": int(raw.get("cell_count") or len(cells)),
        "extraction_method": raw.get("extraction_method") or "quality-engine-v242",
        "confidence": raw.get("confidence"),
        "status": "visually_verified" if verification_status == "verified_from_source_audit" else verification_status,
        "visual_verification": review,
        "verification_status": verification_status,
        "table_structure_verification_status": verification_status,
        "human_verified": verification_status == "verified_from_source_audit",
        "evidence_eligible": verification_status == "verified_from_source_audit",
        "page_image_path": page_path,
        "crop_image_path": crop_path,
        "quality_engine_version": "2.4.2",
        "quality_confidence_kind": raw.get("confidence_kind"),
    })
    # Never infer a header row or synthesize cell values when the detector did not supply them.
    return out


def _convert_figure(raw: dict, document_id: str, filename: str) -> dict | None:
    try:
        page_number = int(raw.get("pdf_page_number"))
    except (TypeError, ValueError):
        return None
    if page_number < 1:
        return None
    page_index = page_number - 1
    bbox = _as_bbox(raw.get("bbox")) or _as_bbox(raw.get("candidate_visual_bbox")) or _as_bbox(raw.get("caption_bbox"))
    caption_bbox = _as_bbox(raw.get("caption_bbox"))
    review, verification_status = _review_state(raw)
    reviewed_caption = str(raw.get("reviewed_caption") or "").strip()
    caption = reviewed_caption if verification_status == "verified_from_source_audit" and reviewed_caption else str(raw.get("caption") or "")
    page_path, crop_path = _page_paths(document_id, page_index, bbox)
    out = deepcopy(raw)
    out.update({
        "document_id": document_id,
        "filename": filename,
        "source_filename": filename,
        "page_index": page_index,
        "pdf_page_number": page_number,
        "printed_page_number": raw.get("printed_page_number"),
        "figure_number": raw.get("figure_number"),
        "caption": caption,
        "bbox": bbox,
        "caption_bbox": caption_bbox,
        "visual_region_kind": raw.get("visual_region_kind"),
        "status": "visually_verified" if verification_status == "verified_from_source_audit" else verification_status,
        "visual_verification": review,
        "verification_status": verification_status,
        "human_verified": verification_status == "verified_from_source_audit",
        "evidence_eligible": verification_status == "verified_from_source_audit",
        "page_image_path": page_path,
        "crop_image_path": crop_path,
        "quality_engine_version": "2.4.2",
    })
    return out


def convert_quality_report(report: dict, source_filename: str, document_id: str, page_count: int) -> dict:
    """Convert a v2.4.2 report to the asset-store schema consumed by existing APIs."""
    if not isinstance(report, dict):
        raise ValueError("Quality report must be an object.")
    if str(report.get("document_id") or document_id) != document_id:
        raise ValueError("Quality report document identity does not match the registered source.")
    converted: dict[str, list[dict]] = {kind: [] for kind in KINDS}
    for kind, converter in (("tables", _convert_table), ("equations", _convert_equation), ("figures", _convert_figure)):
        for raw in report.get(kind, []) or []:
            if not isinstance(raw, dict):
                continue
            item = converter(raw, document_id, source_filename)
            if item is not None:
                item["quality_source_sha256"] = str(report.get("source_sha256") or document_id)
                converted[kind].append(item)
    return {
        "document_id": document_id,
        "source_filename": source_filename,
        "page_count": int(page_count),
        "candidate_counts": {kind: len(converted[kind]) for kind in KINDS},
        "items": converted,
        "evidence_policy": "Machine candidates remain evidence-blocked unless an exact candidate has a persisted human page-image review.",
    }
