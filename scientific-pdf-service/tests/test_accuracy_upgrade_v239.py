from __future__ import annotations

import io
from pathlib import Path

import fitz
import pytest
from PIL import Image, ImageDraw
from fastapi import HTTPException

from app import extract, main


def _make_scanned_table_pdf(path: Path) -> None:
    """Create a scanned/raster table with a selectable OCR-like text overlay."""
    image = Image.new("RGB", (1200, 1500), "white")
    draw = ImageDraw.Draw(image)
    x_edges = [120, 310, 500, 690, 880, 1080]
    y_edges = [240, 360, 480, 600, 720, 840, 960]
    for x in x_edges:
        draw.line((x, y_edges[0], x, y_edges[-1]), fill="black", width=4)
    for y in y_edges:
        draw.line((x_edges[0], y, x_edges[-1], y), fill="black", width=4)
    stream = io.BytesIO()
    image.save(stream, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((80, 85), "Table 1: Scanned table grid sample", fontsize=10)
    page.insert_image(fitz.Rect(50, 110, 550, 735), stream=stream.getvalue())

    headers = ["System", "Pressure", "Mass Flow", "Ratio", "Velocity"]
    for ci, word in enumerate(headers):
        x = 68 + ci * 79
        page.insert_text((x, 225), word, fontsize=8)
    for ri in range(5):
        y = 275 + ri * 50
        values = [f"Engine-{ri+1}", f"{100+ri*10}", f"{20+ri}", f"{1.2+ri/10:.1f}", f"{700+ri*25}"]
        for ci, word in enumerate(values):
            x = 68 + ci * 79
            page.insert_text((x, y), word, fontsize=8)
    doc.save(path)
    doc.close()


def _make_scanned_figure_pdf(path: Path) -> None:
    image = Image.new("RGB", (1200, 1600), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((250, 420, 930, 1080), outline="black", width=10)
    draw.line((310, 980, 850, 540), fill="black", width=12)
    draw.line((310, 540, 850, 980), fill="black", width=12)
    draw.ellipse((540, 710, 650, 820), outline="black", width=12)
    draw.line((250, 750, 120, 750), fill="black", width=10)
    stream = io.BytesIO()
    image.save(stream, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=stream.getvalue())
    page.insert_text((150, 620), "Figure 1: Schematic of the test arrangement", fontsize=10)
    doc.save(path)
    doc.close()


def test_raster_grid_recovers_full_table_cells_and_cell_bboxes(tmp_path):
    pdf = tmp_path / "raster-table.pdf"
    _make_scanned_table_pdf(pdf)

    rows = extract.extract_tables(pdf, "a" * 64, page_index=0, include_uncaptioned_deep_scan=False)
    grid = next(item for item in rows if item.get("extraction_method") == "opencv-raster-grid+embedded-pdf-text")

    assert len(grid["headers"]) == 5
    assert len(grid["rows"]) >= 4
    assert grid["bbox"] is not None
    assert grid["cells"]
    assert all(cell.get("bbox") for cell in grid["cells"])
    assert all(cell.get("text_source") in {"embedded_pdf_text", "empty_source_cell"} for cell in grid["cells"])
    assert grid["status"] == "candidate_requires_visual_verification"


def test_scanned_figure_caption_is_linked_to_raster_ink_region(tmp_path):
    pdf = tmp_path / "raster-figure.pdf"
    _make_scanned_figure_pdf(pdf)

    figures = extract.extract_figures(pdf, "b" * 64, page_index=0, include_vector_geometry=True)

    assert len(figures) == 1
    assert figures[0]["caption"].lower().startswith("figure 1")
    assert figures[0].get("bbox") is not None
    assert figures[0].get("visual_region_kind") == "raster-ink-layout-cluster"
    assert figures[0]["status"] != "visually_verified"


def test_inline_figure_reference_is_not_misclassified_as_caption(tmp_path):
    pdf = tmp_path / "inline-reference.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(70, 100, 540, 250), "As shown in Fig. 2, the measured pressure rises during startup.", fontsize=11)
    doc.save(pdf)
    doc.close()

    assert extract.extract_figures(pdf, "c" * 64, page_index=0, include_vector_geometry=True) == []


def test_equation_with_noisy_embedded_text_is_flagged_low_transcription_confidence(tmp_path):
    pdf = tmp_path / "noisy-equation.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((100, 100), "Froc = _o+ 0aAe", fontsize=11)
    page.insert_text((100, 160), "x = a + b", fontsize=11)
    doc.save(pdf)
    doc.close()

    rows = extract.extract_equations(pdf, "d" * 64, page_index=0)
    noisy = next(item for item in rows if item["source_text"].startswith("Froc"))
    clean = next(item for item in rows if item["source_text"].startswith("x ="))

    assert noisy["transcription_confidence"] == "low"
    assert "noisy" in " ".join(noisy.get("warnings", [])).lower()
    assert noisy["raw_text"] == noisy["source_text"]
    assert clean["transcription_confidence"] == "unverified"


def test_explicit_table_continuation_segments_are_linked_without_automatic_concatenation(tmp_path, monkeypatch):
    pdf = tmp_path / "continued-table.pdf"
    doc = fitz.open()
    for _ in range(3):
        doc.new_page()
    doc.save(pdf)
    doc.close()

    def fake_page_candidates(page, plumber_page, path, document_id, page_index, text, include_uncaptioned_deep_scan=True):
        caption = ["Table 1: Summary", "Table 1 (Continued)", "Table 1 (Concluded)"][page_index]
        return [{
            "table_id": str(page_index), "document_id": document_id,
            "filename": path.name, "page_index": page_index,
            "pdf_page_number": page_index + 1, "caption": caption,
            "rows": [[f"segment-{page_index}"]], "headers": ["Header"],
            "cells": [], "status": "candidate_requires_visual_verification",
        }]

    monkeypatch.setattr(extract, "_page_table_candidates", fake_page_candidates)
    tables = extract.extract_tables(pdf, "e" * 64, include_uncaptioned_deep_scan=False)

    assert len(tables) == 3
    assert len({row["continuation_group_id"] for row in tables}) == 1
    assert [row["continuation_segment"] for row in tables] == ["initial", "continued", "concluded"]
    assert all(row["continuation_page_numbers"] == [1, 2, 3] for row in tables)
    assert all("not concatenated" in " ".join(row["warnings"]) for row in tables)


def test_collection_audit_profile_defaults_to_comprehensive_and_validates_values(monkeypatch):
    submitted = []

    class SubmitStub:
        def submit(self, *args, **kwargs):
            submitted.append((args, kwargs))

    monkeypatch.setattr(main, "_EXTRACTION_POOL", SubmitStub())
    job = main.start_collection_audit({"expected_filenames": ["test.pdf"]})
    assert job["profile"] == "comprehensive"
    assert submitted[-1][0][3] == "comprehensive"

    quick = main.start_collection_audit({"expected_filenames": ["test.pdf"], "profile": "quick"})
    assert quick["profile"] == "quick"
    assert submitted[-1][0][3] == "quick"

    with pytest.raises(HTTPException) as exc:
        main.start_collection_audit({"expected_filenames": ["test.pdf"], "profile": "fastest"})
    assert exc.value.status_code == 400


def test_rescan_preserves_unmatched_legacy_candidates_and_reports_fresh_coverage(tmp_path, monkeypatch):
    result_root = tmp_path / "results"
    monkeypatch.setattr(main, "RESULT_DIR", result_root)
    document_id = "f" * 64
    asset_dir = result_root / "asset-extractions" / document_id
    asset_dir.mkdir(parents=True)

    legacy = {
        "document_id": document_id,
        "source_filename": "sample.pdf",
        "kind": "equations",
        "page_count": 2,
        "items": [{
            "equation_id": "legacy-equation-id",
            "page_index": 0,
            "pdf_page_number": 1,
            "raw_text": "Old noisy equation candidate",
            "bbox": None,
            "visual_verification": {"status": "pending", "page_image_reviewed": False},
        }],
    }
    (asset_dir / "equations.json").write_text(__import__("json").dumps(legacy), encoding="utf-8")

    fresh = {
        "page_index": 1,
        "pdf_page_number": 2,
        "raw_text": "x = a + b",
        "source_text": "x = a + b",
        "bbox": [10, 20, 100, 40],
        "status": "candidate_requires_visual_verification",
    }
    merged = main._upsert_asset_items(document_id, "equations", [fresh], "sample.pdf", 2, replace_all=True)

    assert len(merged) == 2
    retained = next(item for item in merged if item["page_index"] == 0)
    current = next(item for item in merged if item["page_index"] == 1)
    assert retained["latest_scan_match"] is False
    assert retained["retention_reason"] == "preserved_prior_candidate_not_redetected"
    assert current["latest_scan_match"] is True
    assert "retention_reason" not in current

    summary = main._quality_summary("equations", merged, 2)
    assert summary["candidate_count"] == 2
    assert summary["latest_scan_candidate_count"] == 1
    assert summary["preserved_prior_candidate_count"] == 1
    assert summary["bbox_coverage"] == 0.5
    assert summary["latest_scan_bbox_coverage"] == 1.0
