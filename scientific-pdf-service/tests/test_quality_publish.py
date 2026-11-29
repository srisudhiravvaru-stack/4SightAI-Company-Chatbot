from app.quality_publish import convert_quality_report


def _report():
    return {
        "document_id": "doc123",
        "source_sha256": "abc123",
        "equations": [{
            "asset_id": "eq1", "pdf_page_number": 3, "printed_page_number": "2",
            "raw_text": "x = y", "bbox": [10, 20, 30, 40],
            "confidence": 0.42, "status": "machine_candidate_unverified",
            "human_verified": False, "evidence_eligible": False,
            "extraction_method": "native-pdf-text",
        }],
        "tables": [{
            "asset_id": "tb1", "pdf_page_number": 4, "caption": "Table 1. Parameters",
            "bbox": [5, 6, 100, 120], "caption_bbox": [5, 1, 100, 5],
            "rows": [["Parameter", "Value"], ["Pressure", "120"]],
            "cells": [{"row_index": 0, "column_index": 0, "text": "Parameter", "bbox": [5, 6, 50, 10]}],
            "row_count": 2, "column_count": 2, "cell_count": 4,
            "confidence": 0.6, "human_verified": False, "evidence_eligible": False,
        }],
        "figures": [{
            "asset_id": "fig1", "pdf_page_number": 5, "figure_number": "2",
            "caption": "Figure 2. Combustion chamber", "caption_bbox": [20, 80, 80, 90],
            "candidate_visual_bbox": [10, 10, 100, 70], "visual_region_kind": "raster",
            "confidence": 0.9, "human_verified": False, "evidence_eligible": False,
        }],
    }


def test_conversion_maps_all_three_kinds_and_preserves_provenance():
    converted = convert_quality_report(_report(), "paper.pdf", "doc123", 8)
    assert converted["candidate_counts"] == {"tables": 1, "equations": 1, "figures": 1}

    equation = converted["items"]["equations"][0]
    assert equation["filename"] == "paper.pdf"
    assert equation["pdf_page_number"] == 3
    assert equation["page_index"] == 2
    assert equation["page_image_path"] == "/documents/doc123/pages/2/image"
    assert equation["crop_image_path"].startswith("/documents/doc123/pages/2/crop?")
    assert equation["human_verified"] is False
    assert equation["evidence_eligible"] is False
    assert equation["visual_verification"]["status"] == "pending"

    table = converted["items"]["tables"][0]
    assert table["rows"][1] == ["Pressure", "120"]
    assert table["cells"][0]["text"] == "Parameter"
    assert table["page_index"] == 3
    assert table["human_verified"] is False

    figure = converted["items"]["figures"][0]
    assert figure["bbox"] == [10.0, 10.0, 100.0, 70.0]
    assert figure["caption"] == "Figure 2. Combustion chamber"
    assert figure["page_index"] == 4
    assert figure["evidence_eligible"] is False


def test_conversion_only_marks_exact_human_review_as_verified():
    report = _report()
    report["equations"][0].update({
        "human_verified": True,
        "evidence_eligible": True,
        "reviewed_text": "x = y",
        "review_outcome": "verified",
    })
    converted = convert_quality_report(report, "paper.pdf", "doc123", 8)
    item = converted["items"]["equations"][0]
    assert item["human_verified"] is True
    assert item["evidence_eligible"] is True
    assert item["visual_verification"]["page_image_reviewed"] is True
    assert item["verification_status"] == "verified_from_source_audit"


def test_rejects_report_for_different_document():
    report = _report()
    report["document_id"] = "another-doc"
    try:
        convert_quality_report(report, "paper.pdf", "doc123", 8)
    except ValueError as exc:
        assert "identity" in str(exc)
    else:
        raise AssertionError("Mismatched source report must be rejected")


def test_invalid_or_missing_page_numbers_are_not_published():
    report = _report()
    report["equations"].append({"raw_text": "z = 1", "pdf_page_number": 0})
    converted = convert_quality_report(report, "paper.pdf", "doc123", 8)
    assert len(converted["items"]["equations"]) == 1
