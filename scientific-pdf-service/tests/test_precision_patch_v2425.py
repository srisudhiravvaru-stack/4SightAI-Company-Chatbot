"""Regression tests for figure, equation-label and audit-metadata fixes in v2.4.2.5."""

from pathlib import Path

import fitz

from app import quality_engine as qe


def test_table_prose_cross_references_are_rejected_but_real_caption_is_kept():
    prose = """Table 7.2.5a. The tests employed a 7-inch-diameter chamber.\nTable 9.3.5. It can be seen that very short sections are unstable.\n"""
    assert qe._caption_matches(prose, qe.TABLE_CAPTION_RE) == []

    real = qe._caption_matches(
        "TABLE 7.2.5a.--GAS ROCKET TEST HISTORY WITH VARIOUS INJECTION PROFILES",
        qe.TABLE_CAPTION_RE,
    )
    assert len(real) == 1
    assert real[0]["number"] == "7.2.5a"


def test_two_same_baseline_figure_captions_are_split_into_distinct_captions():
    doc = fitz.open()
    page = doc.new_page(width=549, height=739)
    page.insert_text((86, 472), "FIGURE 5.6.2.--Mechanization of pure time delay.", fontsize=10)
    page.insert_text((326, 472), "FIGURE 5.6.3.--Results of a typical analog run.", fontsize=10)

    captions = qe._caption_matches(page.get_text("text"), qe.FIGURE_CAPTION_RE, page=page)
    assert [item["number"] for item in captions] == ["5.6.2", "5.6.3"]

    boxes = [qe._find_caption_rect(page, item["caption"]) for item in captions]
    assert all(box is not None for box in boxes)
    assert boxes[0][0] < boxes[1][0]
    assert boxes[0][2] < boxes[1][0]
    doc.close()


def test_same_baseline_figure_local_ink_regions_are_partitioned_by_caption():
    doc = fitz.open()
    page = doc.new_page(width=549, height=739)
    for x0, x1, y0, y1 in ((80, 285, 280, 420), (305, 518, 280, 420)):
        page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=(0, 0, 0), width=1)
        for index in range(4):
            page.draw_line(
                (x0 + 10, y0 + 20 + index * 25),
                (x1 - 10, y0 + 25 + index * 25),
                color=(0, 0, 0), width=1,
            )
    page.insert_text((86, 472), "FIGURE 5.6.2.--Mechanization of pure time delay.", fontsize=10)
    page.insert_text((326, 472), "FIGURE 5.6.3.--Results of a typical analog run.", fontsize=10)

    captions = qe._caption_matches(page.get_text("text"), qe.FIGURE_CAPTION_RE, page=page)
    regions = []
    for caption in captions:
        box = qe._find_caption_rect(page, caption["caption"])
        region = qe._caption_local_ink_region(page, box, [])
        assert region is not None
        regions.append(region["bbox"])
    assert regions[0][2] < regions[1][0]
    assert regions[0][0] < 100 and regions[1][0] > 295
    doc.close()


def test_uppercase_plot_annotation_is_not_promoted_to_equation():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((80, 100), "MIXTURE RATIO= 2.80", fontsize=9)
    page.insert_text((80, 160), "y = 2*x + 3", fontsize=10)

    equations = qe._detect_equations(page, "doc-id", "test.pdf", 1, None, [])
    texts = [item["raw_text"] for item in equations]
    assert not any("MIXTURE RATIO" in text for text in texts)
    assert any("y = 2*x + 3" in text for text in texts)
    assert all(item["evidence_eligible"] is False for item in equations)
    doc.close()


def test_equation_identifiers_with_double_dash_and_uppercase_suffix_are_flagged_not_normalized():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 120), "Z1 = 2*q (5.3.2--4C)", fontsize=10)
    page.insert_text((100, 160), "W1 = 2*u0 (5.3.2-4d)", fontsize=10)

    equations = qe._detect_equations(page, "doc-id", "test.pdf", 263, None, [])
    by_number = {item.get("equation_number"): item for item in equations if item.get("equation_number")}
    assert "5.3.2--4C" in by_number
    assert "5.3.2-4d" in by_number
    assert by_number["5.3.2--4C"]["equation_number_suspect"] is True
    assert by_number["5.3.2--4C"]["equation_number"] == "5.3.2--4C"
    assert by_number["5.3.2-4d"]["equation_number_suspect"] is False
    assert all(item["evidence_eligible"] is False for item in equations)
    doc.close()


def test_no_equation_number_warning_references_uninitialized_line_state():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(80, 100, 500, 180),
        "q = a + b\n+ c + d\n(8.2.1-5)",
        fontsize=10,
    )
    # The detector must return safely even when it takes the multiline block path.
    items = qe._detect_equations(page, "doc-id", "test.pdf", 1, None, [])
    assert items
    assert all(item["evidence_eligible"] is False for item in items)
    doc.close()


def test_ambiguous_figure_identifier_is_retained_as_raw_reading():
    captions = qe._caption_matches(
        "FIGURE 2.3.lb.-Mass flux distribution for a six-element array.",
        qe.FIGURE_CAPTION_RE,
    )
    assert len(captions) == 1
    assert captions[0]["number"] == "2.3.lb"
    assert captions[0]["number_suspect"] is True


def test_chunk_merge_reports_full_document_page_range_and_explicit_review_priorities():
    chunk1 = {
        "page_range": {"start": 1, "end": 20},
        "ocr_enabled": True,
        "pages": [
            {"pdf_page_number": 1, "page_state": "native_text_available"},
            {"pdf_page_number": 20, "page_state": "native_text_available"},
        ],
        "tables": [
            {"asset_id": "t1", "pdf_page_number": 4, "review_required": True,
             "review_priority": "normal", "confidence_band": "low"}
        ],
        "equations": [
            {"asset_id": "e1", "pdf_page_number": 5, "review_required": True,
             "review_priority": "high", "confidence_band": "low"}
        ],
        "figures": [], "ocr_pages": [], "no_candidate_low_text_pages": [],
    }
    chunk2 = {
        "page_range": {"start": 21, "end": 40},
        "ocr_enabled": True,
        "pages": [
            {"pdf_page_number": 21, "page_state": "native_text_available"},
            {"pdf_page_number": 40, "page_state": "native_text_available"},
        ],
        "tables": [], "equations": [],
        "figures": [
            {"asset_id": "f1", "pdf_page_number": 30, "review_required": True,
             "review_priority": "normal", "confidence_band": "medium"}
        ],
        "ocr_pages": [], "no_candidate_low_text_pages": [],
    }

    merged = qe._merge_document_chunks(
        [chunk1, chunk2], "test.pdf", Path("test.pdf"), "sha256", 40, 2.0
    )
    assert merged["page_range"] == {"start": 1, "end": 40}
    assert merged["pages_analyzed"] == 4
    assert merged["review_priority_counts"]["high"] == 1
    assert merged["review_priority_counts"]["normal"] == 2
    assert merged["review_priority_counts"]["high"] + merged["review_priority_counts"]["normal"] == 3
    assert "basis" in merged["review_priority_counts"]


def test_real_source_page_figure_labels_and_source_review_state_remain_unverified():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((80, 100), "FIGURE 1.--Simple schematic.", fontsize=10)
    page.draw_rect(fitz.Rect(100, 140, 300, 300), color=(0, 0, 0), width=1)
    figures = qe._detect_figures(page, "doc-id", "test.pdf", 1, None, [])
    assert figures
    assert all(item["status"] == "machine_candidate_unverified" for item in figures)
    assert all(item["human_verified"] is False for item in figures)
    assert all(item["evidence_eligible"] is False for item in figures)
    doc.close()
