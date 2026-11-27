"""Regression tests for source-page precision corrections in 4SightAI v2.4.2.4."""

import fitz

from app import quality_engine as qe


def test_table_body_cross_references_are_not_caption_candidates():
    text = (
        "The frequency ranges are listed in Table 3.4.2a and the products in "
        "Table 3.4.2b show the related results.\n"
    )
    assert qe._caption_matches(text, qe.TABLE_CAPTION_RE) == []


def test_real_table_caption_is_kept_and_corrupt_identifier_is_flagged():
    real = qe._caption_matches(
        "TABLE 4.4.2b.--GENERAL EQUATION FOR PULSED TESTS",
        qe.TABLE_CAPTION_RE,
    )
    assert len(real) == 1
    assert real[0]["number"] == "4.4.2b"
    assert real[0]["number_suspect"] is False

    corrupt = qe._caption_matches(
        "TABLE 4.4.2tL--GENERAL EQUATION FOR NONPULSED TESTS",
        qe.TABLE_CAPTION_RE,
    )
    assert len(corrupt) == 1
    assert corrupt[0]["number_suspect"] is True


def test_figure_body_cross_reference_is_not_a_second_figure_caption():
    text = "The flame zone is shown (see Fig. 2.4.2b)* in the accompanying discussion."
    assert qe._caption_matches(text, qe.FIGURE_CAPTION_RE) == []


def test_ocr_figure_number_normalization_is_explicit_and_flagged():
    words = [
        {"block_num": 1, "par_num": 1, "line_num": 1, "word_num": i + 1, "text": token}
        for i, token in enumerate(
            ["FIGURE", "5.6.la.--Block", "diagram", "of", "rocket", "engine", "analog."]
        )
    ]
    captions = qe._caption_matches("", qe.FIGURE_CAPTION_RE, ocr_words=words)
    assert len(captions) == 1
    assert captions[0]["number_raw"] == "5.6.la"
    assert captions[0]["number"] == "5.6.1a"
    assert captions[0]["ocr_number_normalized"] is True


def test_two_column_inference_ignores_full_width_running_header():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(fitz.Rect(20, 20, 590, 38), "FULL WIDTH RUNNING HEADER", fontsize=8)
    for y in (100, 200, 300):
        page.insert_textbox(
            fitz.Rect(40, y, 250, y + 80),
            "Left column body text with enough words for a distinct text block.",
            fontsize=9,
        )
        page.insert_textbox(
            fitz.Rect(340, y, 560, y + 80),
            "Right column body text with enough words for a distinct text block.",
            fontsize=9,
        )
    bounds = qe._caption_column_bounds(page, [340, 420, 550, 440])
    assert bounds is not None
    assert bounds[0] > 300
    assert bounds[1] > 530
    doc.close()


def test_single_column_math_rows_can_be_reconstructed_as_review_only_table():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 100), "TABLE 1--COEFFICIENTS", fontsize=10)
    rows = [
        "-0.27789 (FO3 - 0.28507)",
        "-0.0006173 (IDEF - 1.92209)",
        "+1.43317 (LR - 0.25068)",
        "+2.09309 (LR - 0.25068)",
        "-0.30534 (BF - 0.36833)",
        "+0.001229 (Lc - 16.24385)",
    ]
    for index, value in enumerate(rows):
        page.insert_text((100, 125 + index * 14), value, fontsize=9)
    caption_box = list(page.search_for("TABLE 1--COEFFICIENTS")[0])
    candidate = qe._caption_adjacent_table_candidate(
        page, "TABLE 1--COEFFICIENTS", caption_box, "test.pdf", "doc-id", 1, None
    )
    assert candidate is not None
    assert candidate["row_count"] == 6
    assert candidate["column_count"] == 1
    assert candidate["extraction_method"] == "caption-adjacent-single-column-math-rows"
    assert candidate["status"] == "machine_candidate_unverified"
    assert candidate["human_verified"] is False
    assert candidate["evidence_eligible"] is False
    doc.close()


def test_equation_detector_filters_figure_legend_metrics_and_prose():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    lines = [
        "8 = Displacement thickness",
        "8 = Momentum excess thickness",
        "R2 = 0.592",
        "Se = 0.278",
        "X = 0",
        "By setting u=0, the wall is fixed.",
        "y = 2*x + 3",
    ]
    for index, line in enumerate(lines):
        page.insert_text((80, 100 + index * 24), line, fontsize=10)
    items = qe._detect_equations(page, "doc-id", "test.pdf", 1, None, [])
    texts = [item["raw_text"] for item in items]
    assert any("y = 2*x + 3" in text for text in texts)
    for rejected in ("Displacement thickness", "Momentum excess thickness", "R2 = 0.592", "Se = 0.278", "X = 0", "By setting"):
        assert not any(rejected in text for text in texts)
    assert all(item["status"] == "machine_candidate_unverified" for item in items)
    assert all(item["evidence_eligible"] is False for item in items)
    doc.close()


def test_equation_number_in_adjacent_standalone_line_is_linked_with_trace():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(70, 100, 260, 145),
        "(A cosh Lu + B sinh Lu)\nq_u(Lc) = qJn = --\n(A sinh Lu + B cosh Lu)",
        fontsize=9,
        lineheight=1.2,
    )
    page.insert_text((225, 160), "(8.2.1-5)", fontsize=10)
    items = qe._detect_equations(page, "doc-id", "test.pdf", 1, None, [])
    linked = [item for item in items if item.get("equation_number") == "8.2.1-5"]
    assert len(linked) == 1
    item = linked[0]
    assert item["equation_number_association_method"] == "adjacent_standalone_line_geometry"
    assert item["associated_equation_number_bbox"] is not None
    assert any(span.get("associated_equation_number") for span in item["span_trace"])
    assert item["transcription_status"] == "multiline_block_joined_raw"
    assert item["human_verified"] is False
    assert item["evidence_eligible"] is False
    assert any("verify that it belongs" in warning for warning in item["warnings"])
    doc.close()


def test_small_raster_figure_region_expands_only_as_review_crop():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for index, text in enumerate(("Fuel inlet", "Pressure node", "Valve control")):
        page.insert_text((180, 250 + index * 25), text, fontsize=8)
    region = {"bbox": [170, 190, 210, 220], "kind": "opencv-raster-ink-region", "area_ratio": 0.01}
    expanded = qe._expand_small_figure_region_with_labels(page, region, [150, 350, 300, 360])
    assert expanded["expanded_for_caption_context"] is True
    assert expanded["adjacent_text_block_count"] == 3
    assert expanded["bbox"][3] >= 300
    # The helper expands a review crop only; it never verifies the figure.
    assert region.get("expanded_for_caption_context") is None
    doc.close()


def test_equation_number_conflict_is_flagged_not_silently_corrected():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 120), "x = y + z (8.2.1-131)", fontsize=10)
    page.insert_text((100, 160), "See Eq. (8.2.1-13a) for the corresponding expression.", fontsize=10)
    items = qe._detect_equations(page, "doc-id", "test.pdf", 1, None, [])
    candidate = next(item for item in items if item.get("equation_number") == "8.2.1-131")
    assert candidate["equation_number_suspect"] is True
    assert candidate["equation_number_reference_conflicts"] == ["8.2.1-13a"]
    assert candidate["equation_number"] == "8.2.1-131"  # Preserve the source reading.
    assert any("not been auto-corrected" in warning for warning in candidate["warnings"])
    assert candidate["evidence_eligible"] is False
    doc.close()
