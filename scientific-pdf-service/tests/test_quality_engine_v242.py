from __future__ import annotations
import fitz
import hashlib
import json
from pathlib import Path
from app.quality_engine import (
    EngineConfig, _caption_matches, _table_continuations, _ocr_page,
    analyze_document, _table_confidence
)


def make_pdf(path: Path):
    d=fitz.open()
    p=d.new_page(width=612,height=792)
    # Three column ruled table with a page-local caption.
    p.insert_text((80,80),'Table 1. Synthetic test results',fontsize=11)
    for x in (80,240,400,540):
        p.draw_line((x,110),(x,280),width=1)
    for y in (110,145,180,215,250,280):
        p.draw_line((80,y),(540,y),width=1)
    p.insert_text((95,132),'Model',fontsize=9); p.insert_text((255,132),'Value',fontsize=9); p.insert_text((415,132),'Unit',fontsize=9)
    p.insert_text((95,168),'A',fontsize=9); p.insert_text((255,168),'12.5',fontsize=9); p.insert_text((415,168),'K',fontsize=9)
    p.insert_text((95,203),'B',fontsize=9); p.insert_text((255,203),'4.2',fontsize=9); p.insert_text((415,203),'Pa',fontsize=9)
    p.insert_text((95,238),'C',fontsize=9); p.insert_text((255,238),'',fontsize=9); p.insert_text((415,238),'s',fontsize=9)
    p.insert_text((80,330),'Equation (1): x = a + b',fontsize=12)
    p.draw_rect(fitz.Rect(80,390,350,550),width=1)
    p.draw_line((95,520),(330,415),width=2)
    p.insert_text((80,575),'Figure 1. Synthetic trend plot',fontsize=10)
    d.save(path); d.close()


def test_caption_parser_marks_continuations():
    normal=_caption_matches('TABLE 1. Summary of results',__import__('app.quality_engine', fromlist=['TABLE_CAPTION_RE']).TABLE_CAPTION_RE)[0]
    continued=_caption_matches('TABLE 1 (Continued)',__import__('app.quality_engine', fromlist=['TABLE_CAPTION_RE']).TABLE_CAPTION_RE)[0]
    concluded=_caption_matches('TABLE 1 (Concluded)',__import__('app.quality_engine', fromlist=['TABLE_CAPTION_RE']).TABLE_CAPTION_RE)[0]
    assert normal['number']=='1' and not normal['continued']
    assert continued['continued'] and concluded['concluded']


def test_continuation_links_segments_but_does_not_merge_rows():
    records=[]
    for page,tail,continued,concluded in [(14,'Table 1',False,False),(15,'Table 1 (Continued)',True,False),(16,'Table 1 (Concluded)',False,True)]:
        records.append({'asset_id':str(page),'document_id':'d','table_number':'1','pdf_page_number':page,
                        'continued':continued,'concluded':concluded,'warnings':[],'rows':[[str(page)]]})
    _table_continuations(records)
    assert len({r['continuation_group_id'] for r in records})==1
    assert [r['continuation_segment_index'] for r in records]==[0,1,2]
    assert [r['rows'] for r in records]==[[['14']],[['15']],[['16']]]


def test_confidence_does_not_mark_table_human_verified():
    grid={'row_support':.95,'columns':8,'rows':[['a','b']]*8}
    conf,reason=_table_confidence(grid,[])
    assert conf<.78
    assert 'no independent' in reason


def test_analyze_synthetic_pdf_keeps_evidence_blocked(tmp_path):
    path=tmp_path/'synthetic.pdf'; make_pdf(path)
    result=analyze_document(path,EngineConfig(ocr_enabled=False))
    assert result['page_count']==1
    assert result['counts']['tables']>=1
    assert result['counts']['equations']>=1
    assert result['counts']['figures']>=1
    for kind in ('tables','equations','figures'):
        for item in result[kind]:
            assert item['human_verified'] is False
            assert item['evidence_eligible'] is False


def test_blank_page_is_not_sent_to_ocr(tmp_path):
    path=tmp_path/'blank.pdf'
    d=fitz.open(); d.new_page(width=612,height=792); d.save(path); d.close()
    with fitz.open(path) as doc:
        r=_ocr_page(doc[0],EngineConfig(ocr_enabled=True))
    assert r['status']=='likely_blank'
    assert r['word_count']==0


def test_grid_assignment_keeps_empty_supported_columns_and_single_entry_rows():
    import fitz
    from app.quality_engine import _assign_words_to_grid

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    # The middle column has no value anywhere, but the PDF grid defines it.
    words = [
        {"text": "Header", "bbox": [20, 110, 60, 120]},
        {"text": "Value", "bbox": [220, 110, 250, 120]},
        {"text": "RowA", "bbox": [20, 140, 55, 150]},
        {"text": "RowB", "bbox": [20, 170, 55, 180]},
    ]
    grid = {"status": "grid_candidate", "bbox": [10, 100, 310, 180],
            "vertical_rules": [10, 110, 210, 310]}
    result = _assign_words_to_grid(words, grid, page, 180)
    assert result is not None
    assert result["columns"] == 3
    assert result["row_count"] == 3
    assert result["rows"][1] == ["RowA", "", ""]
    assert result["rows"][2] == ["RowB", "", ""]
    assert result["empty_cell_count"] >= 5
    doc.close()


def test_ocr_equation_candidates_are_low_confidence_and_not_evidence():
    import fitz
    from app.quality_engine import _detect_ocr_equations

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    # Pixel coords at 250 DPI; these words form an OCR candidate equation line.
    ocr = {"words": [
        {"text": "qv", "confidence": 89.0, "bbox_px": [100, 300, 130, 325]},
        {"text": "=", "confidence": 94.0, "bbox_px": [140, 300, 155, 325]},
        {"text": "m_dot", "confidence": 80.0, "bbox_px": [165, 300, 215, 325]},
        {"text": "Cp", "confidence": 82.0, "bbox_px": [225, 300, 250, 325]},
    ]}
    items = _detect_ocr_equations(ocr, page, 250, "a"*64, "x.pdf", 1, None)
    assert len(items) == 1
    assert items[0]["confidence"] <= 0.58
    assert items[0]["evidence_eligible"] is False
    assert items[0]["human_verified"] is False
    doc.close()


def test_uncaptioned_vector_grid_hint_detects_a_table_layout(tmp_path):
    from app.quality_engine import _has_vector_grid_hint
    path = tmp_path / "uncaptioned-grid.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for x in (60, 200, 340, 500):
        page.draw_line((x, 100), (x, 500), width=1)
    for y in (100, 150, 200, 250, 300, 350, 400, 450, 500):
        page.draw_line((60, y), (500, y), width=1)
    doc.save(path); doc.close()
    with fitz.open(path) as src:
        assert _has_vector_grid_hint(src[0]) is True


def test_glossary_abbreviation_definitions_are_not_equations(tmp_path):
    from app.quality_engine import _detect_equations
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((80, 100), "GEMSIP = Gemini Stability Improvement Program")
    page.insert_text((80, 130), "Horiz. = horizontal")
    page.insert_text((80, 200), "Equation (4): q_v = m_dot C_p (T_g - T_d)")
    items = _detect_equations(page, "a" * 64, "synthetic.pdf", 1, None)
    assert len(items) == 1
    assert "Equation (4)" in items[0]["raw_text"]
    doc.close()


def test_equation_inside_table_bbox_is_not_standalone(tmp_path):
    from app.quality_engine import _detect_equations
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 130), "q_v = m_dot C_p (T_g - T_d)")
    page.insert_text((100, 400), "q_v = m_dot C_p (T_g - T_d)")
    items = _detect_equations(page, "b" * 64, "synthetic.pdf", 1, None,
                              excluded_boxes=[[80, 80, 400, 180]])
    assert len(items) == 1
    assert items[0]["bbox"][1] > 180
    assert items[0]["evidence_eligible"] is False
    doc.close()


def test_equation_span_trace_retains_subscript_font_geometry(tmp_path):
    from app.quality_engine import _detect_equations
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((130, 180), "q_v = m_dot C_p (T_g - T_d)", fontsize=14)
    items = _detect_equations(page, "c" * 64, "synthetic.pdf", 1, None)
    assert items
    assert items[0]["bbox"] is not None
    assert items[0]["span_trace"]
    assert all("bbox" in span and "font" in span and "flags" in span for span in items[0]["span_trace"])
    assert items[0]["evidence_eligible"] is False
    doc.close()


def test_weak_figure_caption_association_stays_in_targeted_review_queue():
    import fitz
    from app.quality_engine import _detect_figures
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((40, 100), "Figure 1. Pressure oscillation response")
    # Unrelated diagram far down the page: must not be a high-confidence match.
    page.draw_rect(fitz.Rect(380, 500, 560, 680), width=1)
    items = _detect_figures(page, "d" * 64, "synthetic.pdf", 1, None, [])
    assert len(items) == 1
    item = items[0]
    assert item["association_status"] == "caption_only_unlocalized"
    assert item["review_required"] is True
    assert item["human_verified"] is False and item["evidence_eligible"] is False
    doc.close()


def test_selective_ocr_is_not_invoked_on_healthy_native_text_page(monkeypatch, tmp_path):
    from app import quality_engine
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((80, 100), "This is a sufficiently populated native PDF text page with enough words and ordinary prose.")
    called = []
    monkeypatch.setattr(quality_engine, "_ocr_page", lambda *args, **kwargs: called.append(True))
    # The public analyzer performs OCR only on low-text or corruption-flagged pages.
    path = tmp_path / "4sight-v242-healthy-page.pdf"
    doc.save(path); doc.close()
    report = quality_engine.analyze_document(path, EngineConfig(ocr_enabled=True))
    assert called == []
    assert report["pages"][0]["page_state"] == "native_text_available"
    path.unlink(missing_ok=True)


def test_targeted_review_queue_is_not_same_as_evidence_eligibility(tmp_path):
    path = tmp_path / "targeted-review.pdf"
    make_pdf(path)
    result = analyze_document(path, EngineConfig(ocr_enabled=False))
    candidates = [*result["tables"], *result["equations"], *result["figures"]]
    assert candidates
    assert all(x["evidence_eligible"] is False and x["human_verified"] is False for x in candidates)
    # Some high-ranking machine candidates may leave the uncertainty queue, but
    # they still remain blocked from scientific evidence until human review.
    queued = sum(len(result["review_queue"][k]) for k in ("tables", "equations", "figures"))
    assert queued <= len(candidates)
    assert result["evidence_policy"]["citation_eligible_without_human_verification"] is False


def test_confidence_scores_are_explicitly_heuristic_not_probability(tmp_path):
    path = tmp_path / "confidence-policy.pdf"
    make_pdf(path)
    result = analyze_document(path, EngineConfig(ocr_enabled=False))
    assert result["confidence_policy"]["scores_are_heuristic_triage_ranks_not_probabilities"] is True
    assert result["confidence_policy"]["all_machine_candidates_remain_evidence_blocked"] is True


def test_ocr_disabled_reports_clear_disabled_status(monkeypatch):
    from app.quality_engine import _ocr_page
    doc = fitz.open(); page = doc.new_page(width=612, height=792)
    result = _ocr_page(page, EngineConfig(ocr_enabled=False))
    assert result["status"] == "disabled"
    doc.close()


def test_caption_adjacent_word_grid_recovers_three_column_unruled_table_and_excludes_cell_equations(tmp_path):
    path = tmp_path / "caption-adjacent-table.pdf"
    doc = fitz.open()
    page = doc.new_page(width=610, height=792)
    page.insert_text((152, 35), "Model", fontsize=11)
    page.insert_text((260, 35), "Vaporization", fontsize=11)
    page.insert_text((390, 35), "Heat Transfer", fontsize=11)
    page.insert_text((122, 60), "Priem-Heidmann", fontsize=10)
    page.insert_text((219, 60), "mdot = pi d D Sh ln(p)", fontsize=9)
    page.insert_text((364, 60), "qv = mdot Cp (Tg-Td)", fontsize=9)
    page.insert_text((122, 90), "Abramzon-Sirignano", fontsize=10)
    page.insert_text((219, 90), "mdot = pi d D Sh ln(1+BM)", fontsize=9)
    page.insert_text((364, 90), "qv = mdot Cp (Tg-Td)/BT", fontsize=9)
    page.insert_text((196, 120), "Table 1: Summary of Typical Vaporization Models", fontsize=9)
    doc.save(path); doc.close()
    report = analyze_document(path, EngineConfig(ocr_enabled=False))
    assert report["tables"], "caption-adjacent text-only table should be recovered"
    table = report["tables"][0]
    assert table["column_count"] == 3
    assert table["row_count"] >= 3
    assert table["extraction_method"] == "caption-adjacent-native-word-columns"
    # Formula-looking cell text must not leak into the standalone equation list.
    assert not report["equations"]
    assert table["evidence_eligible"] is False and table["human_verified"] is False


def test_abbreviation_numeric_definitions_are_not_equations(tmp_path):
    from app.quality_engine import _detect_equations
    doc = fitz.open(); page = doc.new_page(width=612, height=792)
    page.insert_text((80, 100), "UDMH-50 = 50 percent")
    page.insert_text((80, 140), "GEMSIP = Gemini Stability Improvement Program")
    page.insert_text((80, 220), "Equation (4): q_v = m_dot C_p (T_g - T_d)")
    items = _detect_equations(page, "e" * 64, "glossary.pdf", 1, None)
    assert len(items) == 1
    assert "Equation (4)" in items[0]["raw_text"]
    doc.close()


def test_ocr_equation_detector_rejects_prose_rows_with_inline_equals():
    import fitz
    from app.quality_engine import _detect_ocr_equations
    doc = fitz.open(); page = doc.new_page(width=612, height=792)
    def words_at(y, tokens):
        rows=[]; x=30
        for token in tokens:
            width=max(9, len(token)*8)
            rows.append({"text":token,"confidence":90.0,"bbox_px":[x,y,x+width,y+18]})
            x += width+7
        return rows
    ocr={"words": words_at(100, ["the","importance","of","various","parameters","can","be","mmax","=","tox"]) +
                  words_at(200, ["qv","=","mdot","Cp","(Tg-Td)"])}
    items=_detect_ocr_equations(ocr,page,250,"f"*64,"scan.pdf",1,None)
    assert len(items)==1
    assert items[0]["raw_text"].startswith("qv")
    assert items[0]["evidence_eligible"] is False
    doc.close()


def test_ocr_math_clusters_keep_right_column_equation_separate_from_prose():
    import fitz
    from app.quality_engine import _detect_ocr_equations

    doc = fitz.open()
    page = doc.new_page(width=550, height=720)
    # Text and a display equation share a baseline in a two-column scan.
    # OCR reports them as one y-row; horizontal clustering must isolate math.
    tokens = []
    def add(text, x, y, width=25, confidence=90):
        tokens.append({"text": text, "confidence": confidence,
                       "bbox_px": [x, y, x + width, y + 18]})
    x = 20
    for word in ["The", "importance", "of", "various", "parameters", "is", "discussed"]:
        add(word, x, 400, max(18, len(word)*8)); x += max(18, len(word)*8) + 5
    add("Ppo=", 2450, 400, 48)
    add("il", 2555, 400, 18)
    add("(=)", 2580, 400, 30)
    add("dt", 2617, 400, 18)
    ocr = {"words": tokens}
    items = _detect_ocr_equations(ocr, page, 250, "9"*64, "scan.pdf", 259, None)
    assert len(items) == 1
    assert "Ppo=" in items[0]["raw_text"]
    assert "importance" not in items[0]["raw_text"]
    assert items[0]["review_required"] is True
    assert items[0]["evidence_eligible"] is False
    doc.close()


def test_duplicate_table_candidates_on_same_region_are_collapsed_with_trace():
    from app.quality_engine import _dedupe_table_candidates
    base = {"pdf_page_number": 32, "bbox": [10, 100, 500, 500],
            "caption_bbox": [50, 60, 450, 80], "caption": "TABLE 1.1.3a. EXAMPLES",
            "table_number": "1.1.3a", "confidence": 0.48,
            "cell_count": 80, "rows": [["a"]]}
    duplicate = {**base, "caption": "Table 1.1.3b.", "table_number": "1.1.3b",
                 "confidence": 0.47, "caption_bbox": [50, 560, 150, 575],
                 "asset_id": "false-reference-candidate"}
    result = _dedupe_table_candidates([base, duplicate])
    assert len(result) == 1
    assert result[0]["caption"] == base["caption"]
    assert result[0]["duplicate_caption_or_engine_candidates"][0]["caption"] == duplicate["caption"]


def test_multi_page_table_segments_are_linked_not_blindly_concatenated(tmp_path):
    from app.quality_engine import _table_continuations
    records = [
        {"asset_id":"p14", "document_id":"d", "table_number":"1", "pdf_page_number":14,
         "continued":False,"concluded":False,"rows":[["header","value"]],"warnings":[]},
        {"asset_id":"p15", "document_id":"d", "table_number":"1", "pdf_page_number":15,
         "continued":True,"concluded":False,"rows":[["continued header","value"]],"warnings":[]},
        {"asset_id":"p16", "document_id":"d", "table_number":"1", "pdf_page_number":16,
         "continued":False,"concluded":True,"rows":[["concluded header","value"]],"warnings":[]},
    ]
    original = [list(x["rows"]) for x in records]
    _table_continuations(records)
    assert len({x["continuation_group_id"] for x in records}) == 1
    assert [x["continuation_segment_index"] for x in records] == [0,1,2]
    assert [x["rows"] for x in records] == original


def test_chunked_collection_preserves_physical_pages_and_source_identity(tmp_path):
    from app.quality_engine import run_collection

    path = tmp_path / "five-pages.pdf"
    doc = fitz.open()
    for i in range(5):
        page = doc.new_page(width=612, height=792)
        page.insert_text((80, 80), f"Page {i + 1} research results", fontsize=11)
        page.insert_text((80, 130), f"Equation ({i + 1}): x = a + {i}", fontsize=11)
        page.insert_text((80, 200), f"Figure {i + 1}. Synthetic plot", fontsize=10)
        page.draw_rect(fitz.Rect(80, 230, 300, 360), width=1)
    doc.save(path)
    doc.close()

    out = tmp_path / "reports"
    progress = []
    summary = run_collection(
        [path], out, EngineConfig(ocr_enabled=False),
        progress=progress.append, chunk_pages=2,
    )
    assert summary["total_pages"] == 5
    assert summary["page_windowing"]["chunk_pages"] == 2
    report = json.loads((out / "five-pages-quality.json").read_text())
    assert report["page_count"] == 5
    assert report["pages_analyzed"] == 5
    assert [p["pdf_page_number"] for p in report["pages"]] == [1, 2, 3, 4, 5]
    assert report["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["page_windowing"]["window_count"] == 3
    assert len({x["asset_id"] for x in report["equations"]}) == len(report["equations"])
    assert all(x["human_verified"] is False and x["evidence_eligible"] is False for x in report["equations"])
    assert any(x.get("stage") == "page_window_complete" for x in progress)
