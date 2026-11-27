from app.extract import printed_page_candidate

def test_pdf_and_printed_page_are_not_conflated():
    assert printed_page_candidate("Header\n34\nFooter") == "34"
    assert printed_page_candidate("Header\nNo page label\nFooter") is None


def test_extraction_progress_callback_reports_page_completion(tmp_path):
    import fitz
    from app.extract import extract_equations, extract_figures, extract_tables

    path = tmp_path / "two-pages.pdf"
    doc = fitz.open()
    for page_no in range(2):
        page = doc.new_page()
        page.insert_text((50, 60), f"Page {page_no + 1}")
    doc.save(path)
    doc.close()

    states = []
    for extractor in (extract_tables, extract_equations, extract_figures):
        states.clear()
        extractor(path, "a" * 64, progress_callback=lambda state: states.append(state.copy()))
        assert len(states) == 2
        assert states[-1]["completed"] == 2
        assert states[-1]["total"] == 2


def test_page_range_is_one_based_and_inclusive(tmp_path):
    import fitz
    from app.extract import extract_tables

    path = tmp_path / "three-pages.pdf"
    doc = fitz.open()
    for page_no in range(3):
        page = doc.new_page()
        page.insert_text((50, 60), f"Page {page_no + 1}")
    doc.save(path)
    doc.close()

    states = []
    extract_tables(path, "b" * 64, page_start=2, page_end=2,
                   progress_callback=lambda state: states.append(state.copy()))
    assert len(states) == 1
    assert states[0]["page_index"] == 1
