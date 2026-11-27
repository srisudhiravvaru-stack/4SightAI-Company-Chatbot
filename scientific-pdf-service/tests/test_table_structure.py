from app.extract import _table_from_matrix

def test_table_preserves_rows_columns_and_original_values():
    matrix = [
        ["Process", "Typical loss percent"],
        ["Nonuniform mixture ratio distribution (stream tubes)", "0 to 5"],
        ["Incomplete energy release", "1 to 5"],
        ["Multi-phase flow (solid particles)", "Not treated here"],
        ["Two-dimensional flow (curvature and divergence)", "0.1 to 3"],
        ["Finite reaction rates (kinetics)", "0.1 to 10"],
        ["Boundary layer (friction and heat transfer)", "0.5 to 5"],
    ]
    item = _table_from_matrix(matrix, "a"*64, "19720026079.pdf", 33, "34",
                              "test-fixture", None, "Table 1.1.3b")
    assert item["headers"] == ["Process", "Typical loss percent"]
    assert len(item["rows"]) == 6
    assert item["rows"][2][1] == "Not treated here"
    assert item["rows"][3][1] == "0.1 to 3"
    assert item["printed_page_number"] == "34"
    assert item["pdf_page_number"] == 34
    assert item["page_index"] == 33
