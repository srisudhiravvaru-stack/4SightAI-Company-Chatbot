from pathlib import Path

import pytest

from app.extract import extract_tables

DOCUMENT_ID = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"
PDF_PATH = Path("data/uploads") / f"{DOCUMENT_ID}.pdf"

EXPECTED_DESCRIPTIONS = [
    "Nonuniform mixture ratio distribution (stream tubes)",
    "Incomplete energy release",
    "Multi-phase flow (solid particles)",
    "Two-dimensional flow (curvature and divergence)",
    "Finite reaction rates (kinetics)",
    "Boundary layer (friction and heat transfer)",
]
EXPECTED_VALUES = [
    "0 to 5", "1 to 5", "Not treated here",
    "0.1 to 3", "0.1 to 10", "0.5 to 5",
]
EXPECTED_CAPTION = "Table 1.1.3b - Real Rocket Motor Processes and Losses"


def test_known_nasa_page_33_table_is_visually_verified():
    if not PDF_PATH.exists():
        pytest.skip("Known NASA regression PDF is not present")
    tables = extract_tables(PDF_PATH, DOCUMENT_ID, page_index=33)
    native = [
        t for t in tables
        if t.get("extraction_method") == "pymupdf-native-word-coordinates"
    ]

    assert len(native) == 1
    table = native[0]
    assert [row[0] for row in table["rows"]] == EXPECTED_DESCRIPTIONS
    assert [row[1] for row in table["rows"]] == EXPECTED_VALUES

    assert table["status"] == "visually_verified"
    assert table["verification_status"] == "visually_verified"
    assert table["caption"] == EXPECTED_CAPTION
    assert table["caption_verification_status"] == "visually_verified"
    assert table["normalization_applied"] is True

    assert table["original_rows"][0][1] == "Oto5"
    assert table["original_rows"][4][1] == "0.1 Iol0"
    assert table["original_caption"] == "TABLE\nI.I.3b.--llEAL"

    value_cells = [c for c in table["cells"] if c.get("column_index") == 1]
    assert [c["original_text"] for c in value_cells] == [
        "Oto5", "1 to5", "Not treated here", "0.1 to3", "0.1 Iol0", "0.5 to 5"
    ]
    assert [c["normalized_text"] for c in value_cells] == EXPECTED_VALUES
    assert all(c["verification_status"] == "visually_verified" for c in table["cells"])


def test_verified_normalization_is_scoped_to_known_document_and_page():
    from app.extract import _apply_verified_table_corrections

    base = {
        "extraction_method": "pymupdf-native-word-coordinates",
        "rows": [["Sample", "Oto5"]],
        "caption": "unverified caption",
        "warnings": [],
    }
    other_document = _apply_verified_table_corrections(dict(base), "other-document", 33)
    other_page = _apply_verified_table_corrections(dict(base), DOCUMENT_ID, 34)
    assert other_document["rows"] == [["Sample", "Oto5"]]
    assert other_page["rows"] == [["Sample", "Oto5"]]
    assert "normalization_applied" not in other_document
    assert "normalization_applied" not in other_page
