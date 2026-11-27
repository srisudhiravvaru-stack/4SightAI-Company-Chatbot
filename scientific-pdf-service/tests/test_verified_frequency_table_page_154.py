from app.extract import _apply_verified_frequency_table_correction

DOC = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"

def test_page_155_is_corrected_and_auditable():
    source = {
        "extraction_method": "pymupdf-native-dynamic-columns",
        "headers": ["Process", "Frequency", "Range, Hz"],
        "rows": [["OCR-corrupt", "051", "0.49 to 1200"]],
        "cells": [],
        "caption": "OCR-corrupt caption",
        "warnings": ["old extraction warning"],
    }
    result = _apply_verified_frequency_table_correction(source, DOC, 154)
    assert result["status"] == "visually_verified"
    assert result["caption"] == "Table 3.4.2b - Frequency Ranges for Unsteady Interaction"
    assert len(result["rows"]) == 6
    assert result["rows"][2] == ["Liquid thermal diffusion", "omega_3", "290 to 2.3 x 10^5"]
    assert result["rows"][3][2] == "38 to 4.7 x 10^5"
    assert result["rows"][4][2] == "380 to 4.7 x 10^6"
    assert result["rows"][5] == ["Combustion instability", "", "500 to 3 x 10^4"]
    assert result["original_rows"] == [["OCR-corrupt", "051", "0.49 to 1200"]]
    assert result["original_caption"] == "OCR-corrupt caption"
    assert len(result["cells"]) == 21

def test_correction_is_strictly_scoped():
    source = {"extraction_method": "pymupdf-native-dynamic-columns", "rows": [], "headers": []}
    assert _apply_verified_frequency_table_correction(source, DOC, 153) is source
    assert _apply_verified_frequency_table_correction(source, "other-document", 154) is source
    other = {"extraction_method": "tesseract-word-coordinates-nearest-row", "rows": [], "headers": []}
    assert _apply_verified_frequency_table_correction(other, DOC, 154) is other
