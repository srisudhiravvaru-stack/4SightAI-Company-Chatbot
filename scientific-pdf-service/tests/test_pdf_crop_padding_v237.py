from __future__ import annotations

import hashlib
import shutil
from io import BytesIO
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app import main as pdf_main
from app.extract import extract_tables, sha256_file

DOCUMENT_ID = "d894be521139ffb479f0167260b35a606326f5167c9d8052ecf8722c0caa2967"
SOURCE_NAME = "19940018573.pdf"


def _source_pdf() -> Path:
    return Path(config.UPLOAD_DIR) / f"{DOCUMENT_ID}.pdf"


def _register_source_for_api(tmp_path: Path, monkeypatch) -> tuple[TestClient, Path]:
    source = _source_pdf()
    if not source.exists():
        pytest.skip("The user's original 1994 PDF is not registered in this test environment.")
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    images = tmp_path / "images"
    for folder in (uploads, results, images):
        folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, uploads / f"{DOCUMENT_ID}.pdf")
    (results / f"{DOCUMENT_ID}.json").write_text(
        '{"document_id":"' + DOCUMENT_ID + '","page_count":5,"original_filename":"' + SOURCE_NAME + '"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(pdf_main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(pdf_main, "RESULT_DIR", results)
    monkeypatch.setattr(pdf_main, "IMAGE_DIR", images)
    return TestClient(pdf_main.app), source


def test_first_formula_uses_lowercase_ell_and_preserves_previous_s_alternative():
    pdf = _source_pdf()
    if not pdf.exists():
        pytest.skip("The original 1994 source PDF is not registered in this test environment.")
    assert sha256_file(pdf) == DOCUMENT_ID

    tables = extract_tables(pdf, DOCUMENT_ID, page_index=4)
    assert len(tables) == 1
    table = tables[0]
    first_formula = next(
        row for row in table["formula_transcriptions"]
        if row["row_index"] == 1 and row["column_index"] == 1
    )
    assert r"p_{v,l}" in first_formula["math_expression_latex"]
    assert r"p_{v,s}" not in first_formula["math_expression_latex"]
    assert any(r"p_{v,s}" in expression for expression in first_formula["alternative_expressions_latex"])
    assert first_formula["previous_transcription"] == "p_v,s"
    assert "lowercase ell" in first_formula["notes"]
    assert first_formula["status"] == "visually_verified_by_user_supplied_crops"
    assert first_formula["verification_status"] == "verified_from_user_supplied_cell_crop"
    assert first_formula["math_expression_latex"].find(r"p_{v,l}") >= 0
    assert table["status"] == "visually_verified"


def test_table_api_returns_padded_full_cell_previews_without_changing_cell_geometry(tmp_path, monkeypatch):
    client, _ = _register_source_for_api(tmp_path, monkeypatch)
    with client:
        response = client.get(f"/documents/{DOCUMENT_ID}/tables?page_index=4")
        assert response.status_code == 200
        table = response.json()["tables"][0]
        assert table["filename"] == SOURCE_NAME
        assert table["cell_crop_padding_points"]["left_all_columns"] == 2.0
        assert table["cell_crop_padding_points"]["right_final_column"] == 12.0
        assert table["cell_crop_scale"] == 8.0
        assert table["cell_crop_geometry"] == "full_table_column_by_row_bounds_plus_asymmetric_padding"

        cells = {(c["row_index"], c["column_index"]): c for c in table["cells"]}
        formula_cell = cells[(1, 2)]
        assert formula_cell["bbox"] == [362.0, 50.58, 439.63, 70.35]
        assert formula_cell["cell_image_padding_points"] == 0.0
        assert "scale=8&padding=0" in formula_cell["cell_image_path"]
        # Preview uses the entire Heat Transfer column, row extents, and an extra
        # right margin for closing delimiters beyond the final text anchor.
        assert formula_cell["cell_preview_bbox"] == [356.35, 39.1, 474.35, 76.73]
        assert formula_cell["cell_preview_padding_points"]["right"] == 12.0

        formula_ref = next(
            row for row in table["formula_transcriptions"]
            if row["row_index"] == 1 and row["column_index"] == 2
        )
        assert formula_ref["cell_image_path"] == formula_cell["cell_image_path"]

        # All four formula cells must return complete, non-empty PNG previews.
        for row_index, column_index in ((1, 1), (1, 2), (2, 1), (2, 2)):
            candidate = cells[(row_index, column_index)]
            image_response = client.get(candidate["cell_image_path"])
            assert image_response.status_code == 200
            assert image_response.headers["content-type"].startswith("image/png")
            assert len(image_response.content) > 500

        padded = client.get(formula_cell["cell_image_path"])
        assert padded.status_code == 200
        assert padded.headers["content-type"].startswith("image/png")
        assert padded.headers["x-crop-padding-points"] == "0.00"
        assert padded.headers["x-crop-scale"] == "8.00"

        bbox = ",".join(str(v) for v in formula_cell["bbox"])
        tight = client.get(
            f"/documents/{DOCUMENT_ID}/pages/4/crop?bbox={bbox}&scale=8&padding=0"
        )
        assert tight.status_code == 200
        with Image.open(BytesIO(tight.content)) as tight_img, Image.open(BytesIO(padded.content)) as padded_img:
            assert padded_img.width > tight_img.width
            assert padded_img.height > tight_img.height

        # Preview expansion must not mutate the measured source-cell geometry.
        again = client.get(f"/documents/{DOCUMENT_ID}/tables?page_index=4").json()["tables"][0]
        again_cells = {(c["row_index"], c["column_index"]): c for c in again["cells"]}
        assert again_cells[(1, 2)]["bbox"] == formula_cell["bbox"]
        assert again_cells[(1, 2)]["cell_preview_bbox"] == formula_cell["cell_preview_bbox"]
        assert table["visual_verification"]["status"] == "verified_from_user_supplied_page_and_cell_images"


def test_crop_padding_is_clamped_at_page_edges_and_has_a_safe_limit(tmp_path, monkeypatch):
    pdf = fitz.open()
    page = pdf.new_page(width=200, height=200)
    page.insert_text((10, 20), "edge crop")
    pdf_path = tmp_path / "edge.pdf"
    pdf.save(pdf_path)
    pdf.close()
    document_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    uploads = tmp_path / "edge-uploads"
    results = tmp_path / "edge-results"
    images = tmp_path / "edge-images"
    for folder in (uploads, results, images):
        folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_path, uploads / f"{document_id}.pdf")
    (results / f"{document_id}.json").write_text(
        '{"document_id":"' + document_id + '","page_count":1,"original_filename":"edge.pdf"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(pdf_main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(pdf_main, "RESULT_DIR", results)
    monkeypatch.setattr(pdf_main, "IMAGE_DIR", images)

    with TestClient(pdf_main.app) as client:
        edge = client.get(
            f"/documents/{document_id}/pages/0/crop?bbox=1,1,25,25&scale=4&padding=10"
        )
        assert edge.status_code == 200
        assert edge.headers["x-crop-padding-points"] == "10.00"
        too_much = client.get(
            f"/documents/{document_id}/pages/0/crop?bbox=1,1,25,25&scale=4&padding=40"
        )
        assert too_much.status_code == 422
