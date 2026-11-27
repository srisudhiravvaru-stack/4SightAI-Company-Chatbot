import json
import time

import fitz
from fastapi.testclient import TestClient

from app import main


def test_background_extraction_progress_and_visual_verification(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    result_dir = tmp_path / "results"
    image_dir = tmp_path / "images"
    for directory in (upload_dir, result_dir, image_dir):
        directory.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main, "RESULT_DIR", result_dir)
    monkeypatch.setattr(main, "IMAGE_DIR", image_dir)

    pdf = fitz.open()
    for page_number in range(2):
        page = pdf.new_page()
        page.insert_text((48, 60), f"Reliability extraction test page {page_number + 1}")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    with TestClient(main.app) as client:
        response = client.post(
            "/documents/analyze",
            files={"file": ("reliability-job-test.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 200
        document_id = response.json()["document_id"]

        start = client.post(f"/documents/{document_id}/extract")
        assert start.status_code == 202
        job_id = start.json()["job_id"]

        job = None
        for _ in range(200):
            job = client.get(f"/extraction-jobs/{job_id}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.025)

        assert job is not None
        assert job["status"] == "completed", job
        assert job["percent"] == 100
        assert set(job["candidate_counts"]) == {"tables", "equations", "figures"}

        assets = client.get(f"/documents/{document_id}/assets?kind=equations")
        assert assets.status_code == 200
        payload = assets.json()
        assert payload["visual_verification_required"] is True

        # Marking an item verified requires a concrete extracted asset and the
        # explicit verified=true acknowledgement from the UI after page preview.
        assert client.post(
            f"/documents/{document_id}/assets/equations/not-an-id/verify",
            json={"verified": True},
        ).status_code == 404

        manifest = client.get(f"/documents/{document_id}/assets?kind=manifest")
        assert manifest.status_code == 200
        assert manifest.json()["pending_visual_verification"] is True
