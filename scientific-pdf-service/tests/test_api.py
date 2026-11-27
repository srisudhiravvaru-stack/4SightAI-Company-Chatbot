from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True

def test_reject_non_pdf():
    response = client.post("/documents/analyze", files={"file": ("sample.txt", b"not a pdf", "text/plain")})
    assert response.status_code == 400
