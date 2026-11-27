from __future__ import annotations
import subprocess
import sys
from pathlib import Path


def test_route_installer_patches_fastapi_main_once(tmp_path):
    root = tmp_path / "scientific-pdf-service"
    app_dir = root / "app"
    app_dir.mkdir(parents=True)
    (app_dir / "main.py").write_text(
        "from fastapi import FastAPI\n"
        "from pathlib import Path\n"
        "UPLOAD_DIR = Path('uploads')\n"
        "RESULT_DIR = Path('results')\n"
        "app = FastAPI(title='test')\n",
        encoding="utf-8",
    )
    (root / "requirements.txt").write_text("fastapi==0.115.12\npdfplumber==0.11.6\n", encoding="utf-8")
    installer = Path(__file__).resolve().parents[1] / "tools" / "install_quality_v242.py"
    first = subprocess.run([sys.executable, str(installer), str(root)], capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    main = (app_dir / "main.py").read_text(encoding="utf-8")
    req = (root / "requirements.txt").read_text(encoding="utf-8")
    assert main.count("FOUR_SIGHT_QUALITY_V242_BEGIN") == 1
    assert "_install_quality_routes_v242(app, UPLOAD_DIR, RESULT_DIR)" in main
    assert "numpy>=1.26,<3" in req
    assert "opencv-python-headless>=4.10,<5" in req
    assert "Pillow>=10,<13" in req
    assert "pytesseract>=0.3.13,<1" in req
    second = subprocess.run([sys.executable, str(installer), str(root)], capture_output=True, text=True)
    assert second.returncode != 0
    assert "already present" in (second.stdout + second.stderr)
