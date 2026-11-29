from pathlib import Path
import os
import shutil
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("P2_DATA_DIR", str(BASE_DIR / "data"))).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"
IMAGE_DIR = DATA_DIR / "page_images"
MAX_UPLOAD_MB = int(os.getenv("P2_MAX_UPLOAD_MB", "250"))
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()
_ocr_override = os.getenv("P2_OCR_ENABLED")
if _ocr_override is None:
    # Enable the existing OCR-assisted extraction paths automatically when
    # Tesseract is installed. An explicit P2_OCR_ENABLED=false still opts out.
    _tesseract_on_path = bool(TESSERACT_CMD and Path(TESSERACT_CMD).is_file()) or bool(shutil.which(TESSERACT_CMD or "tesseract"))
    OCR_ENABLED = _tesseract_on_path
else:
    OCR_ENABLED = _ocr_override.strip().lower() in {"1", "true", "yes", "on"}
RENDER_DPI = int(os.getenv("P2_RENDER_DPI", "180"))

for folder in (UPLOAD_DIR, RESULT_DIR, IMAGE_DIR):
    folder.mkdir(parents=True, exist_ok=True)
