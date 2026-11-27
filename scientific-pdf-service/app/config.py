from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("P2_DATA_DIR", str(BASE_DIR / "data"))).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"
IMAGE_DIR = DATA_DIR / "page_images"
MAX_UPLOAD_MB = int(os.getenv("P2_MAX_UPLOAD_MB", "250"))
OCR_ENABLED = os.getenv("P2_OCR_ENABLED", "false").lower() == "true"
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()
RENDER_DPI = int(os.getenv("P2_RENDER_DPI", "180"))

for folder in (UPLOAD_DIR, RESULT_DIR, IMAGE_DIR):
    folder.mkdir(parents=True, exist_ok=True)
