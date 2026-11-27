import fitz
import pytesseract
from PIL import Image
from pytesseract import Output
from pathlib import Path
import io

doc_id = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"
pdf_path = Path("data/uploads") / f"{doc_id}.pdf"

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

with fitz.open(pdf_path) as pdf:
    pix = pdf[33].get_pixmap(dpi=180, alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png")))

data = pytesseract.image_to_data(image, output_type=Output.DICT, config="--psm 6")

print("\n--- TABLE RIGHT-COLUMN WORDS ---\n")

for i, word in enumerate(data["text"]):
    word = str(word).strip()
    if not word:
        continue

    x = int(data["left"][i])
    y = int(data["top"][i])

    if 440 <= x <= 650 and 290 <= y <= 550:
        print(f"X={x:4} Y={y:4} | {word}")
