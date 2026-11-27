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
    page = pdf[33]
    pix = page.get_pixmap(dpi=180, alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png")))

data = pytesseract.image_to_data(
    image, output_type=Output.DICT, config="--psm 6"
)

groups = {}
for i, raw in enumerate(data["text"]):
    word = str(raw).strip()
    if not word:
        continue

    try:
        conf = float(data["conf"][i])
    except ValueError:
        continue

    if conf < 15:
        continue

    key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
    groups.setdefault(key, []).append({
        "word": word,
        "x": int(data["left"][i]),
        "y": int(data["top"][i]),
        "conf": conf
    })

print("\n--- OCR LINES AROUND TABLE ---\n")

for words in sorted(groups.values(), key=lambda g: min(w["y"] for w in g)):
    words.sort(key=lambda w: w["x"])
    y = sum(w["y"] for w in words) / len(words)

    if 180 <= y <= 570:
        x0 = min(w["x"] for w in words)
        x1 = max(w["x"] for w in words)
        text = " ".join(w["word"] for w in words)
        print(f"X={x0:4}-{x1:4} Y={y:6.1f} | {text}")
