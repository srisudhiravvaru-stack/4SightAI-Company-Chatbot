import io
import re
import fitz
import pytesseract
from PIL import Image
from pytesseract import Output
from pathlib import Path
from app import extract

doc_id = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"
pdf_path = Path("data/uploads") / f"{doc_id}.pdf"

pytesseract.pytesseract.tesseract_cmd = extract.TESSERACT_CMD

with fitz.open(pdf_path) as pdf:
    page = pdf[33]
    pix = page.get_pixmap(dpi=extract.RENDER_DPI, alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png")))

data = pytesseract.image_to_data(
    image, output_type=Output.DICT, config="--psm 6"
)

width, height = image.size
words = []

for j, raw_word in enumerate(data.get("text", [])):
    word = str(raw_word).strip()
    if not word:
        continue
    try:
        conf = float(data["conf"][j])
    except (TypeError, ValueError, KeyError):
        continue
    if conf < 15:
        continue

    x0 = int(data["left"][j])
    y0 = int(data["top"][j])
    h = int(data["height"][j])

    words.append({
        "text": word,
        "x0": x0,
        "yc": y0 + h / 2,
        "conf": conf
    })

process_words = [
    w for w in words
    if re.fullmatch(r"process", w["text"], re.I)
]

print("Image dimensions:", width, height)
print("Total accepted words:", len(words))
print("Process header matches:", len(process_words))

if process_words:
    header_y = min(w["yc"] for w in process_words)
    left_limit = width * 0.285
    right_limit = width * 0.435
    table_top = header_y + height * 0.045
    table_bottom = min(height * 0.78, table_top + height * 0.24)

    candidates = [
        w for w in words
        if table_top <= w["yc"] <= table_bottom
    ]
    right_words = [
        w for w in candidates
        if left_limit <= w["x0"] <= right_limit
    ]
    left_words = [
        w for w in candidates
        if w["x0"] < left_limit
    ]

    value_re = re.compile(
        r"^(?:\d+(?:\.\d+)?|[Oo]to|to\d+|\d+to\d+|not|treated|here)$",
        re.I
    )
    value_words = [
        w for w in right_words if value_re.match(w["text"])
    ]

    print("Header Y:", header_y)
    print("Table vertical range:", table_top, table_bottom)
    print("Left limit:", left_limit)
    print("Right limit:", right_limit)
    print("Candidate words:", len(candidates))
    print("Left-column words:", len(left_words))
    print("Right-column words:", len(right_words))
    print("Value words:", len(value_words))
    print("Recognized value words:")
    for w in value_words:
        print(f"  Y={w['yc']:.1f} X={w['x0']} {w['text']}")

