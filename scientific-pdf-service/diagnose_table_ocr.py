import fitz
import pytesseract
from PIL import Image
from pytesseract import Output
from pathlib import Path
import io

doc_id = "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"
pdf_path = Path("data/uploads") / f"{doc_id}.pdf"

print("PDF exists:", pdf_path.exists())
print("PDF path:", pdf_path.resolve())

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

with fitz.open(pdf_path) as pdf:
    page = pdf[33]
    pix = page.get_pixmap(dpi=180, alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png")))

data = pytesseract.image_to_data(
    image,
    output_type=Output.DICT,
    config="--psm 6"
)

for i, word in enumerate(data["text"]):
    word = word.strip()
    if not word:
        continue
    print(
        f"x={data['left'][i]:4} "
        f"y={data['top'][i]:4} "
        f"conf={data['conf'][i]:>5} "
        f"block={data['block_num'][i]} "
        f"line={data['line_num'][i]} "
        f"text={word}"
    )
