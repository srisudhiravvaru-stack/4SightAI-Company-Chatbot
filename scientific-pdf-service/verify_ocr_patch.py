import os
import inspect
from app import extract

print("Loaded module:", extract.__file__)
print("OCR_ENABLED:", extract.OCR_ENABLED)
print("TESSERACT_CMD:", extract.TESSERACT_CMD)
print("OCR function:", extract._ocr_table_candidate.__name__)
print("Word-level method present:",
      "tesseract-word-coordinates" in inspect.getsource(extract._ocr_table_candidate))
