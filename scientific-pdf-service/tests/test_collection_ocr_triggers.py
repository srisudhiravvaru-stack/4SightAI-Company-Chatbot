import fitz
from app.quality_engine import _has_large_embedded_visual, _native_math_ocr_needed


def test_math_layout_trigger_catches_corrupt_equation_lines_but_not_prose():
    assert _native_math_ocr_needed("Q = )-'ira=0") is True
    assert _native_math_ocr_needed("qv =") is True
    assert _native_math_ocr_needed("The pressure is equal to the chamber value.") is False


def test_large_embedded_visual_trigger_is_geometry_based():
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    pix = fitz.Pixmap(fitz.csRGB, (0, 0, 100, 100), 0)
    pix.clear_with(255)
    image_bytes = pix.tobytes("png")
    page.insert_image(fitz.Rect(80, 100, 500, 500), stream=image_bytes)
    assert _has_large_embedded_visual(page) is True

    page2 = doc.new_page(width=612, height=792)
    page2.insert_image(fitz.Rect(10, 10, 30, 30), stream=image_bytes)
    assert _has_large_embedded_visual(page2) is False

    page3 = doc.new_page(width=612, height=792)
    page3.insert_image(page3.rect, stream=image_bytes)
    assert _has_large_embedded_visual(page3) is False
    doc.close()


def test_math_trigger_does_not_treat_hyphenated_technical_prose_as_equations():
    assert _native_math_ocr_needed("Liquid-propellant rocket-engine combustion-instability analysis") is False
