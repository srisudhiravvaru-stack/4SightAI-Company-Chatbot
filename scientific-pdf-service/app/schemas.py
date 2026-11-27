from pydantic import BaseModel, Field
from typing import Any

class PageInfo(BaseModel):
    page_index: int
    pdf_page_number: int
    printed_page_number: str | None = None
    text_chars: int
    likely_scanned: bool
    rotation: int
    width_pt: float
    height_pt: float

class DocumentAnalysis(BaseModel):
    document_id: str
    filename: str
    sha256: str
    page_count: int
    pages: list[PageInfo]
    status: str
    warnings: list[str] = Field(default_factory=list)

class TableCell(BaseModel):
    row_index: int
    column_index: int
    text: str
    bbox: list[float] | None = None
    # Audit alternatives: source_text preserves the embedded PDF/OCR layer;
    # ocr_text is a separate, unverified Tesseract candidate for the cell crop.
    source_text: str | None = None
    ocr_text: str | None = None
    ocr_confidence: float | None = None
    ocr_candidates: list[dict[str, Any]] = Field(default_factory=list)
    math_expression_latex: str | None = None
    math_transcription_status: str | None = None
    math_transcription_notes: str | None = None
    text_source: str | None = None
    cell_image_path: str | None = None

class StructuredTable(BaseModel):
    table_id: str
    document_id: str
    filename: str
    page_index: int
    pdf_page_number: int
    printed_page_number: str | None = None
    extraction_method: str
    confidence: float
    status: str
    bbox: list[float] | None = None
    caption: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    cells: list[TableCell] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    raw_text: str = ""
    # Optional extension fields; existing API consumers remain compatible.
    header_rows: list[list[str]] = Field(default_factory=list)
    table_region: dict[str, Any] = Field(default_factory=dict)
    printed_page_number_source: str | None = None
    printed_page_number_confidence: float | None = None
    structural_confidence: float | None = None
    confidence_semantics: str | None = None
    formula_transcriptions: list[dict[str, Any]] = Field(default_factory=list)

class EquationCandidate(BaseModel):
    equation_id: str
    document_id: str
    filename: str
    page_index: int
    pdf_page_number: int
    printed_page_number: str | None = None
    raw_text: str
    equation_number: str | None = None
    extraction_method: str = "embedded-text-regex"
    confidence: float
    status: str = "candidate_requires_visual_verification"
    bbox: list[float] | None = None
    printed_page_number_source: str | None = None
    printed_page_number_confidence: float | None = None
    crop_image_path: str | None = None
    ocr_text: str | None = None
    ocr_confidence: float | None = None

class FigureCandidate(BaseModel):
    figure_id: str
    document_id: str
    filename: str
    page_index: int
    pdf_page_number: int
    printed_page_number: str | None = None
    caption: str
    bbox: list[float] | None = None
    status: str = "caption_candidate"
    printed_page_number_source: str | None = None
    printed_page_number_confidence: float | None = None
    caption_bbox: list[float] | None = None
    page_image_path: str | None = None
