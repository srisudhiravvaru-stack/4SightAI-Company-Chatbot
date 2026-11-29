from __future__ import annotations

"""4SightAI extraction quality engine (shadow-mode, evidence-safe).

This module creates independent, source-hashed extraction candidates and QA
signals. It never overwrites existing asset-extractions and never promotes a
machine-produced candidate to human-verified evidence.
"""

import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import re
import statistics
import time
import uuid
from functools import lru_cache
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import fitz
import numpy as np
import pdfplumber

try:
    import cv2
except Exception:  # optional geometry accelerator
    cv2 = None

try:
    import pytesseract
    from PIL import Image
except Exception:  # optional OCR layer
    pytesseract = None
    Image = None

TABLE_CAPTION_RE = re.compile(
    r"(?im)^\s*(?:TABLE|Table)\s+(?P<number>\d+(?:\.\d+)*[a-z]?)\s*"
    r"(?P<tail>[^\n]{0,180})"
)
# OCR can confuse a printed digit 1 with a lower-case l or capital I in figure
# identifiers (for example, 5.6.1a -> 5.6.la). Keep these characters as candidates;
# the report records any normalization so it is never silent.
FIGURE_CAPTION_RE = re.compile(
    r"(?im)^\s*(?:FIGURE|Figure|Fig\.?|FIG\.?)\s*"
    r"(?P<number>\d+(?:\.[0-9IlOo]+)*[a-z]?)\s*(?P<tail>[^\n]{0,220})"
)
MATH_RE = re.compile(r"[=≈≃≅≡∝≤≥±×÷∫∑√∂∆∇→↔∞⋅·⊗⊕₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼α-ωΑ-Ω]|\\(?:frac|sum|int|sqrt|begin|dot|overline)\b")
EQUATION_NUMBER_RE = re.compile(
    r"(?:\(\s*\d+(?:\.\d+)*(?:-\d+[a-z]?)?\s*\)|"
    r"\[\s*\d+(?:\.\d+)*(?:-\d+[a-z]?)?\s*\])\s*$", re.I
)
EQUATION_NUMBER_ANY_RE = re.compile(
    r"(?:\(\s*\d+(?:\.\d+)*(?:-\d+[a-z]?)?\s*\)|"
    r"\[\s*\d+(?:\.\d+)*(?:-\d+[a-z]?)?\s*\])", re.I
)
STANDALONE_EQUATION_NUMBER_RE = re.compile(
    r"^\s*[\(\[](?P<number>\d+(?:\.\d+)*(?:-\d+[a-z]?)?)[\)\]]\s*[.,;:]?\s*$", re.I
)
# Retain visibly noisy equation identifiers such as ``(5.3.2--4C)`` as raw
# source readings. They are candidates for review, not silently normalized labels.
EQUATION_NUMBER_TOLERANT_RE = re.compile(
    r"[\(\[]\s*(?P<number>\d+(?:\.\d+)*(?:-{1,2}\d+[a-z]?)?)\s*[\)\]]", re.I
)
FIGURE_CAPTION_START_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:FIGURE|FIG\.?|Fig\.?)\s*(?P<number>\d+(?:\.[0-9IlOo]+)*[a-z]?)"
)


@dataclass
class EngineConfig:
    render_dpi: int = 180
    ocr_dpi: int = 250
    ocr_prefilter_dpi: int = 72
    ocr_enabled: bool = True
    tesseract_cmd: str | None = None
    blank_ink_ratio: float = 0.0015
    low_text_chars: int = 80
    table_review_threshold: float = 0.76
    equation_review_threshold: float = 0.58
    figure_review_threshold: float = 0.76
    uncaptioned_geometry_scan: bool = True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _normalise(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _bbox(rect: Iterable[float] | fitz.Rect | None) -> list[float] | None:
    if rect is None:
        return None
    try:
        vals = list(rect)
        if len(vals) < 4:
            return None
        return [round(float(v), 2) for v in vals[:4]]
    except Exception:
        return None


def _iou(a: Iterable[float] | None, b: Iterable[float] | None) -> float:
    if not a or not b:
        return 0.0
    ax0, ay0, ax1, ay1 = [float(x) for x in a]
    bx0, by0, bx1, by1 = [float(x) for x in b]
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    aa = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ba = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / max(aa + ba - inter, 1e-9)



def _pad_bbox(box: Iterable[float] | None, pad: float, page: fitz.Page) -> list[float] | None:
    if not box:
        return None
    try:
        r = fitz.Rect(box)
        r.x0 = max(page.rect.x0, r.x0 - pad)
        r.y0 = max(page.rect.y0, r.y0 - pad)
        r.x1 = min(page.rect.x1, r.x1 + pad)
        r.y1 = min(page.rect.y1, r.y1 + pad)
        return _bbox(r)
    except Exception:
        return None


def _overlap_fraction(a: Iterable[float] | None, b: Iterable[float] | None) -> float:
    """Intersection divided by area(a); use for detecting line containment in a table."""
    if not a or not b:
        return 0.0
    ax0, ay0, ax1, ay1 = [float(x) for x in a]
    bx0, by0, bx1, by1 = [float(x) for x in b]
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    return inter / max(area_a, 1e-9)


@lru_cache(maxsize=8)
def _tesseract_available(command: str | None) -> tuple[bool, str | None]:
    if pytesseract is None or Image is None:
        return False, "pytesseract or Pillow is not installed"
    try:
        if command:
            pytesseract.pytesseract.tesseract_cmd = command
        return True, str(pytesseract.get_tesseract_version())
    except Exception as exc:
        return False, str(exc)

def _cluster(values: Iterable[float], tolerance: float) -> list[float]:
    vals = sorted(float(x) for x in values)
    if not vals:
        return []
    groups: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] <= tolerance:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _caption_line_texts(page: fitz.Page | None = None,
                        ocr_words: list[dict] | None = None,
                        fallback_text: str = "") -> list[str]:
    """Return caption candidates from physical text/OCR lines, never across line wraps.

    PyMuPDF sometimes assigns each word on a visually continuous caption its own
    line_no. Native words are therefore rejoined by text block and shared baseline.
    Tesseract's line IDs are retained for OCR pages.
    """
    if page is not None:
        try:
            raw = []
            for w in page.get_text("words", sort=True):
                if len(w) < 8:
                    continue
                raw.append({"block": int(w[5]), "y": (float(w[1])+float(w[3]))/2.0,
                            "x0": float(w[0]), "x1": float(w[2]), "text": str(w[4])})
            by_block: dict[int, list[dict]] = {}
            for w in raw:
                by_block.setdefault(w["block"], []).append(w)
            lines = []
            for block, words in by_block.items():
                words.sort(key=lambda x: (x["y"], x["x0"]))
                clusters: list[list[dict]] = []
                for word in words:
                    target = next((g for g in reversed(clusters)
                                   if abs(word["y"] - statistics.mean(x["y"] for x in g)) <= 2.0), None)
                    if target is None:
                        clusters.append([word])
                    else:
                        target.append(word)
                for group in clusters:
                    group.sort(key=lambda x: x["x0"])
                    lines.append((min(x["y"] for x in group), min(x["x0"] for x in group),
                                  _normalise(" ".join(x["text"] for x in group))))
            return [row[2] for row in sorted(lines, key=lambda x: (x[0], x[1])) if row[2]]
        except Exception:
            pass
    if ocr_words:
        grouped: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
        for i, w in enumerate(ocr_words):
            key = (int(w.get("block_num", 0)), int(w.get("par_num", 0)), int(w.get("line_num", i)))
            grouped.setdefault(key, []).append((int(w.get("word_num", i)), str(w.get("text", ""))))
        if grouped:
            return [
                _normalise(" ".join(token for _, token in sorted(tokens)))
                for _, tokens in sorted(grouped.items(), key=lambda item: item[0])
                if tokens
            ]
    return [_normalise(line) for line in (fallback_text or "").splitlines() if _normalise(line)]


def _normalise_ocr_figure_number(number: str) -> tuple[str, bool]:
    """Normalize only OCR-confusable digits in a figure number, retaining a flag."""
    raw = str(number or "").lower()
    parts = raw.split(".")
    fixed = []
    changed = False
    for part in parts:
        m = re.fullmatch(r"([0-9ilo]+)([a-z])?", part, re.I)
        if not m:
            fixed.append(part)
            continue
        digits = m.group(1).translate(str.maketrans({"l": "1", "i": "1", "o": "0"}))
        suffix = m.group(2) or ""
        new_part = digits + suffix.lower()
        fixed.append(new_part)
        changed = changed or new_part != part
    return ".".join(fixed), changed


def _caption_matches(text: str, regex: re.Pattern, *, page: fitz.Page | None = None,
                     ocr_words: list[dict] | None = None) -> list[dict]:
    out = []
    is_figure = regex is FIGURE_CAPTION_RE
    for line in _caption_line_texts(page=page, ocr_words=ocr_words, fallback_text=text):
        # Some scanned/legacy pages put two complete figure captions on the same
        # visual baseline. Split at each new FIGURE/Fig. identifier so the second
        # caption cannot be swallowed into the first candidate's text/bbox.
        segments = [line]
        if is_figure:
            starts = list(FIGURE_CAPTION_START_RE.finditer(line))
            if len(starts) > 1:
                segments = [line[m.start():starts[i + 1].start() if i + 1 < len(starts) else len(line)].strip()
                            for i, m in enumerate(starts)]
        for segment in segments:
            m = regex.match(segment)
            if not m:
                continue
            caption = _normalise(m.group(0))
            raw_number = (m.groupdict().get("number") or "").lower()
            normalized_number, ocr_number_normalized = (
                _normalise_ocr_figure_number(raw_number) if is_figure and ocr_words else (raw_number, False)
            )
            tail = (m.groupdict().get("tail") or "").strip()
            if not is_figure:
                # Exclude prose references such as "Table 7.2.5a. The tests..."
                # and "Table 9.3.5. It can be seen...". A real table caption normally
                # begins with a noun/title, not a sentence continuation.
                title_tail = re.sub(r"^[\s.\-–—:;,)]+", "", tail)
                first_tail_word = (re.findall(r"[A-Za-z]+", title_tail) or [""])[0].lower()
                if first_tail_word in {
                    "and", "or", "shows", "show", "gives", "give", "lists", "list",
                    "contains", "contain", "is", "are", "was", "were", "has", "have",
                    "indicates", "indicate", "describes", "describe", "compares", "compare",
                    "provides", "provide", "summarizes", "summarises", "discusses",
                    "for", "of", "in", "on", "as", "to", "above", "below", "following",
                    "the", "it", "this", "that", "these", "those", "there", "according",
                }:
                    continue
            # A native text layer can mis-map an identifier. Keep the raw reading,
            # flag it, and never normalize it without source-page review.
            number_suspect = bool(not is_figure and re.match(r"^[A-Z](?:[-–—.]|\s)", tail))
            if is_figure:
                title = re.sub(r"^[\s.\-–—:;,)*\[]+", "", tail)
                first_tail_word = (re.findall(r"[A-Za-z]+", title) or [""])[0].lower()
                if first_tail_word in {"shows", "show", "see", "in", "on", "at", "is", "are", "was", "were", "above", "below"}:
                    continue
                if len(re.findall(r"[A-Za-z]{2,}", title)) < 1:
                    continue
                if not re.search(r"[.\-–—:;]", tail):
                    continue
                # Native PDF text extraction can confuse a lower-case l/I/O with
                # a digit inside a multi-level printed figure number (e.g. 2.3.lb).
                numeric_parts = raw_number.split(".")
                number_suspect = any(re.search(r"[lIoO]", part) for part in numeric_parts[:-1]) or (
                    len(numeric_parts) > 2 and bool(re.search(r"[lIoO]", numeric_parts[-1]))
                )
            else:
                number_suspect = number_suspect or bool(re.search(r"\d+[tIlO](?:$|[^a-z])", raw_number, re.I))
            out.append({
                "number": normalized_number,
                "number_raw": raw_number,
                "ocr_number_normalized": ocr_number_normalized,
                "number_suspect": number_suspect or ocr_number_normalized,
                "caption": caption,
                "continued": bool(re.search(r"\bcontinued\b|\bcont['’]?d\b", caption, re.I)),
                "concluded": bool(re.search(r"\bconcluded\b", caption, re.I)),
            })
    return out


def _expand_to_native_line(page: fitz.Page, rect: fitz.Rect) -> list[float] | None:
    """Expand a matched caption word to the complete native PDF text line."""
    try:
        words = page.get_text("words", sort=True)
        anchor = None
        for w in words:
            wr = fitz.Rect(w[:4])
            if wr.intersects(rect) or wr.contains(rect.tl) or rect.contains(wr.tl):
                anchor = w
                break
        if anchor is None or len(anchor) < 8:
            return _bbox(rect)
        block_id = int(anchor[5])
        anchor_y = (float(anchor[1]) + float(anchor[3])) / 2.0
        same_line = [w for w in words if len(w) >= 8 and int(w[5]) == block_id
                     and abs(((float(w[1]) + float(w[3])) / 2.0) - anchor_y) <= 2.0]
        if not same_line:
            return _bbox(rect)
        expanded = fitz.Rect(
            min(float(w[0]) for w in same_line), min(float(w[1]) for w in same_line),
            max(float(w[2]) for w in same_line), max(float(w[3]) for w in same_line),
        )
        return _bbox(expanded)
    except Exception:
        return _bbox(rect)


def _find_split_figure_caption_rect(page: fitz.Page, caption: str) -> list[float] | None:
    """Return only this caption's word span when two captions share one baseline."""
    match = FIGURE_CAPTION_START_RE.search(caption)
    if not match:
        return None
    target_number = match.group("number").lower()
    words = [w for w in page.get_text("words", sort=True) if len(w) >= 8]
    starts = []
    for index, word in enumerate(words):
        token = str(word[4]).strip().lower().rstrip(".:;)")
        if token not in ("figure", "fig", "fig."):
            continue
        if index + 1 >= len(words):
            continue
        nxt = str(words[index + 1][4]).strip().lower()
        if nxt.startswith(target_number):
            starts.append(index)
    if not starts:
        return None
    start = starts[0]
    anchor = words[start]
    block_id, line_id = int(anchor[5]), int(anchor[6])
    same_line = [w for w in words if int(w[5]) == block_id and int(w[6]) == line_id]
    same_line.sort(key=lambda w: float(w[0]))
    # Stop immediately before the next figure caption on the same visual line.
    segment = []
    collecting = False
    for word in same_line:
        token = str(word[4]).strip().lower()
        if word is anchor:
            collecting = True
        if collecting and token in ("figure", "fig", "fig.") and segment:
            break
        if collecting:
            segment.append(word)
    if len(segment) < 2:
        return None
    rect = fitz.Rect(
        min(float(w[0]) for w in segment), min(float(w[1]) for w in segment),
        max(float(w[2]) for w in segment), max(float(w[3]) for w in segment),
    )
    return _bbox(rect)


def _find_caption_rect(page: fitz.Page, caption: str) -> list[float] | None:
    # Do not expand a caption to the full baseline when two figure captions share
    # that baseline; their individual word boxes are required for separate crops.
    if FIGURE_CAPTION_START_RE.match(caption):
        split_box = _find_split_figure_caption_rect(page, caption)
        if split_box:
            return split_box
    query = caption[:100]
    rects = page.search_for(query)
    if not rects:
        # Text-layer words may be split over multiple PDF line records. Find the
        # first caption token, then expand to its word-line geometry below.
        first = re.sub(r"[^A-Za-z0-9]+", " ", caption).strip().split(" ", 1)[0]
        if first:
            rects = page.search_for(first)
    if rects:
        return _expand_to_native_line(page, fitz.Rect(rects[0]))
    return None


def _find_ocr_caption_rect(caption: str, ocr_words: list[dict], page: fitz.Page, dpi: int) -> list[float] | None:
    """Map caption tokens to OCR word boxes; OCR boxes can contain punctuation-joined tokens."""
    wanted = [x.lower() for x in re.findall(r"[A-Za-z0-9]+", caption) if len(x) > 0]
    if not wanted or not ocr_words:
        return None
    tokens = []
    for word in ocr_words:
        # Tesseract may return `5.6.la.—Block` as one OCR word. Split lexical
        # tokens while retaining the same physical word bbox for provenance.
        for token in re.findall(r"[A-Za-z0-9]+", _normalise(word.get("text", ""))):
            tokens.append((token.lower(), word))
    for i in range(len(tokens)):
        if tokens[i][0] != wanted[0]:
            continue
        j = i
        matched = [tokens[i][1]]
        for term in wanted[1:]:
            j += 1
            while j < len(tokens) and tokens[j][0] != term and j - i <= len(wanted) + 12:
                j += 1
            if j >= len(tokens) or tokens[j][0] != term:
                break
            matched.append(tokens[j][1])
        else:
            scale = dpi / 72.0
            boxes = [w["bbox_px"] for w in matched]
            return [round(min(b[0] for b in boxes)/scale, 2), round(min(b[1] for b in boxes)/scale, 2),
                    round(max(b[2] for b in boxes)/scale, 2), round(max(b[3] for b in boxes)/scale, 2)]
    return None


def _has_vector_grid_hint(page: fitz.Page) -> bool:
    """Cheap vector-line heuristic to find uncaptioned tables without rasterizing every text page."""
    try:
        vertical = 0
        horizontal = 0
        min_v = page.rect.height * 0.12
        min_h = page.rect.width * 0.12
        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                if not item or item[0] != "l" or len(item) < 3:
                    continue
                a, b = item[1], item[2]
                dx, dy = abs(float(a.x)-float(b.x)), abs(float(a.y)-float(b.y))
                if dx <= 2.0 and dy >= min_v:
                    vertical += 1
                elif dy <= 2.0 and dx >= min_h:
                    horizontal += 1
                if vertical >= 3 and horizontal >= 2:
                    return True
        return False
    except Exception:
        return False


def _native_text_suspect(text: str) -> tuple[bool, list[str]]:
    """Detect broken embedded text without treating legitimate mathematical glyphs as corruption."""
    value = str(text or "")
    reasons = []
    if not value.strip():
        return True, ["empty_native_text"]
    if "\ufffd" in value:
        reasons.append("unicode_replacement_character")
    if re.search(r"(?:Ã.|Â.|â€|â€™|â€œ|â€“|â€”|ðŸ)", value):
        reasons.append("mojibake_signature")
    controls = sum(1 for ch in value if ord(ch) < 32 and ch not in "\n\r\t\f")
    if controls / max(1, len(value)) > 0.002:
        reasons.append("unexpected_control_characters")
    private_use = sum(1 for ch in value if 0xE000 <= ord(ch) <= 0xF8FF)
    if private_use / max(1, len(value)) > 0.01:
        reasons.append("private_use_glyphs")
    return bool(reasons), reasons


def _native_math_ocr_needed(text: str) -> bool:
    """Identify equation-like native text lines that merit a visual OCR alternative.

    This is a selective trigger, not a claim that Tesseract understands mathematics.
    OCR output is retained as a separate, unverified candidate and never replaces
    the native PDF text automatically.
    """
    for raw_line in str(text or "").splitlines():
        line = _normalise(raw_line)
        if not line or len(line) > 240 or not MATH_RE.search(line):
            continue
        if re.match(r"(?i)^(?:figure|fig\.?|table)\s+", line):
            continue
        # Hyphens are deliberately excluded: technical prose contains many
        # hyphenated terms and must not trigger an expensive page OCR pass.
        operators = len(re.findall(r"[=+*/^_∫∑√≤≥±×÷∂∆∇]", line))
        has_trailing_operator = bool(re.search(r"[=+*/^]\s*$", line))
        signed_equality = bool(re.search(r"=\s*[-+−]", line))
        if operators >= 2 or has_trailing_operator or signed_equality:
            return True
    return False


def _has_large_embedded_visual(page: fitz.Page, minimum_area_ratio: float = 0.055,
                               maximum_page_area_ratio: float = 0.65) -> bool:
    """Detect substantial in-page raster visuals, excluding full-page scan backgrounds."""
    try:
        page_area = max(1.0, float(page.rect.width) * float(page.rect.height))
        seen = set()
        for image in page.get_images(full=True):
            xref = int(image[0])
            if xref in seen:
                continue
            seen.add(xref)
            for rect in page.get_image_rects(xref):
                area_ratio = (float(rect.width) * float(rect.height)) / page_area
                if (minimum_area_ratio <= area_ratio <= maximum_page_area_ratio
                        and rect.width >= page.rect.width * 0.12
                        and rect.height >= page.rect.height * 0.08):
                    return True
    except Exception:
        return False
    return False


def _score_caption_region(page: fitz.Page, caption_bbox: list[float], region: dict) -> dict:
    """Score caption-to-visual geometry. This is a ranking score, not a correctness probability."""
    cb, rb = fitz.Rect(caption_bbox), fitz.Rect(region["bbox"])
    if cb.is_empty or rb.is_empty:
        return {"score": 0.0, "vertical_gap": None, "horizontal_overlap": 0.0,
                "center_offset": 1.0, "direction": "invalid"}
    if rb.y1 <= cb.y0:
        gap, direction, direction_bonus = cb.y0-rb.y1, "visual_above_caption", 0.06
    elif cb.y1 <= rb.y0:
        gap, direction, direction_bonus = rb.y0-cb.y1, "visual_below_caption", -0.08
    else:
        gap, direction, direction_bonus = 0.0, "vertical_overlap", -0.02
    overlap = max(0.0, min(rb.x1, cb.x1)-max(rb.x0, cb.x0))
    overlap_ratio = overlap/max(1.0, min(rb.width, cb.width))
    center_offset = abs((rb.x0+rb.x1)/2-(cb.x0+cb.x1)/2)/max(page.rect.width,1.0)
    center_score = max(0.0, 1.0-center_offset/0.28)
    proximity = math.exp(-gap/105.0)
    same_column = overlap_ratio >= 0.10 or center_offset <= 0.19
    if not same_column or gap > 210:
        score = 0.0
    else:
        score = 0.44*proximity + 0.31*center_score + 0.25*min(1.0, overlap_ratio) + direction_bonus
        area_ratio = float(region.get("area_ratio") or 0)
        if area_ratio > 0.68: score -= 0.12
        if area_ratio < 0.008: score -= 0.08
        if region.get("kind") in ("embedded-image", "vector-drawing"): score += 0.04
        score = max(0.0, min(0.98, score))
    return {"score": round(score,4), "vertical_gap": round(gap,2),
            "horizontal_overlap": round(overlap_ratio,4), "center_offset": round(center_offset,4),
            "direction": direction}


def _raster(page: fitz.Page, dpi: int) -> tuple[np.ndarray, float]:
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    # Ignore paper texture and faint scan dust when estimating page occupancy.
    ink_ratio = float(np.mean(image < 190))
    return image, ink_ratio


def _ocr_page(page: fitz.Page, config: EngineConfig) -> dict:
    if not config.ocr_enabled:
        return {"status": "disabled", "text": "", "word_count": 0, "mean_confidence": None,
                "warning": "Selective OCR is disabled by configuration."}
    available, version_or_error = _tesseract_available(config.tesseract_cmd)
    if not available:
        return {"status": "unavailable", "text": "", "word_count": 0, "mean_confidence": None,
                "warning": f"Tesseract OCR is not available: {version_or_error}"}
    # First render a small thumbnail. Blank/near-blank pages are classified here
    # without paying for a high-resolution OCR render or invoking Tesseract.
    _, prefilter_ink = _raster(page, config.ocr_prefilter_dpi)
    if prefilter_ink < config.blank_ink_ratio:
        return {"status": "likely_blank", "text": "", "word_count": 0, "mean_confidence": None,
                "ink_ratio": round(prefilter_ink, 6), "prefilter_dpi": config.ocr_prefilter_dpi,
                "warning": "Low-resolution raster prefilter found a nearly blank page; high-resolution OCR skipped."}
    image, ink_ratio = _raster(page, config.ocr_dpi)
    if config.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd
    pil = Image.fromarray(image)
    try:
        data = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT, config="--psm 3")
    except Exception as exc:
        return {"status": "error", "text": "", "word_count": 0, "mean_confidence": None,
                "ink_ratio": round(ink_ratio, 6), "prefilter_ink_ratio": round(prefilter_ink, 6),
                "warning": str(exc)}
    words, confidences, boxes = [], [], []
    for i, token in enumerate(data.get("text", [])):
        token = _normalise(token)
        if not token:
            continue
        try:
            conf = float(data.get("conf", [])[i])
        except Exception:
            conf = -1.0
        words.append(token)
        if conf >= 0:
            confidences.append(conf)
        boxes.append({
            "text": token, "confidence": round(conf, 1),
            "bbox_px": [int(data["left"][i]), int(data["top"][i]),
                        int(data["left"][i] + data["width"][i]),
                        int(data["top"][i] + data["height"][i])],
            "block_num": int(data.get("block_num", [0])[i]),
            "par_num": int(data.get("par_num", [0])[i]),
            "line_num": int(data.get("line_num", [i])[i]),
            "word_num": int(data.get("word_num", [i])[i]),
        })
    mean_conf = statistics.mean(confidences) if confidences else None
    text = " ".join(words)
    if len(words) < 8 or (mean_conf is not None and mean_conf < 35):
        status = "likely_blank" if len(words) == 0 and prefilter_ink < 0.007 else "low_confidence"
    else:
        status = "ocr_candidate"
    return {
        "status": status, "text": text, "word_count": len(words),
        "mean_confidence": round(mean_conf, 1) if mean_conf is not None else None,
        "ink_ratio": round(ink_ratio, 6), "prefilter_ink_ratio": round(prefilter_ink, 6),
        "prefilter_dpi": config.ocr_prefilter_dpi, "words": boxes,
        "tesseract_version": version_or_error,
        "warning": "OCR is a recovery candidate only; compare symbols, row alignment and values to the source image.",
    }


def _grid_geometry(page: fitz.Page, dpi: int) -> dict:
    """Find long raster rules and a plausible table grid on scanned/foldout pages."""
    if cv2 is None:
        return {"status": "unavailable", "bbox": None, "vertical_rules": [], "horizontal_rules": []}
    image, _ = _raster(page, dpi)
    height, width = image.shape
    # Adaptive threshold preserves faint rules from old NASA photocopies.
    bw = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 31, 13)
    h_len = max(18, width // 55)
    v_len = max(18, height // 45)
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    vmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    hproj = np.sum(hmask > 0, axis=1)
    vproj = np.sum(vmask > 0, axis=0)
    hrows = np.where(hproj >= width * 0.12)[0]
    hp = _cluster(hrows, max(2, dpi / 80))
    if len(hp) < 2:
        return {"status": "no_grid", "bbox": None, "vertical_rules": [], "horizontal_rules": [],
                "vertical_rule_count": int(np.sum(vproj >= height * 0.09)), "horizontal_rule_count": len(hp)}

    # Find the largest rule-bounded region, not the whole page image.
    candidates = []
    for top_i, top in enumerate(hp[:-1]):
        for bottom in hp[top_i + 1:]:
            if bottom - top < height * 0.08:
                continue
            # Evaluate vertical-rule persistence only inside this horizontal band.
            # A 25% band-coverage requirement rejects letter stems and page fold marks
            # while retaining actual column rules on long foldout tables.
            band_vproj = np.sum(vmask[int(top):int(bottom)+1] > 0, axis=0)
            cols_px = np.where(band_vproj >= (bottom-top) * 0.25)[0]
            cross = _cluster(cols_px, max(2, dpi / 80))
            if len(cross) < 3:
                continue
            left, right = min(cross), max(cross)
            if right-left < width * 0.25:
                continue
            # Score broad, column-rich grid segments.
            # A true grid has long, persistent vertical separators across its
            # complete height. This rejects accidental unions of a table and a
            # nearby figure frame (a failure seen on technical report pages).
            band_height=max(1, int(bottom-top)+1)
            persistence=[float(band_vproj[int(x)])/band_height for x in cross]
            median_persistence=float(np.median(persistence)) if persistence else 0.0
            if median_persistence < 0.48:
                continue
            persistence_score=float(np.mean(persistence)) if persistence else 0.0
            score = (right-left) * (bottom-top) * min(len(cross), 45) * (persistence_score ** 3)
            candidates.append((score, [left, top, right, bottom], cross, top, bottom))
    if not candidates:
        return {"status": "no_bounded_grid", "bbox": None, "vertical_rules": [], "horizontal_rules": [],
                "vertical_rule_count": int(np.sum(vproj >= height * 0.09)), "horizontal_rule_count": len(hp)}
    _, box_px, cols_px, top_px, bottom_px = max(candidates, key=lambda x: x[0])
    # Keep the detected horizontal strokes inside the selected grid region.
    rows_px = [y for y in hp if top_px - 2 <= y <= bottom_px + 2]
    # Transform pixels to PDF points.
    sx, sy = page.rect.width / width, page.rect.height / height
    bbox_pt = [box_px[0]*sx, box_px[1]*sy, box_px[2]*sx, box_px[3]*sy]
    return {
        "status": "grid_candidate", "bbox": [round(x, 2) for x in bbox_pt],
        "vertical_rules": [round(x*sx, 2) for x in cols_px],
        "horizontal_rules": [round(y*sy, 2) for y in rows_px],
        "vertical_rule_count": len(cols_px), "horizontal_rule_count": len(rows_px),
        "render_dpi": dpi,
    }


def _native_words(page: fitz.Page) -> list[dict]:
    out = []
    try:
        for w in page.get_text("words", sort=True):
            if len(w) < 5:
                continue
            x0, y0, x1, y1, token = w[:5]
            token = _normalise(token)
            if token:
                out.append({"text": token, "bbox": [float(x0), float(y0), float(x1), float(y1)],
                            "source": "native_pdf_text", "confidence": None})
    except Exception:
        pass
    return out


def _ocr_words_as_points(ocr: dict, page: fitz.Page, dpi: int) -> list[dict]:
    out = []
    if not ocr.get("words"):
        return out
    # Pixel dimensions are exactly page points * dpi / 72 (PyMuPDF render).
    scale = dpi / 72.0
    for w in ocr["words"]:
        x0, y0, x1, y1 = w["bbox_px"]
        out.append({"text": w["text"], "bbox": [x0/scale, y0/scale, x1/scale, y1/scale],
                    "source": "tesseract_ocr", "confidence": w.get("confidence")})
    return out


def _word_row_groups(words: list[dict], y0: float, y1: float, tolerance: float = 2.8) -> list[list[dict]]:
    subset = [w for w in words if y0 <= (w["bbox"][1]+w["bbox"][3])/2 <= y1]
    subset.sort(key=lambda w: ((w["bbox"][1]+w["bbox"][3])/2, w["bbox"][0]))
    groups: list[list[dict]] = []
    centers: list[float] = []
    for word in subset:
        yc = (word["bbox"][1] + word["bbox"][3]) / 2
        if not groups or abs(yc-centers[-1]) > tolerance:
            groups.append([word]); centers.append(yc)
        else:
            groups[-1].append(word)
            centers[-1] = sum((x["bbox"][1]+x["bbox"][3])/2 for x in groups[-1]) / len(groups[-1])
    return groups



def _caption_column_bounds(page: fitz.Page, caption_bbox: list[float] | None) -> tuple[float, float] | None:
    """Infer a caption's text column from native text-block centers.

    Old technical reports are frequently two-column. The previous word-grid
    recovery pooled words across both columns, causing nearby prose and an
    adjacent table to be mixed into one matrix. This helper only narrows when
    the page has a clear, well-supported column gap; otherwise it leaves the
    page width unchanged.
    """
    if not caption_bbox:
        return None
    try:
        page_width = float(page.rect.width)
        caption_center = (float(caption_bbox[0]) + float(caption_bbox[2])) / 2.0
        blocks = []
        for block in page.get_text("blocks"):
            if len(block) < 5 or not str(block[4]).strip():
                continue
            x0, y0, x1, y1 = map(float, block[:4])
            width = x1 - x0
            if width <= 0 or width > page_width * 0.55 or y1 <= y0:
                continue
            blocks.append((x0, x1, (x0 + x1) / 2.0))
        centers = sorted((item[2], item) for item in blocks)
        if len(centers) < 4:
            return None
        gaps = [(centers[i+1][0] - centers[i][0], i) for i in range(len(centers)-1)]
        gap, split_i = max(gaps, default=(0.0, -1))
        if gap < page_width * 0.17:
            return None
        left_group = [x[1] for x in centers[:split_i+1]]
        right_group = [x[1] for x in centers[split_i+1:]]
        if len(left_group) < 2 or len(right_group) < 2:
            return None
        left_center = statistics.mean(x[2] for x in left_group)
        right_center = statistics.mean(x[2] for x in right_group)
        chosen = left_group if abs(caption_center-left_center) <= abs(caption_center-right_center) else right_group
        x0 = max(0.0, min(x[0] for x in chosen) - 5.0)
        x1 = min(page_width, max(x[1] for x in chosen) + 5.0)
        # Avoid constraining a full-width table caption to one column.
        if float(caption_bbox[2]) - float(caption_bbox[0]) > page_width * 0.55:
            return None
        return (x0, x1) if x1 - x0 >= page_width * 0.25 else None
    except Exception:
        return None


def _caption_adjacent_table_candidate(page: fitz.Page, caption: str, caption_bbox: list[float] | None,
                                      filename: str, document_id: str, page_no: int,
                                      printed: str | None) -> dict | None:
    """Recover a conservative row/column candidate from native word geometry near a caption.

    This path is intended for tables without persistent raster rules. It builds
    columns from the nearest multi-column header row and retains blank cells.
    It is a candidate only: merged headers and spanning cells are not inferred.
    """
    if not caption_bbox:
        return None
    words = _native_words(page)
    if len(words) < 8:
        return None
    cap = fitz.Rect(caption_bbox)
    column_bounds = _caption_column_bounds(page, caption_bbox)
    if column_bounds:
        col_x0, col_x1 = column_bounds
        words = [w for w in words if col_x0 <= (float(w["bbox"][0]) + float(w["bbox"][2])) / 2.0 <= col_x1]
        if len(words) < 8:
            return None
    row_centres = _cluster([(w["bbox"][1] + w["bbox"][3]) / 2 for w in words], 8.0)
    rows = []
    for centre in row_centres:
        band = [w for w in words if abs((w["bbox"][1] + w["bbox"][3]) / 2 - centre) <= 4.0]
        if not band:
            continue
        band.sort(key=lambda w: w["bbox"][0])
        rows.append({"y": centre, "words": band})
    rows.sort(key=lambda r: r["y"])

    def table_side(direction: str) -> tuple[list[dict], float]:
        selected = []
        edge = cap.y0 if direction == "above" else cap.y1
        sequence = sorted(rows, key=lambda r: r["y"], reverse=(direction == "above"))
        for row in sequence:
            top = min(w["bbox"][1] for w in row["words"])
            bottom = max(w["bbox"][3] for w in row["words"])
            if direction == "above":
                if bottom > edge + 1:
                    continue
                gap = edge - bottom
                if gap > 38:
                    break
                edge = top
            else:
                if top < edge - 1:
                    continue
                gap = top - edge
                if gap > 38:
                    break
                edge = bottom
            selected.append(row)
        selected.sort(key=lambda r: r["y"])
        if not selected:
            return [], 0.0
        populated = [len(r["words"]) for r in selected]
        multiword_rows = sum(1 for n in populated if n >= 4)
        word_total = sum(populated)
        xmin = min(w["bbox"][0] for r in selected for w in r["words"])
        xmax = max(w["bbox"][2] for r in selected for w in r["words"])
        spread = (xmax - xmin) / max(1.0, page.rect.width)
        score = multiword_rows * 8 + min(word_total, 80) * 0.22 + spread * 8 + min(len(selected), 12) * 0.4
        return selected, score

    above, above_score = table_side("above")
    below, below_score = table_side("below")
    selected = above if above_score >= below_score else below
    selected_score = max(above_score, below_score)
    if len(selected) < 2 or selected_score < 10:
        return None

    # Header candidate: a compact line with 2–8 distinct text anchors and wide
    # horizontal spread. Avoid a full paragraph or long body-data row.
    header_candidates = []
    for row in selected:
        tokens = [w for w in row["words"] if re.search(r"[A-Za-z]", w["text"]) and len(w["text"]) >= 2]
        if not 2 <= len(tokens) <= 8:
            continue
        xs = sorted((w["bbox"][0] + w["bbox"][2]) / 2 for w in tokens)
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        if not gaps:
            continue
        # A broad header row has multiple cells separated by a real column gutter.
        groups = []
        current = [tokens[0]]
        for prev, nxt in zip(tokens, tokens[1:]):
            prev_c = (prev["bbox"][0] + prev["bbox"][2]) / 2
            next_c = (nxt["bbox"][0] + nxt["bbox"][2]) / 2
            if next_c - prev_c >= max(38.0, page.rect.width * 0.055):
                groups.append(current)
                current = [nxt]
            else:
                current.append(nxt)
        groups.append(current)
        if 2 <= len(groups) <= 12:
            span = (max(xs) - min(xs)) / max(1.0, page.rect.width)
            alpha_ratio = sum(1 for w in tokens if re.fullmatch(r"[A-Za-z][A-Za-z-]{1,30}", w["text"])) / max(1, len(tokens))
            math_ratio = sum(1 for w in tokens if re.search(r"[=+*/^_0-9]", w["text"])) / max(1, len(tokens))
            # Prefer a compact, text-only header row over a later numerical/data row.
            header_score = len(groups) * 2 + span + alpha_ratio * 7 - math_ratio * 8 - len(tokens) * 0.02
            header_candidates.append((header_score, row, groups))
    def single_column_fallback() -> dict | None:
        # Some NASA coefficient tables are visually one-column lists of
        # mathematical terms. Recover only a sustained sequence of data-like
        # baselines; nearby prose alone is never sufficient.
        def data_rows(rows_in: list[dict]) -> list[dict]:
            selected_data=[]
            prose_words={"the","and","of","to","is","are","for","all","taken","base","from","with","this","that","which","when","where","these","those","equation","tests"}
            for row in rows_in:
                row_text=_normalise(" ".join(w["text"] for w in row["words"]))
                alpha=[x.lower() for x in re.findall(r"[A-Za-z]{2,}",row_text)]
                digits=len(re.findall(r"\d",row_text))
                has_operator=bool(re.search(r"[=+*/^_\-]",row_text))
                prose_hits=sum(1 for x in alpha if x in prose_words)
                if has_operator and (digits>=1 or len(alpha)<=3) and prose_hits<=2:
                    selected_data.append(row)
                elif digits>=3 and len(alpha)<=3 and prose_hits<=1:
                    selected_data.append(row)
            return selected_data

        below_data=data_rows(below)
        above_data=data_rows(above)
        if len(below_data)>=5 and len(below_data)>=len(above_data)+2:
            chosen_data=below_data; data_side="below_caption"
        elif len(above_data)>=5 and len(above_data)>=len(below_data)+2:
            chosen_data=above_data; data_side="above_caption"
        else:
            return None
        matrix=[]; cells=[]; all_words=[]
        for row in chosen_data:
            ordered=sorted(row["words"],key=lambda w:w["bbox"][0])
            value=_normalise(" ".join(w["text"] for w in ordered))
            if not value: continue
            matrix.append([value]); boxes=[w["bbox"] for w in ordered]; all_words.extend(ordered)
            cell_bbox=[round(min(b[0] for b in boxes),2),round(min(b[1] for b in boxes),2),
                       round(max(b[2] for b in boxes),2),round(max(b[3] for b in boxes),2)]
            cells.append({"row_index":len(matrix)-1,"column_index":0,"text":value,"bbox":cell_bbox,
                          "source":"native_pdf_words","cell_status":"candidate_unverified"})
        if len(matrix)<5 or not all_words:
            return None
        bbox=[round(min(w["bbox"][0] for w in all_words),2),round(min(w["bbox"][1] for w in all_words),2),
              round(max(w["bbox"][2] for w in all_words),2),round(max(w["bbox"][3] for w in all_words),2)]
        return {
            "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{document_id}|table-single-column-list|{page_no}|{caption}|{bbox}")),
            "kind":"table","document_id":document_id,"source_filename":filename,
            "pdf_page_number":page_no,"printed_page_number":printed,
            "caption":caption,"table_number":None,"caption_bbox":_bbox(cap),"bbox":bbox,
            "rows":matrix,"header_rows":[],"cells":cells,"row_count":len(matrix),"column_count":1,
            "cell_count":len(matrix),"empty_cell_count":0,"cell_bbox_coverage":1.0,
            "nonempty_cell_ratio":1.0,"extraction_method":"caption-adjacent-single-column-math-rows",
            "confidence":0.52,"confidence_band":"low",
            "confidence_reason":"caption-adjacent sequence of math/data-like native text baselines; single-column layout inferred",
            "confidence_kind":"heuristic_layout_score_not_probability",
            "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
            "review_required":True,"review_priority":"high",
            "warnings":["Single-column mathematical row sequence inferred from nearby native text; compare every row and symbol with the source page.",
                        "This may be a coefficient list or a displayed multi-line expression; column semantics are not certified.",
                        "Machine confidence is a triage score, not a probability or human verification."],
            "table_context_region":{"side":data_side,"candidate_rows":len(matrix),"header_anchor_count":1,
                                    "context_score":round(max(below_score,above_score),3)}
        }

    if not header_candidates:
        return single_column_fallback()
    _, header_row, header_groups = max(header_candidates, key=lambda x: x[0])
    selected_above = above_score >= below_score
    caption_edge = cap.y0 if selected_above else cap.y1
    if abs(float(header_row["y"]) - float(caption_edge)) > 160:
        # A body paragraph above the caption may contain column-like anchors.
        # Try the independent one-column data-sequence path before rejecting.
        return single_column_fallback()
    centres = [statistics.mean((w["bbox"][0] + w["bbox"][2]) / 2 for w in group) for group in header_groups]
    centres.sort()
    if len(centres) < 2:
        return None
    boundaries = [(a + b) / 2 for a, b in zip(centres, centres[1:])]
    x_edges = [0.0, *boundaries, page.rect.width]

    body_rows = [r for r in selected if r["y"] >= header_row["y"] - 1]
    matrix, cells = [], []
    for ri, row in enumerate(body_rows):
        content = [[] for _ in centres]
        cell_boxes = [[] for _ in centres]
        for word in row["words"]:
            cx = (word["bbox"][0] + word["bbox"][2]) / 2
            ci = min(range(len(centres)), key=lambda i: abs(cx - centres[i]))
            content[ci].append(word["text"])
            cell_boxes[ci].append(word["bbox"])
        row_values = [" ".join(v).strip() for v in content]
        matrix.append(row_values)
        for ci, value in enumerate(row_values):
            boxes = cell_boxes[ci]
            cell_bbox = None if not boxes else [round(min(b[0] for b in boxes), 2), round(min(b[1] for b in boxes), 2),
                                                 round(max(b[2] for b in boxes), 2), round(max(b[3] for b in boxes), 2)]
            cells.append({"row_index": ri, "column_index": ci, "text": value, "bbox": cell_bbox,
                          "source": "native_pdf_words", "cell_status": "candidate_unverified"})
    if len(matrix) < 2 or len(centres) < 2:
        return None
    all_words = [w for row in body_rows for w in row["words"]]
    bbox = [round(min(w["bbox"][0] for w in all_words), 2), round(min(w["bbox"][1] for w in all_words), 2),
            round(max(w["bbox"][2] for w in all_words), 2), round(max(w["bbox"][3] for w in all_words), 2)]
    nonempty = sum(bool(x) for row in matrix for x in row)
    total = max(1, len(matrix) * len(centres))
    density = nonempty / total
    conf = min(0.69, 0.42 + 0.07 * min(3, len(centres)) + 0.025 * min(4, len(matrix)) + 0.08 * density)
    return {
        "asset_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}|table-caption-layout|{page_no}|{caption}|{bbox}")),
        "kind": "table", "document_id": document_id, "source_filename": filename,
        "pdf_page_number": page_no, "printed_page_number": printed,
        "caption": caption, "table_number": None, "caption_bbox": _bbox(cap), "bbox": bbox,
        "rows": matrix, "header_rows": [matrix[0]], "cells": cells,
        "row_count": len(matrix), "column_count": len(centres), "cell_count": total,
        "empty_cell_count": total - nonempty, "cell_bbox_coverage": sum(1 for c in cells if c["bbox"]) / total,
        "nonempty_cell_ratio": round(density, 4), "extraction_method": "caption-adjacent-native-word-columns",
        "confidence": round(conf, 3), "confidence_band": "medium" if conf >= 0.58 else "low",
        "confidence_reason": "caption-adjacent word geometry with inferred header anchors; no persistent table grid",
        "confidence_kind": "heuristic_layout_score_not_probability",
        "status": "machine_candidate_unverified", "human_verified": False, "evidence_eligible": False,
        "review_required": True, "review_priority": "high",
        "warnings": ["Rows and columns are inferred from caption-adjacent native word geometry; compare every cell against the original page.",
                     "Merged/vertically spanned cells and multi-page continuation alignment are not automatically normalized.",
                     "Blank cells are retained and are not interpreted as zero or missing values.",
                     "Machine confidence is a triage score, not a probability or human verification."],
        "table_context_region": {"side": "above_caption" if selected_above else "below_caption",
                                  "candidate_rows": len(body_rows), "header_anchor_count": len(centres),
                                  "header_to_caption_gap": round(abs(float(header_row["y"]) - float(caption_edge)), 2),
                                  "context_score": round(selected_score, 3)},
    }


def _caption_table_context_bbox(page: fitz.Page, caption: str, caption_bbox: list[float] | None) -> list[float] | None:
    """Return the caption-adjacent dense text region so table formula text is not emitted as equations/figures."""
    if not caption_bbox:
        return None
    candidate = _caption_adjacent_table_candidate(page, caption, caption_bbox, "", "0" * 64, 1, None)
    return candidate.get("bbox") if candidate else None

def _assign_words_to_grid(words: list[dict], grid: dict, page: fitz.Page, dpi: int) -> dict | None:
    if grid.get("status") != "grid_candidate":
        return None
    x0, y0, x1, y1 = grid["bbox"]
    columns = sorted(grid["vertical_rules"])
    if len(columns) < 3:
        return None
    # Add the outer edges when the printed rule does not align with the detected page edge.
    if columns[0] > x0 + 4: columns.insert(0, x0)
    if columns[-1] < x1 - 4: columns.append(x1)
    groups = _word_row_groups(words, y0+1, y1-1, tolerance=3.0)
    rows = []
    for group in groups:
        cells = [ [] for _ in range(len(columns)-1) ]
        for w in sorted(group, key=lambda a:a["bbox"][0]):
            wx = (w["bbox"][0]+w["bbox"][2])/2
            col = next((i for i in range(len(columns)-1) if columns[i] <= wx < columns[i+1]), None)
            if col is not None:
                cells[col].append(w["text"])
        values = [" ".join(c).strip() for c in cells]
        nonempty = sum(bool(v) for v in values)
        if nonempty >= 1:
            rows.append({"y": round(sum((w["bbox"][1]+w["bbox"][3])/2 for w in group)/len(group),2),
                         "values": values, "words": len(group)})
    if len(rows) < 3:
        return None
    # Keep every column bounded by a detected vertical rule. A column may be
    # intentionally blank throughout a page segment; deleting it shifts data
    # into the wrong scientific fields.
    active = list(range(len(columns)-1))
    if len(active) < 2:
        return None
    matrix = [[r["values"][i] for i in active] for r in rows]
    nonempty = sum(bool(v) for row in matrix for v in row)
    cell_total = len(matrix) * len(active)
    empty = cell_total - nonempty
    # Score table structure; blank cells lower confidence but are never populated by inference.
    row_support = sum(1 for row in matrix if sum(bool(v) for v in row) >= 2) / max(1, len(matrix))
    density = nonempty / max(1, cell_total)
    geometry_score = min(1.0, (len(columns)-1)/12) * min(1.0, len(rows)/8)
    confidence = max(0.15, min(0.92, 0.35 + .25*row_support + .20*geometry_score + .15*min(1,density/.35)))
    cell_records = []
    # Bboxes for text-bearing cells are based on the nearest column edges and row-band midpoints.
    row_centers = [r["y"] for r in rows]
    row_edges = [y0] + [(row_centers[i]+row_centers[i+1])/2 for i in range(len(row_centers)-1)] + [y1]
    for ri, row in enumerate(matrix):
        for ci, value in enumerate(row):
            source_ci = active[ci]
            cell_records.append({
                "row_index": ri, "column_index": ci, "text": value,
                "bbox": [round(columns[source_ci],2), round(row_edges[ri],2),
                         round(columns[source_ci+1],2), round(row_edges[ri+1],2)],
                "bbox_kind": "grid-column-and-row-band-estimate",
                "verification_status": "unverified",
            })
    return {
        "rows": matrix, "headers_candidate": matrix[0] if matrix else [],
        "cell_count": cell_total, "empty_cell_count": empty,
        "cell_bbox_coverage": 1.0, "nonempty_cell_ratio": round(density,4),
        "row_support": round(row_support,4), "columns": len(active), "row_count": len(matrix),
        "confidence": round(confidence,3), "bbox": grid["bbox"], "cells": cell_records,
        "extraction_method": "opencv-raster-grid-plus-native-word-baselines",
        "warnings": [
            "Row baselines were reconstructed from text geometry between detected vertical rules.",
            "Merged headers, vertically spanned labels, wrapped cells and continuation alignment remain unverified.",
            "Every grid-supported column is retained even when all its cells are blank on this page segment.",
            "Empty cells are retained as empty; the engine does not invent missing values.",
            "Cell bboxes are geometry candidates and are not human-verified.",
        ],
    }


def _pymupdf_tables(page: fitz.Page) -> list[dict]:
    out = []
    if not hasattr(page, "find_tables"):
        return out
    methods = [
        ("pymupdf-lines", {}),
        ("pymupdf-text", {"strategy": "text", "min_words_vertical": 3, "min_words_horizontal": 1}),
    ]
    for name, kwargs in methods:
        try:
            finder = page.find_tables(**kwargs)
            for table in finder.tables:
                matrix = table.extract() or []
                if len(matrix) < 3 or max([len(r) for r in matrix] or [0]) < 2:
                    continue
                width = max(len(r) for r in matrix)
                padded = [[_normalise(v) for v in (r + [""]*(width-len(r)))] for r in matrix]
                nonempty = sum(bool(v) for row in padded for v in row)
                density = nonempty/max(1,len(padded)*width)
                if nonempty < 8 or density < 0.04:
                    continue
                out.append({"engine":name,"bbox":_bbox(table.bbox),"rows":padded,
                            "row_count":len(padded),"columns":width,"nonempty_cell_ratio":round(density,4),
                            "cell_count":len(padded)*width})
            if out:
                break
        except Exception:
            continue
    return out


def _pdfplumber_tables(pdf_page) -> list[dict]:
    out = []
    if pdf_page is None:
        return out
    settings_list = [
        ("pdfplumber-lines", {"vertical_strategy":"lines","horizontal_strategy":"lines"}),
        ("pdfplumber-text", {"vertical_strategy":"text","horizontal_strategy":"text",
                              "min_words_vertical":3,"min_words_horizontal":1}),
    ]
    for name, settings in settings_list:
        try:
            for table in pdf_page.find_tables(table_settings=settings):
                matrix = table.extract() or []
                if len(matrix) < 3 or max([len(r) for r in matrix] or [0]) < 2:
                    continue
                width=max(len(r) for r in matrix)
                matrix=[[_normalise(v) for v in (r+[""]*(width-len(r)))] for r in matrix]
                nonempty=sum(bool(v) for row in matrix for v in row)
                density=nonempty/max(1,len(matrix)*width)
                if nonempty < 8 or density < 0.04:
                    continue
                out.append({"engine":name,"bbox":_bbox(table.bbox),"rows":matrix,
                            "row_count":len(matrix),"columns":width,"nonempty_cell_ratio":round(density,4),
                            "cell_count":len(matrix)*width})
            if out:
                break
        except Exception:
            continue
    return out


def _matrix_similarity(a: list[list[str]], b: list[list[str]]) -> float:
    def flat(m): return [_normalise(x).lower() for row in m for x in row if _normalise(x)]
    aa, bb = flat(a), flat(b)
    if not aa or not bb: return 0.0
    sa, sb = set(aa), set(bb)
    return len(sa & sb) / max(1, len(sa | sb))


def _table_confidence(grid_table: dict | None, engines: list[dict]) -> tuple[float,str]:
    if grid_table:
        # Geometry alone can never yield a high confidence rating. We cap it
        # below the high band unless a second independent engine agrees.
        base = 0.35 + 0.12*min(1,grid_table["row_support"]) + 0.08*min(1,grid_table["columns"]/8)
        engine_agreement = 0.0
        for eng in engines:
            if _iou(grid_table.get("bbox"),eng.get("bbox")) >= .5:
                engine_agreement=max(engine_agreement,_matrix_similarity(grid_table["rows"],eng["rows"]))
        if engine_agreement >= 0.60:
            base += 0.20*engine_agreement
            return min(.90,base),"raster-grid and PDF table engine overlap with cell-text agreement"
        if engine_agreement > 0:
            base += 0.06*engine_agreement
            return min(.72,base),"raster-grid and PDF table engine overlap but cell-text agreement is limited"
        return min(.68,base),"raster-grid structure only; no independent engine agreement"
    if len(engines)>=2:
        pair_scores=[]
        for i in range(len(engines)):
            for j in range(i+1,len(engines)):
                if _iou(engines[i].get("bbox"),engines[j].get("bbox"))>.5:
                    pair_scores.append(_matrix_similarity(engines[i]["rows"],engines[j]["rows"]))
        if pair_scores:
            return min(.9,.48+.35*max(pair_scores)),"independent PDF table engines agree partially"
    if engines:
        return .48,"single-engine table candidate"
    return .0,"no structured table engine succeeded"


def _detect_equations(page: fitz.Page, doc_id: str, filename: str, page_no: int,
                      printed: str | None, excluded_boxes: list[list[float]] | None = None) -> list[dict]:
    """Detect display-equation candidates; preserve span geometry and never synthesize LaTeX."""
    out=[]
    excluded_boxes=excluded_boxes or []
    try:
        data=page.get_text("dict")
        prose_markers={"where","therefore","however","because","which","these","this","the","and","with","from","defined","obtained","parameter","ratio","pressure","chamber","combustion","coefficients","coefficient","frequency","diameter","median","conductivity","function","velocity","temperature","area","number","value","results","were","increased","operation","sensitive","maximum","minimum","horizontal","vertical","unsymmetrical","percent","propellant","like","stability","experience","review","summary","since","when","then","that","for","is","as","of","to"}
        # Some PDF generators put a displayed formula and its right-aligned
        # equation number in adjacent text blocks. Index only isolated number
        # lines first; a nearby math block can then be linked conservatively.
        standalone_eq_numbers=[]
        for number_block_index, number_block in enumerate(data.get("blocks",[])):
            if number_block.get("type")!=0:
                continue
            for number_line_index, number_line in enumerate(number_block.get("lines",[])):
                number_line_text=_normalise("".join(str(x.get("text", "")) for x in number_line.get("spans",[])))
                number_match=STANDALONE_EQUATION_NUMBER_RE.fullmatch(number_line_text)
                if not number_match:
                    continue
                number_bbox=_bbox(number_line.get("bbox"))
                if number_bbox:
                    standalone_eq_numbers.append({
                        "block_index":number_block_index,"line_index":number_line_index,
                        "number":number_match.group("number"),"text":number_line_text,"bbox":number_bbox,
                    })
        used_adjacent_number_lines=set()
        for block_index, block in enumerate(data.get("blocks",[])):
            if block.get("type")!=0: continue
            block_lines=block.get("lines",[])
            # Many older technical PDFs position equation numerals, fractions,
            # superscripts and the equation label as separate text lines within
            # one PDF text block. Preserve that layout as one raw, review-only
            # candidate rather than indexing each fragment as a separate equation.
            line_texts=[_normalise("".join(str(x.get("text","")) for x in line.get("spans",[]))) for line in block_lines]
            block_text=_normalise(" ".join(x for x in line_texts if x))
            block_eq_label=re.search(r"(?i)\b(?:eq(?:uation)?\.?)[ ]*\(?[0-9]+(?:\.[0-9]+)*(?:-{1,2}[0-9]+[a-z]?)?\)?",block_text)
            block_eqno=block_eq_label or EQUATION_NUMBER_ANY_RE.search(block_text) or EQUATION_NUMBER_TOLERANT_RE.search(block_text)
            block_spans=[(li,span) for li,line in enumerate(block_lines) for span in line.get("spans",[]) if str(span.get("text"," ")).strip()]
            block_words=re.findall(r"[A-Za-z]{2,}",block_text)
            block_word_set={x.lower() for x in block_words}
            block_symbols=len(re.findall(r"[≈≃≅≡∝≤≥±×÷∫∑√∂∆∇→↔∞*/^⋅·⊗⊕]",block_text))
            block_math_ops=len(re.findall(r"[=+\-−*/^_∫∑√≤≥±×÷]",block_text))
            block_bbox=None
            if block_spans:
                span_boxes=[fitz.Rect(x.get("bbox",(0,0,0,0))) for _,x in block_spans if x.get("bbox")]
                if span_boxes:
                    u=span_boxes[0]
                    for rect in span_boxes[1:]: u |= rect
                    block_bbox=_bbox(u)
            adjacent_number=None
            if not block_eqno and block_bbox and MATH_RE.search(block_text) and block_math_ops>=2:
                bx0,by0,bx1,by1=block_bbox
                possible=[]
                for number_line in standalone_eq_numbers:
                    key=(number_line["block_index"],number_line["line_index"])
                    if key in used_adjacent_number_lines or number_line["block_index"]==block_index:
                        continue
                    nx0,ny0,nx1,ny1=number_line["bbox"]
                    vertical_gap=ny0-by1
                    horizontal_gap=max(0.0,bx0-nx1,nx0-bx1)
                    if -2.0 <= vertical_gap <= 18.0 and horizontal_gap <= page.rect.width*0.12:
                        possible.append((vertical_gap+horizontal_gap*0.08,number_line))
                if possible:
                    _, adjacent_number=min(possible,key=lambda x:x[0])
                    used_adjacent_number_lines.add((adjacent_number["block_index"],adjacent_number["line_index"]))
            first_token_match=re.match(r"[A-Za-zΑ-Ωα-ω_0-9]+", block_text)
            first_token=first_token_match.group(0).lower() if first_token_match else ""
            math_function_start={"tanh","sinh","cosh","log","ln","exp","sqrt","sin","cos"}
            math_like_start=bool(first_token and (re.search(r"[_0-9]",first_token) or len(first_token)<=1 or first_token in math_function_start)) or bool(re.match(r"^\s*[\(\[\{√∫∑]",block_text))
            block_is_joinable=bool(
                len(block_lines)>=2 and (block_eqno or adjacent_number) and MATH_RE.search(block_text) and
                2<=len(block_spans)<=90 and len(block_words)<=18 and
                len(block_word_set & prose_markers)<=1 and math_like_start and block_math_ops>=2 and
                len(block_text)<=520 and block_bbox and
                not any(_overlap_fraction(block_bbox,b)>=0.72 for b in excluded_boxes if b)
            )
            if block_is_joinable:
                eq_number=(block_eqno.group(0).strip("()[] ") if block_eqno else adjacent_number["number"])
                eq_number_suspect=bool(re.search(r"--|[A-Z]$", eq_number))
                joined_text=block_text
                if adjacent_number:
                    joined_text=_normalise(f"{block_text} {adjacent_number['text']}")
                span_trace=[]
                for line_index,span in block_spans:
                    span_trace.append({"text":span.get("text",""),"font":span.get("font"),
                        "size":round(float(span.get("size",0)),2),"flags":span.get("flags",0),
                        "bbox":_bbox(span.get("bbox")),
                        "origin":[round(float(v),2) for v in span.get("origin",[])[:2]] if span.get("origin") else None,
                        "source_line_index":line_index,"source_text_block_index":block_index})
                if adjacent_number:
                    number_block=data.get("blocks",[])[adjacent_number["block_index"]]
                    number_line=number_block.get("lines",[])[adjacent_number["line_index"]]
                    for span in number_line.get("spans",[]):
                        span_trace.append({"text":span.get("text",""),"font":span.get("font"),
                            "size":round(float(span.get("size",0)),2),"flags":span.get("flags",0),
                            "bbox":_bbox(span.get("bbox")),
                            "origin":[round(float(v),2) for v in span.get("origin",[])[:2]] if span.get("origin") else None,
                            "source_line_index":adjacent_number["line_index"],
                            "source_text_block_index":adjacent_number["block_index"],
                            "associated_equation_number":True})
                suspect,suspect_reasons=_native_text_suspect(joined_text)
                candidate_bbox=list(block_bbox)
                if adjacent_number:
                    candidate_bbox=[round(min(block_bbox[0],adjacent_number["bbox"][0]),2),
                                    round(min(block_bbox[1],adjacent_number["bbox"][1]),2),
                                    round(max(block_bbox[2],adjacent_number["bbox"][2]),2),
                                    round(max(block_bbox[3],adjacent_number["bbox"][3]),2)]
                out.append({
                    "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|equation-block|{page_no}|{candidate_bbox}|{joined_text}")),
                    "kind":"equation","source_filename":filename,"document_id":doc_id,
                    "pdf_page_number":page_no,"printed_page_number":printed,
                    "raw_text":joined_text,"equation_number":eq_number,"bbox":candidate_bbox,
                    "span_trace":span_trace,"math_symbol_count":block_symbols,
                    "unicode_math_mark_count":len(re.findall(r"[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼ᵢⱼₐₑₜₚₙₘᵣᵥα-ωΑ-Ω]",block_text)),
                    "math_operator_count":block_math_ops,"alpha_token_count":len(block_words),
                    "native_text_quality":"suspect" if suspect else "clean",
                    "native_text_warnings":suspect_reasons,"display_equation_hint":True,
                    "transcription_status":"multiline_block_joined_raw",
                    "source_pdf_text_block_index":block_index,"source_text_line_count":len(block_lines)+(1 if adjacent_number else 0),
                    "associated_equation_number_bbox":adjacent_number["bbox"] if adjacent_number else None,
                    "equation_number_association_method":"adjacent_standalone_line_geometry" if adjacent_number else "same_text_block",
                    "confidence":0.52,"confidence_band":"low",
                    "confidence_kind":"heuristic_triage_score_not_probability",
                    "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
                    "review_required":True,"review_priority":"high",
                    "equation_number_suspect":eq_number_suspect,
                    "warnings":["The PDF text layer splits this displayed equation across multiple positioned lines/spans.",
                                "The raw block join preserves source spans but does not reconstruct 2-D mathematical layout or certify symbol order.",
                                "Inspect the original page crop; no LaTeX or missing symbol is synthesized."]+
                               (["The equation identifier contains OCR-confusable punctuation/case; the source reading is retained and requires visual verification."] if eq_number_suspect else [])+
                               (["Equation number was associated from a nearby standalone line by geometry; verify that it belongs to this expression."] if adjacent_number else [])+
                               (["Native text corruption indicators were detected."] if suspect else [])
                })
                continue
            for line in block_lines:
                spans=line.get("spans",[])
                normalized=_normalise("".join(str(x.get("text","")) for x in spans))
                if not normalized or not MATH_RE.search(normalized): continue
                bbox=_bbox(line.get("bbox"))
                # Never classify a line inside a detected table as a standalone equation.
                # A small line fully inside a large table has low IoU; use line-area
                # containment so table values do not become standalone equations.
                if bbox and any(_overlap_fraction(bbox, b) >= 0.72 for b in excluded_boxes if b):
                    continue
                eq_label=re.search(r"(?i)\b(?:eq(?:uation)?\.?)[ ]*\(?[0-9]+(?:\.[0-9]+)*\)?", normalized)
                eqno=eq_label or EQUATION_NUMBER_RE.search(normalized) or EQUATION_NUMBER_TOLERANT_RE.search(normalized)
                symbols=len(re.findall(r"[≈≃≅≡∝≤≥±×÷∫∑√∂∆∇→↔∞*/^⋅·⊗⊕]",normalized))
                math_ops=len(re.findall(r"[=+\-−*/^_∫∑√≤≥±×÷]",normalized))
                equals_count=normalized.count("=")
                words=re.findall(r"[A-Za-z]{2,}",normalized)
                unicode_math_marks=len(re.findall(r"[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼ᵢⱼₐₑₜₚₙₘᵣᵥα-ωΑ-Ω]", normalized))
                word_set={x.lower() for x in words}
                lhs=normalized.split("=",1)[0].strip() if "=" in normalized else ""
                rhs=normalized.rsplit("=",1)[-1] if "=" in normalized else normalized
                rhs_words=re.findall(r"[A-Za-z]{3,}",rhs)
                # Figure/table legends often define a symbol in words (for
                # example, `delta = Displacement thickness`). These are useful
                # annotations but not standalone scientific equations.
                single_symbol_lhs = bool(re.fullmatch(r"(?:[A-Za-zΑ-Ωα-ω∆∇δθ][A-Za-z0-9_'*]*)|(?:[0-9]{1,2})", lhs))
                uppercase_label_lhs = bool(re.fullmatch(r"[A-Z][A-Z0-9 -]{3,60}", lhs.strip()))
                rhs_is_plain_definition = bool(re.fullmatch(r"[A-Za-z][A-Za-z -]{2,70}", rhs.strip()))
                # All-caps multiword labels with a value (e.g. MIXTURE RATIO=2.80)
                # are normally annotations inside a plot/photograph, not governing
                # equations. Keep them in page text and figure crops, not the formula index.
                if uppercase_label_lhs and not eqno and symbols == 0 and equals_count == 1 and math_ops <= 1:
                    continue
                if single_symbol_lhs and rhs_is_plain_definition and not eqno and symbols == 0 and unicode_math_marks == 0:
                    continue
                # Isolated one-symbol scalar values (R^2=0.592, S_e=0.278,
                # X=0) are usually reported metrics or boundary conditions,
                # not standalone governing equations. The surrounding native
                # text remains searchable; do not clutter the equation index.
                compact_lhs = re.sub(r"\s+", "", lhs)
                scalar_lhs = bool(re.fullmatch(r"[A-Za-zΑ-Ωα-ω][A-Za-z0-9_{}'′²³₀₁₂₃₄₅₆₇₈₉.-]{0,8}", compact_lhs))
                scalar_rhs_text = rhs.strip().rstrip(",.;:")
                scalar_rhs = bool(re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", scalar_rhs_text))
                if scalar_lhs and scalar_rhs and equals_count == 1 and not eqno and symbols == 0 and unicode_math_marks == 0:
                    continue
                # Do not promote inline prose relations (e.g. `when Le=1 and`
                # on a body-text baseline) into display-equation candidates.
                if bbox and not eqno:
                    try:
                        line_y = (bbox[1] + bbox[3]) / 2.0
                        line_words = [w for w in page.get_text("words", sort=True)
                                      if abs(((float(w[1]) + float(w[3])) / 2.0) - line_y) <= max(2.2, (bbox[3]-bbox[1]) * 0.22)
                                      and not (float(w[0]) >= bbox[0]-1 and float(w[2]) <= bbox[2]+1)]
                        near_left = any(float(w[2]) <= bbox[0] and bbox[0]-float(w[2]) <= 22 for w in line_words)
                        near_right = any(float(w[0]) >= bbox[2] and float(w[0])-bbox[2] <= 22 for w in line_words)
                        if near_left and near_right:
                            continue
                    except Exception:
                        pass
                prose_hits=word_set & prose_markers
                if re.search(r"(?i)\b(?:predicted|figure|fig\.|table|versus|comparison|representative|schematic|curve|plot)\b",normalized): continue
                if re.match(r"^\s*[=≈≃≅≡]",normalized): continue
                if not eqno and re.match(r"(?i)^\s*(?:by|since|when|where|making|assuming|therefore|however|and|the|if|for|it)\b", normalized):
                    continue
                if len(words)>16 and not eqno: continue
                # Filter glossary definitions (GEMSIP = Gemini Stability, Horiz. = horizontal).
                lhs_abbrev=bool(re.fullmatch(r"(?:[A-Z][A-Z0-9./-]{1,14}|[A-Za-z]{2,}\.)",lhs))
                rhs_plain=bool(re.fullmatch(r"[A-Za-z][A-Za-z -]{2,60}",rhs.strip()))
                rhs_has_math=bool(re.search(r"[0-9+*/^∫∑√≤≥±×÷]",rhs))
                rhs_numeric_definition = bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?\s+(?:percent|per cent|inch(?:es)?|feet|ft|psi|atm|bar|kelvin|k|hz|sec(?:ond)?s?)", rhs.strip(), re.I))
                if lhs_abbrev and ((rhs_plain and not rhs_has_math) or rhs_numeric_definition) and not eqno: continue
                if equals_count<=1 and len(rhs_words)>3 and not eqno and symbols==0: continue
                if equals_count<=1 and len(prose_hits)>=2 and not eqno: continue
                if equals_count==0 and not eqno: continue
                if not re.search(r"[A-Za-zΑ-Ωα-ω0-9]",normalized): continue
                line_rect=fitz.Rect(line.get("bbox",(0,0,0,0)))
                centered=abs((line_rect.x0+line_rect.x1)/2-page.rect.width/2) < page.rect.width*.22
                span_sizes=[float(x.get("size",0)) for x in spans if str(x.get("text"," ")).strip()]
                size_var=(max(span_sizes)-min(span_sizes))/max(max(span_sizes),1) if span_sizes else 0
                compact=len(normalized)<=220 and len(words)<=10 and not prose_hits
                display_hint=bool(eqno or centered or math_ops>=2 or size_var>.16)
                if not display_hint and equals_count<=1 and math_ops==0: continue
                suspect,suspect_reasons=_native_text_suspect(normalized)
                span_trace=[]
                for span in spans:
                    span_trace.append({"text":span.get("text",""),"font":span.get("font"),
                        "size":round(float(span.get("size",0)),2),"flags":span.get("flags",0),
                        "bbox":_bbox(span.get("bbox")),
                        "origin":[round(float(v),2) for v in span.get("origin",[])[:2]] if span.get("origin") else None})
                score=.18+min(.22,symbols*.055)+min(.18,math_ops*.065)+min(.10,unicode_math_marks*.025)+(.18 if eqno else 0)+(.12 if centered else 0)+(.08 if compact else 0)+(.06 if size_var>.16 else 0)
                score-=.10 if len(prose_hits)==1 else 0
                score-=.24 if suspect else 0
                score=max(.08,min(.88,score))
                review=score<0.58 or suspect or not display_hint
                likely_fragment = bool(not eqno and (
                    re.search(r"(?:=|[+\-−*/^])\s*$", normalized) or
                    (len(normalized) < 30 and equals_count == 1 and len(words) <= 1) or
                    re.search(r"(?:,,|__|¢|�|~{2,})", normalized)
                ))
                line_eq_number = eqno.group(0).strip("()[] ") if eqno else None
                line_eq_number_suspect = bool(line_eq_number and re.search(r"--|[A-Z]$", line_eq_number))
                out.append({
                    "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|equation|{page_no}|{bbox}|{normalized}")),
                    "kind":"equation","source_filename":filename,"document_id":doc_id,
                    "pdf_page_number":page_no,"printed_page_number":printed,"raw_text":normalized,
                    "equation_number":line_eq_number,"equation_number_suspect":line_eq_number_suspect,"bbox":bbox,
                    "span_trace":span_trace,"math_symbol_count":symbols,"unicode_math_mark_count":unicode_math_marks,
                    "math_operator_count":math_ops,
                    "alpha_token_count":len(words),"native_text_quality":"suspect" if suspect else "clean",
                    "native_text_warnings":suspect_reasons,"display_equation_hint":display_hint,
                    "confidence":round(score,3),"confidence_band":"high" if score>=.78 else "medium" if score>=.58 else "low",
                    "transcription_status":"likely_fragment" if likely_fragment else "single_text_line_candidate",
                    "confidence_kind":"heuristic_triage_score_not_probability",
                    "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
                    "review_required":review,"review_priority":"high" if score<.42 or suspect else "normal",
                    "warnings":["Native PDF line geometry detected; symbol fidelity is not certified.",
                                "Span boxes, font flags and baselines are preserved for subscript/superscript inspection.",
                                "No LaTeX or missing symbol is synthesized."]+
                               (["This line appears to be only a fragment of a larger displayed equation; do not use it as a complete formula."] if likely_fragment else [])+
                               (["Native text corruption indicators were detected."] if suspect else [])
                })
    except Exception:
        pass
    # If the PDF text layer reads an equation suffix as a digit but the same
    # page contains an explicit "Eq. (number)" reference with the matching
    # prefix and a letter suffix, flag the conflict for visual review. Keep the
    # source-derived identifier unchanged; never silently rewrite `131` to `13a`.
    try:
        page_text=page.get_text("text") or ""
        reference_re=re.compile(
            r"\b(?:Eq(?:uation)?\.?)\s*\(?\s*(\d+(?:\.\d+)*(?:-\d+[a-z]?)?)\s*\)?",
            re.I,
        )
        page_references={m.group(1).lower() for m in reference_re.finditer(page_text)}
        for item in out:
            number=str(item.get("equation_number") or "").lower()
            if not number or number in page_references or not number[-1:].isdigit():
                continue
            prefix=number[:-1]
            alternatives=sorted(ref for ref in page_references
                                if len(ref)==len(number) and ref.startswith(prefix) and ref[-1:].isalpha())
            if alternatives:
                item["equation_number_suspect"]=True
                item["equation_number_reference_conflicts"]=alternatives
                item.setdefault("warnings",[]).append(
                    "The extracted equation-number suffix differs from a same-page textual equation reference. "
                    "The source identifier has not been auto-corrected; compare the printed label visually."
                )
    except Exception:
        pass
    unique=[]
    for item in out:
        k=re.sub(r"[^a-z0-9]+","",item["raw_text"].lower())
        if any(prev["pdf_page_number"]==item["pdf_page_number"] and
               re.sub(r"[^a-z0-9]+","",prev["raw_text"].lower())==k and
               _iou(prev.get("bbox"),item.get("bbox"))>.35 for prev in unique[-30:]):
            continue
        unique.append(item)
    return unique


def _ocr_math_clusters(group: list[dict], page: fitz.Page) -> list[list[dict]]:
    """Split two-column OCR baselines so prose on the left cannot suppress a formula on the right."""
    ordered = sorted(group, key=lambda w: w["bbox"][0])
    if not ordered:
        return []
    raw_clusters: list[list[dict]] = []
    current: list[dict] = []
    gap_limit = max(17.0, page.rect.width * 0.035)
    for word in ordered:
        if current and word["bbox"][0] - current[-1]["bbox"][2] > gap_limit:
            raw_clusters.append(current)
            current = []
        current.append(word)
    if current:
        raw_clusters.append(current)

    # OCR often splits a single display formula into adjacent islands (fraction
    # numerator/denominator, integral sign, differential). Rejoin neighbouring
    # math-bearing islands in the same right-hand column, but never bridge a
    # prose column into that expression.
    merged: list[list[dict]] = []
    for cluster in raw_clusters:
        cluster_text = _normalise(" ".join(w["text"] for w in cluster))
        has_math = bool(MATH_RE.search(cluster_text))
        centre = (cluster[0]["bbox"][0] + cluster[-1]["bbox"][2]) / 2
        if merged:
            prev = merged[-1]
            prev_text = _normalise(" ".join(w["text"] for w in prev))
            prev_centre = (prev[0]["bbox"][0] + prev[-1]["bbox"][2]) / 2
            gap = cluster[0]["bbox"][0] - prev[-1]["bbox"][2]
            if (has_math and MATH_RE.search(prev_text) and
                    centre >= page.rect.width * 0.42 and prev_centre >= page.rect.width * 0.42 and
                    0 <= gap <= page.rect.width * 0.13):
                prev.extend(cluster)
                continue
        merged.append(list(cluster))
    return merged


def _detect_ocr_equations(ocr: dict, page: fitz.Page, dpi: int, doc_id: str,
                          filename: str, page_no: int, printed: str | None) -> list[dict]:
    """Retain OCR-read formula lines as low-confidence candidates, never as verified LaTeX."""
    words = _ocr_words_as_points(ocr, page, dpi)
    groups = _word_row_groups(words, 0, page.rect.height, tolerance=3.8)
    output = []
    for row_group in groups:
      for group in _ocr_math_clusters(row_group, page):
        group = sorted(group, key=lambda w: w["bbox"][0])
        raw = _normalise(" ".join(w["text"] for w in group))
        if len(raw) < 4 or not MATH_RE.search(raw):
            continue
        prose_words = {"the", "of", "and", "to", "in", "is", "are", "was", "were", "including", "importance", "various", "parameters", "using", "either", "digital", "analog", "computer", "discussion", "section", "applicable", "directed", "specifically", "toward", "because", "however", "therefore", "model", "engine", "system", "obtained", "defined", "function", "pressure", "temperature", "combustion", "stability"}
        alpha_words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", raw)]
        prose_hits = sum(1 for w in alpha_words if w in prose_words)
        if re.search(r"\b(?:figure|table|where|therefore|however|because)\b", raw, re.I):
            continue
        if len(alpha_words) > 7 or prose_hits >= 2:
            continue
        confidences = [float(w.get("confidence")) for w in group if w.get("confidence") is not None and float(w.get("confidence")) >= 0]
        mean_conf = statistics.mean(confidences) if confidences else 0.0
        bbox = [round(min(w["bbox"][0] for w in group),2), round(min(w["bbox"][1] for w in group),2),
                round(max(w["bbox"][2] for w in group),2), round(max(w["bbox"][3] for w in group),2)]
        score = min(.58, .20 + .0035*mean_conf + .05*min(3, len(re.findall(r"[=≈≃≅≡∝≤≥±×÷∫∑√∂∆∇→↔∞]", raw))))
        output.append({
            "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|ocr-equation|{page_no}|{bbox}|{raw}")),
            "kind":"equation","source_filename":filename,"document_id":doc_id,
            "pdf_page_number":page_no,"printed_page_number":printed,"raw_text":raw,
            "equation_number":None,"bbox":bbox,"extraction_method":"tesseract-ocr-line-candidate",
            "ocr_mean_confidence":round(mean_conf,1),"confidence":round(score,3),
            "confidence_band":"low","status":"machine_candidate_unverified",
            "human_verified":False,"evidence_eligible":False,"review_required":True,
            "warnings":["OCR math text is lossy; check every subscript, superscript, operator and sign on the page image.",
                        "No LaTeX or missing symbol has been inferred."]
        })
    return output


def _expand_small_figure_region_with_labels(page: fitz.Page, region: dict,
                                               caption_bbox: list[float] | None) -> dict:
    """Expand a small raster mark to nearby short label/equation blocks above its caption.

    On technical report pages, labels, symbols and equations may be stored in
    the PDF text layer while the schematic strokes are raster ink. Include
    short nearby text blocks only in the review crop; this is not verification.
    """
    try:
        if not caption_bbox or region.get("kind") != "opencv-raster-ink-region":
            return region
        page_area=max(page.rect.get_area(),1.0)
        if float(region.get("area_ratio") or 0) >= 0.05:
            return region
        visual=fitz.Rect(region["bbox"]); caption=fitz.Rect(caption_bbox)
        gap=caption.y0-visual.y1
        if visual.y0 >= caption.y0 or gap < 35 or gap > 185:
            return region
        page_width=float(page.rect.width)
        caption_cx=(caption.x0+caption.x1)/2
        top_limit=max(0.0,caption.y0-190.0)
        adjacent=[]
        for block in page.get_text("blocks"):
            if len(block)<5 or not str(block[4]).strip():
                continue
            x0,y0,x1,y1=map(float,block[:4]); value=str(block[4]).strip()
            if y0<top_limit or y1>caption.y0+1 or y1<=y0:
                continue
            if len(value)>260 or len(value.split())>24:
                continue
            if abs((x0+x1)/2-caption_cx)>page_width*0.31:
                continue
            adjacent.append(fitz.Rect(x0,y0,x1,y1))
        if len(adjacent)<3:
            return region
        union=fitz.Rect(visual)
        for rect in adjacent:
            union |= rect
        if union.y1>caption.y0+1 or union.get_area()/page_area>0.55:
            return region
        updated=dict(region)
        updated["bbox"]=_bbox(union)
        updated["area_ratio"]=round(union.get_area()/page_area,4)
        updated["kind"]="opencv-raster-ink-region+adjacent-labels"
        updated["adjacent_text_block_count"]=len(adjacent)
        updated["expanded_for_caption_context"]=True
        return updated
    except Exception:
        return region


def _drawing_regions(page: fitz.Page, excluded: list[list[float]], include_raster: bool = True) -> list[dict]:
    regs=[]
    area=max(page.rect.get_area(),1)
    try:
        for drawing in page.get_drawings():
            r=fitz.Rect(drawing.get("rect",(0,0,0,0)))
            if r.is_empty or r.is_infinite: continue
            ratio=r.get_area()/area
            if ratio<.006 or ratio>.82: continue
            box=_bbox(r)
            if any(_iou(box,b)>.18 for b in excluded if b): continue
            regs.append({"bbox":box,"kind":"vector-drawing","area_ratio":round(ratio,4)})
    except Exception:
        pass
    try:
        for info in page.get_image_info(xrefs=True):
            r=fitz.Rect(info.get("bbox",(0,0,0,0)))
            ratio=r.get_area()/area
            if ratio<.008 or ratio>.9: continue
            box=_bbox(r)
            if any(_iou(box,b)>.18 for b in excluded if b): continue
            regs.append({"bbox":box,"kind":"embedded-image","area_ratio":round(ratio,4)})
    except Exception:
        pass
    # Scanned NASA pages often store the whole page as one image. In that case
    # image-info is page-sized and not a figure bbox. Use OpenCV to localize
    # large non-text ink regions after masking native text boxes.
    if cv2 is not None and include_raster:
        try:
            dpi=150
            image,_=_raster(page,dpi)
            height,width=image.shape
            bw=cv2.adaptiveThreshold(image,255,cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV,31,13)
            text_mask=np.zeros_like(bw)
            for word in page.get_text("words",sort=True):
                if len(word)>=5:
                    x0,y0,x1,y1=[float(v) for v in word[:4]]
                    sx,sy=dpi/72.0,dpi/72.0
                    x0p=max(0,int(x0*sx)-2); y0p=max(0,int(y0*sy)-2)
                    x1p=min(width,int(x1*sx)+2); y1p=min(height,int(y1*sy)+2)
                    if x1p>x0p and y1p>y0p:
                        cv2.rectangle(text_mask,(x0p,y0p),(x1p,y1p),255,-1)
            ink=bw.copy()
            ink[text_mask>0]=0
            # Close nearby plotted lines and panel frames while avoiding merging
            # unrelated paragraphs into page-wide blobs.
            kx=max(9,width//140); ky=max(9,height//120)
            kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(kx,ky))
            closed=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,kernel,iterations=1)
            contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            page_area=max(page.rect.get_area(),1)
            sx,sy=page.rect.width/width,page.rect.height/height
            for contour in contours:
                x,y,w,h=cv2.boundingRect(contour)
                area_px=w*h
                ratio=area_px/max(1,width*height)
                if ratio<0.008 or ratio>0.55 or w<width*.09 or h<height*.045:
                    continue
                box=[x*sx,y*sy,(x+w)*sx,(y+h)*sy]
                if any(_iou(box,b)>.12 for b in excluded if b):
                    continue
                if any(_iou(box,reg["bbox"])>.35 for reg in regs):
                    continue
                regs.append({"bbox":[round(v,2) for v in box],"kind":"opencv-raster-ink-region",
                             "area_ratio":round(ratio,4)})
        except Exception:
            pass
    # Merge strongly overlapping or adjacent graphical components to preserve multi-panel figures.
    changed=True
    while changed:
        changed=False
        for i in range(len(regs)):
            if changed: break
            a=fitz.Rect(regs[i]["bbox"])
            for j in range(i+1,len(regs)):
                b=fitz.Rect(regs[j]["bbox"])
                horiz_gap=max(0,max(a.x0,b.x0)-min(a.x1,b.x1))
                vert_gap=max(0,max(a.y0,b.y0)-min(a.y1,b.y1))
                aligned=abs((a.y0+a.y1)/2-(b.y0+b.y1)/2)<40 or abs((a.x0+a.x1)/2-(b.x0+b.x1)/2)<40
                if _iou(regs[i]["bbox"],regs[j]["bbox"])>.15 or (horiz_gap<18 and vert_gap<18 and aligned):
                    u=a|b
                    regs[i]={"bbox":_bbox(u),"kind":"merged-visual-components","area_ratio":round(u.get_area()/area,4)}
                    regs.pop(j); changed=True; break
    return regs


def _caption_local_ink_region(page: fitz.Page, caption_bbox: list[float] | None,
                              excluded_boxes: list[list[float]] | None = None) -> dict | None:
    """Recover a caption-adjacent line-art crop when global contour detection misses it.

    Native word boxes are masked before grouping ink components. The result is a
    review crop only; no visual verification or evidence promotion occurs.
    """
    if cv2 is None or not caption_bbox:
        return None
    try:
        dpi = 180
        image, _ = _raster(page, dpi)
        height, width = image.shape
        scale = dpi / 72.0
        text_mask = np.zeros_like(image, dtype=np.uint8)
        for word in page.get_text("words", sort=True):
            if len(word) < 5:
                continue
            wx0, wy0, wx1, wy1 = [float(v) for v in word[:4]]
            px0 = max(0, int(wx0 * scale) - 3)
            py0 = max(0, int(wy0 * scale) - 3)
            px1 = min(width, int(wx1 * scale) + 3)
            py1 = min(height, int(wy1 * scale) + 3)
            if px1 > px0 and py1 > py0:
                text_mask[py0:py1, px0:px1] = 255
        text_mask = cv2.dilate(text_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        ink = np.where(image < 190, 255, 0).astype(np.uint8)
        ink[text_mask > 0] = 0

        cap = fitz.Rect(caption_bbox)
        cap_cx = (cap.x0 + cap.x1) / 2.0
        cap_cy = (cap.y0 + cap.y1) / 2.0
        cap_width = cap.width
        half_width = max(page.rect.width * 0.22, cap_width * 0.82)
        crop_x0 = max(0, int((cap_cx - half_width) * scale))
        crop_x1 = min(width, int((cap_cx + half_width) * scale))
        # If several figure captions share a baseline, inspect the full horizontal
        # strip once and assign each disconnected ink component to its nearest
        # caption center. This separates side-by-side figures without clipping a
        # wide diagram merely because its caption is short or asymmetric.
        same_line_centers = [cap_cx]
        try:
            page_caps = _caption_matches(page.get_text("text") or "", FIGURE_CAPTION_RE, page=page)
            for page_cap in page_caps:
                other_box = _find_split_figure_caption_rect(page, page_cap["caption"])
                if not other_box:
                    continue
                other = fitz.Rect(other_box)
                other_cy = (other.y0 + other.y1) / 2.0
                other_cx = (other.x0 + other.x1) / 2.0
                if abs(other_cy - cap_cy) <= 3.0 and abs(other_cx - cap_cx) >= 70.0:
                    same_line_centers.append(other_cx)
            if len(same_line_centers) > 1:
                crop_x0, crop_x1 = 0, width
        except Exception:
            same_line_centers = [cap_cx]
        crop_y1 = max(0, min(height, int((cap.y0 - 2.0) * scale)))
        crop_y0 = max(0, int((cap.y0 - 240.0) * scale))
        if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
            return None
        crop = ink[crop_y0:crop_y1, crop_x0:crop_x1]
        if crop.size == 0:
            return None
        closed = cv2.morphologyEx(
            crop, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 2)), iterations=1
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
        min_width = max(28, int(crop.shape[1] * 0.10))
        components = []
        for cx, cy, cw, ch, area_px in stats[1:]:
            if cw < min_width or ch < 3 or area_px < 40:
                continue
            if ch > crop.shape[0] * 0.82 or cw > crop.shape[1] * 0.98:
                continue
            components.append((int(cx), int(cy), int(cx + cw), int(cy + ch), int(area_px)))
        if len(same_line_centers) > 1:
            components = [component for component in components
                          if min(same_line_centers, key=lambda center: abs(center - (component[0] + component[2]) / (2.0 * scale)))
                          == min(same_line_centers, key=lambda center: abs(center - cap_cx))]
        if not components:
            return None
        # Group separate strokes/panels within the same caption column. Text has
        # already been masked, so the union is an explicit source-page review crop.
        bx0 = min(c[0] for c in components)
        by0 = min(c[1] for c in components)
        bx1 = max(c[2] for c in components)
        by1 = max(c[3] for c in components)
        box = [round(crop_x0 / scale + bx0 / scale, 2),
               round(crop_y0 / scale + by0 / scale, 2),
               round(crop_x0 / scale + bx1 / scale, 2),
               round(crop_y0 / scale + by1 / scale, 2)]
        rect = fitz.Rect(box)
        page_area = max(page.rect.get_area(), 1.0)
        area_ratio = rect.get_area() / page_area
        if rect.is_empty or area_ratio < 0.004 or area_ratio > 0.55:
            return None
        if rect.y1 >= cap.y0 or cap.y0 - rect.y1 > 245:
            return None
        if any(_iou(box, other) > 0.18 for other in (excluded_boxes or []) if other):
            return None
        return {
            "bbox": box,
            "kind": "opencv-caption-local-ink-review-crop",
            "area_ratio": round(area_ratio, 4),
            "local_ink_component_count": len(components),
            "local_ink_render_dpi": dpi,
        }
    except Exception:
        return None


def _detect_figures(page: fitz.Page, doc_id: str, filename: str, page_no: int,
                    printed: str | None, table_boxes: list[list[float]],
                    caption_text: str | None = None, ocr_words: list[dict] | None = None,
                    ocr_dpi: int = 250, caption_matches: list[dict] | None = None) -> list[dict]:
    text=caption_text if caption_text is not None else (page.get_text("text") or "")
    caps=caption_matches if caption_matches is not None else _caption_matches(
        text, FIGURE_CAPTION_RE,
        page=page if caption_text is None else None,
        ocr_words=ocr_words if caption_text is not None and ocr_words else None,
    )
    # First use vector drawings and embedded image bounds (cheap). Raster/OpenCV
    # localization is a fallback only when a caption has no plausible vector/image
    # candidate; rasterizing every caption page made long reports unnecessarily slow.
    regions=_drawing_regions(page,table_boxes,include_raster=False)
    out=[]
    raster_attempted = False
    for cap in caps:
        cap_box=_find_caption_rect(page,cap["caption"]) or _find_ocr_caption_rect(cap["caption"],ocr_words or [],page,ocr_dpi)
        ranked=[]
        if cap_box:
            caption_regions=[_expand_small_figure_region_with_labels(page,reg,cap_box) for reg in regions]
            for reg in caption_regions:
                geom=_score_caption_region(page,cap_box,reg)
                if geom["score"]>0: ranked.append({"region":reg,**geom})
        ranked.sort(key=lambda x:x["score"],reverse=True)
        best=ranked[0] if ranked else None
        second=ranked[1]["score"] if len(ranked)>1 else 0.0
        margin=round(best["score"]-second,4) if best else 0.0
        strong=bool(best and cap_box and best["score"]>=.78 and margin>=.06)
        # An unrelated vector line/frame can exist on the same page as a figure.
        # If it fails the geometric association test, run raster region analysis
        # before deciding the figure is unlocalized. This is still a candidate,
        # not visual verification.
        if caps and not strong and cv2 is not None and not raster_attempted:
            raster_regions=_drawing_regions(page,table_boxes,include_raster=True)
            raster_attempted=True
            known={tuple(round(float(v),1) for v in r["bbox"]) for r in regions}
            regions.extend(r for r in raster_regions if tuple(round(float(v),1) for v in r["bbox"]) not in known)
            ranked=[]
            if cap_box:
                caption_regions=[_expand_small_figure_region_with_labels(page,reg,cap_box) for reg in regions]
                for reg in caption_regions:
                    geom=_score_caption_region(page,cap_box,reg)
                    if geom["score"]>0:
                        ranked.append({"region":reg,**geom})
            ranked.sort(key=lambda x:x["score"],reverse=True)
            best=ranked[0] if ranked else None
            second=ranked[1]["score"] if len(ranked)>1 else 0.0
            margin=round(best["score"]-second,4) if best else 0.0
            strong=bool(best and cap_box and best["score"]>=.78 and margin>=.06)
        # Sparse line-art scans (for example pairs of wavy jet-disturbance curves)
        # can fall below the global OpenCV contour thresholds. Search only the
        # caption's local column after native text is masked, and retain the crop
        # as a review candidate rather than claiming visual verification.
        if cap_box and (not best or best["score"] < .78):
            local_region = _caption_local_ink_region(page, cap_box, table_boxes)
            if local_region:
                geom = _score_caption_region(page, cap_box, local_region)
                if geom["score"] > (best["score"] if best else 0.0):
                    best = {"region": local_region, **geom}
                    second = ranked[0]["score"] if ranked else 0.0
                    margin = round(best["score"] - second, 4)
                    strong = bool(best["score"] >= .78 and margin >= .06)
        ambiguous=bool(best and cap_box and best["score"]>=.54 and not strong)
        association="strong_geometric_match" if strong else "ambiguous_geometric_match" if ambiguous else "caption_only_unlocalized"
        conf=min(.94,.22+(.22 if cap_box else 0)+(.48*best["score"] if best else 0)+(.05 if best and best["region"].get("kind") in ("embedded-image","vector-drawing") else 0)+min(.08,margin*.4))
        if not strong: conf=min(conf,.75)
        chosen=best["region"] if best and best["score"]>=.45 else None
        out.append({
            "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|figure|{page_no}|{cap['number']}|{cap['caption']}")),
            "kind":"figure","source_filename":filename,"document_id":doc_id,
            "pdf_page_number":page_no,"printed_page_number":printed,
            "figure_number":cap["number"],"figure_number_raw":cap.get("number_raw"),
            "figure_number_suspect":bool(cap.get("number_suspect")),
            "caption":cap["caption"],"caption_bbox":cap_box,
            "bbox":chosen["bbox"] if chosen else None,
            "candidate_visual_bbox":best["region"]["bbox"] if best else None,
            "visual_region_kind":chosen["kind"] if chosen else None,
            "multi_panel_group":False,
            "association_status":association,"association_score":round(best["score"],3) if best else 0.0,
            "association_margin":margin,
            "association_geometry":{k:best[k] for k in ("vertical_gap","horizontal_overlap","center_offset","direction")} if best else None,
            "visual_region_area_ratio":best["region"].get("area_ratio") if best else None,
            "visual_region_is_page_sized":bool(best and float(best["region"].get("area_ratio") or 0) > .68),
            "adjacent_label_blocks_included":int(best["region"].get("adjacent_text_block_count",0)) if best else 0,
            "multi_panel_detection_method":None,
            "confidence":round(conf,3),"confidence_band":"high" if strong else "medium" if ambiguous else "low",
            "confidence_kind":"heuristic_geometry_rank_not_probability",
            "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
            "review_required":not strong,"review_priority":"high" if not best or not cap_box else "normal",
            "warnings":["Caption-to-visual association is geometric, not human verification."]+
                (["OCR figure-number characters were normalized using a digit-confusion rule; verify the printed identifier."] if cap.get("ocr_number_normalized") else [])+
                (["Figure identifier contains OCR-confusable characters; raw source reading is retained for visual verification."] if cap.get("number_suspect") else [])+
                (["Visual crop was expanded to include nearby short text/label blocks; inspect the crop to confirm its full extent."] if best and best["region"].get("expanded_for_caption_context") else [])+
                (["No strong unambiguous visual region was associated with this caption."] if not strong else [])+
                (["A competing visual region has a similar association score."] if best and margin<.06 else [])
        })
    if not caps:
        for region in regions:
            ratio=float(region.get("area_ratio") or 0)
            if ratio<.025 or ratio>.72: continue
            box=region["bbox"]
            out.append({
                "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|uncaptioned-visual|{page_no}|{box}")),
                "kind":"figure","source_filename":filename,"document_id":doc_id,
                "pdf_page_number":page_no,"printed_page_number":printed,
                "figure_number":None,"caption":None,"caption_bbox":None,"bbox":box,
                "visual_region_kind":region["kind"],"multi_panel_group":False,
                "association_status":"uncaptioned_visual_candidate","association_score":0.0,
                "confidence":.38,"confidence_band":"low","confidence_kind":"heuristic_geometry_rank_not_probability",
                "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
                "review_required":True,"review_priority":"high",
                "warnings":["Uncaptioned visual region; could be a plot, diagram, photograph, logo or decorative element.",
                            "Classification and source context require review."]
            })
    return out


def _table_continuations(items: list[dict]) -> None:
    """Link only adjacent page segments explicitly marked Continued/Concluded.

    Segments retain separate page-level matrices. A later unrelated reuse of the
    same table number is never pulled into an earlier continuation group.
    """
    by_number=defaultdict(list)
    for item in items:
        number=item.get("table_number")
        if number:
            by_number[number].append(item)
    for number, group in by_number.items():
        # Collapse engine alternatives on one page for grouping purposes.
        by_page=defaultdict(list)
        for item in group:
            by_page[int(item["pdf_page_number"])].append(item)
        pages=sorted(by_page)
        runs=[]
        current=[]
        for page_no in pages:
            page_items=by_page[page_no]
            has_continued=any(x.get("continued") for x in page_items)
            has_concluded=any(x.get("concluded") for x in page_items)
            if not current:
                current=[page_no]
            else:
                previous_items=by_page[current[-1]]
                previous_marked=any(x.get("continued") for x in previous_items)
                adjacent=(page_no==current[-1]+1)
                if adjacent and (has_continued or has_concluded or previous_marked):
                    current.append(page_no)
                else:
                    if len(current)>1 and any(any(x.get("continued") or x.get("concluded") for x in by_page[p]) for p in current):
                        runs.append(current)
                    current=[page_no]
            if has_concluded:
                if len(current)>1:
                    runs.append(current)
                current=[]
        if len(current)>1 and any(any(x.get("continued") or x.get("concluded") for x in by_page[p]) for p in current):
            runs.append(current)
        for run in runs:
            gid=str(uuid.uuid5(uuid.NAMESPACE_URL,f"continuation|{group[0]['document_id']}|{number}|{run[0]}"))
            for segment_index,page_no in enumerate(run):
                for item in by_page[page_no]:
                    item["continuation_group_id"]=gid
                    item["continuation_segment_index"]=segment_index
                    item["continuation_segment_count"]=len(run)
                    if item.get("concluded"):
                        relation="concluded"
                    elif item.get("continued"):
                        relation="continued"
                    else:
                        relation="opening_segment"
                    item["continuation_relation"]=relation
                    item.setdefault("warnings",[]).append(
                        "Linked as a page segment of a multi-page table. Matrices remain separate; no automatic row concatenation was performed."
                    )


def _dedupe_table_candidates(items: list[dict]) -> list[dict]:
    """Collapse duplicate captions/engines that point to the same physical table region."""
    kept: list[dict] = []
    for item in sorted(items, key=lambda x: (int(x.get("pdf_page_number") or 0), -float(x.get("confidence") or 0))):
        duplicate_index = None
        for idx, prior in enumerate(kept):
            if int(prior.get("pdf_page_number") or 0) != int(item.get("pdf_page_number") or 0):
                continue
            a, b = prior.get("bbox"), item.get("bbox")
            if a and b and (_iou(a, b) >= 0.82 or (_overlap_fraction(a, b) >= 0.88 and _overlap_fraction(b, a) >= 0.88)):
                duplicate_index = idx
                break
        if duplicate_index is None:
            kept.append(item)
            continue
        prior = kept[duplicate_index]
        alternatives = prior.setdefault("duplicate_caption_or_engine_candidates", [])
        alternatives.append({
            "caption": item.get("caption"), "table_number": item.get("table_number"),
            "extraction_method": item.get("extraction_method"),
            "confidence": item.get("confidence"), "asset_id": item.get("asset_id"),
            "row_count": item.get("row_count"), "column_count": item.get("column_count"),
            "rows": item.get("rows"), "cells": item.get("cells"),
            "bbox": item.get("bbox"),
        })
        # Prefer the candidate whose caption is physically closest to the detected
        # table region; break ties using confidence and recovered cell count.
        def rank(row: dict) -> tuple[float, float, int]:
            cb, tb = row.get("caption_bbox"), row.get("bbox")
            if cb and tb:
                c, t = fitz.Rect(cb), fitz.Rect(tb)
                gap = min(abs(c.y1 - t.y0), abs(t.y1 - c.y0))
            else:
                gap = 1e6
            return (-float(gap), float(row.get("confidence") or 0), int(row.get("cell_count") or 0))
        if rank(item) > rank(prior):
            item.setdefault("duplicate_caption_or_engine_candidates", []).extend(alternatives)
            kept[duplicate_index] = item
    return kept


def analyze_document(
    pdf_path: Path,
    config: EngineConfig | None = None,
    progress=None,
    *,
    page_start: int = 1,
    page_end: int | None = None,
    source_document_id: str | None = None,
    source_filename: str | None = None,
    source_sha256: str | None = None,
) -> dict:
    """Analyze a physical page range while retaining the original PDF identity.

    Page numbers in every candidate remain one-based physical PDF page numbers.
    The optional source identity arguments let run_collection reopen a large PDF
    in bounded windows without changing asset IDs or source provenance.
    """
    config=config or EngineConfig()
    pdf_path=Path(pdf_path)
    source_name=source_filename or pdf_path.name
    started=time.monotonic()
    digest=source_sha256 or sha256_file(pdf_path)
    doc_id=source_document_id or digest
    tables=[]; equations=[]; figures=[]; page_rows=[]
    ocr_pages=[]; no_candidate_pages=[]
    with fitz.open(pdf_path) as doc, pdfplumber.open(pdf_path) as plumber:
        full_page_count=len(doc)
        first_page=max(1,int(page_start or 1))
        last_page=min(full_page_count,int(page_end if page_end is not None else full_page_count))
        if first_page > last_page or first_page > full_page_count:
            raise ValueError(f"Invalid physical page range {first_page}-{last_page} for {source_name} ({full_page_count} pages)")
        for index in range(first_page-1,last_page):
            page=doc.load_page(index)
            page_no=index+1
            text=page.get_text("text") or ""
            printed=None
            lines=[_normalise(s) for s in text.splitlines() if _normalise(s)]
            if lines:
                for candidate in lines[:3]+lines[-3:]:
                    if re.fullmatch(r"(?:page\s+)?(?:[ivxlcdm]+|\d{1,4})",candidate,re.I):
                        printed=candidate; break
            chars=len(text.strip())
            native_words=_native_words(page)
            native_suspect,native_suspect_reasons=_native_text_suspect(text)
            math_ocr_candidate = bool(config.ocr_enabled and _native_math_ocr_needed(text))
            image_ocr_candidate = bool(config.ocr_enabled and _has_large_embedded_visual(page))
            need_ocr=(chars<config.low_text_chars) or native_suspect or math_ocr_candidate or image_ocr_candidate
            ocr={"status":"not_needed","text":"","word_count":0,"mean_confidence":None}
            if need_ocr:
                ocr=_ocr_page(page,config)
                if ocr.get("status") in ("ocr_candidate","low_confidence"):
                    ocr_pages.append(page_no)
            ocr_is_usable=(ocr.get("status")=="ocr_candidate" and int(ocr.get("word_count") or 0)>=8
                           and float(ocr.get("mean_confidence") or 0)>=45)
            if chars<config.low_text_chars and ocr.get("status")=="likely_blank":
                page_state="blank_or_near_blank"
            elif (chars<config.low_text_chars or native_suspect) and ocr_is_usable:
                page_state="ocr_recovered_candidate"
            elif math_ocr_candidate and ocr_is_usable:
                page_state="native_text_with_math_ocr_alternative"
            elif image_ocr_candidate and ocr_is_usable:
                page_state="native_text_with_visual_ocr_alternative"
            elif math_ocr_candidate:
                page_state="native_text_math_ocr_unresolved"
            elif image_ocr_candidate:
                page_state="native_text_visual_ocr_unresolved"
            elif chars<config.low_text_chars:
                page_state="low_text_unresolved"
            elif native_suspect:
                page_state="native_text_corrupt_unresolved"
            else:
                page_state="native_text_available"
            ocr_text=ocr.get("text","") if ocr_is_usable else ""
            prefer_ocr_text=bool(ocr_is_usable and (chars<config.low_text_chars or native_suspect))
            caption_source_text=ocr_text if prefer_ocr_text else text
            ocr_words_for_captions = ocr.get("words") if ocr_is_usable else None
            if prefer_ocr_text:
                table_caps = _caption_matches(caption_source_text, TABLE_CAPTION_RE, page=None,
                                              ocr_words=ocr_words_for_captions)
                figure_caps = _caption_matches(caption_source_text, FIGURE_CAPTION_RE, page=None,
                                               ocr_words=ocr_words_for_captions)
                table_caps_from_ocr = bool(table_caps)
            else:
                table_caps = _caption_matches(text, TABLE_CAPTION_RE, page=page)
                figure_caps = _caption_matches(text, FIGURE_CAPTION_RE, page=page)
                table_caps_from_ocr = False
                # If captions are embedded in a raster figure/table, native text may
                # be otherwise healthy. Use OCR only as a fallback when no native
                # caption of that kind was found; do not duplicate a native caption.
                if not table_caps and ocr_words_for_captions:
                    table_caps = _caption_matches("", TABLE_CAPTION_RE, page=None, ocr_words=ocr_words_for_captions)
                    table_caps_from_ocr = bool(table_caps)
                if not figure_caps and ocr_words_for_captions:
                    figure_caps = _caption_matches("", FIGURE_CAPTION_RE, page=None, ocr_words=ocr_words_for_captions)
            vector_grid_hint = config.uncaptioned_geometry_scan and _has_vector_grid_hint(page)
            scan_grid = bool(table_caps) or chars < config.low_text_chars or vector_grid_hint
            grid=_grid_geometry(page,config.render_dpi) if scan_grid else {"status":"not_scanned","bbox":None,"vertical_rules":[],"horizontal_rules":[]}
            ocr_words=_ocr_words_as_points(ocr,page,config.ocr_dpi) if ocr.get("words") else []
            words=(ocr_words if (prefer_ocr_text or table_caps_from_ocr or image_ocr_candidate) and ocr_words
                   else native_words if len(native_words)>=20 else ocr_words)
            grid_table=_assign_words_to_grid(words,grid,page,config.render_dpi) if grid.get("status")=="grid_candidate" else None
            # Run PDF table engines on caption pages, grid hints, or a recovered low-text page;
            # avoid text-layout scans on ordinary prose pages.
            run_table_engines=bool(table_caps) or vector_grid_hint or (chars < config.low_text_chars and bool(ocr_words))
            ppage=plumber.pages[index] if run_table_engines and index<len(plumber.pages) else None
            engines=(_pymupdf_tables(page)+_pdfplumber_tables(ppage)) if run_table_engines else []
            effective_caps=table_caps
            if not effective_caps and (grid_table or engines):
                effective_caps=[{"number":"","caption":"Uncaptioned table candidate","continued":False,"concluded":False}]

            page_table_ids=[]
            table_context_boxes=[]
            # Caption-adjacent word geometry is an independent detector, not merely
            # a fallback inside the grid/pdfplumber branches. Many older NASA
            # tables have no persistent rules and are not detected by either
            # PDF table engine; run this conservative path before giving up.
            if table_caps and not grid_table and not engines:
                for cap in table_caps:
                    cap_box = _find_caption_rect(page, cap["caption"])
                    if not cap_box:
                        continue
                    context_table = _caption_adjacent_table_candidate(
                        page, cap["caption"], cap_box, source_name, doc_id, page_no, printed
                    )
                    if context_table:
                        context_table["table_number"] = None if cap.get("number_suspect") else (cap["number"] or None)
                        if cap.get("number_suspect"):
                            context_table.setdefault("warnings", []).append("Table caption identifier may be corrupted in the PDF text layer; verify the printed label visually.")
                        context_table["continued"] = cap["continued"]
                        context_table["concluded"] = cap["concluded"]
                        tables.append(context_table)
                        page_table_ids.append(context_table)
                        table_context_boxes.append(context_table["bbox"])
            if grid_table and effective_caps:
                for cap in effective_caps:
                    cap_box=_find_caption_rect(page,cap["caption"]) if cap["number"] else None
                    if not cap_box and cap["number"]:
                        cap_box=_find_ocr_caption_rect(cap["caption"],ocr.get("words",[]),page,config.ocr_dpi)
                    context_table = _caption_adjacent_table_candidate(page, cap["caption"], cap_box, source_name, doc_id, page_no, printed) if cap_box else None
                    grid_matches_context = bool(context_table and _overlap_fraction(grid_table.get("bbox"), context_table.get("bbox")) >= 0.45)
                    if context_table and not grid_matches_context:
                        context_table["table_number"] = None if cap.get("number_suspect") else (cap["number"] or None)
                        if cap.get("number_suspect"):
                            context_table.setdefault("warnings", []).append("Table caption identifier may be corrupted in the PDF text layer; verify the printed label visually.")
                        context_table["continued"] = cap["continued"]
                        context_table["concluded"] = cap["concluded"]
                        tables.append(context_table)
                        page_table_ids.append(context_table)
                        table_context_boxes.append(context_table["bbox"])
                        continue
                    if len(effective_caps)>1 and not grid_matches_context:
                        # A page-wide grid must not be duplicated as the visual
                        # candidate for multiple caption IDs when there is no
                        # caption-specific geometry association.
                        continue
                    conf,reason=_table_confidence(grid_table,engines)
                    item={
                        "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|table|{page_no}|{cap['number']}|{grid_table['bbox']}")),
                        "kind":"table","document_id":doc_id,"source_filename":source_name,
                        "pdf_page_number":page_no,"printed_page_number":printed,
                        "table_number":None if cap.get("number_suspect") else (cap["number"] or None),"caption":cap["caption"],"caption_bbox":cap_box,
                        "bbox":grid_table["bbox"],"rows":grid_table["rows"],"cells":grid_table["cells"],
                        "row_count":grid_table["row_count"],"column_count":grid_table["columns"],
                        "cell_count":grid_table["cell_count"],"empty_cell_count":grid_table["empty_cell_count"],
                        "nonempty_cell_ratio":grid_table["nonempty_cell_ratio"],
                        "cell_bbox_coverage":grid_table["cell_bbox_coverage"],
                        "cell_bbox_kind":"estimated_from_grid_rules_and_row_baselines",
                        "extraction_method":grid_table["extraction_method"],
                        "confidence":round(conf,3),"confidence_reason":reason,
                        "confidence_band":"high" if conf>=.78 else "medium" if conf>=.58 else "low",
                        "continued":cap["continued"],"concluded":cap["concluded"],
                        "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
                        "review_required":bool(conf < config.table_review_threshold or cap_box is None or cap["continued"] or cap["concluded"]),
                        "review_priority":"high" if conf < 0.50 or cap_box is None else "normal",
                        "confidence_kind":"cross_signal_heuristic_not_probability",
                        "warnings":grid_table["warnings"]+["Machine confidence is not a substitute for source-page review.",
                            *( ["Caption was recovered by OCR; verify the exact caption text."] if cap_box and len(text.strip())<config.low_text_chars else [] ),
                            *( ["Table caption identifier may be corrupted in the PDF text layer; verify the printed label visually."] if cap.get("number_suspect") else [] )]
                    }
                    item["alternative_engine_candidates"]=[{k:v for k,v in e.items() if k!="rows"} for e in engines[:3]]
                    tables.append(item); page_table_ids.append(item)
            elif engines and effective_caps:
                for cap in effective_caps:
                    cap_box = _find_caption_rect(page, cap["caption"]) if cap["number"] else None
                    context_table = _caption_adjacent_table_candidate(page, cap["caption"], cap_box, source_name, doc_id, page_no, printed) if cap_box else None
                    if context_table:
                        context_table["table_number"] = None if cap.get("number_suspect") else (cap["number"] or None)
                        if cap.get("number_suspect"):
                            context_table.setdefault("warnings", []).append("Table caption identifier may be corrupted in the PDF text layer; verify the printed label visually.")
                        context_table["continued"] = cap["continued"]
                        context_table["concluded"] = cap["concluded"]
                        tables.append(context_table)
                        page_table_ids.append(context_table)
                        table_context_boxes.append(context_table["bbox"])
                        continue
                    if len(effective_caps)>1:
                        # Do not attach the same page-wide pdfplumber/PyMuPDF
                        # table to a second caption as a substitute for a
                        # caption-specific reconstruction.
                        continue
                    # Choose one canonical engine candidate; preserve other matrices as alternatives.
                    ranked=sorted(engines,key=lambda e:(e.get("nonempty_cell_ratio",0),e.get("row_count",0)*e.get("columns",0)),reverse=True)
                    eng=ranked[0]
                    conf,reason=_table_confidence(None,[eng])
                    item={
                        "asset_id":str(uuid.uuid5(uuid.NAMESPACE_URL,f"{doc_id}|table|{page_no}|{cap['number']}|{eng['engine']}|{eng['bbox']}")),
                        "kind":"table","document_id":doc_id,"source_filename":source_name,
                        "pdf_page_number":page_no,"printed_page_number":printed,
                        "table_number":None if cap.get("number_suspect") else (cap["number"] or None),"caption":cap["caption"],
                        "caption_bbox":_find_caption_rect(page,cap["caption"]) if cap["number"] else None,
                        "bbox":eng["bbox"],"rows":eng["rows"],"row_count":eng["row_count"],"column_count":eng["columns"],
                        "cell_count":eng["cell_count"],"nonempty_cell_ratio":eng["nonempty_cell_ratio"],
                        "extraction_method":eng["engine"],"confidence":conf,
                        "confidence_reason":reason,"confidence_band":"low",
                        "continued":cap["continued"],"concluded":cap["concluded"],
                        "status":"machine_candidate_unverified","human_verified":False,"evidence_eligible":False,
                        "review_required":True,"review_priority":"high",
                        "confidence_kind":"single_engine_heuristic_not_probability",
                        "alternative_engine_candidates":[{k:v for k,v in e.items() if k!="rows"} for e in ranked[1:3]],
                        "warnings":["Single-engine table candidate; compare all headers, rows and cells to the source image."]+
                                  (["Table caption identifier may be corrupted in the PDF text layer; verify the printed label visually."] if cap.get("number_suspect") else [])
                    }
                    tables.append(item); page_table_ids.append(item)

            page_figures = _detect_figures(page,doc_id,source_name,page_no,printed,
                                           [t["bbox"] for t in page_table_ids if t.get("bbox")],
                                           caption_text=caption_source_text,ocr_words=ocr.get("words",[]),
                                           ocr_dpi=config.ocr_dpi,caption_matches=figure_caps)
            # Text labels embedded in a localized figure (for example, "MIXTURE
            # RATIO = 2.80" on a combustion photograph) are annotations, not
            # standalone equations. Pad the localized figure crop slightly to
            # catch labels touching its visual boundary.
            figure_exclusions = [
                _pad_bbox(f.get("bbox"), 20.0, page)
                for f in page_figures
                if f.get("bbox") and float(f.get("association_score") or 0) >= .72
            ]
            page_equations = _detect_equations(
                page,doc_id,source_name,page_no,printed,
                excluded_boxes=[t.get("bbox") for t in page_table_ids if t.get("bbox")] +
                               [b for b in figure_exclusions if b]
            )
            if ocr_words and (chars < config.low_text_chars or native_suspect or math_ocr_candidate):
                native_keys={(_normalise(x.get("raw_text","")).lower(),tuple(round(v,0) for v in (x.get("bbox") or []))) for x in page_equations}
                for candidate in _detect_ocr_equations(ocr,page,config.ocr_dpi,doc_id,source_name,page_no,printed):
                    # Keep OCR alternatives as separate candidates; no attempt to overwrite native text.
                    candidate["native_alternative_count"]=sum(1 for x in page_equations if _iou(x.get("bbox"),candidate.get("bbox"))>.5)
                    equations.append(candidate)
            equations.extend(page_equations)
            figures.extend(page_figures)
            page_has_candidate = any(x.get("pdf_page_number")==page_no for x in tables[-3:]) or \
                                 any(x.get("pdf_page_number")==page_no for x in equations[-12:]) or \
                                 any(x.get("pdf_page_number")==page_no for x in figures[-8:])
            if not page_has_candidate and page_state in (
                "ocr_recovered_candidate", "low_text_unresolved", "native_text_corrupt_unresolved",
                "native_text_math_ocr_unresolved", "native_text_visual_ocr_unresolved",
            ):
                no_candidate_pages.append(page_no)
            page_rows.append({
                "pdf_page_number":page_no,"printed_page_number":printed,
                "native_text_chars":chars,"native_word_count":len(native_words),
                "page_state":page_state,"native_text_suspect":native_suspect,
                "native_text_suspect_reasons":native_suspect_reasons,
                "math_ocr_triggered":bool(math_ocr_candidate and config.ocr_enabled),
                "visual_ocr_triggered":bool(image_ocr_candidate and config.ocr_enabled),
                "text_source":"tesseract_ocr" if prefer_ocr_text else "native_pdf_text",
                "ocr_trigger_reason":"low_native_text" if chars<config.low_text_chars else "native_text_corruption" if native_suspect else None,
                "ocr_status":ocr.get("status"),"ocr_tesseract_version":ocr.get("tesseract_version"),
                "ocr_word_count":ocr.get("word_count",0),"ocr_mean_confidence":ocr.get("mean_confidence"),
                "ink_ratio":ocr.get("ink_ratio"),"table_caption_count":len(table_caps),
                "figure_caption_count":len(figure_caps),"grid_status":grid.get("status"),
                "grid_vertical_rules":grid.get("vertical_rule_count",0),
                "grid_horizontal_rules":grid.get("horizontal_rule_count",0),
            })
            if progress:
                progress({"completed":page_no,"total":full_page_count,"document":source_name,
                          "stage":"page_analysis","percent":round(page_no/max(full_page_count,1)*100,1)})

    tables = _dedupe_table_candidates(tables)
    _table_continuations(tables)
    for item in equations:
        suspect = item.get("native_text_quality") == "suspect" or item.get("extraction_method") == "tesseract-ocr-line-candidate"
        item["review_required"] = bool(item.get("confidence", 0) < config.equation_review_threshold or suspect or not item.get("display_equation_hint", True))
        item["review_priority"] = "high" if item.get("confidence", 0) < 0.42 or suspect else "normal"
        item["evidence_eligible"] = False
        item["human_verified"] = False
    # Duplicate equation lines across native blocks are removed by stable bbox/text.
    eq_unique=[]; seen_eq=set()
    for e in equations:
        key=(e["pdf_page_number"],_normalise(e["raw_text"]).lower(),tuple(round(v,1) for v in (e["bbox"] or [])))
        if key not in seen_eq:
            seen_eq.add(key); eq_unique.append(e)
    equations=eq_unique
    candidate_counts={"tables":len(tables),"equations":len(equations),"figures":len(figures)}
    review={
        "tables":[x for x in tables if x.get("review_required")],
        "equations":[x for x in equations if x.get("review_required")],
        "figures":[x for x in figures if x.get("review_required")],
        "pages":[p for p in page_rows if p["page_state"] in ("ocr_recovered_candidate","low_text_unresolved","native_text_corrupt_unresolved")],
    }
    report={
        "schema_version":"4sight-quality-v242",
        "run_id":str(uuid.uuid4()),"source_filename":source_name,"source_path":str(pdf_path),
        "source_sha256":digest,"page_count":len(page_rows),"source_page_count":full_page_count,"page_range":{"start":first_page,"end":last_page},"status":"analysis_complete_review_required",
        "elapsed_seconds":round(time.monotonic()-started,2),"ocr_enabled":config.ocr_enabled,
        "ocr_engine":"Tesseract" if any(p.get("ocr_status") in ("ocr_candidate","low_confidence") for p in page_rows) else "not_used_or_unavailable",
        "ocr_summary":{
            "pages_triggered":sum(1 for p in page_rows if p.get("ocr_trigger_reason")),
            "pages_recovered_candidates":sum(1 for p in page_rows if p.get("page_state")=="ocr_recovered_candidate"),
            "pages_unresolved":sum(1 for p in page_rows if p.get("page_state") in ("low_text_unresolved","native_text_corrupt_unresolved")),
            "pages_blank_skipped":sum(1 for p in page_rows if p.get("page_state")=="blank_or_near_blank"),
            "tesseract_version":next((p.get("ocr_tesseract_version") for p in page_rows if p.get("ocr_tesseract_version")),None),
        },
        "geometry_engine":"OpenCV" if cv2 is not None else "unavailable",
        "counts":candidate_counts,
        "confidence_bands":{
            "tables":dict(__import__('collections').Counter(x['confidence_band'] for x in tables)),
            "equations":dict(__import__('collections').Counter(x['confidence_band'] for x in equations)),
            "figures":dict(__import__('collections').Counter(x['confidence_band'] for x in figures)),
        },
        "review_queue_counts":{k:len(v) for k,v in review.items()},
        "confidence_policy":{
            "score_semantics":"heuristic ranking score, not a calibrated probability of correctness",
            "scores_are_heuristic_triage_ranks_not_probabilities":True,
            "high_band_does_not_mean_human_verified":True,
            "high_confidence_is_not_human_verification":True,
            "review_queue_contains_uncertain_candidates_only":True,
            "all_machine_candidates_remain_evidence_blocked":True,
        },
        "review_priority_counts":{
            "high":sum(1 for kind in ("tables","equations","figures") for x in review[kind] if x.get("review_priority")=="high"),
            "normal":sum(1 for kind in ("tables","equations","figures") for x in review[kind] if x.get("review_priority")=="normal"),
            "unspecified":sum(1 for kind in ("tables","equations","figures") for x in review[kind] if x.get("review_priority") not in ("high","normal")),
            "basis":"explicit review_priority field; confidence bands are reported separately",
        },
        "evidence_policy":{
            "machine_candidates_are_established_evidence":False,
            "citation_eligible_without_human_verification":False,
            "human_verification_required_for_scientific_claims":True,
            "high_machine_confidence_means_cross_signals_only_not_visual_truth":True,
        },
        "table_continuations":[
            {k:x.get(k) for k in ("asset_id","table_number","pdf_page_number","continuation_group_id","continuation_segment_index","continuation_segment_count","continuation_relation")}
            for x in tables if x.get("continuation_group_id")
        ],
        "ocr_pages":ocr_pages,"possible_blank_or_unreadable_pages":[p["pdf_page_number"] for p in page_rows if p["page_state"]=="blank_or_near_blank"],
        "no_candidate_low_text_pages":no_candidate_pages,
        "pages":page_rows,"tables":tables,"equations":equations,"figures":figures,
        "review_queue":review,
        "warnings":[
            "This engine produces independent machine candidates; it does not replace or overwrite existing v2.3.9 extraction data.",
            "No machine candidate is marked human-verified; heuristic confidence is a queue-priority score, not a correctness probability.",
            "OCR is selective: low-resolution blank prefilter first, then high-resolution Tesseract on low-text or corruption-flagged native-text pages with visible ink.",
            "OCR equations and captions are lower-confidence alternatives; no missing math symbols or LaTeX is synthesized.",
            "OCR is triggered selectively for low-text/corrupt pages, equation-like native text layouts, and pages with large embedded raster visuals.",
            "Uncaptioned vector/raster table and figure regions are retained as low-confidence review candidates when detectable.",
            "Multi-page tables are linked only across contiguous pages with continuation cues; page matrices are not concatenated automatically.",
        ]
    }
    return report


def _run_isolated_page_window(pdf_path: Path, config: EngineConfig, source_id: str,
                              page_start: int, page_end: int, timeout_seconds: float,
                              progress=None) -> dict:
    """Run a window in a disposable process without pipe-reader threads.

    Progress is streamed through an append-only JSONL file. This avoids
    inheriting renderer state between windows and avoids long-lived pipe-reader
    threads in the parent collection worker.
    """
    worker = Path(__file__).with_name("quality_chunk_worker_v242.py")
    if not worker.is_file():
        raise RuntimeError(f"Isolated QA worker is missing: {worker}")
    with tempfile.TemporaryDirectory(prefix="4sight-v242-window-") as temp_dir:
        temp_root=Path(temp_dir)
        output_path=temp_root / "window-report.json"
        progress_path=temp_root / "progress.jsonl"
        log_path=temp_root / "worker.log"
        command = [
            sys.executable, str(worker), "--pdf", str(pdf_path.resolve()),
            "--output", str(output_path), "--page-start", str(page_start),
            "--page-end", str(page_end), "--config", json.dumps(asdict(config)),
            "--source-document-id", source_id, "--source-filename", pdf_path.name,
            "--source-sha256", source_id, "--progress-file", str(progress_path),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        with log_path.open("w", encoding="utf-8") as log_stream:
            process = subprocess.Popen(
                command, cwd=str(worker.parent), stdout=log_stream,
                stderr=subprocess.STDOUT, text=True, creationflags=creationflags,
            )
            deadline=time.monotonic()+float(timeout_seconds)
            progress_offset=0
            while process.poll() is None:
                if progress_path.is_file():
                    with progress_path.open("r",encoding="utf-8") as progress_stream:
                        progress_stream.seek(progress_offset)
                        new_text=progress_stream.read()
                        progress_offset=progress_stream.tell()
                    for line in new_text.splitlines():
                        try: state=json.loads(line)
                        except Exception: continue
                        if progress: progress(state)
                if time.monotonic()>deadline:
                    try:
                        process.terminate()
                        process.wait(timeout=3)
                    except Exception:
                        try: process.kill()
                        except Exception: pass
                    raise TimeoutError(f"Window {page_start}-{page_end} exceeded {timeout_seconds:.1f}s and was terminated")
                time.sleep(0.25)
            # Drain any progress records written just before process exit.
            if progress_path.is_file():
                with progress_path.open("r",encoding="utf-8") as progress_stream:
                    progress_stream.seek(progress_offset)
                    for line in progress_stream:
                        try: state=json.loads(line)
                        except Exception: continue
                        if progress: progress(state)
            return_code=process.returncode
        if return_code!=0:
            log_text=log_path.read_text(encoding="utf-8",errors="replace")[-5000:]
            raise RuntimeError(f"Window {page_start}-{page_end} failed with exit code {return_code}: {log_text}")
        if not output_path.is_file():
            raise RuntimeError(f"Worker returned success without a report for pages {page_start}-{page_end}")
        return json.loads(output_path.read_text(encoding="utf-8"))


def _merge_document_chunks(chunk_reports: list[dict], source_name: str, source_path: Path,
                           digest: str, full_page_count: int, elapsed: float) -> dict:
    """Merge bounded page-window reports without losing physical page identity."""
    if not chunk_reports:
        raise ValueError(f"No page windows were analyzed for {source_name}")
    base=dict(chunk_reports[0])
    tables=[item for report in chunk_reports for item in report.get("tables", [])]
    equations=[item for report in chunk_reports for item in report.get("equations", [])]
    figures=[item for report in chunk_reports for item in report.get("figures", [])]
    page_rows=[item for report in chunk_reports for item in report.get("pages", [])]

    tables=_dedupe_table_candidates(tables)
    _table_continuations(tables)
    equation_unique=[]; seen_equations=set()
    for equation in equations:
        key=(int(equation.get("pdf_page_number") or 0),
             _normalise(equation.get("raw_text")).lower(),
             tuple(round(float(v),1) for v in (equation.get("bbox") or [])))
        if key not in seen_equations:
            seen_equations.add(key); equation_unique.append(equation)
    equations=equation_unique
    figure_unique=[]; seen_figures=set()
    for figure in figures:
        key=figure.get("asset_id") or (
            int(figure.get("pdf_page_number") or 0),
            _normalise(figure.get("caption")).lower(),
            tuple(round(float(v),1) for v in (figure.get("bbox") or [])),
        )
        if key not in seen_figures:
            seen_figures.add(key); figure_unique.append(figure)
    figures=figure_unique
    page_by_number={int(row["pdf_page_number"]):row for row in page_rows}
    page_rows=[page_by_number[k] for k in sorted(page_by_number)]

    candidate_counts={"tables":len(tables),"equations":len(equations),"figures":len(figures)}
    review={
        "tables":[x for x in tables if x.get("review_required")],
        "equations":[x for x in equations if x.get("review_required")],
        "figures":[x for x in figures if x.get("review_required")],
        "pages":[p for p in page_rows if p["page_state"] in ("ocr_recovered_candidate","low_text_unresolved","native_text_corrupt_unresolved")],
    }
    ocr_page_numbers=sorted({int(p) for report in chunk_reports for p in report.get("ocr_pages", [])})
    no_candidate_pages=sorted({int(p) for report in chunk_reports for p in report.get("no_candidate_low_text_pages", [])})
    bands={kind:dict(__import__('collections').Counter(x.get('confidence_band','low') for x in items))
           for kind,items in (("tables",tables),("equations",equations),("figures",figures))}
    ocr_summary={
        "pages_triggered":sum(1 for p in page_rows if p.get("ocr_trigger_reason")),
        "pages_recovered_candidates":sum(1 for p in page_rows if p.get("page_state")=="ocr_recovered_candidate"),
        "pages_unresolved":sum(1 for p in page_rows if p.get("page_state") in ("low_text_unresolved","native_text_corrupt_unresolved")),
        "pages_blank_skipped":sum(1 for p in page_rows if p.get("page_state")=="blank_or_near_blank"),
        "tesseract_version":next((p.get("ocr_tesseract_version") for p in page_rows if p.get("ocr_tesseract_version")),None),
    }
    base.update({
        "run_id":str(uuid.uuid4()),"source_filename":source_name,"source_path":str(source_path),
        "source_sha256":digest,"page_count":full_page_count,"source_page_count":full_page_count,
        "page_range":{"start":min((int(p.get("pdf_page_number") or full_page_count) for p in page_rows), default=1),
                      "end":max((int(p.get("pdf_page_number") or 1) for p in page_rows), default=full_page_count)},
        "pages_analyzed":len(page_rows),"page_ranges_analyzed":[r.get("page_range") for r in chunk_reports],
        "status":"analysis_complete_review_required","elapsed_seconds":round(elapsed,2),
        "ocr_enabled":any(bool(r.get("ocr_enabled")) for r in chunk_reports),
        "ocr_engine":"Tesseract" if ocr_summary["pages_triggered"] and ocr_summary["tesseract_version"] else "not_used_or_unavailable",
        "ocr_summary":ocr_summary,"geometry_engine":"OpenCV" if cv2 is not None else "unavailable",
        "counts":candidate_counts,"confidence_bands":bands,
        "review_queue_counts":{k:len(v) for k,v in review.items()},
        "review_priority_counts":{
            "high":sum(1 for kind in ("tables","equations","figures") for x in review[kind] if x.get("review_priority")=="high"),
            "normal":sum(1 for kind in ("tables","equations","figures") for x in review[kind] if x.get("review_priority")=="normal"),
            "unspecified":sum(1 for kind in ("tables","equations","figures") for x in review[kind] if x.get("review_priority") not in ("high","normal")),
            "basis":"explicit review_priority field; confidence bands are reported separately",
        },
        "table_continuations":[
            {k:x.get(k) for k in ("asset_id","table_number","pdf_page_number","continuation_group_id","continuation_segment_index","continuation_segment_count","continuation_relation")}
            for x in tables if x.get("continuation_group_id")
        ],
        "ocr_pages":ocr_page_numbers,
        "possible_blank_or_unreadable_pages":[p["pdf_page_number"] for p in page_rows if p["page_state"] in ("blank_or_near_blank","low_text_unresolved","native_text_corrupt_unresolved")],
        "no_candidate_low_text_pages":no_candidate_pages,
        "pages":page_rows,"tables":tables,"equations":equations,"figures":figures,"review_queue":review,
        "page_windowing":{"enabled":len(chunk_reports)>1,"window_count":len(chunk_reports),
                          "window_size_pages":max((r.get("page_range",{}).get("end",0)-r.get("page_range",{}).get("start",0)+1 for r in chunk_reports),default=full_page_count),
                          "reopened_pdf_per_window":True,"overlap_pages":0},
    })
    return base


def run_collection(pdf_paths: list[Path], output_dir: Path, config: EngineConfig | None = None,
                   progress=None, *, chunk_pages: int = 20, window_timeout_seconds: float = 90.0) -> dict:
    """Analyze all pages in disposable worker windows with adaptive timeout splitting.

    A timed-out window is retried as two smaller windows, recursively down to a
    single physical page. A single-page timeout becomes an explicit failed-page
    record and remains in the manual review queue; it is never counted as
    analyzed or silently treated as an empty page.
    """
    config=config or EngineConfig()
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    if int(chunk_pages)<1 or int(chunk_pages)>200:
        raise ValueError("chunk_pages must be between 1 and 200")
    if float(window_timeout_seconds)<5 or float(window_timeout_seconds)>900:
        raise ValueError("window_timeout_seconds must be between 5 and 900")
    run_id=str(uuid.uuid4()); started=time.monotonic(); results=[]
    for i,path in enumerate(pdf_paths,1):
        path=Path(path)
        if progress: progress({"completed_documents":i-1,"total_documents":len(pdf_paths),"current_document":path.name,"status":"running","stage":"document_start"})
        document_started=time.monotonic()
        digest=sha256_file(path)
        with fitz.open(path) as source_doc:
            full_page_count=len(source_doc)
        chunk_reports=[]; failed_pages=[]; attempted_windows=[]

        def analyze_window(page_start: int, page_end: int, depth: int=0) -> None:
            attempted_windows.append({"start":page_start,"end":page_end,"depth":depth})
            if progress:
                progress({"document":path.name,"stage":"page_window_start",
                          "page_window":{"start":page_start,"end":page_end},"depth":depth})
            try:
                report=_run_isolated_page_window(
                    path,config,digest,page_start,page_end,
                    timeout_seconds=float(window_timeout_seconds),progress=progress,
                )
                chunk_reports.append(report)
                if progress:
                    progress({"completed":page_end,"total":full_page_count,"document":path.name,
                              "completed_documents":i-1,"total_documents":len(pdf_paths),
                              "stage":"page_window_complete","page_window":{"start":page_start,"end":page_end},
                              "window_depth":depth})
            except TimeoutError as exc:
                if page_end>page_start:
                    midpoint=(page_start+page_end)//2
                    if progress:
                        progress({"document":path.name,"stage":"window_split_after_timeout",
                                  "page_window":{"start":page_start,"end":page_end},"depth":depth,
                                  "message":str(exc)})
                    analyze_window(page_start,midpoint,depth+1)
                    analyze_window(midpoint+1,page_end,depth+1)
                else:
                    failed_pages.append({"pdf_page_number":page_start,"failure_type":"page_timeout",
                                         "error":str(exc),"status":"processing_failed"})
                    if progress:
                        progress({"document":path.name,"completed":page_start,"total":full_page_count,
                                  "stage":"page_failed","failed_page":page_start,"message":str(exc)})
            except Exception as exc:
                if page_end>page_start:
                    midpoint=(page_start+page_end)//2
                    if progress:
                        progress({"document":path.name,"stage":"window_split_after_error",
                                  "page_window":{"start":page_start,"end":page_end},"depth":depth,
                                  "message":str(exc)})
                    analyze_window(page_start,midpoint,depth+1)
                    analyze_window(midpoint+1,page_end,depth+1)
                else:
                    failed_pages.append({"pdf_page_number":page_start,"failure_type":type(exc).__name__,
                                         "error":str(exc),"status":"processing_failed"})
                    if progress:
                        progress({"document":path.name,"completed":page_start,"total":full_page_count,
                                  "stage":"page_failed","failed_page":page_start,"message":str(exc)})

        for page_start in range(1,full_page_count+1,int(chunk_pages)):
            page_end=min(full_page_count,page_start+int(chunk_pages)-1)
            analyze_window(page_start,page_end)
        elapsed=time.monotonic()-document_started
        if not chunk_reports:
            raise RuntimeError(f"No pages could be analyzed for {path.name}; see failed page records")
        result=_merge_document_chunks(chunk_reports,path.name,path,digest,full_page_count,elapsed)
        failed_pages.sort(key=lambda x:x["pdf_page_number"])
        result["failed_pages"]=failed_pages
        result["failed_page_count"]=len(failed_pages)
        result["failed_page_ranges"]=[]
        if failed_pages:
            failed_numbers={x["pdf_page_number"] for x in failed_pages}
            result["pages"].extend({
                "pdf_page_number":p,"printed_page_number":None,"native_text_chars":0,"native_word_count":0,
                "page_state":"processing_failed","native_text_suspect":True,
                "native_text_suspect_reasons":["Page processing failed or timed out; no extraction completeness claim is made."],
                "text_source":"none","ocr_trigger_reason":None,"ocr_status":"not_run",
                "ocr_word_count":0,"ocr_mean_confidence":None,"ink_ratio":None,
                "table_caption_count":0,"figure_caption_count":0,"grid_status":"not_scanned",
                "grid_vertical_rules":0,"grid_horizontal_rules":0,
            } for p in sorted(failed_numbers))
            result["pages"].sort(key=lambda x:x["pdf_page_number"])
            result["review_queue"]["pages"].extend([x for x in result["pages"] if x.get("page_state")=="processing_failed"])
            result["review_queue_counts"]={k:len(v) for k,v in result["review_queue"].items()}
            result["status"]="analysis_complete_with_page_gaps_review_required"
            result["warnings"].append(f"{len(failed_pages)} physical page(s) failed processing and were not treated as empty or complete.")
        result["page_windowing"].update({
            "attempted_window_count":len(attempted_windows),
            "max_window_depth":max((x["depth"] for x in attempted_windows),default=0),
            "window_timeout_seconds":float(window_timeout_seconds),
            "worker_process_isolation":True,
            "failed_page_count":len(failed_pages),
        })
        target=output_dir/f"{path.stem}-quality.json"
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        results.append({"source_filename":path.name,"source_sha256":result["source_sha256"],
                        "page_count":result["page_count"],"analyzed_pages":result["pages_analyzed"],
                        "failed_page_count":len(failed_pages),"counts":result["counts"],
                        "review_queue_counts":result["review_queue_counts"],"elapsed_seconds":result["elapsed_seconds"],
                        "page_windowing":result["page_windowing"],"file":target.name})
    total_failed=sum(int(x.get("failed_page_count") or 0) for x in results)
    combined={
        "schema_version":"4sight-quality-v242-collection","run_id":run_id,
        "status":"analysis_complete_with_page_gaps_review_required" if total_failed else "analysis_complete_review_required",
        "documents":results,"total_pages":sum(x["page_count"] for x in results),
        "analyzed_pages":sum(x.get("analyzed_pages",0) for x in results),"failed_page_count":total_failed,
        "total_candidates":{k:sum(x["counts"][k] for x in results) for k in ("tables","equations","figures")},
        "manual_review_queue":{k:sum(x["review_queue_counts"][k] for x in results) for k in ("tables","equations","figures","pages")},
        "elapsed_seconds":round(time.monotonic()-started,2),
        "page_windowing":{"enabled":True,"chunk_pages":int(chunk_pages),"pdf_reopened_in_disposable_worker_per_window":True,
                          "window_timeout_seconds":float(window_timeout_seconds),"adaptive_split_on_timeout":True},
        "evidence_policy":{"all_machine_candidates_are_unverified":True,"citation_eligible_without_human_review":False},
        "confidence_policy":{"scores_are_heuristic_triage_ranks_not_probabilities":True,
                             "high_confidence_is_not_human_verification":True,
                             "all_machine_candidates_remain_evidence_blocked":True},
        "document_reports":[x["file"] for x in results],
    }
    (output_dir/"collection-quality-summary.json").write_text(json.dumps(combined,ensure_ascii=False,indent=2),encoding="utf-8")
    return combined

