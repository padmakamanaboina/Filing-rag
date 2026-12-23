"""PDF -> list of page texts (index = page number, 0-based). Needs PyMuPDF: pip install pymupdf.

Rich extraction (optional, both gracefully skipped if not installed):
- Tables  : PyMuPDF's page.get_text() (includes all tables text) + optional page.find_tables() for structured tables
- Image OCR: easyocr (pip install easyocr) or pytesseract (needs Tesseract binary)

Bumps the cache version so old text-only caches get regenerated with tables + OCR text.
"""
import io
import json
import re
from pathlib import Path

_CACHE_VERSION = "v4-fast"

_EASYOCR_READER = None
_EASYOCR_TRIED = False


def _extract_tables(page) -> str:
    """Table text is already included in page.get_text() — no extra step needed."""
    return ""


def _get_easyocr_reader():
    global _EASYOCR_READER, _EASYOCR_TRIED
    if _EASYOCR_TRIED:
        return _EASYOCR_READER
    _EASYOCR_TRIED = True
    try:
        import easyocr
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception:
        _EASYOCR_READER = None
    return _EASYOCR_READER


def _ocr_image(doc, xref) -> str:
    try:
        import fitz
        pix = fitz.Pixmap(doc, xref)
        if pix.n - pix.alpha > 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        img_bytes = pix.tobytes("png")
    except Exception:
        return ""

    reader = _get_easyocr_reader()
    if reader is not None:
        try:
            result = reader.readtext(img_bytes, detail=0)
            if result:
                return " ".join(result)
        except Exception:
            pass

    try:
        import pytesseract
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        text = pytesseract.image_to_string(img).strip()
        if text:
            return text
    except Exception:
        pass
    return ""


def _extract_image_ocr(page, doc) -> str:
    parts = []
    try:
        for img in page.get_images(full=True):
            xref = img[0]
            text = _ocr_image(doc, xref)
            if text.strip():
                parts.append("IMAGE_OCR: " + text.strip())
    except Exception:
        pass
    return " ".join(parts)


def _page_text(page, doc) -> str:
    text = page.get_text() or ""
    tables = _extract_tables(page)
    if tables.strip():
        text += " " + tables
    ocr = _extract_image_ocr(page, doc)
    if ocr.strip():
        text += " " + ocr
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(pdf_path: str | Path) -> list[str]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise SystemExit("PyMuPDF is missing. Run: pip install pymupdf")
    with fitz.open(str(pdf_path)) as doc:
        return [_page_text(page, doc) for page in doc]


def load_pages(doc_name: str, pdf_dir: Path, cache_dir: Path, extractor=extract_pages) -> list[str] | None:
    cache = cache_dir / f"{doc_name}.json"
    if cache.exists():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("_version") == _CACHE_VERSION:
                return data["pages"]
        except Exception:
            pass
    pdf = pdf_dir / f"{doc_name}.pdf"
    if not pdf.exists():
        return None
    pages = extractor(pdf)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"_version": _CACHE_VERSION, "pages": pages}), encoding="utf-8")
    return pages