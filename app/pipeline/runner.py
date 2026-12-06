"""Orchestrates: load -> preprocess -> OCR -> extract -> (LLM fallback) -> gazetteer -> validate -> score -> persist."""
import time
import traceback
from pathlib import Path

import cv2
import pymupdf as fitz  # PyMuPDF
import numpy as np

from .. import audit
from ..config import settings
from ..db import Document, Field, Issue, SessionLocal, utcnow
from .confidence import field_confidence
from .extract import Extracted, clean_value, extract_fields
from .llm import LLM_CONFIDENCE, llm_extract
from .ocr import OcrLine, ocr_image
from .preprocess import preprocess
from .schema import field_def, load_schema
from .validate import apply_gazetteer, format_ok, validate


def _load_pages(path: Path) -> list[tuple[np.ndarray, list[OcrLine] | None]]:
    """Returns [(image, prebuilt_lines_or_None)] per page. PDFs with a text layer skip OCR."""
    if path.suffix.lower() == ".pdf":
        pages = []
        with fitz.open(path) as pdf:
            for n, page in enumerate(pdf, start=1):
                zoom = 2.0
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
                img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
                lines = None
                if len(page.get_text().strip()) > 50:
                    lines = []
                    for b in page.get_text("dict")["blocks"]:
                        for ln in b.get("lines", []):
                            txt = "".join(s["text"] for s in ln["spans"]).strip()
                            if txt:
                                x0, y0, x1, y1 = [int(v * zoom) for v in ln["bbox"]]
                                lines.append(OcrLine(txt, 0.98, [x0, y0, x1 - x0, y1 - y0], n))
                pages.append((img, lines))
        return pages
    img = cv2.imread(str(path))
    if img is None:
        from PIL import Image  # TIFF etc.
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return [(img, None)]


def process_document(doc_id: int) -> None:
    t0 = time.perf_counter()
    db = SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        doc.status, doc.error = "processing", ""
        db.commit()
        all_lines: list[OcrLine] = []
        preview_bytes = b""
        for n, (img, prebuilt) in enumerate(_load_pages(Path(doc.stored_path)), start=1):
            gray = preprocess(img)
            if n == 1:
                ok, buf = cv2.imencode(".png", gray)
                preview_bytes = buf.tobytes()
                preview = Path(doc.stored_path).with_suffix(".preview.png")
                preview.write_bytes(preview_bytes)
                doc.preview_path = str(preview)
            lines = prebuilt if prebuilt is not None else ocr_image(gray, n)
            all_lines += lines
        doc.pages = max(l.page for l in all_lines) if all_lines else 1
        doc.raw_text = "\n".join(l.text for l in all_lines)
        doc.ocr_confidence = round(sum(l.conf for l in all_lines) / len(all_lines), 3) if all_lines else 0.0

        found = extract_fields(all_lines)

        # Optional LLM fallback: fill missing fields only (never overwrites rule-based results)
        missing = [f["key"] for f in load_schema() if f["key"] not in found]
        if missing and settings.anthropic_api_key and preview_bytes:
            for k, v in llm_extract(preview_bytes).items():
                if k in missing:
                    found[k] = Extracted(k, clean_value(field_def(k), v), v, LLM_CONFIDENCE, 0.8, None, "llm")

        values = {k: e.value for k, e in found.items()}
        fixes = apply_gazetteer(db, values)
        for k, (old, new) in fixes.items():
            found[k].value, found[k].source = new, "gazetteer"
            values[k] = new

        for f in list(doc.fields):
            db.delete(f)
        for f in list(doc.issues):
            db.delete(f)
        db.flush()

        for fdef in load_schema():
            e = found.get(fdef["key"])
            if not e:
                continue
            conf = field_confidence(e.ocr_conf, format_ok(fdef, e.value), e.label_score, e.source)
            db.add(Field(document_id=doc.id, key=e.key, value=e.value, original_value=e.value,
                         confidence=conf, source=e.source, uncertain=conf < settings.review_threshold,
                         bbox=e.bbox))
        issues = validate(db, values, doc.state or settings.default_state, doc.id)
        for i in issues:
            db.add(Issue(document_id=doc.id, **i))

        if not doc.district and values.get("district"):
            doc.district = values["district"]
        db.flush()
        has_uncertain = db.query(Field).filter_by(document_id=doc.id, uncertain=True).count() > 0
        needs_review = has_uncertain or any(i["severity"] == "error" for i in issues)
        doc.status = "needs_review" if (needs_review or not found) else "validated"
        doc.processing_ms = int((time.perf_counter() - t0) * 1000)
        doc.processed_at = utcnow()
        db.commit()
        audit.log(db, "system", "processed", "document", doc.id,
                  {"status": doc.status, "fields": len(found), "issues": len(issues),
                   "ocr_conf": doc.ocr_confidence, "processing_ms": doc.processing_ms})
    except Exception as exc:
        db.rollback()
        doc = db.get(Document, doc_id)
        if doc:
            doc.status, doc.error = "failed", f"{exc}"
            db.commit()
            audit.log(db, "system", "failed", "document", doc_id, {"error": str(exc)})
        traceback.print_exc()
    finally:
        db.close()
