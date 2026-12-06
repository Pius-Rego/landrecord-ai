"""OCR engines: Tesseract, optional PaddleOCR, and TrOCR for handwritten text lines."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pytesseract
from PIL import Image
from pytesseract import Output

from ..config import settings


@dataclass
class OcrLine:
    text: str
    conf: float                 # 0..1
    bbox: list[int]             # x, y, w, h
    page: int = 1


def _available_langs(requested: str) -> str:
    try:
        have = set(pytesseract.get_languages(config=""))
    except Exception:
        return "eng"
    langs = [l for l in requested.split("+") if l in have]
    return "+".join(langs) or "eng"


def _run_tesseract(gray: np.ndarray, langs: str, page: int = 1) -> list[OcrLine]:
    d = pytesseract.image_to_data(gray, lang=langs, config="--psm 3", output_type=Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, txt in enumerate(d["text"]):
        if txt.strip() and float(d["conf"][i]) >= 0:
            groups.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
    lines = []
    for idxs in groups.values():
        idxs.sort(key=lambda i: d["left"][i])
        x0 = min(d["left"][i] for i in idxs)
        y0 = min(d["top"][i] for i in idxs)
        x1 = max(d["left"][i] + d["width"][i] for i in idxs)
        y1 = max(d["top"][i] + d["height"][i] for i in idxs)
        conf = sum(float(d["conf"][i]) for i in idxs) / len(idxs) / 100.0
        lines.append(OcrLine(" ".join(d["text"][i] for i in idxs), conf, [x0, y0, x1 - x0, y1 - y0], page))
    lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return lines


def tesseract_lines(gray: np.ndarray, page: int = 1, langs: str | None = None) -> list[OcrLine]:
    """Run Tesseract with automatic best-script selection to avoid cross-script hallucinations
    (e.g. Kannada glyphs appearing on Hindi/English deeds when eng+kan+hin are combined)."""
    resolved = _available_langs(langs or settings.ocr_langs)
    parts = resolved.split("+")
    indic = [p for p in parts if p != "eng"]
    if len(indic) <= 1:
        return _run_tesseract(gray, resolved, page)
    # Try eng+<script> per configured Indic script and pick the highest-confidence result
    best_lines: list[OcrLine] = []
    best_score = -1.0
    for script in indic:
        combo = f"eng+{script}" if "eng" in parts else script
        cand = _run_tesseract(gray, combo, page)
        if not cand:
            continue
        avg_conf = sum(l.conf for l in cand) / len(cand)
        if avg_conf > best_score:
            best_score = avg_conf
            best_lines = cand
    return best_lines or _run_tesseract(gray, resolved, page)


@lru_cache(maxsize=1)
def _load_paddleocr():
    """Lazy-load PaddleOCR if installed."""
    from paddleocr import PaddleOCR
    return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)


def paddleocr_lines(gray: np.ndarray, page: int = 1) -> list[OcrLine]:
    """Extract text lines using PaddleOCR; falls back to Tesseract if not installed."""
    try:
        ocr = _load_paddleocr()
    except Exception:
        return tesseract_lines(gray, page)
    result = ocr.ocr(gray, cls=True)
    lines: list[OcrLine] = []
    for block in (result or []):
        if not block:
            continue
        for item in block:
            box, (txt, conf) = item
            txt = (txt or "").strip()
            if not txt:
                continue
            xs = [int(p[0]) for p in box]
            ys = [int(p[1]) for p in box]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            lines.append(OcrLine(txt, float(conf), [x0, y0, max(1, x1 - x0), max(1, y1 - y0)], page))
    lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return lines


@lru_cache(maxsize=1)
def _load_trocr(model_name: str):
    """Lazy-load HuggingFace TrOCR processor & model for handwriting recognition."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.eval()
    return processor, model


def trocr_recognize_crop(gray: np.ndarray, bbox: list[int], pad: int = 4) -> str | None:
    """Run TrOCR on a cropped line region [x, y, w, h]. Returns recognized text or None if unavailable."""
    try:
        processor, model = _load_trocr(settings.trocr_model)
    except Exception:
        return None
    h, w = gray.shape[:2]
    x, y, bw, bh = bbox
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = gray[y0:y1, x0:x1]
    pil_img = Image.fromarray(crop).convert("RGB")
    pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values, max_new_tokens=96)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return text or None


def trocr_refine_lines(gray: np.ndarray, lines: list[OcrLine], threshold: float | None = None) -> list[OcrLine]:
    """Re-read low-confidence (e.g. handwritten/faded) lines using TrOCR when enabled."""
    thresh = settings.trocr_confidence_threshold if threshold is None else threshold
    refined: list[OcrLine] = []
    for line in lines:
        if line.conf < thresh:
            htr_text = trocr_recognize_crop(gray, line.bbox)
            if htr_text:
                refined.append(OcrLine(htr_text, max(line.conf, 0.78), line.bbox, line.page))
                continue
        refined.append(line)
    return refined


def ocr_image(gray: np.ndarray, page: int = 1) -> list[OcrLine]:
    """Single entry point used by the runner. Supports tesseract, paddleocr, trocr, and hybrid modes."""
    engine = settings.ocr_engine
    if engine == "paddleocr":
        lines = paddleocr_lines(gray, page)
    else:
        lines = tesseract_lines(gray, page)

    if engine == "trocr":
        return trocr_refine_lines(gray, lines, threshold=1.01)
    if engine == "hybrid" or settings.enable_trocr:
        return trocr_refine_lines(gray, lines)
    return lines
