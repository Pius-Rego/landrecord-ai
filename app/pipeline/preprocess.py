"""Paperless-ngx / OCRmyPDF-inspired image preprocessing:
EXIF auto-orient -> alpha removal -> OSD page rotation -> projection-profile deskew
-> denoise/CLAHE/sharpen (preview) + background illumination removal (OCR clean pass).
"""
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps

from ..config import settings


def load_image_upright(path: Path) -> np.ndarray:
    """Load an image honoring EXIF orientation and compositing alpha onto white (like Paperless-ngx)."""
    with Image.open(path) as pil:
        pil = ImageOps.exif_transpose(pil)
        if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
            bg = Image.new("RGB", pil.size, (255, 255, 255))
            rgba = pil.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = pil.convert("RGB")
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def _auto_rotate_osd(gray: np.ndarray) -> np.ndarray:
    """Rotate 90/180/270-degree scans upright via Tesseract OSD (Paperless-ngx rotate_pages)."""
    if not settings.ocr_rotate_pages:
        return gray
    try:
        osd = pytesseract.image_to_osd(gray, output_type=pytesseract.Output.DICT)
        rotate = int(osd.get("rotate", 0))
        conf = float(osd.get("orientation_conf", 0.0))
    except Exception:
        return gray
    if conf < settings.ocr_rotate_threshold or rotate not in (90, 180, 270):
        return gray
    if rotate == 90:
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    if rotate == 180:
        return cv2.rotate(gray, cv2.ROTATE_180)
    return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _deskew_projection(gray: np.ndarray, max_angle: float = 8.0) -> np.ndarray:
    """Projection-profile variance deskew (robust to stamps and dark book-binding edges)."""
    h, w = gray.shape
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    sh, sw = inv.shape
    center = (sw / 2.0, sh / 2.0)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(inv, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(proj))

    # Coarse search (-max_angle..+max_angle step 1.0), then fine search (+/- 0.75 step 0.25)
    best_angle = max(np.arange(-max_angle, max_angle + 0.5, 1.0), key=score)
    best_angle = max(np.arange(best_angle - 0.75, best_angle + 0.8, 0.25), key=score)
    if abs(best_angle) < 0.3:
        return gray
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(best_angle), 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _remove_table_lines(norm: np.ndarray) -> np.ndarray:
    """Suppress long thin horizontal/vertical table ruling lines (Liang et al., 2021)
    while preserving character strokes."""
    inv = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (65, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 65))
    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel, iterations=1)
    mask = cv2.bitwise_or(h_lines, v_lines)
    if int(np.count_nonzero(mask)) == 0:
        return norm
    # Only erase thin ruling lines via light inpainting so intersecting character strokes stay intact
    return cv2.inpaint(norm, mask, 2, cv2.INPAINT_TELEA)


def clean_for_ocr(gray: np.ndarray) -> np.ndarray:
    """Paperless-ngx / OCRmyPDF-style background illumination removal, border wipe,
    and morphological table-line suppression for OCR."""
    bg = cv2.GaussianBlur(gray, (0, 0), 35)
    norm = cv2.divide(gray, bg, scale=255)
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    h, w = norm.shape
    bw, bh = max(4, int(w * 0.01)), max(4, int(h * 0.01))
    for sl in (norm[:bh, :], norm[h - bh:, :], norm[:, :bw], norm[:, w - bw:]):
        if float(np.mean(sl)) < 90:
            sl[:] = 255
    return _remove_table_lines(norm)


def preprocess(img: np.ndarray, min_width: int = 2200) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.shape[1] < min_width:
        s = min_width / gray.shape[1]
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    gray = _auto_rotate_osd(gray)
    gray = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)  # lifts faded ink
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gray = cv2.addWeighted(gray, 1.3, blur, -0.3, 0)                       # crisp character strokes
    return _deskew_projection(gray)
