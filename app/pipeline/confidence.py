"""Per-field confidence = weighted OCR confidence, format validity and label match."""


def field_confidence(ocr_conf: float, format_valid: bool, label_score: float, source: str = "rules") -> float:
    if source == "human":
        return 1.0
    fmt = 1.0 if format_valid else 0.35
    c = 0.5 * min(max(ocr_conf, 0.0), 1.0) + 0.3 * fmt + 0.2 * min(max(label_score, 0.0), 1.0)
    return round(min(c, 0.99), 3)
