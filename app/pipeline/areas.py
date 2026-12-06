"""Parse land-area strings into square metres and check unit consistency."""
import re

SQM = {
    "acre": 4046.8564224, "gunta": 101.17141056, "hectare": 10000.0,
    "sqft": 0.09290304, "sqm": 1.0, "cent": 40.4685642,
    "kanal": 505.8570528, "marla": 25.29285264,
}
UNIT_PATTERNS = [
    ("acre", r"acres?|ac\b|ಎಕರೆ|एकड़|एकड"),
    ("gunta", r"guntas?|gunthas?|ಗುಂಟೆ|गुंटा"),
    ("hectare", r"hectares?|ha\b|हेक्टेयर"),
    ("kanal", r"kanals?|कनाल|ऊनाल"),
    ("marla", r"marlas?|मरला|मरल"),
    ("sqft", r"sq\.?\s*ft|square\s*feet|sq\.?\s*feet|sft"),
    ("sqm", r"sq\.?\s*m(?:etres?|eters?)?\b|square\s*met"),
    ("cent", r"cents?\b"),
]


def parse_area_details(text: str, style: str = "metric") -> tuple[float | None, list[str], list[str]]:
    """Return (sqm_or_None, detected_units, unit_consistency_warnings)."""
    # Normalize OCR decimal comma (e.g. "26,5856 Cents" -> "26.5856 Cents"), keep thousands commas removed
    t = re.sub(r"(\d),(\d{4})\b", r"\1.\2", text.lower()).replace(",", "")
    total, matched = 0.0, False
    units_found: list[str] = []
    warnings: list[str] = []

    for unit, pat in UNIT_PATTERNS:
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:" + pat + ")", t):
            val = float(m.group(1))
            total += val * SQM[unit]
            matched = True
            if unit not in units_found:
                units_found.append(unit)
            if unit == "gunta" and val >= 40:
                warnings.append(f"Gunta value ({val:g}) is 40 or more (40 guntas = 1 acre); verify area units")

    if matched:
        if style == "acre_gunta":
            non_standard = [u for u in units_found if u not in ("acre", "gunta")]
            if non_standard:
                warnings.append(
                    f"Area uses {', '.join(non_standard)} instead of standard acre/gunta units for this state"
                )
        if len(units_found) > 1 and set(units_found) != {"acre", "gunta"}:
            warnings.append(f"Mixed area units detected ({', '.join(units_found)}); verify unit consistency")
        return total, units_found, warnings

    # Karnataka RTC dotted format: "3.30.00.00" or "3.29.00" (acres.guntas.annas[.00])
    m = re.fullmatch(r"\s*(\d{1,3})\.(\d{2})\.(\d{2})(?:\.(\d{2}))?\s*", t)
    if m and style == "acre_gunta":
        acres, guntas = int(m.group(1)), int(m.group(2))
        if guntas >= 40:
            warnings.append(f"Gunta value ({guntas}) is 40 or more in '{text.strip()}' (40 guntas = 1 acre)")
        return acres * SQM["acre"] + guntas * SQM["gunta"], ["acre", "gunta"], warnings

    m = re.fullmatch(r"\s*(\d+)\s*[-/]\s*(\d{1,2})\s*", t)   # "2-10" -> 2 acres 10 guntas
    if m and style == "acre_gunta":
        acres, guntas = int(m.group(1)), int(m.group(2))
        if guntas >= 40:
            warnings.append(f"Gunta value ({guntas}) is 40 or more in '{text.strip()}' (40 guntas = 1 acre)")
        return acres * SQM["acre"] + guntas * SQM["gunta"], ["acre", "gunta"], warnings

    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", t)
    if m:
        warnings.append("Plot area is missing an explicit unit (e.g., acres, guntas, hectares, sq m)")
        return float(m.group(1)) * (SQM["acre"] if style == "acre_gunta" else 1.0), [], warnings

    return None, [], warnings


def area_to_sqm(text: str, style: str = "metric") -> float | None:
    sqm, _, _ = parse_area_details(text, style)
    return sqm
