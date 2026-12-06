"""Rule-based + pattern/layout field extraction from OCR lines (English / Hindi / Kannada)."""
import re
from dataclasses import dataclass, field
from datetime import datetime

from rapidfuzz import fuzz, process

from .ocr import OcrLine
from .schema import load_schema

SEP = r"[\s:：\-–—.=;>]*"
DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d", "%d %b %Y", "%d %B %Y")

# Common form boilerplate / headers that should never be accepted as field values
BOILERPLATE = {
    "village": ("ನಮೂನೆ", "form", "seal", "ಮೊಹರು"),
    "tehsil": ("ಮೊಹರು", "seal", "office"),
    "plot_area": ("ಎಕರೆ ಮತ್ತು ಗುಂಟೆಗಳಲ್ಲಿ", "ನಿಯಮಾವಳಿ", "ಭೂಕಂದಾಯ", "rules"),
    "owner_name": ("if the purchaser", "minor", "guardian", "as shown before", "signature", "thumb impression"),
}

# Stop location values cleanly before the next inline location / header marker
LOC_STOP_RE = re.compile(
    r"\s+(?:Tal\.?|Taluk|Taluka|Tehsil|Mandal|District|Dist\.?|within\s+the|ಹೋಬಳಿ|ಗ್ರಾಮ|ಗಾಮ|ತಾಲ್ಲೂಕು|ತಾಲೂಕು|ಪುಟದ|Baw\?)\b.*$",
    re.IGNORECASE,
)

# Kannada -> canonical Karnataka district names (for RTC header/body detection)
KANNADA_DISTRICTS = {
    "ಬೆಂಗಳೂರು ದಕ್ಷಿಣ": "Bengaluru Urban",
    "ಬೆಂಗಳೂರು ಉತ್ತರ": "Bengaluru Urban",
    "ಬೆಂಗಳೂರು ನಗರ": "Bengaluru Urban",
    "ಬೆಂಗಳೂರು ಗ್ರಾಮಾಂತರ": "Bengaluru Rural",
    "ಬೆಂಗಳೂರು": "Bengaluru Urban",
    "ಬೆ೦ಗಳೂರು": "Bengaluru Urban",
    "ಮೈಸೂರು": "Mysuru",
    "ಮಂಡ್ಯ": "Mandya",
    "ತುಮಕೂರು": "Tumakuru",
    "ಹಾಸನ": "Hassan",
    "ದಕ್ಷಿಣ ಕನ್ನಡ": "Dakshina Kannada",
    "ಉತ್ತರ ಕನ್ನಡ": "Uttara Kannada",
    "ಉಡುಪಿ": "Udupi",
    "ಶಿವಮೊಗ್ಗ": "Shivamogga",
    "ಧಾರವಾಡ": "Dharwad",
    "ಬೆಳಗಾವಿ": "Belagavi",
    "ಕಲಬುರಗಿ": "Kalaburagi",
    "ಬಳ್ಳಾರಿ": "Ballari",
    "ದಾವಣಗೆರೆ": "Davanagere",
    "ಕೋಲಾರ": "Kolar",
    "ಚಿಕ್ಕಬಳ್ಳಾಪುರ": "Chikkaballapur",
    "ಚಿಕ್ಕಮಗಳೂರು": "Chikkamagaluru",
    "ಕೊಡಗು": "Kodagu",
    "ರಾಮನಗರ": "Ramanagara",
}


@dataclass
class Extracted:
    key: str
    value: str
    raw: str
    ocr_conf: float
    label_score: float
    bbox: list[int] | None = None
    source: str = "rules"
    notes: list[str] = field(default_factory=list)


def _is_boilerplate(key: str, value: str) -> bool:
    low = value.lower()
    for bad in BOILERPLATE.get(key, ()):
        if bad in low:
            return True
    if key == "plot_area" and not re.search(r"\d", value):
        return True
    return False


def _label_hits(text: str, fdef: dict) -> list[tuple[int, int, str]]:
    hits = []
    for lang_labels in fdef["labels"].values():
        for label in lang_labels or []:
            # Allow Kannada/Hindi labels even without ASCII word boundary
            end_bound = r"(?![A-Za-z])" if label[-1].isascii() else ""
            for m in re.finditer(re.escape(label) + end_bound, text, flags=re.IGNORECASE):
                rest = text[m.end():]
                # Match when followed by separator (: ： > ; .), or at line start when not a partial prefix before ':'
                if re.match(r"\s*[:：>;]", rest):
                    hits.append((m.start(), m.end(), fdef["key"]))
                elif fdef["key"] in ("tehsil", "survey_number", "registration_number") and re.match(r"\.\s+\S", rest):
                    hits.append((m.start(), m.end(), fdef["key"]))
                elif m.start() <= 1 and not re.match(r"\s+[A-Za-z.]{1,20}\s*[:：>;]", rest):
                    hits.append((m.start(), m.end(), fdef["key"]))
    return hits


def clean_value(fdef: dict, raw: str) -> str:
    v = raw.strip(" \t:：-–—.=|_;,'\"`~>").strip()
    t = fdef["type"]
    key = fdef["key"]
    if key in ("village", "tehsil", "district"):
        v = LOC_STOP_RE.sub("", v).strip(" \t:：-–—.=|_;,'\"`~>")
    if t == "number":
        parts = v.split()
        if len(parts) >= 2 and parts[0].isalpha() and len(parts[0]) <= 4 and any(c.isdigit() for c in parts[1]):
            v = f"{parts[0]} {parts[1]}"            # prefixed ids such as "MR 17/2019"
        else:
            v = parts[0] if parts else v
        v = v.strip(" \t:：-–—.=|_;,'\"`~>")
        # common OCR confusions inside numeric identifiers
        v = re.sub(r"(?<=\d)[Oo](?=\d|/|-|$)", "0", v)
        v = re.sub(r"(?<=\d)[lI|](?=\d|/|-|$)", "1", v)
        v = v.replace("\\", "/")
    elif t == "date":
        v = normalize_date(v) or v
    elif t == "enum":
        match = process.extractOne(v, fdef["values"], scorer=fuzz.WRatio, score_cutoff=70)
        v = match[0] if match else v
    elif t == "text":
        v = re.sub(r"\s{2,}", " ", v)
    return v


def normalize_date(s: str) -> str | None:
    s = s.strip().replace(",", "")
    # Handle ordinal English deed dates: "29th day of AUG 2015" or OCR "22” day of April 2015"
    m_ord = re.search(r"(\d{1,2})(?:st|nd|rd|th|[”\"'°]{1,2})?\s+(?:day\s+of\s+)?([A-Za-z]{3,9})\s+(\d{4})", s, re.IGNORECASE)
    if m_ord:
        day, mon, yr = m_ord.group(1), m_ord.group(2).title(), m_ord.group(3)
        for fmt in ("%d %b %Y", "%d %B %Y"):
            try:
                return datetime.strptime(f"{day} {mon} {yr}", fmt).date().isoformat()
            except ValueError:
                continue
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _extract_patterns(lines: list[OcrLine], by_key: dict[str, dict], found: dict[str, Extracted]) -> None:
    """Fallback pattern & layout extraction for Indian deeds and Karnataka RTC tables."""
    full_text = "\n".join(l.text for l in lines)

    def put_if_missing(key: str, value: str, line: OcrLine, score: float = 0.85) -> None:
        if key in found or key not in by_key:
            return
        cleaned = clean_value(by_key[key], value)
        if not cleaned or _is_boilerplate(key, cleaned):
            return
        found[key] = Extracted(key, cleaned, value, line.conf, score, line.bbox)

    for idx, line in enumerate(lines):
        t = line.text

        # 1. Inline deed location clauses: "... Village : X Tal. Y ... Z District", "Dist. X; P.S. Y", "Mouza-Z"
        m_dist = re.search(r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\s+District\b", t)
        if m_dist:
            put_if_missing("district", m_dist.group(1), line, 0.9)
        m_dist2 = re.search(r"\bDist[.)\s:]+([A-Z][A-Za-z]{2,25})\b", t)
        if m_dist2:
            put_if_missing("district", m_dist2.group(1), line, 0.88)

        m_tal = re.search(r"\bTal[.,]?\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)", t)
        if m_tal:
            put_if_missing("tehsil", m_tal.group(1), line, 0.9)
        m_ps = re.search(r"\bP\.?S\.?\s+([A-Z][A-Za-z]{2,25})\b", t)
        if m_ps:
            put_if_missing("tehsil", m_ps.group(1), line, 0.86)
        m_mouza = re.search(r"\bMouza[\s\-:]+([A-Z][A-Za-z]{2,25})\b", t, re.IGNORECASE)
        if m_mouza:
            put_if_missing("village", m_mouza.group(1), line, 0.88)
        m_jl = re.search(r"(?:J\.?L\.?|4\.1\.)\s*No\.?\s*[:\-]?\s*([0-9S$]{1,4})\b", t, re.IGNORECASE)
        if m_jl:
            jl_val = m_jl.group(1).replace("$", "5").replace("S", "5")
            put_if_missing("survey_number", jl_val, line, 0.84)
        m_hi_teh = re.search(r"तह[0०.ए]?\s*([\u0900-\u097F]{3,25})", t)
        if m_hi_teh:
            put_if_missing("tehsil", m_hi_teh.group(1), line, 0.84)
            put_if_missing("district", m_hi_teh.group(1), line, 0.78)

        # Karnataka RTC header: "... ಕು: <Taluk> ಹೋಬಳಿ :"
        m_kn_tal = re.search(r"(?:ತಾಲ್ಲೂಕು|ತಾಲೂಕು|ಕು)\s*[:：]\s*([^\n:]{2,35}?)(?=\s+ಹೋಬಳಿ)", t)
        if m_kn_tal:
            put_if_missing("tehsil", m_kn_tal.group(1).strip(), line, 0.88)

        m_subreg = re.search(r"Sub-Registrar,?\s+([A-Z][A-Za-z]+)", t)
        if m_subreg:
            put_if_missing("tehsil", m_subreg.group(1), line, 0.82)

        # 2. Deed owner prose: "by Sri E. Ranga Reddy", "<NAME> S/O. <FATHER>", Kannada "<NAME> ಬಿನ್ <FATHER>"
        m_sri = re.search(r"\bby\s+(?:Sri|Smt|Shri|Mr|Mrs)\.?\s+([A-Z][A-Za-z.\s]{3,40})", t)
        if m_sri:
            put_if_missing("owner_name", m_sri.group(1).strip(), line, 0.85)

        m_so = re.search(r"^([A-Z][A-Z.\s]{3,40})\s+S/O\.?\s+", t)
        if m_so:
            put_if_missing("owner_name", m_so.group(1).title().strip(), line, 0.85)

        m_kn_bin = re.search(r"([\u0C80-\u0CFF][\u0C80-\u0CFF\s\u200c\u200d]{2,35}\s+ಬಿನ್[\u200c\u200d\s]+[\u0C80-\u0CFF\s\u200c\u200d]{2,25})", t)
        if m_kn_bin:
            put_if_missing("owner_name", m_kn_bin.group(1).replace("\u200c", "").strip(), line, 0.88)

        # Deed party block: "BETWEEN" followed on the next line by "<PARTY NAME>, situated..."
        if "owner_name" not in found and re.search(r"\bBETWEEN\b", t) and idx + 1 < len(lines):
            nxt_t = lines[idx + 1].text
            m_party = re.match(r"^([A-Z0-9][A-Za-z0-9.!\s&'-]{3,55}?)(?:,|\s+situated|\s+residing|\s+aged|$)", nxt_t)
            if m_party:
                put_if_missing("owner_name", m_party.group(1).replace("!", ".").strip(), lines[idx + 1], 0.84)

        # 3. Ordinal English or Hindi deed date anywhere in endorsement
        if "registration_date" not in found:
            nd = normalize_date(t)
            if nd and re.search(r"day\s+of|dated|date|दिनांक", t, re.IGNORECASE):
                put_if_missing("registration_date", nd, line, 0.88)
            else:
                m_hd = re.search(r"(\d{1,2}[-/.]\d{1,2}[-/.](?:19|20)\d{2})", t)
                if m_hd:
                    nd2 = normalize_date(m_hd.group(1))
                    if nd2:
                        put_if_missing("registration_date", nd2, line, 0.82)

        # 4. Mutation number pattern (e.g. "MR 18/96-97" or "MR 17/2019")
        m_mr = re.search(r"\b(MR\s*\d{1,5}/\d{2,4}(?:-\d{2,4})?)\b", t, re.IGNORECASE)
        if m_mr:
            put_if_missing("mutation_number", m_mr.group(1).upper(), line, 0.9)

        # 5. Karnataka RTC dotted extent format or inline area with explicit units (cents, kanal/marla, acres, sq ft)
        if "plot_area" not in found:
            m_rtc_area = re.search(r"\b([1-9]\d{0,2}|0)\.(\d{2})\.(\d{2})\.(\d{2})\b", t)
            if m_rtc_area:
                ac, gu = int(m_rtc_area.group(1)), int(m_rtc_area.group(2))
                if (ac > 0 or gu > 0) and gu < 40:
                    put_if_missing("plot_area", f"{ac} acres {gu} guntas", line, 0.88)
            else:
                m_km = re.search(r"(\d{1,3})\s*(?:कनाल|ऊनाल|kanals?)\s*(?:(\d{1,2})\s*(?:मरला|मरल|marlas?))?", t, re.IGNORECASE)
                if m_km:
                    area_str = f"{m_km.group(1)} kanal" + (f" {m_km.group(2)} marla" if m_km.group(2) else "")
                    put_if_missing("plot_area", area_str, line, 0.85)
                else:
                    m_unit = re.search(r"(\d+(?:[.,]\d+)?\s*(?:acres?|guntas?|cents?|hectares?|sq\.?\s*(?:ft|feet|m)))\b", t, re.IGNORECASE)
                    if m_unit:
                        val = re.sub(r"(\d),(\d{4})\b", r"\1.\2", m_unit.group(1))
                        put_if_missing("plot_area", val, line, 0.86)

        # 6. Karnataka RTC Khata number next to extent row (e.g. "0.00.00.00 | 80" or "0000000 | 80 RR 513")
        if "khata_number" not in found:
            m_kh = re.search(r"(?:0\.00\.00[.,]00|0000000|000/0000)\s*[| ]\s*(\d{1,5})\b", t)
            if m_kh:
                put_if_missing("khata_number", m_kh.group(1), line, 0.84)

        # 7. Karnataka RTC Survey number + Hissa in tabular rows, or Deed "7357/4 Dated:"
        m_sr_dated = re.search(r"^(\d{1,5}/\d{1,4})\s+Dated\b", t, re.IGNORECASE)
        if m_sr_dated and ("survey_number" not in found or found["survey_number"].value == "1"):
            found["survey_number"] = Extracted("survey_number", m_sr_dated.group(1), m_sr_dated.group(1), line.conf, 0.9, line.bbox)

        if "survey_number" not in found and re.search(r"ಸರ್ವೇ|ಸರ್ವೆ|ಪೂಟ್|ಖರಾಬ್|0\.00\.00", full_text):
            m_sy = re.search(r"(?:^|[\s|])(\d{1,4})\s+[^\d\n]{0,5}\d\.\d{2}\.", t)
            if m_sy and not re.search(r"19\d{2}|20\d{2}", m_sy.group(1)):
                sy = m_sy.group(1)
                m_hissa = re.search(r"2\.\s*(?:ಹಿಸ್ಸಾ|ಹಸ್ಬಾ)[^\d]{0,15}(\d{1,3})\b", full_text)
                if m_hissa:
                    sy = f"{sy}/{m_hissa.group(1)}"
                put_if_missing("survey_number", sy, line, 0.82)

        # 8. Land classification keywords in deed prose
        if "land_classification" not in found:
            if re.search(r"\bnon[\s-]?agricultural\b", t, re.IGNORECASE):
                put_if_missing("land_classification", "Non-agricultural", line, 0.88)

        # 9. Kannada district names in RTC header / body
        if "district" not in found:
            for kn_name, canonical in KANNADA_DISTRICTS.items():
                if kn_name in t:
                    put_if_missing("district", canonical, line, 0.86)
                    break


def extract_fields(lines: list[OcrLine]) -> dict[str, Extracted]:
    schema = load_schema()
    by_key = {f["key"]: f for f in schema}
    found: dict[str, Extracted] = {}

    def offer(fdef, raw, line, label_score):
        value = clean_value(fdef, raw)
        if not value or _is_boilerplate(fdef["key"], value):
            return False
        ex = Extracted(fdef["key"], value, raw, line.conf, label_score, line.bbox)
        cur = found.get(fdef["key"])
        if cur is None or (ex.label_score, ex.ocr_conf) > (cur.label_score, cur.ocr_conf):
            found[fdef["key"]] = ex
        return True

    for i, line in enumerate(lines):
        text = line.text
        hits = []
        for fdef in schema:
            hits += _label_hits(text, fdef)
        # keep longest, non-overlapping label hits (so "Survey Number" beats "Survey")
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        chosen, last_end = [], -1
        for h in hits:
            if h[0] >= last_end:
                chosen.append(h)
                last_end = h[1]
        if chosen:
            for n, (s, e, key) in enumerate(chosen):
                nxt = chosen[n + 1][0] if n + 1 < len(chosen) else len(text)
                raw = re.sub(r"^" + SEP, "", text[e:nxt])
                if not raw and i + 1 < len(lines):      # label alone on a line: value is next line
                    offer(by_key[key], lines[i + 1].text, lines[i + 1], 0.9)
                else:
                    offer(by_key[key], raw, line, 1.0)
            continue
        # fuzzy fallback: "Survay Numbar : 45/2" or "‘Sutvey Number. 45/2" (OCR damaged label or colon read as '.')
        m_sep = re.search(r"[:：>;]|\.(?=\s+\S)", text)
        if m_sep:
            left = text[:m_sep.start()].strip(" \t‘'\"`.,;:-–—|")
            right = text[m_sep.end():]
            best = (0.0, None)
            for fdef in schema:
                for labels in fdef["labels"].values():
                    for label in labels or []:
                        sc = fuzz.ratio(left.lower(), label.lower())
                        if sc > best[0]:
                            best = (sc, fdef)
            if best[1] is not None and best[0] >= 80:
                offer(best[1], right, line, best[0] / 100 * 0.9)

    _extract_patterns(lines, by_key, found)
    return found
