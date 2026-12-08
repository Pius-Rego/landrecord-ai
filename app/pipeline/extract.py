"""Rule-based + pattern/layout field extraction from OCR lines (English / Hindi / Kannada)."""
import re
from dataclasses import dataclass, field
from datetime import datetime

from rapidfuzz import fuzz, process

from .ocr import OcrLine
from .schema import load_schema

SEP = r"[\s:：\-–—.=;>]*"
DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d", "%d %b %Y", "%d %B %Y")

DOCUMENT_TYPE_LABELS = {
    "rtc": "RTC / Record of Rights",
    "sale_deed": "Sale Deed",
    "registration_agreement": "Registration Agreement",
    "historical_register": "Historical Land Register",
}


def detect_document_type(raw_text: str) -> str:
    """Classify a land document into 'rtc', 'sale_deed', 'registration_agreement', or 'historical_register'."""
    t = (raw_text or "").lower()
    if not t.strip():
        return "rtc"

    hist_patterns = (
        r"\bland\s+records\s+during\s+18\d{2}", r"\bhand\s*written\s+rtc\b",
        r"\bvillage\s+(?:account\s+)?form\s+no\.?\s*[12]\b", r"\bbhoomiya\s+register\b",
        r"ಭೂಮಿಯ\s*ರಜಿಸ್ಟರ", r"ರಜಿಸ್ಟರ", r"ಗ್ರಾಮ\s*ನಮೂನೆ\s*ನಂಬರು", r"ನಮೂನೆ\s*ನಂಬರು",
        r"\b18\d{2}\s*[-–]\s*\d{2,4}\b", r"\bfrom\s+19[0-8]\d\s+to\s+(?:19|20)\d{2}\b",
        r"ಸನೆ\s*18\d{2}", r"ಜಿರಾಯತ", r"ಬಾಗಾಯತ", r"ಜೂಡಿ", r"ಇನಾಮ", r"ಶೇರಾ",
    )
    sale_patterns = (
        r"\babsolute\s+sale\s+deed\b", r"\bsale\s+deed\b", r"\bdeed\s+of\s+sale\b",
        r"\bconveyance\s+deed\b", r"\bvendor\b", r"\bvendee\b",
        r"\bsale\s+consideration\b", r"\bconsideration\s+amount\b",
        r"\bparticulars\s+of\s+the\s+property\s+sold\b", r"ಕ್ರಯ\s*ಪತ್ರ", r"विक्रय\s*पत्र", r"बैनामा",
    )
    reg_patterns = (
        r"\bagreement\s+(?:of|to)\s+sale\b", r"\bregistration\s+agreement\b",
        r"\bdeed\s+of\s+gift\b", r"\bgift\s+deed\b", r"\bsettlement\s+deed\b",
        r"\blease\s+deed\b", r"\brectification\s+deed\b", r"\bpower\s+of\s+attorney\b",
        r"\bpresentation\s+endorsement\b", r"\bregistration\s+act\b",
        r"\bindia\s+non\s+judicial\b", r"\bsub[\s-]?registrar\b", r"\bstamp\s+duty\b",
        r"\bexecutant\b", r"\bclaimant\b", r"ದಾನ\s*ಪತ್ರ", r"दस्तावेज", r"पट्टा\s*नामा", r"దస్తావేజు",
    )
    rtc_patterns = (
        r"\brecord\s+of\s+rights\b", r"\brtc\b", r"\bpahani\b", r"\bform\s*(?:no\.?\s*)?16\b",
        r"\bkhatedar\b", r"\bcultivator\b", r"\bmutation\b", r"\bhissa\b",
        r"ಫಾರಂ\s*ನಂ", r"ಪಹಣಿ", r"ಸರ್ವೇ\s*ನಂಬರ್", r"ಖಾತೆ", r"ಒಟ್ಟು\s*ವಿಸ್ತೀರ್ಣ",
    )

    hist_score = sum(2 if i < 8 else 1 for i, p in enumerate(hist_patterns) if re.search(p, t))
    sale_score = sum(2 if i < 4 else 1 for i, p in enumerate(sale_patterns) if re.search(p, t))
    reg_score = sum(2 if i < 7 else 1 for i, p in enumerate(reg_patterns) if re.search(p, t))
    rtc_score = sum(2 if i < 4 else 1 for i, p in enumerate(rtc_patterns) if re.search(p, t))

    if hist_score >= 2 and hist_score >= rtc_score and hist_score >= sale_score:
        return "historical_register"
    if sale_score >= 2 and sale_score >= rtc_score and sale_score >= reg_score:
        return "sale_deed"
    if reg_score >= 2 and reg_score > rtc_score:
        return "registration_agreement"
    if sale_score > rtc_score and sale_score > 0:
        return "sale_deed"
    return "rtc"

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
    "ಗದಗ": "Gadag",
    "ಧಾರವಾಡ": "Dharwad",
    "ಧಾರವಾಡಜಿಲ್ಲಾ": "Dharwad",
    "ಹಾವೇರಿ": "Haveri",
    "ವಿಜಯಪುರ": "Vijayapura",
    "ಬಾಗಲಕೋಟೆ": "Bagalkot",
}

KANNADA_TALUKS = {
    "ಗದಗ": "Gadag",
    "ರೋಣ": "Ron",
    "ಶಿರಹಟ್ಟಿ": "Shirahatti",
    "ನರಗುಂದ": "Nargund",
    "ಮುಂಡರಗಿ": "Mundargi",
    "ಹುಬ್ಬಳ್ಳಿ": "Hubballi",
    "ಧಾರವಾಡ": "Dharwad",
    "ನವಲಗುಂದ": "Navalgund",
    "ಕಲಘಟಗಿ": "Kalghatgi",
    "ಕುಂದಗೋಳ": "Kundgol",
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
        if key in ("consideration_amount", "stamp_duty"):
            v = re.sub(r"/-?$", "", v).strip()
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
    m_num = re.search(r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}-\d{2}-\d{2})\b", s)
    cand = m_num.group(1) if m_num else s
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cand, fmt).date().isoformat()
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

        # 10. Sale Deed & Registration Agreement specific patterns
        # Sub-Registrar office
        m_sro = re.search(r"(?:Office\s+of\s+the\s+)?((?:Joint\s+)?Sub[\s-]?Registrar(?:\s*,?\s*[A-Za-z0-9][A-Za-z0-9\s-]{1,35})?)", t, re.IGNORECASE)
        if m_sro:
            sro_val = re.sub(r"\s+(?:along|with|on|at|dated|under)\b.*$", "", m_sro.group(1), flags=re.IGNORECASE).strip(" ,.:")
            if len(sro_val) >= 12:
                put_if_missing("sub_registrar_office", sro_val, line, 0.88)

        # Registration / Document number (e.g. Doct No. 8669/2015, Doc No: BNG-1-04521-2024-25)
        m_docno = re.search(r"\b(?:Doct\.?|Doc\.?|Document|Regn\.?|Registration|CS)\s*No\.?\s*[:\-]?\s*([A-Za-z0-9]{1,8}[/\-][A-Za-z0-9/\-]{2,20})\b", t, re.IGNORECASE)
        if m_docno:
            put_if_missing("registration_number", m_docno.group(1), line, 0.9)

        # Book / Volume number
        m_bk = re.search(r"\b((?:Book|Bk)\s*[\-:.]?\s*\d+(?:\s*,?\s*(?:Vol(?:ume)?|CS\s*No\.?)\s*[\-:.]?\s*[0-9/\-]+)?)", t, re.IGNORECASE)
        if m_bk:
            put_if_missing("book_volume_number", m_bk.group(1).strip(), line, 0.85)

        # Consideration / Sale Value
        m_cons = re.search(r"(?:Sale\s+Consideration|Consideration(?:\s+Amount)?|Total\s+Set\s+Forth\s+Value|Market\s+Value)[^\d\n]{0,20}((?:Rs\.?|INR|₹)?\s*[\d,]+(?:\.\d{1,2})?(?:/-)?)", t, re.IGNORECASE)
        if m_cons:
            val = m_cons.group(1).strip()
            if not re.match(r"^(?:Rs|INR|₹)", val, re.IGNORECASE):
                val = f"Rs. {val}"
            put_if_missing("consideration_amount", val, line, 0.9)

        # Stamp Duty / Non-Judicial Stamp Paper denomination
        m_sd = re.search(r"(?:Stamp\s+Duty(?:\s+Paid)?|Value\s+of\s+Stamp\s+Paper)\s*[:\-]?\s*(?:Rs\.?\s*[:\-]?\s*)?([\d,]+(?:\.\d{1,2})?(?:/-)?|[A-Z][A-Z\s]{4,35}ONLY)", t, re.IGNORECASE)
        if m_sd:
            val = m_sd.group(1).strip()
            if re.match(r"^\d", val):
                val = f"Rs. {val}"
            put_if_missing("stamp_duty", val, line, 0.88)
        elif "stamp_duty" not in found and re.search(r"INDIA\s+NON\s+JUDICIAL", full_text, re.IGNORECASE):
            m_nj = re.search(r"\bRs\.?\s*([1-9]\d{1,5}(?:,\d{2,3})*)\b", t)
            if m_nj:
                put_if_missing("stamp_duty", f"Rs. {m_nj.group(1)}", line, 0.8)

        # Seller / Vendor & Buyer / Vendee prose clauses
        m_v = re.search(r"\b(?:Sri|Smt|Shri|Mr|Mrs|M/s)\.?\s+([A-Z][A-Za-z.\s]{2,40}?)(?:,|\s+S/o|\s+W/o|\s+D/o|\s+aged|\s+residing).*?(?:VENDOR|SELLER|TRANSFEROR|DONOR|EXECUTANT)", t, re.IGNORECASE)
        if m_v:
            put_if_missing("seller_name", m_v.group(1).strip(), line, 0.88)
        m_b = re.search(r"\b(?:Sri|Smt|Shri|Mr|Mrs|M/s)\.?\s+([A-Z][A-Za-z.\s]{2,40}?)(?:,|\s+S/o|\s+W/o|\s+D/o|\s+aged|\s+residing).*?(?:VENDEE|PURCHASER|BUYER|TRANSFEREE|DONEE|CLAIMANT)", t, re.IGNORECASE)
        if m_b:
            put_if_missing("buyer_name", m_b.group(1).strip(), line, 0.88)

        # Property Boundaries / Schedule line
        if "property_boundaries" not in found and re.search(r"\b(?:East|North)\s*[:\-]", t, re.IGNORECASE) and re.search(r"\b(?:West|South)\s*[:\-]", t, re.IGNORECASE):
            put_if_missing("property_boundaries", t.strip(), line, 0.86)

        # Witnesses prose (e.g. "Witnesses: 1. X, 2. Y")
        m_wit = re.search(r"\bWitness(?:es)?\s*[:\-]\s*([A-Za-z][A-Za-z0-9.,\s&/-]{3,90})", t, re.IGNORECASE)
        if m_wit:
            put_if_missing("witness_names", m_wit.group(1).strip(), line, 0.84)

        # 11. Historical Land Register (Bombay-Karnataka Village Form No. 1 / Handwritten RTC)
        # Record year / period (e.g. "Land Records during 1875-76", "FROM 1968 TO 2001", "ಸನೆ 1875-76")
        m_yr = re.search(r"\b((?:18|19)\d{2}\s*[-–]\s*\d{2,4})\b", t)
        if m_yr:
            put_if_missing("record_year", re.sub(r"\s+", "", m_yr.group(1)).replace("–", "-"), line, 0.92)
        else:
            m_yr_span = re.search(r"\bfrom\s+((?:18|19)\d{2})\s+to\s+((?:18|19|20)\d{2})\b", t, re.IGNORECASE)
            if m_yr_span:
                put_if_missing("record_year", f"{m_yr_span.group(1)}-{m_yr_span.group(2)}", line, 0.92)

        # Archival form / register title
        if "form_type" not in found:
            if re.search(r"hand\s*written\s+rtc", t, re.IGNORECASE):
                put_if_missing("form_type", "Handwritten RTC (Village Account Form No. 2)", line, 0.92)
            elif re.search(r"ಭೂಮಿಯ\s*ರಜಿಸ್ಟರ|bhoomiya\s+register", t, re.IGNORECASE):
                put_if_missing("form_type", "Village Form No. 1 (Bhoomiya Register)", line, 0.9)
            elif re.search(r"ಗ್ರಾಮ\s*ನಮೂನೆ\s*ನಂಬರು|village\s+form\s+no\.?\s*1|land\s+records\s+during\s+18\d{2}", t, re.IGNORECASE):
                put_if_missing("form_type", "Village Form No. 1 (Land Register)", line, 0.9)

        # Archival Kannada Taluk / District without colons (e.g. "ತಾಲೂಕ ಗದಗ ಜಿಲ್ಲಾ ಧಾರವಾಡ")
        m_arch_tal = re.search(r"ತಾಲೂಕ(?:ು)?\s*[:：\-]?\s*([\u0C80-\u0CFF]{2,20})", t)
        if m_arch_tal:
            tal_raw = m_arch_tal.group(1).strip()
            put_if_missing("tehsil", KANNADA_TALUKS.get(tal_raw, tal_raw), line, 0.86)
        else:
            for kn_tal, en_tal in KANNADA_TALUKS.items():
                if kn_tal in t and "ತಾಲೂಕ" in t:
                    put_if_missing("tehsil", en_tal, line, 0.85)
                    break

        m_arch_dist = re.search(r"ಜಿಲ್ಲಾ\s*[:：\-]?\s*([\u0C80-\u0CFF]{2,20})", t)
        if m_arch_dist:
            dist_raw = m_arch_dist.group(1).strip()
            put_if_missing("district", KANNADA_DISTRICTS.get(dist_raw, dist_raw), line, 0.86)

        m_mauje = re.search(r"(?:ಮೌಜೆ|ಮೌಜೇ|Mauje)\s*[:：\-]?\s*([\u0C80-\u0CFFA-Za-z]{2,25})", t, re.IGNORECASE)
        if m_mauje:
            put_if_missing("village", m_mauje.group(1).strip(), line, 0.84)

    # Cross-populate owner_name <-> buyer_name when buyer/seller parties are extracted
    doc_type = detect_document_type(full_text)
    if "owner_name" not in found and "buyer_name" in found:
        b = found["buyer_name"]
        found["owner_name"] = Extracted("owner_name", b.value, b.raw, b.ocr_conf, b.label_score, b.bbox, b.source)
    elif doc_type in ("sale_deed", "registration_agreement") and "buyer_name" not in found and "owner_name" in found:
        o = found["owner_name"]
        found["buyer_name"] = Extracted("buyer_name", o.value, o.raw, o.ocr_conf, o.label_score, o.bbox, o.source)
    elif "owner_name" not in found and "seller_name" in found:
        s = found["seller_name"]
        found["owner_name"] = Extracted("owner_name", s.value, s.raw, s.ocr_conf, s.label_score * 0.9, s.bbox, s.source)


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


def extract_table_rows(raw_text: str) -> list[dict]:
    """Reconstruct multi-row joint-holder / parcel entries from tabular RTC text
    (Singh & Middleton, 2025; Liang et al., 2021)."""
    rows: list[dict] = []
    seen: set[str] = set()
    for line in (raw_text or "").splitlines():
        t = line.replace("\u200c", "").strip()
        if len(t) < 4:
            continue
        m_holder = (
            re.search(r"([\u0C80-\u0CFF][\u0C80-\u0CFF\s]{2,35}\s+ಬಿನ್\s+[\u0C80-\u0CFF\s]{2,25})", t)
            or re.search(r"([\u0C80-\u0CFF][\u0C80-\u0CFF\s]{2,30})(?=\s*(?:ಮೇಲಿನ\s*ಜ|0\.00\.00|0000000|1\.\d{2}\.))", t)
        )
        if not m_holder:
            continue
        name = re.sub(r"\s{2,}", " ", m_holder.group(1)).strip(" |.,:-")
        if len(name) < 3 or name in seen or any(w in name for w in ("ನಮೂನೆ", "ವಿಸ್ತೀರ್ಣ", "ಹೆಸರು", "ಕಂದಾಯ")):
            continue
        seen.add(name)
        m_ext = re.search(r"\b(\d{1,2}\.\d{2}\.\d{2}[.,]\d{2})\b", t)
        m_kh = re.search(r"(?:0\.00\.00[.,]00|0000000|1\.\d{2}\.\d{2}\.\d{2})\s*[| ]\s*(\d{1,5})\b", t)
        share = "Joint holder (ಮೇಲಿನ ಜಂಟಿ)" if "ಮೇಲಿನ" in t else "Recorded holder"
        rows.append({
            "holder_name": name,
            "extent": m_ext.group(1).replace(",", ".") if m_ext else "",
            "khata_number": m_kh.group(1) if m_kh else "",
            "share_note": share,
        })
    return rows
