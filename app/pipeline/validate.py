"""Business-rule validation, gazetteer auto-correction and duplicate detection."""
import re
from datetime import date

from rapidfuzz import fuzz, process
from sqlalchemy.orm import Session

from ..db import Document, Field, LearnedValue
from .areas import area_to_sqm, parse_area_details
from .schema import load_rules, load_schema


def apply_gazetteer(db: Session, values: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Fix OCR typos in village/taluk/district using values humans approved before.
    Returns {key: (old, new)} for corrections applied."""
    fixes = {}
    for f in load_schema():
        if not f.get("gazetteer") or not values.get(f["key"]):
            continue
        known = [r.value for r in db.query(LearnedValue).filter(LearnedValue.key == f["key"]).all()]
        if not known or values[f["key"]] in known:
            continue
        m = process.extractOne(values[f["key"]], known, scorer=fuzz.WRatio, score_cutoff=88)
        if m:
            fixes[f["key"]] = (values[f["key"]], m[0])
    return fixes


def format_ok(fdef: dict, value: str) -> bool:
    if not value:
        return False
    if fdef["type"] == "date":
        return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))
    if fdef["type"] == "enum":
        return value in fdef["values"]
    if fdef["type"] == "area":
        return area_to_sqm(value) is not None
    if fdef.get("pattern"):
        return bool(re.fullmatch(fdef["pattern"], value))
    return True


def validate(db: Session, values: dict[str, str], state: str, doc_id: int | None = None,
             doc_type: str = "rtc") -> list[dict]:
    rules = load_rules(state)
    issues: list[dict] = []

    def add(key, rule, sev, msg):
        issues.append({"field_key": key, "rule": rule, "severity": sev, "message": msg})

    is_deed = doc_type in ("sale_deed", "registration_agreement")
    is_hist = doc_type == "historical_register"
    for f in load_schema():
        k = f["key"]
        v = values.get(k, "")
        if f.get("required") and not v:
            # On historical archival ledgers, cursive handwritten body cells often need higher-res crops
            # or Vision AI; emit actionable warnings rather than generic blocking errors.
            if is_hist:
                add(k, "archival_handwriting", "warn",
                    f"{f['title']} was not legible from the low-resolution archival ledger (upload zoomed crop or enable Vision AI)")
                continue
            # On sale deeds / registration agreements, registration_number can stand in for survey_number
            # and sub_registrar_office can stand in for tehsil (emitting a warning rather than blocking error).
            if is_deed and k == "survey_number" and values.get("registration_number"):
                add(k, "recommended", "warn", "Survey number is not listed on this deed (verify against RTC)")
                continue
            if is_deed and k == "tehsil" and values.get("sub_registrar_office"):
                add(k, "recommended", "warn", "Tehsil / Taluk is not explicitly listed (Sub-Registrar office recorded)")
                continue
            add(k, "required", rules.get("required_severity", "error"), f"{f['title']} is missing")
            continue
        if v and not format_ok(f, v):
            add(k, "format", "error" if f["type"] != "text" else "warn", f"{f['title']} '{v}' has an invalid format")

    if is_hist:
        add("", "archival_guidance", "warn",
            "Historical handwritten land register detected — verify cursive Kannada table cells against a zoomed-in crop or configure GEMINI_API_KEY / ANTHROPIC_API_KEY for Vision AI transcription.")

    if doc_type == "sale_deed":
        for k, label in (
            ("seller_name", "Seller / Vendor name"),
            ("buyer_name", "Buyer / Vendee name"),
            ("consideration_amount", "Sale consideration amount"),
            ("registration_number", "Registration / Document number"),
            ("registration_date", "Registration / Execution date"),
        ):
            if not values.get(k):
                add(k, "deed_recommended", "warn", f"{label} is not recorded on this Sale Deed")
    elif doc_type == "registration_agreement":
        for k, label in (
            ("registration_number", "Registration / Document number"),
            ("registration_date", "Registration / Execution date"),
            ("sub_registrar_office", "Sub-Registrar office"),
        ):
            if not values.get(k):
                add(k, "agreement_recommended", "warn", f"{label} is not recorded on this Registration Agreement")

    for key in rules.get("dates_not_future", []):
        v = values.get(key, "")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) and date.fromisoformat(v) > date.today():
            add(key, "date_future", "error", f"{key.replace('_', ' ').title()} is in the future")

    if values.get("mutation_date") and values.get("registration_date"):
        a, b = values["registration_date"], values["mutation_date"]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", a) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", b) and b < a:
            add("mutation_date", "date_order", "warn", "Mutation date is earlier than registration date")

    for key, allowed in (rules.get("enums") or {}).items():
        v = values.get(key, "")
        if v and v not in allowed:
            close = process.extractOne(v, allowed, scorer=fuzz.WRatio, score_cutoff=80)
            hint = f" (did you mean '{close[0]}'?)" if close else ""
            add(key, "enum", "warn", f"{key.title()} '{v}' is not in the state list{hint}")

    if values.get("plot_area"):
        sqm, _, unit_warnings = parse_area_details(values["plot_area"], rules.get("area_style", "metric"))
        for msg in unit_warnings:
            add("plot_area", "unit_consistency", "warn", msg)
        if sqm is not None and not (rules.get("area_min_sqm", 1) <= sqm <= rules.get("area_max_sqm", 4e7)):
            add("plot_area", "area_range", "warn", f"Area of {sqm:,.0f} sq m is outside the expected range")

    issues += find_duplicates(db, values, doc_id)
    return issues


def suggest_corrections(db: Session, values: dict[str, str], state: str) -> dict[str, list[dict]]:
    """Generate non-destructive post-hoc OCR correction suggestions (Lyu et al., 2021; Veerendernath et al., 2025).
    Never silently mutates owner names or survey numbers; lets reviewers confirm suggestions."""
    rules = load_rules(state)
    suggestions: dict[str, list[dict]] = {}

    def add_sug(key: str, suggested: str, reason: str):
        if suggested and suggested != values.get(key):
            suggestions.setdefault(key, []).append({"value": suggested, "reason": reason})

    # 1. State enum suggestions (e.g., canonical Karnataka district spelling)
    for key, allowed in (rules.get("enums") or {}).items():
        v = (values.get(key) or "").strip()
        if v and v not in allowed:
            m = process.extractOne(v, allowed, scorer=fuzz.WRatio, score_cutoff=72)
            if m:
                add_sug(key, m[0], f"Closest official {state.title()} {key} ({int(m[1])}% match)")

    # 2. Learned gazetteer suggestions for village / taluk / district
    for f in load_schema():
        if not f.get("gazetteer"):
            continue
        k = f["key"]
        v = (values.get(k) or "").strip()
        if not v:
            continue
        known = [r.value for r in db.query(LearnedValue).filter(LearnedValue.key == k).all()]
        if known and v not in known:
            m = process.extractOne(v, known, scorer=fuzz.WRatio, score_cutoff=78)
            if m:
                add_sug(k, m[0], f"Previously approved {k} in gazetteer ({int(m[1])}% match)")

    # 3. Plot area OCR punctuation suggestion (e.g. "26:5856 Cents" -> "26.5856 Cents")
    area_v = (values.get("plot_area") or "").strip()
    if area_v and re.search(r"\d[:;]\d", area_v):
        fixed = re.sub(r"(\d)[:;](\d)", r"\1.\2", area_v)
        add_sug("plot_area", fixed, "Normalized OCR colon/semicolon inside decimal area")

    return suggestions


def find_duplicates(db: Session, values: dict[str, str], doc_id: int | None) -> list[dict]:
    """Detect duplicate parcels and escalate owner-name conflicts for official dispute routing
    (Ramakumar & Ramesh, 2023)."""
    sy, village = values.get("survey_number"), values.get("village")
    if not sy or not village:
        return []
    out = []
    q = (db.query(Field, Document).join(Document, Field.document_id == Document.id)
         .filter(Field.key == "survey_number", Field.value == sy, Document.status != "rejected"))
    for field, doc in q.all():
        if doc.id == doc_id:
            continue
        other = {f.key: f.value for f in doc.fields}
        if fuzz.WRatio(other.get("village", ""), village) >= 90:
            same_owner = fuzz.WRatio(other.get("owner_name", ""), values.get("owner_name", "")) >= 85
            if same_owner:
                out.append({
                    "field_key": "survey_number", "rule": "duplicate", "severity": "warn",
                    "message": f"Possible duplicate of document #{doc.id} (same survey number, village, and owner)",
                })
            else:
                out.append({
                    "field_key": "owner_name", "rule": "ownership_conflict", "severity": "error",
                    "message": (
                        f"Ownership conflict with document #{doc.id} (same survey '{sy}' & village '{village}', "
                        f"different owner '{other.get('owner_name', '')}' vs '{values.get('owner_name', '')}') "
                        "— route to revenue officer before approval"
                    ),
                })
    return out
