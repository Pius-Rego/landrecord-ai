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


def validate(db: Session, values: dict[str, str], state: str, doc_id: int | None = None) -> list[dict]:
    rules = load_rules(state)
    issues: list[dict] = []

    def add(key, rule, sev, msg):
        issues.append({"field_key": key, "rule": rule, "severity": sev, "message": msg})

    for f in load_schema():
        v = values.get(f["key"], "")
        if f.get("required") and not v:
            add(f["key"], "required", rules.get("required_severity", "error"), f"{f['title']} is missing")
            continue
        if v and not format_ok(f, v):
            add(f["key"], "format", "error" if f["type"] != "text" else "warn", f"{f['title']} '{v}' has an invalid format")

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


def find_duplicates(db: Session, values: dict[str, str], doc_id: int | None) -> list[dict]:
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
            msg = f"Possible duplicate of document #{doc.id} (same survey number and village" + \
                  (", same owner)" if same_owner else ", different owner - check for conflict)")
            out.append({"field_key": "survey_number", "rule": "duplicate", "severity": "warn", "message": msg})
    return out
