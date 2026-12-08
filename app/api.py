"""REST API: auth, documents, search, export, review workflow, history, dashboard, audit, learning, integration."""
import csv
import hashlib
import io
import json
import uuid
from collections import Counter
from pathlib import Path

import pymupdf as fitz
from fastapi import (APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, UploadFile)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.security import OAuth2PasswordRequestForm
from PIL import Image
from pydantic import BaseModel
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from . import audit
from .config import settings
from .db import AuditLog, Correction, Document, Field, Issue, LearnedValue, User, get_db
from .integration import ladm_payload, notify_approved, record_payload
from .pipeline.areas import SQM, area_to_sqm
from .pipeline.extract import DOCUMENT_TYPE_LABELS, extract_table_rows
from .pipeline.metrics import cer as calc_cer, wer as calc_wer
from .pipeline.runner import process_document
from .pipeline.schema import field_def, load_rules, load_schema
from .pipeline.validate import suggest_corrections, validate
from .security import ROLES, create_token, current_user, hash_password, require_roles, verify_password

router = APIRouter(prefix="/api")
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
WRITERS = ("admin", "operator", "verifier")
REVIEWERS = ("admin", "verifier")
SUMMARY_KEYS = ("owner_name", "survey_number", "village", "plot_area")


def _check_readable(data: bytes, ext: str) -> None:
    """Verify the uploaded PDF or image can be opened and read before storing."""
    if not data:
        raise HTTPException(422, "Uploaded file is empty")
    if ext == ".pdf":
        try:
            with fitz.open(stream=data, filetype="pdf") as pdf:
                if pdf.page_count < 1:
                    raise HTTPException(422, "PDF has no pages")
                if pdf.is_encrypted:
                    raise HTTPException(422, "Encrypted PDF cannot be read")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(422, "Unreadable or corrupted PDF file")
    else:
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
        except Exception:
            raise HTTPException(422, "Unreadable or corrupted image file")


def doc_dict(d: Document, detail: bool = False) -> dict:
    fmap = {f.key: f.value for f in d.fields}
    dtype = getattr(d, "document_type", "rtc") or "rtc"
    out = {
        "id": d.id, "filename": d.filename, "status": d.status,
        "document_type": dtype,
        "document_type_label": DOCUMENT_TYPE_LABELS.get(dtype, dtype.replace("_", " ").title()),
        "state": d.state, "district": d.district,
        "pages": d.pages, "ocr_confidence": d.ocr_confidence, "processing_ms": d.processing_ms or 0,
        "uploaded_by": d.uploaded_by,
        "created_at": d.created_at.isoformat() if d.created_at else None,
        "processed_at": d.processed_at.isoformat() if d.processed_at else None,
        "error": d.error,
        "uncertain_fields": sum(1 for f in d.fields if f.uncertain),
        "issue_count": len(d.issues),
        "summary": {k: fmap.get(k, "") for k in SUMMARY_KEYS},
    }
    if detail:
        order = {f["key"]: i for i, f in enumerate(load_schema())}
        out["fields"] = [{"key": f.key, "title": (field_def(f.key) or {}).get("title", f.key), "value": f.value,
                          "original_value": f.original_value, "confidence": f.confidence, "source": f.source,
                          "uncertain": f.uncertain, "corrected": f.corrected, "bbox": f.bbox}
                         for f in sorted(d.fields, key=lambda f: order.get(f.key, 99))]
        out["issues"] = [{"field": i.field_key, "rule": i.rule, "severity": i.severity, "message": i.message}
                         for i in d.issues]
        out["raw_text"] = d.raw_text
    return out


def get_doc(db: Session, doc_id: int) -> Document:
    d = db.get(Document, doc_id)
    if not d:
        raise HTTPException(404, "Document not found")
    return d


def _filter_documents(db: Session, status: str = "", q: str = "", doc_type: str = ""):
    query = db.query(Document)
    if status:
        query = query.filter(Document.status == status)
    if doc_type:
        query = query.filter(Document.document_type == doc_type)
    q = q.strip()
    if q:
        pat = f"%{q}%"
        field_doc_ids = db.query(Field.document_id).filter(Field.value.ilike(pat))
        query = query.filter(or_(
            Document.filename.ilike(pat),
            Document.district.ilike(pat),
            Document.state.ilike(pat),
            Document.id.in_(field_doc_ids),
        ))
    return query.order_by(Document.id.desc())


# ---------- auth ----------
@router.post("/auth/login")
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    u = db.query(User).filter(User.username == form.username).first()
    if not u or not verify_password(form.password, u.password_hash):
        audit.log(db, form.username, "login_failed", "user")
        raise HTTPException(401, "Wrong username or password")
    audit.log(db, u.username, "login", "user", u.id)
    return {"access_token": create_token(u.username, u.role), "token_type": "bearer", "role": u.role,
            "username": u.username}


class NewUser(BaseModel):
    username: str
    password: str
    role: str


@router.post("/users")
def create_user(body: NewUser, admin: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    if body.role not in ROLES:
        raise HTTPException(422, f"role must be one of {ROLES}")
    if db.query(User).filter(User.username == body.username).first():
        raise HTTPException(409, "Username already exists")
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
    db.add(u)
    db.commit()
    audit.log(db, admin.username, "user_created", "user", u.id, {"role": body.role})
    return {"id": u.id, "username": u.username, "role": u.role}


@router.get("/schema")
def schema(user: User = Depends(current_user)):
    return [{"key": f["key"], "title": f["title"], "type": f["type"], "required": bool(f.get("required"))}
            for f in load_schema()]


# ---------- documents ----------
@router.post("/documents")
async def upload(background: BackgroundTasks, file: UploadFile = File(...), state: str = Form(""),
                 district: str = Form(""), document_type: str = Form("auto"),
                 user: User = Depends(require_roles(*WRITERS)), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED))}")
    dtype = (document_type or "auto").strip().lower()
    if dtype not in ("auto", "rtc", "sale_deed", "registration_agreement", "historical_register"):
        raise HTTPException(422, "document_type must be one of: auto, rtc, sale_deed, registration_agreement, historical_register")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    _check_readable(data, ext)
    sha = hashlib.sha256(data).hexdigest()
    existing = db.query(Document).filter(Document.sha256 == sha).first()
    if existing:
        return {**doc_dict(existing), "duplicate": True}
    path = settings.storage_dir / f"{uuid.uuid4().hex}{ext}"
    path.write_bytes(data)
    doc = Document(filename=Path(file.filename).name, stored_path=str(path), sha256=sha, document_type=dtype,
                   state=state.strip(), district=district.strip(), uploaded_by=user.username)
    db.add(doc)
    db.commit()
    audit.log(db, user.username, "uploaded", "document", doc.id,
              {"filename": doc.filename, "sha256": sha, "document_type": dtype})
    background.add_task(process_document, doc.id)
    return {**doc_dict(doc), "duplicate": False}


@router.get("/documents")
def list_documents(status: str = "", q: str = "", doc_type: str = "", limit: int = 200,
                   user: User = Depends(current_user), db: Session = Depends(get_db)):
    docs = _filter_documents(db, status=status, q=q, doc_type=doc_type).limit(min(limit, 500)).all()
    return [doc_dict(d) for d in docs]


@router.get("/documents/export")
def export_documents(format: str = "csv", status: str = "", q: str = "", doc_type: str = "",
                     user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Export searchable/filtered digitized land records as CSV or JSON."""
    fmt = format.lower()
    if fmt not in ("csv", "json"):
        raise HTTPException(422, "format must be 'csv' or 'json'")
    docs = _filter_documents(db, status=status, q=q, doc_type=doc_type).limit(1000).all()
    if fmt == "json":
        payload = [record_payload(d) for d in docs]
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": 'attachment; filename="land_records.json"'},
        )
    schema_keys = [f["key"] for f in load_schema()]
    headers = ["id", "filename", "document_type", "status", "state", "district", "ocr_confidence",
               "processing_ms", "issue_count", "uploaded_by", "created_at"] + schema_keys
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    for d in docs:
        fmap = {f.key: f.value for f in d.fields}
        row = {
            "id": d.id, "filename": d.filename, "document_type": getattr(d, "document_type", "rtc") or "rtc",
            "status": d.status, "state": d.state,
            "district": d.district, "ocr_confidence": d.ocr_confidence,
            "processing_ms": d.processing_ms or 0, "issue_count": len(d.issues),
            "uploaded_by": d.uploaded_by,
            "created_at": d.created_at.isoformat() if d.created_at else "",
        }
        for k in schema_keys:
            row[k] = fmap.get(k, "")
        writer.writerow(row)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="land_records.csv"'},
    )


@router.get("/documents/{doc_id}")
def get_document(doc_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    out = doc_dict(d, detail=True)
    values = {f.key: f.value for f in d.fields}
    out["suggestions"] = suggest_corrections(db, values, d.state or settings.default_state)
    return out


@router.get("/documents/{doc_id}/history")
def document_history(doc_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Return chronological field correction history and review events for a document."""
    get_doc(db, doc_id)
    corrections = (db.query(Correction)
                   .filter(Correction.document_id == doc_id)
                   .order_by(Correction.id.desc())
                   .all())
    events = (db.query(AuditLog)
              .filter(AuditLog.entity == "document", AuditLog.entity_id == doc_id)
              .order_by(AuditLog.id.desc())
              .all())
    return {
        "document_id": doc_id,
        "corrections": [
            {"id": c.id, "field": c.key, "title": (field_def(c.key) or {}).get("title", c.key),
             "ocr_value": c.ocr_value, "corrected_value": c.corrected_value, "user": c.user,
             "ts": c.ts.isoformat() if c.ts else ""}
            for c in corrections
        ],
        "events": [
            {"id": e.id, "ts": e.ts, "actor": e.actor, "action": e.action, "detail": e.detail}
            for e in events
        ],
    }


@router.get("/documents/{doc_id}/digital")
def digital_record(doc_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Return an interactive digital land-record certificate payload with area conversions and provenance."""
    d = get_doc(db, doc_id)
    detail = doc_dict(d, detail=True)
    fmap = {f["key"]: f for f in detail["fields"]}
    rules = load_rules(d.state or settings.default_state)
    area_val = (fmap.get("plot_area") or {}).get("value", "")
    sqm = area_to_sqm(area_val, rules.get("area_style", "metric")) if area_val else None
    area_conversions = None
    if sqm is not None and sqm > 0:
        acres_total = sqm / SQM["acre"]
        whole_acres = int(acres_total)
        rem_guntas = round((acres_total - whole_acres) * 40, 2)
        area_conversions = {
            "sqm": round(sqm, 2),
            "sqft": round(sqm / SQM["sqft"], 2),
            "hectares": round(sqm / SQM["hectare"], 4),
            "acres": round(acres_total, 4),
            "acres_guntas": f"{whole_acres} acres {rem_guntas:g} guntas",
            "cents": round(sqm / SQM["cent"], 2),
            "kanal": round(sqm / SQM["kanal"], 2),
        }
    approval_ev = (db.query(AuditLog)
                   .filter(AuditLog.entity == "document", AuditLog.entity_id == doc_id, AuditLog.action == "approved")
                   .order_by(AuditLog.id.desc())
                   .first())
    latest_ev = (db.query(AuditLog)
                 .filter(AuditLog.entity == "document", AuditLog.entity_id == doc_id)
                 .order_by(AuditLog.id.desc())
                 .first())
    corr_count = db.query(func.count(Correction.id)).filter(Correction.document_id == doc_id).scalar() or 0
    return {
        **detail,
        "sha256": d.sha256,
        "area_conversions": area_conversions,
        "table_rows": extract_table_rows(d.raw_text),
        "verification": {
            "approved_by": approval_ev.actor if approval_ev else None,
            "approved_at": approval_ev.ts if approval_ev else None,
            "correction_count": corr_count,
            "audit_hash": latest_ev.hash[:16] if latest_ev else None,
        },
    }


@router.get("/documents/{doc_id}/ladm")
def document_ladm(doc_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Export a digitized land record in ISO 19152:2012 LADM JSON format (Gupta & Shekhawat, 2023)."""
    d = get_doc(db, doc_id)
    return JSONResponse(
        content=ladm_payload(d),
        headers={"Content-Disposition": f'attachment; filename="ladm_record_{d.id}.json"'},
    )


@router.get("/documents/{doc_id}/preview")
def preview(doc_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    if not d.preview_path or not Path(d.preview_path).exists():
        raise HTTPException(404, "Preview not ready")
    return FileResponse(d.preview_path, media_type="image/png")


@router.post("/documents/{doc_id}/reprocess")
def reprocess(doc_id: int, background: BackgroundTasks, user: User = Depends(require_roles(*REVIEWERS)),
              db: Session = Depends(get_db)):
    get_doc(db, doc_id)
    audit.log(db, user.username, "reprocess", "document", doc_id)
    background.add_task(process_document, doc_id)
    return {"queued": True}


class FieldEdits(BaseModel):
    fields: dict[str, str]


def _revalidate(db: Session, d: Document) -> None:
    for i in list(d.issues):
        db.delete(i)
    db.flush()
    values = {f.key: f.value for f in d.fields}
    for i in validate(db, values, d.state or settings.default_state, d.id, doc_type=d.document_type or "rtc"):
        db.add(Issue(document_id=d.id, **i))
    db.flush()
    errors = db.query(Issue).filter_by(document_id=d.id, severity="error").count()
    uncertain = db.query(Field).filter_by(document_id=d.id, uncertain=True).count()
    if d.status in ("needs_review", "validated"):
        d.status = "validated" if (errors == 0 and uncertain == 0) else "needs_review"


@router.put("/documents/{doc_id}/fields")
def edit_fields(doc_id: int, body: FieldEdits, user: User = Depends(require_roles(*REVIEWERS)),
                db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    if d.status == "approved":
        raise HTTPException(409, "Approved records are locked. Reprocess or ask an admin.")
    existing = {f.key: f for f in d.fields}
    changes = {}
    for key, new in body.fields.items():
        fdef = field_def(key)
        if not fdef:
            raise HTTPException(422, f"Unknown field '{key}'")
        new = new.strip()
        f = existing.get(key)
        if f is None:
            f = Field(document_id=d.id, key=key, value="", original_value="", source="human")
            db.add(f)
            existing[key] = f
        if f.value == new and not f.uncertain:
            continue
        db.add(Correction(document_id=d.id, key=key, ocr_value=f.original_value, corrected_value=new,
                          user=user.username))
        changes[key] = {"from": f.value, "to": new}
        f.value, f.source, f.confidence, f.uncertain, f.corrected = new, "human", 1.0, False, f.original_value != new
    db.flush()
    _revalidate(db, d)
    db.commit()
    audit.log(db, user.username, "fields_edited", "document", d.id, changes)
    return doc_dict(d, detail=True)


@router.post("/documents/{doc_id}/approve")
def approve(doc_id: int, user: User = Depends(require_roles(*REVIEWERS)), db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    if d.status in ("queued", "processing", "failed"):
        raise HTTPException(409, f"Cannot approve a document that is {d.status}")
    blocking = [i for i in d.issues if i.severity == "error"]
    if blocking:
        raise HTTPException(422, "Fix these before approving: " + "; ".join(i.message for i in blocking))
    for f in d.fields:           # approving confirms every remaining field
        f.uncertain = False
        fdef = field_def(f.key) or {}
        if fdef.get("gazetteer") and f.value:      # learning loop: remember approved place names
            lv = db.query(LearnedValue).filter_by(key=f.key, value=f.value).first()
            if lv:
                lv.count += 1
            else:
                db.add(LearnedValue(key=f.key, value=f.value))
    d.status = "approved"
    db.commit()
    audit.log(db, user.username, "approved", "document", d.id)
    notify_approved(d)
    return doc_dict(d, detail=True)


@router.post("/documents/{doc_id}/reject")
def reject(doc_id: int, user: User = Depends(require_roles(*REVIEWERS)), db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    d.status = "rejected"
    db.commit()
    audit.log(db, user.username, "rejected", "document", d.id)
    return doc_dict(d)


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, user: User = Depends(require_roles(*REVIEWERS)), db: Session = Depends(get_db)):
    """Permanently delete a document, its fields/issues/corrections, and stored scan files (audit-logged)."""
    d = get_doc(db, doc_id)
    meta = {"filename": d.filename, "sha256": d.sha256, "status": d.status}
    for p_str in (d.stored_path, d.preview_path):
        if p_str:
            try:
                Path(p_str).unlink(missing_ok=True)
            except OSError:
                pass
    db.query(Correction).filter(Correction.document_id == doc_id).delete()
    db.delete(d)
    db.commit()
    audit.log(db, user.username, "deleted", "document", doc_id, meta)
    return {"deleted": True, "id": doc_id}


# ---------- dashboard ----------
@router.get("/dashboard")
def dashboard(user: User = Depends(current_user), db: Session = Depends(get_db)):
    docs = db.query(Document).all()
    by_status = Counter(d.status for d in docs)
    by_document_type = Counter((getattr(d, "document_type", "rtc") or "rtc") for d in docs)
    done = [d for d in docs if d.status in ("approved", "validated", "needs_review")]
    approved_ids = [d.id for d in docs if d.status == "approved"]
    total_f = corrected_f = 0
    cer_vals: list[float] = []
    wer_vals: list[float] = []
    if approved_ids:
        approved_fields = db.query(Field).filter(Field.document_id.in_(approved_ids)).all()
        total_f = len(approved_fields)
        corrected_f = sum(1 for f in approved_fields if f.corrected)
        for f in approved_fields:
            if f.value:
                cer_vals.append(calc_cer(f.original_value or "", f.value))
                wer_vals.append(calc_wer(f.original_value or "", f.value))
    required_keys = [f["key"] for f in load_schema() if f.get("required")]
    cov_scores = []
    for d in done:
        fmap = {f.key: f.value for f in d.fields if (f.value or "").strip()}
        if required_keys:
            cov_scores.append(sum(1 for k in required_keys if k in fmap) / len(required_keys))
    total_corrections = db.query(func.count(Correction.id)).scalar() or 0
    reviewed_docs = by_status.get("approved", 0) + by_status.get("rejected", 0)
    timed = [d.processing_ms for d in done if (d.processing_ms or 0) > 0]
    avg_processing_ms = round(sum(timed) / len(timed)) if timed else 0
    rule_counts = Counter(r for (r,) in db.query(Issue.rule).all())
    progress: dict[tuple, Counter] = {}
    for d in docs:
        key = (d.state or "Unknown", d.district or "Unknown")
        progress.setdefault(key, Counter())[("approved" if d.status == "approved" else "other")] += 1
    return {
        "total_documents": len(docs),
        "processed": len(done) + by_status.get("rejected", 0),
        "by_status": dict(by_status),
        "by_document_type": dict(by_document_type),
        "pending_verification": by_status.get("needs_review", 0),
        "avg_ocr_confidence": round(sum(d.ocr_confidence for d in done) / len(done), 3) if done else 0,
        "extraction_accuracy": round(1 - corrected_f / total_f, 3) if total_f else None,
        "extraction_coverage": round(sum(cov_scores) / len(cov_scores), 3) if cov_scores else None,
        "avg_cer": round(sum(cer_vals) / len(cer_vals), 4) if cer_vals else None,
        "avg_wer": round(sum(wer_vals) / len(wer_vals), 4) if wer_vals else None,
        "accuracy_basis_fields": total_f,
        "avg_processing_ms": avg_processing_ms,
        "avg_processing_sec": round(avg_processing_ms / 1000, 2) if avg_processing_ms else 0,
        "total_corrections": total_corrections,
        "avg_corrections_per_doc": round(total_corrections / reviewed_docs, 2) if reviewed_docs else 0,
        "field_edit_rate": round(corrected_f / total_f, 3) if total_f else None,
        "errors_by_rule": dict(rule_counts),
        "progress": [{"state": s, "district": dt, "approved": c["approved"], "total": c["approved"] + c["other"]}
                     for (s, dt), c in sorted(progress.items())],
    }


# ---------- audit & learning ----------
@router.get("/audit")
def audit_log(limit: int = 100, user: User = Depends(require_roles("admin", "auditor")), db: Session = Depends(get_db)):
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 1000)).all()
    return [{"id": r.id, "ts": r.ts, "actor": r.actor, "action": r.action, "entity": r.entity,
             "entity_id": r.entity_id, "detail": r.detail, "hash": r.hash[:12]} for r in rows]


@router.get("/audit/verify")
def audit_verify(user: User = Depends(require_roles("admin", "auditor")), db: Session = Depends(get_db)):
    return audit.verify_chain(db)


@router.get("/learning/export", response_class=PlainTextResponse)
def learning_export(user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    """JSONL of human corrections - use to fine-tune OCR/extraction models or improve rules."""
    rows = db.query(Correction).order_by(Correction.id).all()
    return "\n".join(json.dumps({"document_id": r.document_id, "field": r.key, "ocr_value": r.ocr_value,
                                 "corrected_value": r.corrected_value, "ts": r.ts.isoformat()}) for r in rows)


# ---------- integration (API-key protected, for external government systems) ----------
def api_key(x_api_key: str = Header("")):
    if x_api_key != settings.integration_api_key:
        raise HTTPException(401, "Invalid API key")


@router.get("/integration/records", dependencies=[Depends(api_key)])
def integration_records(db: Session = Depends(get_db)):
    return [record_payload(d) for d in db.query(Document).filter(Document.status == "approved").all()]


@router.get("/integration/records/{doc_id}", dependencies=[Depends(api_key)])
def integration_record(doc_id: int, db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    if d.status != "approved":
        raise HTTPException(404, "Record not approved")
    return record_payload(d)


@router.get("/integration/records/{doc_id}/ladm", dependencies=[Depends(api_key)])
def integration_record_ladm(doc_id: int, db: Session = Depends(get_db)):
    d = get_doc(db, doc_id)
    if d.status != "approved":
        raise HTTPException(404, "Record not approved")
    return ladm_payload(d)
