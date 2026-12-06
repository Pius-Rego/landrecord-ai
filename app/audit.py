"""Tamper-evident audit trail: each row stores sha256(prev_hash + record)."""
import hashlib
import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from .db import AuditLog


def _digest(prev: str, ts: str, actor: str, action: str, entity: str, entity_id: int, detail: dict) -> str:
    body = json.dumps([ts, actor, action, entity, entity_id, detail], sort_keys=True, default=str)
    return hashlib.sha256((prev + body).encode()).hexdigest()


def log(db: Session, actor: str, action: str, entity: str, entity_id: int = 0, detail: dict | None = None) -> AuditLog:
    detail = detail or {}
    last = db.query(AuditLog).order_by(AuditLog.id.desc()).first()
    prev = last.hash if last else ""
    ts = datetime.now(timezone.utc).isoformat()
    row = AuditLog(ts=ts, actor=actor, action=action, entity=entity, entity_id=entity_id,
                   detail=detail, prev_hash=prev, hash=_digest(prev, ts, actor, action, entity, entity_id, detail))
    db.add(row)
    db.commit()
    return row


def verify_chain(db: Session) -> dict:
    prev = ""
    count = 0
    for row in db.query(AuditLog).order_by(AuditLog.id).all():
        expected = _digest(prev, row.ts, row.actor, row.action, row.entity, row.entity_id, row.detail)
        if row.prev_hash != prev or row.hash != expected:
            return {"valid": False, "broken_at": row.id, "checked": count}
        prev = row.hash
        count += 1
    return {"valid": True, "checked": count}
