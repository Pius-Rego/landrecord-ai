"""Integration points. Replace the mock adapters with real LRMS / DILRMP / GIS clients."""
import httpx

from .config import settings
from .db import Document


def record_payload(doc: Document) -> dict:
    """Stable export shape consumed by downstream systems (adapt to the target spec, e.g. DILRMP / Bhoomi)."""
    return {
        "document_id": doc.id, "source_file": doc.filename, "sha256": doc.sha256, "state": doc.state,
        "district": doc.district, "status": doc.status,
        "fields": {f.key: {"value": f.value, "confidence": f.confidence, "source": f.source} for f in doc.fields},
        "issues": [{"field": i.field_key, "rule": i.rule, "severity": i.severity, "message": i.message}
                   for i in doc.issues],
    }


class LRMSAdapter:
    """Push approved records into a Land Records Management System. Mock: logs only."""
    def push(self, payload: dict) -> dict:
        print(f"[LRMS mock] would push record for document {payload['document_id']}")
        return {"ok": True, "mock": True}


class GISAdapter:
    """Link survey number -> cadastral parcel polygon. TODO: PostGIS query / WFS call."""
    def lookup_parcel(self, state: str, district: str, village: str, survey_number: str) -> dict | None:
        return None


def notify_approved(doc: Document) -> None:
    payload = record_payload(doc)
    LRMSAdapter().push(payload)
    if settings.webhook_url:
        try:
            httpx.post(settings.webhook_url, json=payload, timeout=10)
        except Exception as exc:
            print(f"[webhook] failed: {exc}")
