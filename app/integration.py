"""Integration points. Replace the mock adapters with real LRMS / DILRMP / GIS clients."""
import httpx

from .config import settings
from .db import Document


def record_payload(doc: Document) -> dict:
    """Stable export shape consumed by downstream systems (adapt to the target spec, e.g. DILRMP / Bhoomi)."""
    return {
        "document_id": doc.id, "source_file": doc.filename, "sha256": doc.sha256,
        "document_type": getattr(doc, "document_type", "rtc") or "rtc",
        "state": doc.state, "district": doc.district, "status": doc.status,
        "fields": {f.key: {"value": f.value, "confidence": f.confidence, "source": f.source} for f in doc.fields},
        "issues": [{"field": i.field_key, "rule": i.rule, "severity": i.severity, "message": i.message}
                   for i in doc.issues],
    }


def ladm_payload(doc: Document) -> dict:
    """Map a digitized land record (RTC, Sale Deed, or Registration Agreement) to ISO 19152:2012 LADM
    classes while retaining native Indian labels and source provenance (Gupta & Shekhawat, 2023)."""
    fmap = {f.key: f for f in doc.fields}
    val = lambda k: fmap[k].value if k in fmap else ""
    dtype = getattr(doc, "document_type", "rtc") or "rtc"
    parties = [
        {
            "pID": f"PARTY-{doc.id}-OWNER",
            "name": val("owner_name") or val("buyer_name"),
            "role": "Buyer / Vendee / New Owner" if dtype in ("sale_deed", "registration_agreement") else "Recorded Holder / Khatedar",
            "native_label": "buyer_name" if dtype in ("sale_deed", "registration_agreement") else "owner_name",
        }
    ]
    if val("seller_name"):
        parties.append({
            "pID": f"PARTY-{doc.id}-SELLER",
            "name": val("seller_name"),
            "role": "Seller / Vendor / Executant",
            "native_label": "seller_name",
        })
    if val("witness_names"):
        parties.append({
            "pID": f"PARTY-{doc.id}-WITNESS",
            "name": val("witness_names"),
            "role": "Attesting Witness(es)",
            "native_label": "witness_names",
        })
    return {
        "standard": "ISO 19152:2012 (LADM)",
        "documentType": dtype,
        "jurisdiction": {"country": "IN", "state": doc.state or "Karnataka", "district": val("district") or doc.district},
        "LA_Party": parties[0] if len(parties) == 1 else parties,
        "LA_RRR": {
            "rID": f"RRR-{doc.id}",
            "rightType": val("ownership_type") or ("Conveyance / Ownership Transfer" if dtype == "sale_deed" else "Ownership / Occupancy"),
            "mutationNumber": val("mutation_number"),
            "mutationDate": val("mutation_date"),
        },
        "LA_BAUnit": {
            "uID": f"BAU-{doc.id}",
            "khataNumber": val("khata_number"),
            "landClassification": val("land_classification"),
        },
        "LA_SpatialUnit": {
            "suID": f"SU-{doc.id}",
            "surveyNumber": val("survey_number"),
            "khasraNumber": val("khasra_number"),
            "areaNative": val("plot_area"),
            "boundaries": val("property_boundaries"),
            "location": {
                "village": val("village"),
                "tehsil_taluk": val("tehsil"),
                "district": val("district") or doc.district,
            },
        },
        "LA_AdministrativeSource": {
            "sID": f"SRC-{doc.id}",
            "documentType": dtype,
            "sourceFilename": doc.filename,
            "sha256": doc.sha256,
            "registrationNumber": val("registration_number"),
            "registrationDate": val("registration_date"),
            "subRegistrarOffice": val("sub_registrar_office"),
            "bookVolumeNumber": val("book_volume_number"),
            "considerationAmount": val("consideration_amount"),
            "stampDuty": val("stamp_duty"),
            "verificationStatus": doc.status,
            "ocrConfidence": doc.ocr_confidence,
        },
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
