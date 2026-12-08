import pytest
from fastapi.testclient import TestClient

import make_sample
from app.config import settings
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def auth(client, user, pw=None):
    r = client.post("/api/auth/login", data={"username": user, "password": pw or f"{user}123"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload(client, headers, path, **form):
    with open(path, "rb") as f:
        return client.post("/api/documents", headers=headers, files={"file": (path.split("/")[-1], f, "image/png")},
                           data=form)


def test_login_and_rbac(client, tmp_path):
    assert client.post("/api/auth/login", data={"username": "admin", "password": "bad"}).status_code == 401
    assert client.get("/api/documents").status_code == 401
    img = make_sample.make(str(tmp_path / "x.png"))
    assert upload(client, auth(client, "auditor"), img).status_code == 403      # auditors can't upload
    assert client.get("/api/audit", headers=auth(client, "operator")).status_code == 403


def test_full_workflow(client, tmp_path):
    op, ver, adm, aud = (auth(client, u) for u in ("operator", "verifier", "admin", "auditor"))
    img = make_sample.make(str(tmp_path / "rtc.png"), skew=True, noisy=True)
    r = upload(client, op, img, state="karnataka")
    assert r.status_code == 200 and r.json()["duplicate"] is False
    doc_id = r.json()["id"]

    # re-uploading the identical file is detected
    assert upload(client, op, img).json()["duplicate"] is True

    d = client.get(f"/api/documents/{doc_id}", headers=op).json()
    assert d["status"] in ("validated", "needs_review"), d
    assert d["processing_ms"] >= 0
    f = {x["key"]: x for x in d["fields"]}
    assert f["survey_number"]["value"] == "45/2"
    assert f["owner_name"]["value"] == "Ramesh Gowda"
    assert f["registration_date"]["value"] == "2018-11-02"
    assert client.get(f"/api/documents/{doc_id}/preview", headers=op).status_code == 200

    # searchable by extracted field values (owner name / survey number)
    by_owner = client.get("/api/documents?q=Ramesh", headers=op).json()
    assert any(x["id"] == doc_id for x in by_owner)
    by_survey = client.get("/api/documents?q=45/2", headers=op).json()
    assert any(x["id"] == doc_id for x in by_survey)

    # operator cannot approve; verifier can correct + approve
    assert client.post(f"/api/documents/{doc_id}/approve", headers=op).status_code == 403
    r = client.put(f"/api/documents/{doc_id}/fields", headers=ver, json={"fields": {"owner_name": "Ramesh M Gowda"}})
    assert r.status_code == 200
    assert {x["key"]: x for x in r.json()["fields"]}["owner_name"]["corrected"] is True

    # per-document correction history
    hist = client.get(f"/api/documents/{doc_id}/history", headers=op).json()
    assert hist["corrections"] and hist["corrections"][0]["corrected_value"] == "Ramesh M Gowda"

    r = client.post(f"/api/documents/{doc_id}/approve", headers=ver)
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert client.put(f"/api/documents/{doc_id}/fields", headers=ver, json={"fields": {"village": "x"}}).status_code == 409

    # interactive digital record payload (area conversions + verification provenance + tabular rows)
    dig = client.get(f"/api/documents/{doc_id}/digital", headers=op).json()
    assert dig["sha256"] and dig["area_conversions"]["sqm"] > 0
    assert dig["verification"]["approved_by"] == "verifier"
    assert dig["verification"]["correction_count"] >= 1
    assert isinstance(dig["table_rows"], list)

    # ISO 19152:2012 LADM export (Gupta & Shekhawat, 2023)
    ladm = client.get(f"/api/documents/{doc_id}/ladm", headers=op).json()
    assert ladm["standard"] == "ISO 19152:2012 (LADM)"
    assert ladm["LA_Party"]["name"] == "Ramesh M Gowda"
    assert ladm["LA_SpatialUnit"]["surveyNumber"] == "45/2"
    ladm_ext = client.get(f"/api/integration/records/{doc_id}/ladm", headers={"X-API-Key": settings.integration_api_key}).json()
    assert ladm_ext["LA_AdministrativeSource"]["verificationStatus"] == "approved"

    # export CSV and JSON
    csv_res = client.get("/api/documents/export?format=csv&status=approved", headers=op)
    assert csv_res.status_code == 200 and "Ramesh M Gowda" in csv_res.text
    json_res = client.get("/api/documents/export?format=json&status=approved", headers=op)
    assert json_res.status_code == 200 and json_res.json()[0]["fields"]["owner_name"]["value"] == "Ramesh M Gowda"

    # dashboard evaluation metrics (accuracy, coverage, CER, WER, processing time, review effort)
    dash = client.get("/api/dashboard", headers=op).json()
    assert dash["by_status"]["approved"] >= 1 and dash["extraction_accuracy"] is not None
    assert dash["extraction_coverage"] is not None and dash["avg_cer"] is not None and dash["avg_wer"] is not None
    assert "avg_processing_ms" in dash and dash["total_corrections"] >= 1
    assert "avg_corrections_per_doc" in dash and dash["field_edit_rate"] is not None

    # learning loop + integration + audit
    assert "Ramesh M Gowda" in client.get("/api/learning/export", headers=adm).text
    assert client.get("/api/integration/records").status_code == 401
    recs = client.get("/api/integration/records", headers={"X-API-Key": settings.integration_api_key}).json()
    assert recs and recs[0]["fields"]["survey_number"]["value"] == "45/2"
    assert client.get("/api/audit/verify", headers=aud).json()["valid"] is True


def test_rejects_bad_and_unreadable_uploads(client, tmp_path):
    op = auth(client, "operator")
    p = tmp_path / "x.exe"
    p.write_bytes(b"MZ")
    r = client.post("/api/documents", headers=op, files={"file": ("x.exe", p.read_bytes())})
    assert r.status_code == 415

    corrupt_png = client.post("/api/documents", headers=op, files={"file": ("bad.png", b"not-a-valid-png")})
    assert corrupt_png.status_code == 422

    corrupt_pdf = client.post("/api/documents", headers=op, files={"file": ("bad.pdf", b"not-a-valid-pdf")})
    assert corrupt_pdf.status_code == 422


def test_sale_deed_and_registration_agreement_workflow(client, tmp_path):
    op, ver = auth(client, "operator"), auth(client, "verifier")

    # 1. Sale Deed auto-detection, extraction, digital view, and ISO 19152 LADM multi-party export
    deed_img = make_sample.make_sale_deed(str(tmp_path / "sale_deed.png"))
    r = upload(client, op, deed_img, state="karnataka")
    assert r.status_code == 200 and r.json()["duplicate"] is False
    deed_id = r.json()["id"]

    d = client.get(f"/api/documents/{deed_id}", headers=op).json()
    assert d["document_type"] == "sale_deed"
    f = {x["key"]: x["value"] for x in d["fields"]}
    assert f["seller_name"] == "Mahesh Kumar"
    assert f["buyer_name"] == "Anita Rao"
    assert f["owner_name"] == "Anita Rao"
    assert f["survey_number"] == "78/4"
    assert "45,00,000" in f["consideration_amount"]
    assert "2,25,000" in f["stamp_duty"]
    assert f["registration_date"] == "2024-06-18"

    # Digital view + LADM export include multi-party ownership transfer
    dig = client.get(f"/api/documents/{deed_id}/digital", headers=op).json()
    assert dig["document_type"] == "sale_deed"
    assert dig["area_conversions"]["sqm"] > 0

    ladm = client.get(f"/api/documents/{deed_id}/ladm", headers=op).json()
    assert ladm["documentType"] == "sale_deed"
    assert isinstance(ladm["LA_Party"], list) and len(ladm["LA_Party"]) >= 2
    assert any(p["name"] == "Anita Rao" for p in ladm["LA_Party"])
    assert any(p["name"] == "Mahesh Kumar" for p in ladm["LA_Party"])
    assert "45,00,000" in ladm["LA_AdministrativeSource"]["considerationAmount"]

    # Filter documents by doc_type=sale_deed
    sale_docs = client.get("/api/documents?doc_type=sale_deed", headers=op).json()
    assert any(x["id"] == deed_id for x in sale_docs)
    assert all(x["document_type"] == "sale_deed" for x in sale_docs)

    # 2. Registration Agreement auto-detection & extraction
    agr_img = make_sample.make_registration_agreement(str(tmp_path / "agreement.png"))
    r2 = upload(client, op, agr_img, state="karnataka")
    assert r2.status_code == 200
    agr_id = r2.json()["id"]

    d2 = client.get(f"/api/documents/{agr_id}", headers=op).json()
    assert d2["document_type"] == "registration_agreement"
    f2 = {x["key"]: x["value"] for x in d2["fields"]}
    assert f2["seller_name"] == "Prakash Shetty"
    assert f2["buyer_name"] == "Divya Nair"
    assert f2["owner_name"] == "Divya Nair"
    assert f2["registration_number"] == "REG-2025-8821"
    assert f2["registration_date"] == "2025-01-12"
    # Tehsil omitted on agreement, but Sub-Registrar office is recorded -> no blocking tehsil error
    assert not any(i["field"] == "tehsil" and i["severity"] == "error" for i in d2["issues"])

    # Dashboard includes by_document_type breakdown
    dash = client.get("/api/dashboard", headers=ver).json()
    assert dash["by_document_type"]["sale_deed"] >= 1
    assert dash["by_document_type"]["registration_agreement"] >= 1

    # Delete document: operator forbidden, verifier allowed, removed from DB, audit chain intact
    assert client.delete(f"/api/documents/{agr_id}", headers=op).status_code == 403
    del_res = client.delete(f"/api/documents/{agr_id}", headers=ver)
    assert del_res.status_code == 200 and del_res.json()["deleted"] is True
    assert client.get(f"/api/documents/{agr_id}", headers=ver).status_code == 404
