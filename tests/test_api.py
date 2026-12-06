import pytest
from fastapi.testclient import TestClient

import make_sample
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

    # interactive digital record payload (area conversions + verification provenance)
    dig = client.get(f"/api/documents/{doc_id}/digital", headers=op).json()
    assert dig["sha256"] and dig["area_conversions"]["sqm"] > 0
    assert dig["verification"]["approved_by"] == "verifier"
    assert dig["verification"]["correction_count"] >= 1

    # export CSV and JSON
    csv_res = client.get("/api/documents/export?format=csv&status=approved", headers=op)
    assert csv_res.status_code == 200 and "Ramesh M Gowda" in csv_res.text
    json_res = client.get("/api/documents/export?format=json&status=approved", headers=op)
    assert json_res.status_code == 200 and json_res.json()[0]["fields"]["owner_name"]["value"] == "Ramesh M Gowda"

    # dashboard evaluation metrics (accuracy, processing time, review effort)
    dash = client.get("/api/dashboard", headers=op).json()
    assert dash["by_status"]["approved"] >= 1 and dash["extraction_accuracy"] is not None
    assert "avg_processing_ms" in dash and dash["total_corrections"] >= 1
    assert "avg_corrections_per_doc" in dash and dash["field_edit_rate"] is not None

    # learning loop + integration + audit
    assert "Ramesh M Gowda" in client.get("/api/learning/export", headers=adm).text
    assert client.get("/api/integration/records").status_code == 401
    recs = client.get("/api/integration/records", headers={"X-API-Key": "dev-integration-key"}).json()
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
