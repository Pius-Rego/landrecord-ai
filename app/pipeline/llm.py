"""Optional Vision-LLM fallback for handwritten, archival, or low-confidence land records.
Supports Google Gemini (AI Studio `AIza...` and Vertex AI Express `AQ....` keys via GEMINI_API_KEY)
and Anthropic Claude (ANTHROPIC_API_KEY).
Returns structured fields + detected document_type; confidence is capped so a human still reviews."""
import base64
import json
import re

import httpx

from ..config import settings
from .schema import load_schema

LLM_CONFIDENCE = 0.78


def has_vision_llm() -> bool:
    return bool(settings.gemini_api_key or settings.anthropic_api_key)


def _build_prompt(keys: dict[str, str]) -> str:
    return (
        "You are an expert in Indian land records: modern RTC / Pahani, Sale Deeds, Registration Agreements, "
        "and historical/handwritten 19th- and 20th-century Kannada, Hindi, Telugu, Gujarati, Bengali, and English "
        "land registers (such as Bombay-Karnataka Village Form No. 1 / Bhoomiya Register and Handwritten RTCs / "
        "Village Account Form No. 2).\n"
        "Inspect this scan carefully — including printed headers, handwritten table cells, stamps, seals, and "
        "marginal notes — and return a single valid JSON object with:\n"
        '1. "document_type": one of "rtc", "sale_deed", "registration_agreement", or "historical_register"\n'
        f"2. These field keys (use empty string \"\" when genuinely illegible or absent; ISO YYYY-MM-DD for dates): "
        f"{json.dumps(keys)}\n"
        "Rules:\n"
        "- For old/handwritten Kannada or regional-script records, transcribe legible names/places clearly "
        "(you may include standard English transliteration, e.g. 'Gadag', 'Dharwad', '1875-76', "
        "'Village Form No. 1 (Bhoomiya Register)', 'Handwritten RTC (1968-2001)').\n"
        "- For areas like '1-16' or '0-36' in Karnataka RTC acre-gunta columns, format as '1 acre 16 guntas' or '0 acres 36 guntas'.\n"
        "- For Sale Deeds / Registration Agreements, extract seller_name, buyer_name, owner_name (same as buyer), "
        "consideration_amount, stamp_duty, registration_number, registration_date, sub_registrar_office, and witnesses.\n"
        "- Do NOT fabricate illegible cursive entries; leave unreadable fields as empty string \"\".\n"
        "Return ONLY the raw JSON object."
    )


def _parse_json_response(text: str, valid_keys: set[str]) -> dict[str, str]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return {}
    data = json.loads(m.group(0))
    out: dict[str, str] = {}
    if isinstance(data.get("document_type"), str) and data["document_type"].strip():
        out["document_type"] = data["document_type"].strip().lower()
    for k, v in data.items():
        if k in valid_keys and v is not None and str(v).strip():
            out[k] = str(v).strip()
    return out


def _gemini_endpoints(key: str, model: str) -> list[str]:
    ai_studio = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    vertex_express = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent?key={key}"
    # Vertex AI Express Mode keys start with "AQ."; AI Studio keys start with "AIza"
    if key.startswith("AQ."):
        return [vertex_express, ai_studio]
    return [ai_studio, vertex_express]


def _gemini_extract(img_bytes: bytes, mime_type: str, prompt: str, valid_keys: set[str]) -> dict[str, str]:
    body = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": mime_type, "data": base64.b64encode(img_bytes).decode()}},
            ],
        }],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    last_err: Exception | None = None
    for url in _gemini_endpoints(settings.gemini_api_key, settings.gemini_model):
        try:
            r = httpx.post(url, json=body, timeout=90)
            r.raise_for_status()
            parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)
            parsed = _parse_json_response(text, valid_keys)
            if parsed:
                return parsed
        except Exception as exc:
            last_err = exc
            continue
    if last_err:
        raise last_err
    return {}


def _anthropic_extract(img_bytes: bytes, mime_type: str, prompt: str, valid_keys: set[str]) -> dict[str, str]:
    body = {
        "model": settings.llm_model, "max_tokens": 1200,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": mime_type,
                                         "data": base64.b64encode(img_bytes).decode()}},
            {"type": "text", "text": prompt}]}],
    }
    r = httpx.post("https://api.anthropic.com/v1/messages", json=body, timeout=90,
                   headers={"x-api-key": settings.anthropic_api_key, "anthropic-version": "2023-06-01"})
    r.raise_for_status()
    text = "".join(b.get("text", "") for b in r.json()["content"])
    return _parse_json_response(text, valid_keys)


def llm_extract(img_bytes: bytes, mime_type: str = "image/png") -> dict[str, str]:
    """Run Vision-LLM extraction using Gemini (AI Studio or Vertex Express) or Anthropic Claude."""
    if not has_vision_llm() or not img_bytes:
        return {}
    keys = {f["key"]: f["title"] for f in load_schema()}
    prompt = _build_prompt(keys)
    valid = set(keys)
    try:
        if settings.gemini_api_key:
            return _gemini_extract(img_bytes, mime_type, prompt, valid)
        if settings.anthropic_api_key:
            return _anthropic_extract(img_bytes, mime_type, prompt, valid)
    except Exception as exc:  # network/JSON problems must never break the pipeline
        print(f"[llm] extraction failed: {exc}")
    return {}
