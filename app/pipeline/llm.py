"""Optional vision-LLM fallback for handwritten / low-confidence records.
Enabled only when ANTHROPIC_API_KEY is set. Returns {key: value}; confidence is capped low so a human still reviews."""
import base64
import json
import re

import httpx

from ..config import settings
from .schema import load_schema

LLM_CONFIDENCE = 0.72


def llm_extract(png_bytes: bytes) -> dict[str, str]:
    if not settings.anthropic_api_key:
        return {}
    keys = {f["key"]: f["title"] for f in load_schema()}
    prompt = ("This is an Indian land record (may be handwritten, Kannada/Hindi/English). Extract these fields "
              f"as JSON using exactly these keys: {json.dumps(keys)}. Use ISO dates (YYYY-MM-DD). "
              "Use an empty string when a field is not present. Return ONLY the JSON object.")
    body = {
        "model": settings.llm_model, "max_tokens": 1000,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(png_bytes).decode()}},
            {"type": "text", "text": prompt}]}],
    }
    try:
        r = httpx.post("https://api.anthropic.com/v1/messages", json=body, timeout=90,
                       headers={"x-api-key": settings.anthropic_api_key, "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        text = "".join(b.get("text", "") for b in r.json()["content"])
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip())
        return {k: str(v).strip() for k, v in data.items() if k in keys and str(v).strip()}
    except Exception as exc:  # network/JSON problems must never break the pipeline
        print(f"[llm] extraction skipped: {exc}")
        return {}
