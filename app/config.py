"""Central settings, read from environment (.env is loaded if present)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = BASE_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


class Settings:
    secret_key = os.getenv("SECRET_KEY", "dev-secret-change-me")
    database_url = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'landrecord.db'}")
    storage_dir = Path(os.getenv("STORAGE_DIR", BASE_DIR / "data" / "storage"))
    ocr_langs = os.getenv("OCR_LANGS", "eng+kan+hin")
    ocr_engine = os.getenv("OCR_ENGINE", "tesseract").lower()  # tesseract | paddleocr | trocr | hybrid
    ocr_image_dpi = int(os.getenv("OCR_IMAGE_DPI", "300"))
    ocr_rotate_pages = os.getenv("OCR_ROTATE_PAGES", "true").lower() in ("1", "true", "yes")
    ocr_rotate_threshold = float(os.getenv("OCR_ROTATE_THRESHOLD", "12.0"))
    ocr_clean = os.getenv("OCR_CLEAN", "true").lower() in ("1", "true", "yes")
    enable_trocr = os.getenv("ENABLE_TROCR", "false").lower() in ("1", "true", "yes")
    trocr_model = os.getenv("TROCR_MODEL", "microsoft/trocr-base-handwritten")
    trocr_confidence_threshold = float(os.getenv("TROCR_CONFIDENCE_THRESHOLD", "0.65"))
    review_threshold = float(os.getenv("REVIEW_THRESHOLD", "0.80"))
    default_state = os.getenv("DEFAULT_STATE", "karnataka")
    integration_api_key = os.getenv("INTEGRATION_API_KEY", "dev-integration-key")
    webhook_url = os.getenv("WEBHOOK_URL", "")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")
    llm_model = os.getenv("LLM_MODEL", "claude-sonnet-4-6")
    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "25"))
    token_minutes = int(os.getenv("TOKEN_MINUTES", "480"))
    schema_path = BASE_DIR / "config" / "schema.yaml"
    rules_dir = BASE_DIR / "config" / "rules"


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(exist_ok=True)
