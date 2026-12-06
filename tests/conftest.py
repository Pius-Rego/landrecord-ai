import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"   # isolated DB per test run
os.environ["STORAGE_DIR"] = f"{_tmp}/storage"
os.environ["ANTHROPIC_API_KEY"] = ""
