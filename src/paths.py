"""Project paths and shared constants."""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
LIVE = DATA / "live"
FIGURES = DATA / "figures"
MODELS = ROOT / "models"
NOTEBOOKS = ROOT / "notebooks"
SRC = ROOT / "src"

# Study window: bulletin archive starts 2021-12-01; four winters through 2024/25.
BULLETIN_START = "2021-12-01"
STUDY_END = "2025-04-30"

DANGER_MAP = {
    "low": 1,
    "moderate": 2,
    "considerable": 3,
    "high": 4,
    "very_high": 5,
}

# Override with the environment variable AVALANCHE_POSTGRES_URL. Keep passwords
# out of the code: libpq reads PGPASSWORD or the pgpass file by itself.
POSTGRES_URL = os.environ.get("AVALANCHE_POSTGRES_URL") or "postgresql+psycopg2://postgres@localhost:5433/avalanche"
SQLITE_PATH = PROCESSED / "avalanche.sqlite"
SQLITE_URL = f"sqlite:///{SQLITE_PATH}"
