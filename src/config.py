import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_SAMPLES = DATA_DIR / "samples"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_SAMPLES):
    _p.mkdir(parents=True, exist_ok=True)

METRIC_CRS = "EPSG:32637"  # UTM Zone 37N (метры для Москвы)
WEB_CRS = "EPSG:4326"     # WGS84 (для Folium и GeoJSON)

MOS_DATA_API_KEY = os.getenv("MOS_DATA_API_KEY", "")

# Опционально: локальная открытая LLM через Ollama (бесплатно, работает локально)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")  # Например, "qwen2.5:7b" (если пусто — работает оффлайн-парсер)
