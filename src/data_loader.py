# src/data_loader.py
import requests
import json
from pathlib import Path
from dotenv import load_dotenv
import os

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("MOS_DATA_API_KEY")
BASE_URL = "https://apidata.mos.ru/v1/datasets"

def download_dataset(
    dataset_id: str,
    bbox: list[float],
    out_path: Path,
    max_records: int = 5000, # Сколько объектов максимум хотим выкачать
) -> None:
    url = f"{BASE_URL}/{dataset_id}/features"
    all_features = []
    skip = 0
    page_size = 1000  # Лимит API mos.ru на один запрос
    
    while skip < max_records:
        params = {
            "bbox": bbox,
            "$top": page_size,
            "$skip": skip,
            "api_key": API_KEY,
        }
        headers = {"Accept": "application/json"}
        
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        
        data = resp.json()
        features = data.get("features", [])
        
        if not features:
            break
            
        all_features.extend(features)
        print(f"Dataset {dataset_id}: загружено {len(features)} объектов (всего: {len(all_features)})")
        
        # Если меньше 1000, значит забрали все данные по BBOX
        if len(features) < page_size:
            break
            
        skip += page_size
    
    # Собираем итоговый GeoJSON
    result_geojson = {
        "type": "FeatureCollection",
        "features": all_features
    }
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result_geojson, ensure_ascii=False), encoding="utf-8")