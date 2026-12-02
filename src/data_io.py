from pathlib import Path
from typing import Optional
import geopandas as gpd
import pandas as pd

from .config import METRIC_CRS, WEB_CRS
from .dxf_parser import parse_dxf_to_gdfs

LAYER_ALIASES = {
    "BUILDINGS": "buildings",
    "BUILDING": "buildings",
    "ЗДАНИЯ": "buildings",
    "ROADS": "roads",
    "ROAD": "roads",
    "ДОРОГИ": "roads",
    "УДС": "roads",
    "YARDS": "yards",
    "YARD": "yards",
    "ДВОРЫ": "yards",
    "PARKS": "parks",
    "PARK": "parks",
    "СКВЕРЫ": "parks",
    "GRASS": "grass",
    "ГАЗОНЫ": "grass",
    "UTILITIES": "networks",
    "NETWORKS": "networks",
    "СЕТИ": "networks",
    "КОММУНИКАЦИИ": "networks",
}


def load_layers_from_dir(raw_dir: Path, crs: str = METRIC_CRS) -> dict[str, gpd.GeoDataFrame]:
    """Загружает GeoJSON/SHP слои из папки и приводит их к метрической CRS."""
    layers = {}
    for name in ["buildings", "yards", "roads", "parks", "grass", "networks"]:
        path = raw_dir / f"{name}.geojson"
        if not path.exists():
            continue
        gdf = gpd.read_file(str(path))
        if gdf.crs is None:
            gdf = gdf.set_crs(WEB_CRS)
        layers[name] = gdf.to_crs(crs)
    return layers


def load_layers_from_dxf(dxf_source, crs: str = METRIC_CRS) -> dict[str, gpd.GeoDataFrame]:
    """Читает DXF и нормализует названия слоев под планировщик."""
    raw_gdfs = parse_dxf_to_gdfs(dxf_source, crs=crs)
    normalized: dict[str, list[gpd.GeoDataFrame]] = {}

    for raw_name, gdf in raw_gdfs.items():
        std_name = LAYER_ALIASES.get(raw_name.upper(), raw_name.lower())
        normalized.setdefault(std_name, []).append(gdf)

    return {
        name: gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=crs)
        for name, parts in normalized.items()
    }


def load_layers_from_geojson(geojson_source, crs: str = METRIC_CRS) -> dict[str, gpd.GeoDataFrame]:
    """
    Читает GeoJSON (путь или BytesIO из Streamlit):
    - если есть колонка 'layer' (или 'type' с именами слоев), разбивает по слоям;
    - если это просто контур участка (полигон), возвращает его как целевую зону 'yards'.
    """
    gdf = gpd.read_file(geojson_source)
    if gdf.empty:
        return {}

    if gdf.crs is None:
        gdf = gdf.set_crs(WEB_CRS)
    gdf = gdf.to_crs(crs)

    layer_col = next((c for c in ("layer", "layer_name", "type") if c in gdf.columns), None)
    if layer_col is not None:
        mapped = gdf[layer_col].astype(str).str.upper().map(LAYER_ALIASES)
        if mapped.notna().any():
            gdf = gdf.assign(_std_layer=mapped).dropna(subset=["_std_layer"])
            return {
                lname: gpd.GeoDataFrame(geometry=grp.geometry.tolist(), crs=crs)
                for lname, grp in gdf.groupby("_std_layer")
            }

    return {"yards": gpd.GeoDataFrame(geometry=gdf.geometry.tolist(), crs=crs)}


def export_plan_to_geojson_str(
    plan_gdf: gpd.GeoDataFrame,
    grass_gdf: Optional[gpd.GeoDataFrame] = None,
    flowerbeds_gdf: Optional[gpd.GeoDataFrame] = None,
) -> str:
    """Объединяет точки посадок и полигоны газонов/цветников в единый GeoJSON (EPSG:4326) со стилями simplestyle."""
    parts = []

    if plan_gdf is not None and not plan_gdf.empty:
        p_wgs = plan_gdf.to_crs(WEB_CRS).copy()
        p_wgs["marker-color"] = p_wgs["type"].map({"tree": "#2e7d32", "shrub": "#26a69a"}).fillna("#2e7d32")
        p_wgs["marker-size"] = p_wgs["type"].map({"tree": "medium", "shrub": "small"}).fillna("small")
        p_wgs["marker-symbol"] = p_wgs["type"].map({"tree": "park", "shrub": "garden"}).fillna("park")
        parts.append(p_wgs)

    if grass_gdf is not None and not grass_gdf.empty:
        g_wgs = grass_gdf.to_crs(WEB_CRS).copy()
        g_wgs["fill"] = "#81c784"
        g_wgs["fill-opacity"] = 0.45
        g_wgs["stroke"] = "#43a047"
        g_wgs["stroke-width"] = 1.0
        parts.append(g_wgs)

    if flowerbeds_gdf is not None and not flowerbeds_gdf.empty:
        f_wgs = flowerbeds_gdf.to_crs(WEB_CRS).copy()
        f_wgs["fill"] = "#ec407a"
        f_wgs["fill-opacity"] = 0.8
        f_wgs["stroke"] = "#ad1457"
        f_wgs["stroke-width"] = 1.5
        parts.append(f_wgs)

    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs=WEB_CRS).to_json()

    combined = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=WEB_CRS)
    return combined.to_json()
