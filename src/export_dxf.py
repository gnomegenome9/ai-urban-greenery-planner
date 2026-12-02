import io
from pathlib import Path
from typing import Optional
import ezdxf
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, MultiPolygon, Point, Polygon


def _write_geometry_to_msp(msp, geom, layer_name: str) -> None:
    if geom is None or geom.is_empty:
        return

    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    for g in parts:
        if isinstance(g, Polygon):
            msp.add_lwpolyline([(p[0], p[1]) for p in g.exterior.coords], close=True, dxfattribs={"layer": layer_name})
            for interior in g.interiors:
                msp.add_lwpolyline([(p[0], p[1]) for p in interior.coords], close=True, dxfattribs={"layer": layer_name})
        elif isinstance(g, LineString):
            msp.add_lwpolyline([(p[0], p[1]) for p in g.coords], close=False, dxfattribs={"layer": layer_name})


def build_plan_dxf_doc(
    plan_gdf: gpd.GeoDataFrame,
    flowerbeds_gdf: Optional[gpd.GeoDataFrame] = None,
    grass_gdf: Optional[gpd.GeoDataFrame] = None,
    base_layers: Optional[dict[str, gpd.GeoDataFrame]] = None,
):
    """Формирует документ ezdxf со слоями подосновы и проектирования (TREES, SHRUBS, GRASS, FLOWERS)."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    if base_layers:
        base_colors = {"BUILDINGS": 7, "ROADS": 2, "YARDS": 5, "UTILITIES": 1, "NETWORKS": 1}
        for name, gdf in base_layers.items():
            if gdf is None or gdf.empty:
                continue
            lname = name.upper()
            if lname not in doc.layers:
                doc.layers.add(lname, color=base_colors.get(lname, 8))
            for geom in gdf.geometry:
                _write_geometry_to_msp(msp, geom, lname)

    layers_config = {
        "TREES": 3,      # Зелёный
        "SHRUBS": 92,    # Оливковый
        "GRASS": 79,     # Светло-зелёный
        "FLOWERS": 6,    # Пурпурный
    }
    for lname, color_idx in layers_config.items():
        if lname not in doc.layers:
            doc.layers.add(lname, color=color_idx)

    layer_map = {"tree": "TREES", "shrub": "SHRUBS", "grass": "GRASS", "flowerbed": "FLOWERS"}
    default_radii = {"tree": 2.5, "shrub": 0.75, "grass": 0.5, "flowerbed": 1.0}

    if plan_gdf is not None and not plan_gdf.empty:
        for _, row in plan_gdf.iterrows():
            geom = row["geometry"]
            if geom is None or geom.is_empty:
                continue
            p_type = row.get("type", "tree")
            lname = layer_map.get(p_type, "TREES")

            if isinstance(geom, Point):
                raw_r = row.get("crown_radius")
                radius = float(raw_r) if pd.notna(raw_r) else default_radii.get(p_type, 2.0)
                msp.add_circle(center=(geom.x, geom.y), radius=radius, dxfattribs={"layer": lname})
            elif isinstance(geom, (Polygon, MultiPolygon)):
                _write_geometry_to_msp(msp, geom, lname)

    if flowerbeds_gdf is not None and not flowerbeds_gdf.empty:
        for geom in flowerbeds_gdf.geometry:
            _write_geometry_to_msp(msp, geom, "FLOWERS")

    if grass_gdf is not None and not grass_gdf.empty:
        for geom in grass_gdf.geometry:
            _write_geometry_to_msp(msp, geom, "GRASS")

    return doc


def export_plan_dxf(
    plan_gdf: gpd.GeoDataFrame,
    output_path: str | Path,
    flowerbeds_gdf: Optional[gpd.GeoDataFrame] = None,
    grass_gdf: Optional[gpd.GeoDataFrame] = None,
    base_layers: Optional[dict[str, gpd.GeoDataFrame]] = None,
) -> Path:
    doc = build_plan_dxf_doc(plan_gdf, flowerbeds_gdf, grass_gdf, base_layers)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out))
    return out


def export_plan_to_dxf_bytes(
    plan_gdf: gpd.GeoDataFrame,
    flowerbeds_gdf: Optional[gpd.GeoDataFrame] = None,
    grass_gdf: Optional[gpd.GeoDataFrame] = None,
    base_layers: Optional[dict[str, gpd.GeoDataFrame]] = None,
) -> bytes:
    """Возвращает готовый DXF в виде байтов для st.download_button."""
    doc = build_plan_dxf_doc(plan_gdf, flowerbeds_gdf, grass_gdf, base_layers)
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")
