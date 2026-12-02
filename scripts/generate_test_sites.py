from pathlib import Path
import ezdxf
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Polygon

from src.config import DATA_SAMPLES, METRIC_CRS, WEB_CRS

OUT_DIR = DATA_SAMPLES / "uploads"


def _save_dxf(layers: dict[str, gpd.GeoDataFrame], path: Path) -> None:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    colors = {"BUILDINGS": 7, "ROADS": 2, "YARDS": 5, "UTILITIES": 1}

    for name, gdf in layers.items():
        if gdf is None or gdf.empty:
            continue
        lname = name.upper()
        if lname not in doc.layers:
            doc.layers.add(lname, color=colors.get(lname, 8))
        for geom in gdf.geometry:
            if isinstance(geom, Polygon):
                msp.add_lwpolyline(list(geom.exterior.coords), close=True, dxfattribs={"layer": lname})
            elif isinstance(geom, LineString):
                msp.add_lwpolyline(list(geom.coords), close=False, dxfattribs={"layer": lname})

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(path))
    print(f"Создан DXF: {path}")


def _save_geojson(layers: dict[str, gpd.GeoDataFrame], path: Path) -> None:
    parts = []
    for name, gdf in layers.items():
        if gdf is None or gdf.empty:
            continue
        g = gdf.to_crs(WEB_CRS).copy()
        g["layer"] = name
        parts.append(g[["layer", "geometry"]])

    combined = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=WEB_CRS)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(combined.to_json(), encoding="utf-8")
    print(f"Создан GeoJSON: {path}")


def build_all_test_uploads() -> None:
    # Базовая точка в Москве (EPSG:32637, метры)
    x0, y0 = 413500.0, 6178200.0

    # 1. Бульвар вдоль магистрали (DXF)
    boulevard_layers = {
        "yards": gpd.GeoDataFrame(
            geometry=[Polygon([(x0, y0 + 12), (x0 + 240, y0 + 12), (x0 + 240, y0 + 58), (x0, y0 + 58)])],
            crs=METRIC_CRS,
        ),
        "roads": gpd.GeoDataFrame(
            geometry=[
                LineString([(x0 - 10, y0 + 5), (x0 + 250, y0 + 5)]),    # Проспект снизу
                LineString([(x0 - 10, y0 + 65), (x0 + 250, y0 + 65)]),  # Дублёр сверху
                LineString([(x0, y0 + 35), (x0 + 240, y0 + 35)]),       # Центральная аллея
            ],
            crs=METRIC_CRS,
        ),
        "buildings": gpd.GeoDataFrame(
            geometry=[
                Polygon([(x0 + 20, y0 + 75), (x0 + 95, y0 + 75), (x0 + 95, y0 + 95), (x0 + 20, y0 + 95)]),
                Polygon([(x0 + 130, y0 + 75), (x0 + 215, y0 + 75), (x0 + 215, y0 + 95), (x0 + 130, y0 + 95)]),
            ],
            crs=METRIC_CRS,
        ),
        "utilities": gpd.GeoDataFrame(
            geometry=[LineString([(x0 - 5, y0 + 18), (x0 + 245, y0 + 18)])],
            crs=METRIC_CRS,
        ),
    }
    _save_dxf(boulevard_layers, OUT_DIR / "01_boulevard_avenue.dxf")

    # 2. Закрытый П-образный двор-колодец (DXF)
    bx, by = 414200.0, 6179100.0
    p_building = Polygon([
        (bx + 15, by + 15), (bx + 135, by + 15), (bx + 135, by + 115),
        (bx + 110, by + 115), (bx + 110, by + 40), (bx + 40, by + 40),
        (bx + 40, by + 115), (bx + 15, by + 115),
    ])
    courtyard_layers = {
        "yards": gpd.GeoDataFrame(
            geometry=[Polygon([(bx, by), (bx + 150, by), (bx + 150, by + 130), (bx, by + 130)])],
            crs=METRIC_CRS,
        ),
        "buildings": gpd.GeoDataFrame(geometry=[p_building], crs=METRIC_CRS),
        "roads": gpd.GeoDataFrame(
            geometry=[
                LineString([(bx, by + 125), (bx + 150, by + 125)]),
                LineString([(bx + 48, by + 48), (bx + 102, by + 48), (bx + 102, by + 125)]),
            ],
            crs=METRIC_CRS,
        ),
        "utilities": gpd.GeoDataFrame(
            geometry=[
                LineString([(bx + 75, by + 40), (bx + 75, by + 125)]),
                LineString([(bx + 40, by + 80), (bx + 75, by + 80)]),
                LineString([(bx + 110, by + 80), (bx + 75, by + 80)]),
            ],
            crs=METRIC_CRS,
        ),
    }
    _save_dxf(courtyard_layers, OUT_DIR / "02_courtyard_complex.dxf")

    # 3. Многослойный треугольный сквер (GeoJSON в WGS84)
    sx, sy = 416800.0, 6183500.0
    park_layers = {
        "yards": gpd.GeoDataFrame(
            geometry=[Polygon([(sx, sy), (sx + 140, sy), (sx + 70, sy + 110)])],
            crs=METRIC_CRS,
        ),
        "roads": gpd.GeoDataFrame(
            geometry=[
                LineString([(sx - 15, sy - 6), (sx + 155, sy - 6)]),
                LineString([(sx - 8, sy - 10), (sx + 70, sy + 120)]),
                LineString([(sx + 148, sy - 10), (sx + 70, sy + 120)]),
            ],
            crs=METRIC_CRS,
        ),
        "buildings": gpd.GeoDataFrame(
            geometry=[Polygon([(sx + 20, sy - 35), (sx + 110, sy - 35), (sx + 110, sy - 15), (sx + 20, sy - 15)])],
            crs=METRIC_CRS,
        ),
        "utilities": gpd.GeoDataFrame(
            geometry=[LineString([(sx + 15, sy + 20), (sx + 125, sy + 20)])],
            crs=METRIC_CRS,
        ),
    }
    _save_geojson(park_layers, OUT_DIR / "03_pocket_park_square.geojson")

    # 4. Одиночный контур участка пользователя без подслоёв (GeoJSON)
    cx, cy = 410500.0, 6176800.0
    single_plot = gpd.GeoDataFrame(
        geometry=[Polygon([(cx, cy), (cx + 95, cy + 10), (cx + 85, cy + 80), (cx - 10, cy + 70)])],
        crs=METRIC_CRS,
    ).to_crs(WEB_CRS)
    out_single = OUT_DIR / "04_custom_plot_boundary.geojson"
    out_single.write_text(single_plot.to_json(), encoding="utf-8")
    print(f"Создан GeoJSON (контур участка): {out_single}")


if __name__ == "__main__":
    build_all_test_uploads()
    