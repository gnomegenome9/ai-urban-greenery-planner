from pathlib import Path
import ezdxf
import geopandas as gpd
from shapely.geometry import LineString, Polygon, box

from src.config import DATA_RAW, DATA_SAMPLES, METRIC_CRS
from src.data_io import load_layers_from_dir
from src.planner import generate_mock_utilities


def save_layers_as_dxf(layers: dict[str, gpd.GeoDataFrame], output_path: Path) -> None:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    layer_colors = {
        "BUILDINGS": 7,  # Белый/черный
        "ROADS": 2,      # Желтый
        "YARDS": 5,      # Синий
        "PARKS": 3,      # Зеленый
        "GRASS": 92,     # Светло-зеленый
        "UTILITIES": 1,  # Красный (инженерные сети)
    }

    for name, gdf in layers.items():
        if gdf is None or gdf.empty:
            continue

        lname = name.upper()
        if lname not in doc.layers:
            doc.layers.add(lname, color=layer_colors.get(lname, 8))

        for geom in gdf.geometry:
            if geom is None or geom.is_empty:
                continue
            parts = geom.geoms if hasattr(geom, "geoms") else [geom]
            for g in parts:
                if isinstance(g, Polygon):
                    msp.add_lwpolyline([(p[0], p[1]) for p in g.exterior.coords], close=True, dxfattribs={"layer": lname})
                    for hole in g.interiors:
                        msp.add_lwpolyline([(p[0], p[1]) for p in hole.coords], close=True, dxfattribs={"layer": lname})
                elif isinstance(g, LineString):
                    msp.add_lwpolyline([(p[0], p[1]) for p in g.coords], close=False, dxfattribs={"layer": lname})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(output_path))
    print(f"Сохранен тестовый DXF: {output_path}")


def main() -> None:
    layers = load_layers_from_dir(DATA_RAW, crs=METRIC_CRS)
    if not layers:
        raise FileNotFoundError(f"В папке {DATA_RAW} не найдены .geojson файлы.")

    # Добавляем слой инженерных коммуникаций
    layers["utilities"] = generate_mock_utilities(
        buildings_gdf=layers.get("buildings"),
        roads_gdf=layers.get("roads"),
        yards_gdf=layers.get("yards"),
    )

    # 1. Полный квартал (все скачанные данные)
    save_layers_as_dxf(layers, DATA_SAMPLES / "cheremushki_full_block.dxf")

    # 2. Компактный сквер/двор (вырезка 300x300 м в центре — для быстрого демо < 1 сек)
    ref_gdf = layers.get("buildings") if "buildings" in layers else next(iter(layers.values()))
    minx, miny, maxx, maxy = ref_gdf.total_bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    crop_box = box(cx - 150, cy - 150, cx + 150, cy + 150)

    cropped_layers = {}
    for k, gdf in layers.items():
        if gdf is not None and not gdf.empty:
            clipped = gpd.clip(gdf, crop_box)
            if not clipped.empty:
                cropped_layers[k] = clipped

    save_layers_as_dxf(cropped_layers, DATA_SAMPLES / "compact_yard_sample.dxf")


if __name__ == "__main__":
    main()
    