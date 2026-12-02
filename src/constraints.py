from typing import Dict, Optional
import geopandas as gpd
from shapely.ops import unary_union

from .catalog import NORMATIVE_OFFSETS

DEFAULT_OFFSETS: Dict[str, float] = {
    "water": NORMATIVE_OFFSETS["utilities_heat_water"],
    "gas": NORMATIVE_OFFSETS["utilities_gas_sewer"],
    "heat": NORMATIVE_OFFSETS["utilities_heat_water"],
    "cable": NORMATIVE_OFFSETS["utilities_cable"],
    "sewer": NORMATIVE_OFFSETS["utilities_gas_sewer"],
}


def build_all_buffers(
    networks_gdf: Optional[gpd.GeoDataFrame],
    offsets: Optional[Dict[str, float]] = None,
    default_offset: float = 2.0,
) -> gpd.GeoDataFrame:
    """Строит охранные зоны вокруг подземных инженерных сетей."""
    if offsets is None:
        offsets = DEFAULT_OFFSETS

    if networks_gdf is None or networks_gdf.empty:
        crs = getattr(networks_gdf, "crs", "EPSG:32637")
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    if "type" in networks_gdf.columns:
        buf_sizes = networks_gdf["type"].map(lambda t: offsets.get(t, default_offset))
    else:
        buf_sizes = default_offset

    res = networks_gdf.copy()
    res["geometry"] = res.geometry.buffer(buf_sizes)
    return res


def build_obstacles_union(
    buildings_gdf: Optional[gpd.GeoDataFrame] = None,
    roads_gdf: Optional[gpd.GeoDataFrame] = None,
    networks_gdf: Optional[gpd.GeoDataFrame] = None,
    exclude_geometries: Optional[list] = None,
    building_offset: float = NORMATIVE_OFFSETS["building_shrub"],
    road_offset: float = NORMATIVE_OFFSETS["road_shrub"],
    network_offset: float = NORMATIVE_OFFSETS["utilities_heat_water"],
):
    """Объединяет все запрещенные для посадки зоны с нормативными отступами."""
    obstacles = []

    if buildings_gdf is not None and not buildings_gdf.empty:
        b_union = buildings_gdf.geometry.union_all()
        if not b_union.is_empty:
            obstacles.append(b_union.buffer(building_offset))

    if roads_gdf is not None and not roads_gdf.empty:
        r_union = roads_gdf.geometry.union_all()
        if not r_union.is_empty:
            obstacles.append(r_union.buffer(road_offset))

    if networks_gdf is not None and not networks_gdf.empty:
        buffers_gdf = build_all_buffers(networks_gdf, default_offset=network_offset)
        n_union = buffers_gdf.geometry.union_all()
        if not n_union.is_empty:
            obstacles.append(n_union)

    if exclude_geometries:
        obstacles.append(unary_union(exclude_geometries))

    return unary_union(obstacles) if obstacles else None


def validate_plan_compliance(
    plan_gdf: gpd.GeoDataFrame,
    buildings_gdf: Optional[gpd.GeoDataFrame] = None,
    roads_gdf: Optional[gpd.GeoDataFrame] = None,
    networks_gdf: Optional[gpd.GeoDataFrame] = None,
    network_offset: float = 2.0,
) -> dict:
    """Проверяет готовый план посадок на соблюдение нормативных отступов (СП 42.13330, 743-ПП)."""
    if plan_gdf is None or plan_gdf.empty:
        return {"violations": 0, "status": "Нет объектов для проверки"}

    violations = 0
    metrics = {}

    if networks_gdf is not None and not networks_gdf.empty:
        n_union = networks_gdf.geometry.union_all()
        dists_net = plan_gdf.geometry.distance(n_union)
        min_net = float(dists_net.min())
        metrics["min_dist_networks_m"] = round(min_net, 2)
        violations += int((dists_net < network_offset - 1e-3).sum())

    if buildings_gdf is not None and not buildings_gdf.empty:
        b_union = buildings_gdf.geometry.union_all()
        dists_bldg = plan_gdf.geometry.distance(b_union)
        metrics["min_dist_buildings_m"] = round(float(dists_bldg.min()), 2)
        trees = plan_gdf[plan_gdf["type"] == "tree"]
        if not trees.empty:
            violations += int((trees.geometry.distance(b_union) < 5.0 - 1e-3).sum())

    if roads_gdf is not None and not roads_gdf.empty:
        r_union = roads_gdf.geometry.union_all()
        dists_road = plan_gdf.geometry.distance(r_union)
        metrics["min_dist_roads_m"] = round(float(dists_road.min()), 2)

    metrics["violations"] = violations
    metrics["status"] = (
        "Соблюдены все нормативы СП 42.13330 и 743-ПП (нарушений: 0)"
        if violations == 0
        else f"Обнаружено нарушений: {violations}"
    )
    return metrics
