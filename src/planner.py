from typing import Any, Optional
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, nearest_points, unary_union
from shapely.validation import make_valid

from .catalog import PLANT_CATALOG
from .config import METRIC_CRS
from .constraints import build_obstacles_union, validate_plan_compliance
from .prompt_parser import DesignParams, parse_user_prompt


def _prepare_geom(geom):
    if geom is not None and not geom.is_empty:
        try:
            shapely.prepare(geom)
        except Exception:
            pass
    return geom


def _union_geom(gdf: Optional[gpd.GeoDataFrame]):
    if gdf is None or gdf.empty:
        return None
    return gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union


def _extract_lines(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if hasattr(geom, "geoms"):
        lines = []
        for g in geom.geoms:
            lines.extend(_extract_lines(g))
        return lines
    return []


def _safe_radii_series(gdf: gpd.GeoDataFrame, default: float = 1.5) -> pd.Series:
    if "crown_radius" not in gdf.columns:
        return pd.Series(float(default), index=gdf.index, dtype="float64")
    return pd.to_numeric(gdf["crown_radius"], errors="coerce").fillna(float(default)).astype("float64")


def generate_mock_utilities(
    buildings_gdf: gpd.GeoDataFrame,
    roads_gdf: Optional[gpd.GeoDataFrame] = None,
    yards_gdf: Optional[gpd.GeoDataFrame] = None,
    max_connect_dist: float = 45.0,
) -> gpd.GeoDataFrame:
    """Генерирует трассы инженерных сетей вдоль дорог и границ дворов с ортогональными вводами."""
    crs = buildings_gdf.crs if buildings_gdf is not None and buildings_gdf.crs is not None else METRIC_CRS
    if buildings_gdf is None or buildings_gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    b_raw_union = _union_geom(buildings_gdf)
    if b_raw_union is None or b_raw_union.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    b_polys = [
        g for g in (b_raw_union.geoms if hasattr(b_raw_union, "geoms") else [b_raw_union])
        if isinstance(g, Polygon) and g.area > 25.0
    ]
    if not b_polys:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    buildings_union = unary_union(b_polys)
    building_keepout = buildings_union.buffer(2.0)

    corridors = []
    if roads_gdf is not None and not roads_gdf.empty:
        for geom in roads_gdf.geometry:
            if geom is None or geom.is_empty:
                continue
            if isinstance(geom, (LineString, MultiLineString)):
                off = geom.parallel_offset(2.5, side="left")
                if not off.is_empty:
                    corridors.append(off)
            elif isinstance(geom, (Polygon, MultiPolygon)):
                corridors.append(geom.buffer(2.5).boundary)

    if yards_gdf is not None and not yards_gdf.empty:
        y_union = _union_geom(yards_gdf)
        if y_union is not None and not y_union.is_empty:
            corridors.append(y_union.boundary.simplify(1.5))
    else:
        corridors.append(buildings_union.buffer(7.0).boundary.simplify(1.5))

    if not corridors:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    mains_geom = unary_union(corridors).difference(building_keepout)
    if mains_geom.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    b_interior = buildings_union.buffer(-0.2)
    _prepare_geom(mains_geom)
    _prepare_geom(b_interior)

    service_lines = []
    for poly in b_polys:
        wall_pt, net_pt = nearest_points(poly.boundary, mains_geom)
        dist = wall_pt.distance(net_pt)
        if dist < 1.0 or dist > max_connect_dist:
            continue

        c1 = Point(wall_pt.x, net_pt.y)
        c2 = Point(net_pt.x, wall_pt.y)
        for line in (
            LineString([wall_pt, c1, net_pt]),
            LineString([wall_pt, c2, net_pt]),
            LineString([wall_pt, net_pt]),
        ):
            if line.is_valid and not line.crosses(b_interior):
                service_lines.append(line)
                break

    all_lines = _extract_lines(unary_union([mains_geom] + service_lines))
    if not all_lines:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    merged = linemerge(all_lines)
    final_lines = [g for g in _extract_lines(merged) if g.length > 2.0]
    return gpd.GeoDataFrame(geometry=final_lines, crs=crs)


def generate_grid_points(geometry, step: float = 3.5, crs: str = METRIC_CRS) -> list[Point]:
    if geometry is None or geometry.is_empty or step <= 0:
        return []
    minx, miny, maxx, maxy = geometry.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, step), np.arange(miny, maxy, step))
    pts_series = gpd.GeoSeries(gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=crs)
    return list(pts_series[pts_series.within(geometry)])


def filter_min_distance(points: list[Point], min_dist: float) -> list[Point]:
    if not points:
        return []
    if min_dist <= 0:
        return points
    coords = np.array([[p.x, p.y] for p in points])
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=min_dist)

    disabled = set()
    for i, j in sorted(pairs):
        if i not in disabled and j not in disabled:
            disabled.add(j)
    return [pt for idx, pt in enumerate(points) if idx not in disabled]


def _merge_geoms(geoms: list, crs: str):
    valid = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        fixed = g if g.is_valid else make_valid(g)
        if not fixed.is_empty:
            valid.append(fixed)
    if not valid:
        return None
    return gpd.GeoSeries(valid, crs=crs).union_all()


def _generate_manual_woody_rows(
    target_zone,
    b_union,
    params: DesignParams,
    custom_zones: list[dict],
    crs: str,
    rng: np.random.Generator,
) -> list[dict]:
    """Строит деревья и кустарники строго внутри пользовательских зон на карте."""
    rows: list[dict] = []
    tree_zone_union = _merge_geoms([z["geom"] for z in custom_zones if z.get("zone_type") == "trees"], crs)
    shrub_zone_union = _merge_geoms([z["geom"] for z in custom_zones if z.get("zone_type") == "shrubs"], crs)

    def _dist_to_bldg(gs: gpd.GeoSeries) -> np.ndarray:
        if b_union is not None and not b_union.is_empty:
            return gs.distance(b_union).to_numpy()
        return np.full(len(gs), 999.0)

    if tree_zone_union is not None:
        legal_tree_zone = target_zone.intersection(tree_zone_union)
        if not legal_tree_zone.is_empty:
            t_step = 1.5 if legal_tree_zone.area < 300 else min(params.step, 3.0)
            t_pts = filter_min_distance(
                generate_grid_points(legal_tree_zone, step=t_step, crs=crs),
                min_dist=min(params.min_dist_between_trees, 3.5),
            )
            if not t_pts:
                t_pts = [legal_tree_zone.representative_point()]
            d_bldg = _dist_to_bldg(gpd.GeoSeries(t_pts, crs=crs))
            for idx, pt in enumerate(t_pts):
                allow_tall = not params.no_tall_trees_anywhere and (
                    not params.no_tall_trees_near_buildings or d_bldg[idx] >= 10.0
                )
                cat = "large_tree" if allow_tall else "small_tree"
                meta = PLANT_CATALOG[cat]
                rows.append({
                    "type": meta["type"],
                    "category": cat,
                    "species": str(rng.choice(meta["species"])),
                    "crown_radius": meta["crown_radius"],
                    "score": 0.98,
                    "reason": "Дерево в зоне, заданной пользователем на карте",
                    "is_manual": True,
                    "geometry": pt,
                })

    if shrub_zone_union is not None:
        legal_shrub_zone = target_zone.intersection(shrub_zone_union)
        if tree_zone_union is not None:
            legal_shrub_zone = legal_shrub_zone.difference(tree_zone_union)
        if not legal_shrub_zone.is_empty:
            s_step = 0.8 if legal_shrub_zone.area < 150 else 1.2
            s_pts = filter_min_distance(
                generate_grid_points(legal_shrub_zone, step=s_step, crs=crs),
                min_dist=1.5,
            )
            if not s_pts:
                s_pts = [legal_shrub_zone.representative_point()]
            meta = PLANT_CATALOG["shrub"]
            for pt in s_pts:
                rows.append({
                    "type": meta["type"],
                    "category": "shrub",
                    "species": str(rng.choice(meta["species"])),
                    "crown_radius": meta["crown_radius"],
                    "score": 0.96,
                    "reason": "Кустарник в зоне, заданной пользователем на карте",
                    "is_manual": True,
                    "geometry": pt,
                })

    return rows


def plan_greenery(
    site_gdf: gpd.GeoDataFrame,
    networks_gdf: Optional[gpd.GeoDataFrame] = None,
    buildings_gdf: Optional[gpd.GeoDataFrame] = None,
    roads_gdf: Optional[gpd.GeoDataFrame] = None,
    step: float = 3.5,
    min_dist_between_trees: float = 4.0,
    building_offset: float = 1.5,
    road_offset: float = 1.5,
    network_offset: float = 2.0,
    params: Optional[DesignParams] = None,
    exclude_geometries: Optional[list] = None,
    custom_zones: Optional[list[dict]] = None,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    crs = site_gdf.crs if site_gdf is not None and site_gdf.crs is not None else METRIC_CRS
    empty_plan = gpd.GeoDataFrame(
        columns=["type", "category", "species", "crown_radius", "score", "reason", "is_manual", "geometry"],
        geometry="geometry",
        crs=crs,
    )
    if site_gdf is None or site_gdf.empty:
        return empty_plan

    if params is None:
        params = DesignParams(step=step, min_dist_between_trees=min_dist_between_trees, network_offset=network_offset)

    step_val = float(params.step) if params.step is not None else 4.0
    min_tree_dist = float(params.min_dist_between_trees) if params.min_dist_between_trees is not None else 4.0
    shrub_ratio_val = float(params.shrub_ratio) if params.shrub_ratio is not None else 0.45
    network_offset_val = float(params.network_offset) if params.network_offset is not None else 2.0

    custom_zones = custom_zones or []
    all_excludes = list(exclude_geometries or []) + [
        z["geom"] for z in custom_zones if z.get("zone_type") == "exclude"
    ]

    site_union = _union_geom(site_gdf)
    b_union = _union_geom(buildings_gdf)
    r_union = _union_geom(roads_gdf)

    combined_obstacles = build_obstacles_union(
        buildings_gdf=buildings_gdf,
        roads_gdf=roads_gdf,
        networks_gdf=networks_gdf,
        exclude_geometries=all_excludes,
        building_offset=building_offset,
        road_offset=road_offset,
        network_offset=network_offset_val,
    )

    target_zone = site_union.difference(combined_obstacles) if combined_obstacles is not None else site_union
    empty_plan.attrs["target_zone"] = target_zone
    if target_zone.is_empty:
        return empty_plan

    tree_zone_union = _merge_geoms([z["geom"] for z in custom_zones if z.get("zone_type") == "trees"], crs)
    shrub_zone_union = _merge_geoms([z["geom"] for z in custom_zones if z.get("zone_type") == "shrubs"], crs)
    lawn_or_flower_union = _merge_geoms(
        [z["geom"] for z in custom_zones if z.get("zone_type") in ("lawn", "flowerbeds")],
        crs,
    )

    has_manual_trees = tree_zone_union is not None
    has_manual_shrubs = shrub_zone_union is not None

    auto_trees = params.include_trees and params.max_trees != 0 and not has_manual_trees
    auto_shrubs = params.include_shrubs and not has_manual_shrubs

    if not auto_trees and not auto_shrubs and not has_manual_trees and not has_manual_shrubs:
        return empty_plan

    rng = np.random.default_rng(seed)
    rows = _generate_manual_woody_rows(target_zone, b_union, params, custom_zones, crs, rng)
    tree_count = sum(1 for r in rows if r["type"] == "tree")

    def _dist_to_bldg(gs: gpd.GeoSeries) -> np.ndarray:
        if b_union is not None and not b_union.is_empty:
            return gs.distance(b_union).to_numpy()
        return np.full(len(gs), 999.0)

    if auto_trees or auto_shrubs:
        reserved_union = _merge_geoms([tree_zone_union, shrub_zone_union, lawn_or_flower_union], crs)
        auto_zone = target_zone.difference(reserved_union) if reserved_union is not None else target_zone

        if not auto_zone.is_empty:
            effective_step = min(step_val, 1.5) if auto_zone.area < 10_000 else step_val
            valid_points = filter_min_distance(
                generate_grid_points(auto_zone, step=effective_step, crs=crs),
                min_dist=min_tree_dist,
            )
            if valid_points:
                valid_gs = gpd.GeoSeries(valid_points, crs=crs)
                if r_union is not None and not r_union.is_empty:
                    dist_roads = valid_gs.distance(r_union).to_numpy()
                elif params.street_priority:
                    dist_roads = valid_gs.distance(site_union.boundary).to_numpy()
                else:
                    dist_roads = np.full(len(valid_points), 999.0)

                dist_bldgs = _dist_to_bldg(valid_gs)
                rand_vals = rng.random(len(valid_points))
                sparse_vals = rng.random(len(valid_points))

                for idx, pt in enumerate(valid_points):
                    dist_road = dist_roads[idx]
                    dist_bldg = dist_bldgs[idx]
                    allow_tall = not params.no_tall_trees_anywhere and (
                        not params.no_tall_trees_near_buildings or dist_bldg >= 10.0
                    )

                    can_add_tree = (
                        auto_trees
                        and (params.max_trees is None or tree_count < params.max_trees)
                    )
                    need_more_trees = can_add_tree and params.min_trees is not None and tree_count < params.min_trees

                    if can_add_tree and params.sparse_trees and not need_more_trees and sparse_vals[idx] > 0.15:
                        can_add_tree = False

                    if not can_add_tree:
                        if not auto_shrubs:
                            continue
                        if params.sparse_shrubs and sparse_vals[idx] > 0.18:
                            continue
                        cat = "shrub"
                        reason = "Кустарниковая группа по запросу пользователя"
                        score = 0.85
                    elif dist_bldg < 5.0:
                        if not auto_shrubs:
                            continue
                        if params.sparse_shrubs and sparse_vals[idx] > 0.25:
                            continue
                        cat = "shrub"
                        reason = "Прифасадный кустарник (1.5–5.0 м от стен, 743-ПП)"
                        score = 0.90
                    elif params.street_priority and dist_road <= 12.0 and (need_more_trees or rand_vals[idx] > shrub_ratio_val * 0.4):
                        cat = "large_tree" if allow_tall else "small_tree"
                        reason = "Шумозащитная посадка вдоль УДС (СП 42.13330)"
                        score = 0.94
                    elif "parks" in params.priority_zones and (need_more_trees or rand_vals[idx] > shrub_ratio_val):
                        cat = "large_tree" if allow_tall else "small_tree"
                        reason = "Ландшафтная группа сквера / парка (743-ПП)"
                        score = 0.92
                    elif dist_bldg >= 10.0 and (not auto_shrubs or need_more_trees or rand_vals[idx] > shrub_ratio_val):
                        cat = "large_tree" if allow_tall else "small_tree"
                        reason = "Дерево в открытой внутриквартальной зоне (743-ПП)"
                        score = 0.91
                    elif not auto_shrubs or need_more_trees or rand_vals[idx] > shrub_ratio_val:
                        cat = "small_tree"
                        reason = "Компактное дерево 2–3 величины во дворе (743-ПП)"
                        score = 0.88
                    else:
                        if params.sparse_shrubs and sparse_vals[idx] > 0.18:
                            continue
                        cat = "shrub"
                        reason = "Декоративный кустарник в дворовой зоне"
                        score = 0.82

                    meta = PLANT_CATALOG[cat]
                    if meta["type"] == "tree":
                        tree_count += 1

                    rows.append({
                        "type": meta["type"],
                        "category": cat,
                        "species": str(rng.choice(meta["species"])),
                        "crown_radius": meta["crown_radius"],
                        "score": score,
                        "reason": reason,
                        "is_manual": False,
                        "geometry": pt,
                    })

    if not rows:
        return empty_plan

    res = gpd.GeoDataFrame(rows, crs=crs)
    res.attrs["target_zone"] = target_zone
    return res


def generate_grass_polygons(
    plan_gdf: gpd.GeoDataFrame,
    custom_zones: Optional[list[dict]] = None,
    auto_generate: bool = True,
) -> gpd.GeoDataFrame:
    crs = plan_gdf.crs if plan_gdf is not None and plan_gdf.crs is not None else METRIC_CRS
    target_zone = plan_gdf.attrs.get("target_zone") if plan_gdf is not None else None
    if target_zone is None or target_zone.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    custom_zones = custom_zones or []
    manual_lawn_union = _merge_geoms(
        [z["geom"] for z in custom_zones if z.get("zone_type") == "lawn"],
        crs,
    )

    if manual_lawn_union is not None:
        base_grass_zone = target_zone.intersection(manual_lawn_union)
    elif auto_generate:
        base_grass_zone = target_zone
    else:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    if base_grass_zone.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    if not plan_gdf.empty:
        radii = _safe_radii_series(plan_gdf, 1.5)
        crowns = plan_gdf.geometry.buffer(radii, resolution=4).union_all()
        grass_geom = base_grass_zone.difference(crowns)
    else:
        grass_geom = base_grass_zone

    if grass_geom.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    return gpd.GeoDataFrame(
        [{
            "type": "grass",
            "species": PLANT_CATALOG["grass"]["species"][0],
            "area_m2": round(grass_geom.area, 1),
            "score": 0.85,
            "reason": "Газон на свободной от крон площади (743-ПП п. 3.8)",
            "geometry": grass_geom,
        }],
        crs=crs,
    )


def generate_flowerbeds(
    plan_gdf: gpd.GeoDataFrame,
    max_beds: int = 20,
    bed_radius: float = 2.5,
    min_bed_spacing: float = 6.0,
    custom_zones: Optional[list[dict]] = None,
    auto_generate: bool = True,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    crs = plan_gdf.crs if plan_gdf is not None and plan_gdf.crs is not None else METRIC_CRS
    target_zone = plan_gdf.attrs.get("target_zone") if plan_gdf is not None else None
    if target_zone is None or target_zone.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    custom_zones = custom_zones or []
    rng = np.random.default_rng(seed)
    fb_meta = PLANT_CATALOG.get("flowerbed", {})
    density = float(fb_meta.get("default_density_m2", 12))
    species_list = fb_meta.get("species", ["Многолетники (хоста, астильба, шалфей)"])

    bed_radius_val = float(bed_radius) if bed_radius is not None else 2.5
    min_bed_spacing_val = float(min_bed_spacing) if min_bed_spacing is not None else 6.0
    max_beds_val = max(1, int(max_beds)) if max_beds is not None else 20

    beds_rows = []
    placed_union = None

    for z in custom_zones:
        if z.get("zone_type") != "flowerbeds":
            continue
        bed_poly = z["geom"].intersection(target_zone)
        if not bed_poly.is_empty and bed_poly.area >= 1.0:
            area_val = round(bed_poly.area, 1)
            beds_rows.append({
                "type": "flowerbed",
                "species": str(rng.choice(species_list)),
                "area_m2": area_val,
                "seedlings_pcs": int(round(area_val * density)),
                "score": 0.98,
                "reason": "Цветник по контуру, заданному на карте (743-ПП п. 3.9.11)",
                "is_manual": True,
                "geometry": bed_poly,
            })
            placed_union = bed_poly if placed_union is None else placed_union.union(bed_poly)

    if not auto_generate:
        return gpd.GeoDataFrame(beds_rows, crs=crs) if beds_rows else gpd.GeoDataFrame(geometry=[], crs=crs)

    reserved_union = _merge_geoms(
        [z["geom"] for z in custom_zones if z.get("zone_type") in ("lawn", "trees", "shrubs")],
        crs,
    )
    open_area = target_zone.difference(reserved_union) if reserved_union is not None else target_zone

    if plan_gdf is not None and not plan_gdf.empty and "type" in plan_gdf.columns:
        radii = _safe_radii_series(plan_gdf, 1.5)
        crowns = plan_gdf.geometry.buffer(radii, resolution=4).union_all()
        open_area = open_area.difference(crowns)

    if open_area.is_empty:
        return gpd.GeoDataFrame(beds_rows, crs=crs) if beds_rows else gpd.GeoDataFrame(geometry=[], crs=crs)

    _prepare_geom(open_area)
    grid_step = 1.5 if open_area.area < 400 else min(5.5, max(2.0, (open_area.area ** 0.5) / 5.0))
    anchors_geoms = generate_grid_points(
        open_area,
        step=grid_step,
        crs=crs,
    ) or [open_area.representative_point()]

    effective_radius = min(bed_radius_val, 1.6) if open_area.area < 400 else bed_radius_val
    effective_spacing = min(min_bed_spacing_val, 3.0) if open_area.area < 400 else min_bed_spacing_val
    min_bed_area = 1.2 if open_area.area < 400 else 2.0

    step_idx = max(1, len(anchors_geoms) // max(1, max_beds_val * 2))
    for anchor_pt in anchors_geoms[::step_idx]:
        if len(beds_rows) >= max_beds_val:
            break
        bed_poly = anchor_pt.buffer(effective_radius, resolution=8).intersection(open_area)
        if placed_union is not None:
            bed_poly = bed_poly.difference(placed_union.buffer(effective_spacing, resolution=4))

        if not bed_poly.is_empty and bed_poly.area >= min_bed_area:
            area_val = round(bed_poly.area, 1)
            beds_rows.append({
                "type": "flowerbed",
                "species": str(rng.choice(species_list)),
                "area_m2": area_val,
                "seedlings_pcs": int(round(area_val * density)),
                "score": 0.90,
                "reason": "Акцентный цветник на открытом участке (743-ПП п. 3.9.11)",
                "is_manual": False,
                "geometry": bed_poly,
            })
            placed_union = bed_poly if placed_union is None else placed_union.union(bed_poly)

    if not beds_rows:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    return gpd.GeoDataFrame(beds_rows, crs=crs)


def _prepare_site_context(
    layers: dict[str, gpd.GeoDataFrame],
    site_layer_keys: Optional[list[str]] = None,
    generate_utilities_if_missing: bool = True,
):
    empty_gdf = gpd.GeoDataFrame(geometry=[], crs=METRIC_CRS)
    clean_layers: dict[str, gpd.GeoDataFrame] = {}
    for k, gdf in layers.items():
        if gdf is not None and not gdf.empty:
            g = gdf.copy()
            g["geometry"] = g.geometry.simplify(0.5)
            clean_layers[k] = g
        else:
            clean_layers[k] = gdf

    buildings_gdf = clean_layers.get("buildings", empty_gdf)
    roads_gdf = clean_layers.get("roads", empty_gdf)
    yards_gdf = clean_layers.get("yards", empty_gdf)
    networks_gdf = clean_layers.get("networks", empty_gdf)

    if networks_gdf.empty and generate_utilities_if_missing and not buildings_gdf.empty:
        networks_gdf = generate_mock_utilities(buildings_gdf, roads_gdf, yards_gdf)

    target_keys = site_layer_keys or [
        k for k in ["yards", "grass", "parks", "site"]
        if k in clean_layers and clean_layers[k] is not None and not clean_layers[k].empty
    ]
    target_gdfs = [
        clean_layers[k] for k in target_keys
        if k in clean_layers and clean_layers[k] is not None and not clean_layers[k].empty
    ]
    return buildings_gdf, roads_gdf, networks_gdf, target_gdfs


def _finalize_result(
    params: DesignParams,
    plan_gdf: gpd.GeoDataFrame,
    grass_gdf: gpd.GeoDataFrame,
    flowerbeds_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    networks_gdf: gpd.GeoDataFrame,
    warnings: list[str],
    check_min_trees: bool = True,
) -> dict[str, Any]:
    if not flowerbeds_gdf.empty and not grass_gdf.empty:
        beds_union = flowerbeds_gdf.geometry.union_all()
        grass_gdf = grass_gdf.copy()
        grass_gdf["geometry"] = grass_gdf.geometry.difference(beds_union)
        grass_gdf["area_m2"] = grass_gdf.geometry.area.round(1)

    metrics = validate_plan_compliance(
        plan_gdf=plan_gdf,
        buildings_gdf=buildings_gdf,
        roads_gdf=roads_gdf,
        networks_gdf=networks_gdf,
        network_offset=params.network_offset,
    )
    has_type = not plan_gdf.empty and "type" in plan_gdf.columns
    trees_cnt = int((plan_gdf["type"] == "tree").sum()) if has_type else 0
    shrubs_cnt = int((plan_gdf["type"] == "shrub").sum()) if has_type else 0

    if check_min_trees and params.min_trees is not None and trees_cnt < params.min_trees:
        warnings.append(
            f"Запрошено минимум {params.min_trees} деревьев, но с учётом площади участка и нормативных "
            f"отступов (743-ПП, СП 42.13330) удалось разместить {trees_cnt} шт."
        )

    metrics["trees_count"] = trees_cnt
    metrics["shrubs_count"] = shrubs_cnt
    metrics["grass_area_m2"] = round(float(grass_gdf["area_m2"].sum()), 1) if not grass_gdf.empty else 0.0
    metrics["flowerbeds_area_m2"] = round(float(flowerbeds_gdf["area_m2"].sum()), 1) if not flowerbeds_gdf.empty else 0.0
    metrics["seedlings_count"] = int(flowerbeds_gdf["seedlings_pcs"].sum()) if not flowerbeds_gdf.empty else 0

    return {
        "params": params,
        "networks": networks_gdf,
        "plan": plan_gdf,
        "grass": grass_gdf,
        "flowerbeds": flowerbeds_gdf,
        "warnings": warnings,
        "metrics": metrics,
    }


def apply_manual_edits_to_locked_plan(
    layers: dict[str, gpd.GeoDataFrame],
    locked_base: dict[str, Any],
    custom_zones: Optional[list[dict]] = None,
    generate_utilities_if_missing: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Применяет ручные зоны поверх зафиксированного плана:
    базовые растения не смещаются, удаляются только попавшие под запрет/перекрытие (с учётом крон),
    а новые объекты строятся в пользовательских зонах с проверкой нормативов.
    """
    empty_gdf = gpd.GeoDataFrame(geometry=[], crs=METRIC_CRS)
    params: DesignParams = locked_base["params"]
    custom_zones = custom_zones or []
    warnings: list[str] = []

    buildings_gdf, roads_gdf, networks_gdf, target_gdfs = _prepare_site_context(
        layers, generate_utilities_if_missing=generate_utilities_if_missing
    )
    if not target_gdfs:
        return locked_base

    site_gdf = gpd.GeoDataFrame(geometry=[pd.concat(target_gdfs).geometry.union_all()], crs=METRIC_CRS)
    site_union = _union_geom(site_gdf)
    b_union = _union_geom(buildings_gdf)

    all_excludes = [z["geom"] for z in custom_zones if z.get("zone_type") == "exclude"]
    combined_obstacles = build_obstacles_union(
        buildings_gdf=buildings_gdf,
        roads_gdf=roads_gdf,
        networks_gdf=networks_gdf,
        exclude_geometries=all_excludes,
        building_offset=1.5,
        road_offset=1.5,
        network_offset=params.network_offset,
    )
    target_zone = site_union.difference(combined_obstacles) if combined_obstacles is not None else site_union

    exclude_union = _merge_geoms(all_excludes, METRIC_CRS)
    other_zones_union = _merge_geoms(
        [z["geom"] for z in custom_zones if z.get("zone_type") in ("lawn", "flowerbeds", "trees", "shrubs")],
        METRIC_CRS,
    )

    if exclude_union is not None and not site_union.is_empty:
        covered_ratio = site_union.intersection(exclude_union).area / site_union.area
        if covered_ratio > 0.85:
            warnings.append(
                "Выделенная запретная зона перекрывает почти всю территорию участка — "
                "посадки внутри неё удалены."
            )

    # 1. Берем замороженный базовый план и удаляем объекты, попавшие в запретную зону (включая кроны) или новые зоны
    base_plan: gpd.GeoDataFrame = locked_base["plan"].copy()
    if not base_plan.empty and "is_manual" in base_plan.columns:
        base_plan = base_plan[~base_plan["is_manual"]].copy()

    if not base_plan.empty:
        if target_zone.is_empty:
            base_plan = empty_gdf
        else:
            keep_mask = base_plan.geometry.within(target_zone)
            if exclude_union is not None:
                radii = _safe_radii_series(base_plan, 1.5)
                crowns_check = base_plan.geometry.buffer(radii * 0.5, resolution=4)
                keep_mask = keep_mask & (~crowns_check.intersects(exclude_union))
            if other_zones_union is not None:
                keep_mask = keep_mask & (~base_plan.geometry.intersects(other_zones_union))
            base_plan = base_plan[keep_mask].copy()

    # 2. Генерируем объекты для ручных зон деревьев и кустарников (строго вне запретных зон)
    rng = np.random.default_rng(seed)
    manual_rows = (
        _generate_manual_woody_rows(target_zone, b_union, params, custom_zones, METRIC_CRS, rng)
        if not target_zone.is_empty
        else []
    )
    manual_plan = gpd.GeoDataFrame(manual_rows, crs=METRIC_CRS) if manual_rows else empty_gdf

    plan_parts = [df for df in (base_plan, manual_plan) if df is not None and not df.empty]
    final_plan = (
        gpd.GeoDataFrame(pd.concat(plan_parts, ignore_index=True), crs=METRIC_CRS)
        if plan_parts
        else gpd.GeoDataFrame(
            columns=["type", "category", "species", "crown_radius", "score", "reason", "is_manual", "geometry"],
            geometry="geometry",
            crs=METRIC_CRS,
        )
    )
    final_plan.attrs["target_zone"] = target_zone

    # 3. Замороженные цветники + новые ручные цветники
    base_fb: gpd.GeoDataFrame = locked_base["flowerbeds"].copy()
    if not base_fb.empty and "is_manual" in base_fb.columns:
        base_fb = base_fb[~base_fb["is_manual"]].copy()

    if not base_fb.empty:
        if target_zone.is_empty:
            base_fb = empty_gdf
        else:
            geom_s = base_fb.geometry.intersection(target_zone)
            if other_zones_union is not None:
                geom_s = geom_s.difference(other_zones_union)
            if not final_plan.empty:
                crowns = final_plan.geometry.buffer(final_plan["crown_radius"], resolution=4).union_all()
                geom_s = geom_s.difference(crowns)
            base_fb["geometry"] = geom_s.buffer(0)
            base_fb = base_fb[(~base_fb.geometry.is_empty) & (base_fb.geometry.area >= 1.5)].copy()
            if not base_fb.empty:
                density = float(PLANT_CATALOG.get("flowerbed", {}).get("default_density_m2", 12))
                base_fb["area_m2"] = base_fb.geometry.area.round(1)
                base_fb["seedlings_pcs"] = (base_fb["area_m2"] * density).round().astype(int)

    manual_fb = generate_flowerbeds(
        final_plan,
        custom_zones=custom_zones,
        auto_generate=False,
        seed=seed,
    )
    fb_parts = [df for df in (base_fb, manual_fb) if df is not None and not df.empty]
    final_fb = (
        gpd.GeoDataFrame(pd.concat(fb_parts, ignore_index=True), crs=METRIC_CRS)
        if fb_parts
        else empty_gdf
    )

    # 4. Пересчёт газона под обновлённый набор крон и цветников
    has_manual_lawn = any(z.get("zone_type") == "lawn" for z in custom_zones)
    had_base_grass = locked_base.get("grass") is not None and not locked_base["grass"].empty
    final_grass = (
        generate_grass_polygons(
            final_plan,
            custom_zones=custom_zones,
            auto_generate=had_base_grass and not has_manual_lawn,
        )
        if (had_base_grass or has_manual_lawn)
        else empty_gdf
    )

    return _finalize_result(
        params=params,
        plan_gdf=final_plan,
        grass_gdf=final_grass,
        flowerbeds_gdf=final_fb,
        buildings_gdf=buildings_gdf,
        roads_gdf=roads_gdf,
        networks_gdf=networks_gdf,
        warnings=warnings,
        check_min_trees=False,
    )


def run_planning_pipeline(
    layers: dict[str, gpd.GeoDataFrame],
    prompt: str = "",
    site_layer_keys: Optional[list[str]] = None,
    generate_utilities_if_missing: bool = True,
    exclude_geometries: Optional[list] = None,
    custom_zones: Optional[list[dict]] = None,
) -> dict[str, Any]:
    empty_gdf = gpd.GeoDataFrame(geometry=[], crs=METRIC_CRS)
    params = parse_user_prompt(prompt)
    warnings: list[str] = []
    custom_zones = custom_zones or []

    buildings_gdf, roads_gdf, networks_gdf, target_gdfs = _prepare_site_context(
        layers,
        site_layer_keys=site_layer_keys,
        generate_utilities_if_missing=generate_utilities_if_missing,
    )

    if not target_gdfs:
        warnings.append("В загруженном файле не найдена целевая зона озеленения (дворы, газоны или контур участка).")
        return {
            "params": params,
            "networks": networks_gdf,
            "plan": empty_gdf,
            "grass": empty_gdf,
            "flowerbeds": empty_gdf,
            "warnings": warnings,
            "metrics": {"violations": 0, "status": "Не определена целевая территория"},
        }

    site_gdf = gpd.GeoDataFrame(geometry=[pd.concat(target_gdfs).geometry.union_all()], crs=METRIC_CRS)

    plan_gdf = plan_greenery(
        site_gdf=site_gdf,
        networks_gdf=networks_gdf,
        buildings_gdf=buildings_gdf,
        roads_gdf=roads_gdf,
        params=params,
        exclude_geometries=exclude_geometries,
        custom_zones=custom_zones,
    )

    target_zone = plan_gdf.attrs.get("target_zone")
    if target_zone is None or target_zone.is_empty:
        warnings.append(
            "На данной территории не осталось свободной площади после соблюдения обязательных отступов "
            "от зданий, дорог и инженерных сетей (СП 42.13330, 743-ПП). Попробуйте уменьшить зоны исключения."
        )

    has_manual_lawn = any(z.get("zone_type") == "lawn" for z in custom_zones)
    has_manual_flowers = any(z.get("zone_type") == "flowerbeds" for z in custom_zones)

    grass_gdf = (
        generate_grass_polygons(
            plan_gdf,
            custom_zones=custom_zones,
            auto_generate=params.include_grass and not has_manual_lawn,
        )
        if (params.include_grass or has_manual_lawn)
        else empty_gdf
    )

    flowerbeds_gdf = (
        generate_flowerbeds(
            plan_gdf,
            max_beds=params.max_flowerbeds,
            bed_radius=params.flowerbed_radius,
            custom_zones=custom_zones,
            auto_generate=params.include_flowers and not has_manual_flowers,
        )
        if (params.include_flowers or has_manual_flowers)
        else empty_gdf
    )

    if (
        params.include_flowers
        and not has_manual_flowers
        and flowerbeds_gdf.empty
        and target_zone is not None
        and not target_zone.is_empty
    ):
        flowerbeds_gdf = generate_flowerbeds(
            plan_gdf,
            bed_radius=1.5,
            min_bed_spacing=3.5,
            custom_zones=custom_zones,
            auto_generate=True,
        )
        if flowerbeds_gdf.empty:
            warnings.append(
                "На данном участке недостаточно свободных от крон полян для размещения цветников "
                "(743-ПП п. 3.9.11) — выполнен расчёт для остальных элементов."
            )

    return _finalize_result(
        params=params,
        plan_gdf=plan_gdf,
        grass_gdf=grass_gdf,
        flowerbeds_gdf=flowerbeds_gdf,
        buildings_gdf=buildings_gdf,
        roads_gdf=roads_gdf,
        networks_gdf=networks_gdf,
        warnings=warnings,
        check_min_trees=True,
    )
