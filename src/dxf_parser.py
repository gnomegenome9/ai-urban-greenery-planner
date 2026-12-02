import io
from pathlib import Path
import tempfile
import ezdxf
import geopandas as gpd
from shapely.geometry import LineString, Polygon

from .config import METRIC_CRS


def _points_to_geom(pts: list[tuple[float, float]], force_closed: bool = False):
    if len(pts) < 2:
        return None
    is_closed = force_closed or (
        len(pts) >= 4
        and abs(pts[0][0] - pts[-1][0]) < 1e-6
        and abs(pts[0][1] - pts[-1][1]) < 1e-6
    )
    if is_closed and len(pts) >= 3:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if not poly.is_empty else None
    return LineString(pts)


def _collect_entity(entity, layer_geoms: dict[str, list], parent_layer: str | None = None) -> None:
    etype = entity.dxftype()
    raw_layer = getattr(entity.dxf, "layer", None)
    layer = (parent_layer or raw_layer or "DEFAULT").upper()

    if etype == "INSERT":
        try:
            for virtual_ent in entity.virtual_entities():
                _collect_entity(virtual_ent, layer_geoms, parent_layer=layer)
        except Exception:
            pass
        return

    geom = None
    if etype == "LWPOLYLINE":
        pts = [(float(p[0]), float(p[1])) for p in entity.get_points()]
        geom = _points_to_geom(pts, force_closed=bool(entity.is_closed))

    elif etype == "POLYLINE":
        pts = [(float(p[0]), float(p[1])) for p in entity.points()]
        geom = _points_to_geom(pts, force_closed=bool(entity.is_closed))

    elif etype == "LINE":
        start = (float(entity.dxf.start.x), float(entity.dxf.start.y))
        end = (float(entity.dxf.end.x), float(entity.dxf.end.y))
        if start != end:
            geom = LineString([start, end])

    elif etype == "SPLINE":
        try:
            pts = [(float(p.x), float(p.y)) for p in entity.flattening(0.5)]
            geom = _points_to_geom(pts, force_closed=bool(entity.closed))
        except Exception:
            pass

    if geom is not None and not geom.is_empty:
        layer_geoms.setdefault(layer, []).append(geom)


def parse_dxf_to_gdfs(dxf_source, crs: str = METRIC_CRS) -> dict[str, gpd.GeoDataFrame]:
    """
    Читает DXF (путь к файлу или BytesIO / UploadedFile из Streamlit)
    и возвращает словарь GeoDataFrame по слоям чертежа.
    """
    if isinstance(dxf_source, (str, Path)):
        doc = ezdxf.readfile(str(dxf_source))
    else:
        raw_bytes = dxf_source.read()
        if hasattr(dxf_source, "seek"):
            dxf_source.seek(0)
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("cp1251", errors="ignore")

        # Убираем символы \r (Windows CRLF), иначе io.StringIO оставляет их в конце тегов DXF
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        try:
            doc = ezdxf.read(io.StringIO(text))
        except Exception:
            with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)
            try:
                doc = ezdxf.readfile(str(tmp_path))
            finally:
                tmp_path.unlink(missing_ok=True)

    msp = doc.modelspace()
    layer_geoms: dict[str, list] = {}

    for entity in msp:
        _collect_entity(entity, layer_geoms)

    return {
        layer_name: gpd.GeoDataFrame(geometry=geoms, crs=crs)
        for layer_name, geoms in layer_geoms.items()
        if geoms
    }
