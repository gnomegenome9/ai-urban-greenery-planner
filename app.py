import importlib
import io
import json
from pathlib import Path
import time
import folium
from folium.plugins import Draw
import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import box, shape
from shapely.validation import make_valid
import streamlit as st
from streamlit_folium import st_folium

import src.catalog
import src.config
import src.data_io
import src.dxf_parser
import src.export_dxf
import src.planner
import src.prompt_parser

for _mod in (
    src.config,
    src.catalog,
    src.prompt_parser,
    src.dxf_parser,
    src.data_io,
    src.export_dxf,
    src.planner,
):
    importlib.reload(_mod)

from src.catalog import PLANT_CATALOG
from src.config import DATA_RAW, DATA_SAMPLES, METRIC_CRS, WEB_CRS
from src.data_io import (
    export_plan_to_geojson_str,
    load_layers_from_dir,
    load_layers_from_dxf,
    load_layers_from_geojson,
)
from src.export_dxf import export_plan_to_dxf_bytes
from src.planner import apply_manual_edits_to_locked_plan, run_planning_pipeline

st.set_page_config(
    page_title="AI Urban Greenery Planner (743-ПП)",
    page_icon="🌳",
    layout="wide",
)

st.markdown(
    """
    <style>
        iframe[title="streamlit_folium.st_folium"] {
            background: linear-gradient(90deg, #eef2f5 25%, #f7f9fb 50%, #eef2f5 75%);
            background-size: 200% 100%;
            animation: mapSkeletonShimmer 1.4s ease-in-out infinite;
            border: 1px solid #dce3ea;
            border-radius: 10px;
            min-height: 560px;
        }
        @keyframes mapSkeletonShimmer {
            0% { background-position: 200% 0; }
            100% { background-position: -200% 0; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ZONE_META = {
    "exclude": {"label": "🚫 Запретная зона", "fill": "#ff1744", "stroke": "#b71c1c"},
    "trees": {"label": "🌳 Зона деревьев", "fill": "#2e7d32", "stroke": "#0d3b12"},
    "shrubs": {"label": "🌿 Зона кустарников", "fill": "#26a69a", "stroke": "#00695c"},
    "flowerbeds": {"label": "🌸 Зона цветников", "fill": "#ec407a", "stroke": "#ad1457"},
    "lawn": {"label": "🌱 Чистый газон (поляна)", "fill": "#81c784", "stroke": "#2e7d32"},
}

if "prompt_text" not in st.session_state:
    st.session_state.prompt_text = (
        "Хочу больше деревьев вдоль улиц, во дворе — кустарники, газон и клумбы, "
        "без высоких деревьев у окон"
    )
if "custom_zones" not in st.session_state:
    st.session_state.custom_zones = []
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "locked_base" not in st.session_state:
    st.session_state.locked_base = None
if "active_source_id" not in st.session_state:
    st.session_state.active_source_id = None
if "map_data_version" not in st.session_state:
    st.session_state.map_data_version = 0
if "active_brush" not in st.session_state:
    st.session_state.active_brush = None
if "view_reset_seq" not in st.session_state:
    st.session_state.view_reset_seq = 0
if "last_handled_drawing" not in st.session_state:
    st.session_state.last_handled_drawing = None


def _clear_brush():
    st.session_state.active_brush = None


def _reset_view():
    st.session_state.view_reset_seq += 1


def _simplify_layers_once(raw_layers: dict[str, gpd.GeoDataFrame]) -> dict[str, gpd.GeoDataFrame]:
    cleaned: dict[str, gpd.GeoDataFrame] = {}
    for k, gdf in raw_layers.items():
        if gdf is not None and not gdf.empty:
            g = gdf.copy()
            g["geometry"] = g.geometry.simplify(0.5, preserve_topology=True)
            cleaned[k] = g
        else:
            cleaned[k] = gdf
    return cleaned


@st.cache_data(show_spinner=False)
def load_cached_dir_layers(raw_path_str: str) -> dict[str, gpd.GeoDataFrame]:
    return _simplify_layers_once(load_layers_from_dir(Path(raw_path_str), crs=METRIC_CRS))


@st.cache_data(show_spinner=False)
def load_cached_dxf_path(path_str: str, mtime: float) -> dict[str, gpd.GeoDataFrame]:
    return _simplify_layers_once(load_layers_from_dxf(Path(path_str), crs=METRIC_CRS))


@st.cache_data(show_spinner=False)
def load_cached_dxf_bytes(file_bytes: bytes) -> dict[str, gpd.GeoDataFrame]:
    return _simplify_layers_once(load_layers_from_dxf(io.BytesIO(file_bytes), crs=METRIC_CRS))


@st.cache_data(show_spinner=False)
def load_cached_geojson_bytes(file_bytes: bytes) -> dict[str, gpd.GeoDataFrame]:
    return _simplify_layers_once(load_layers_from_geojson(io.BytesIO(file_bytes), crs=METRIC_CRS))


def _to_web_geojson(gdf: gpd.GeoDataFrame, simplify_tol: float = 0.8) -> dict:
    g = gdf.copy()
    if simplify_tol > 0:
        g["geometry"] = g.geometry.simplify(simplify_tol, preserve_topology=True)
    g_wgs = g.to_crs(WEB_CRS)
    try:
        g_wgs["geometry"] = shapely.set_precision(g_wgs.geometry.values, grid_size=1e-6)
    except Exception:
        pass
    return g_wgs.__geo_interface__


@st.cache_data(show_spinner=False)
def _get_cached_base_web_layers(
    source_id: str,
    _layers: dict[str, gpd.GeoDataFrame],
) -> tuple[dict[str, dict], tuple[float, float, float, float] | None]:
    web_dict: dict[str, dict] = {}
    ref_bounds = None
    for name, gdf in _layers.items():
        if gdf is None or gdf.empty:
            continue
        if ref_bounds is None:
            ref_bounds = tuple(gdf.to_crs(WEB_CRS).total_bounds)
        web_dict[name] = _to_web_geojson(gdf, simplify_tol=0.8)
    return web_dict, ref_bounds


@st.cache_data(show_spinner=False)
def _get_cached_plan_web_layers(
    source_id: str,
    data_version: int,
    _result: dict,
) -> dict[str, dict | None]:
    grass = _result["grass"]
    flowerbeds = _result["flowerbeds"]
    plan = _result["plan"]
    networks = _result["networks"]

    out: dict[str, dict | None] = {
        "networks": _to_web_geojson(networks, simplify_tol=0.8) if networks is not None and not networks.empty else None,
        "grass": _to_web_geojson(grass, simplify_tol=1.0) if grass is not None and not grass.empty else None,
        "flowerbeds": _to_web_geojson(flowerbeds, simplify_tol=0.4) if flowerbeds is not None and not flowerbeds.empty else None,
        "shrubs": None,
        "trees": None,
    }

    if plan is not None and not plan.empty:
        plan_wgs = plan.to_crs(WEB_CRS)
        try:
            plan_wgs["geometry"] = shapely.set_precision(plan_wgs.geometry.values, grid_size=1e-6)
        except Exception:
            pass
        shrubs_wgs = plan_wgs[plan_wgs["type"] == "shrub"][["species", "reason", "geometry"]]
        trees_wgs = plan_wgs[plan_wgs["type"] == "tree"][["species", "reason", "geometry"]]
        if not shrubs_wgs.empty:
            out["shrubs"] = shrubs_wgs.__geo_interface__
        if not trees_wgs.empty:
            out["trees"] = trees_wgs.__geo_interface__

    return out


@st.cache_data(show_spinner=False)
def _get_cached_exports(
    source_id: str,
    data_version: int,
    _result: dict,
    _layers: dict[str, gpd.GeoDataFrame],
) -> tuple[bytes, bytes]:
    dxf_bytes = export_plan_to_dxf_bytes(
        plan_gdf=_result["plan"],
        flowerbeds_gdf=_result["flowerbeds"],
        grass_gdf=_result["grass"],
        base_layers=_layers,
    )
    geojson_bytes = export_plan_to_geojson_str(
        plan_gdf=_result["plan"],
        grass_gdf=_result["grass"],
        flowerbeds_gdf=_result["flowerbeds"],
    ).encode("utf-8")
    return dxf_bytes, geojson_bytes


def build_interactive_map(
    layers: dict[str, gpd.GeoDataFrame],
    result: dict | None,
    custom_zones: list[dict],
    source_id: str,
    data_version: int = 0,
    view_reset_seq: int = 0,
) -> folium.Map:
    base_web, ref_bounds = _get_cached_base_web_layers(source_id, layers)
    if ref_bounds is not None:
        minx, miny, maxx, maxy = ref_bounds
        center_lat, center_lon = (miny + maxy) / 2, (minx + maxx) / 2
        bounds_js = f"[[{miny},{minx}],[{maxy},{maxx}]]"
    else:
        center_lat, center_lon = 55.745, 37.610
        bounds_js = "null"

    # prefer_canvas=True рисует тысячи маркеров на одном <canvas> вместо 14 000 DOM-элементов
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=17,
        max_zoom=22,
        tiles=None,
        prefer_canvas=True,
    )

    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        name="OpenStreetMap",
        max_native_zoom=19,
        max_zoom=22,
        keepBuffer=6,
        overlay=False,
        control=False,
    ).add_to(m)

    v_seq = int(view_reset_seq)
    safe_source_id = str(source_id).replace("'", "")

    # Весь JS внутри onload использует только одинарные кавычки
    onload_js = (
        f"(function(srcId,vSeq,initBounds){{"
        f"var host=window.parent||window;"
        f"if(host.__greenerySourceId!==srcId){{"
        f"host.__greenerySourceId=srcId;"
        f"host.__greeneryView=null;"
        f"host.__greeneryBearing=0;"
        f"}}"
        f"if(host.__greeneryVSeq===undefined){{host.__greeneryVSeq=vSeq;}}"
        f"function norm(d){{d=Math.round(d)%360;if(d>180)d-=360;if(d<-180)d+=360;return d;}}"
        f"function applyPatches(){{"
        f"if(!window.L)return;"
        f"if(L.SVG&&L.SVG.prototype&&L.SVG.prototype.options){{L.SVG.prototype.options.padding=2.5;}}"
        f"if(L.Canvas&&L.Canvas.prototype&&L.Canvas.prototype.options){{L.Canvas.prototype.options.padding=2.5;}}"
        f"if(!L.Map.prototype._capAny){{"
        f"L.Map.prototype._capAny=true;"
        f"var origAddLayer=L.Map.prototype.addLayer;"
        f"L.Map.prototype.addLayer=function(l){{"
        f"if(this._container)this._container._leafletMap=this;"
        f"return origAddLayer.apply(this,arguments);"
        f"}};"
        f"var origSetView=L.Map.prototype.setView;"
        f"L.Map.prototype.setView=function(c,z,o){{"
        f"if(this._container)this._container._leafletMap=this;"
        f"return origSetView.apply(this,arguments);"
        f"}};"
        f"}}"
        f"if(L.Control&&L.Control.Draw&&!L.Control.Draw._capHook){{"
        f"L.Control.Draw._capHook=true;"
        f"L.Control.Draw.addInitHook(function(){{window.__greeneryDrawCtrl=this;}});"
        f"}}"
        f"if(!L.Map.prototype._rotMETCP){{"
        f"L.Map.prototype._rotMETCP=true;"
        f"var origMETCP=L.Map.prototype.mouseEventToContainerPoint;"
        f"L.Map.prototype.mouseEventToContainerPoint=function(e){{"
        f"if(this._container)this._container._leafletMap=this;"
        f"var pt=origMETCP.call(this,e);"
        f"var el=this._container;"
        f"var deg=el&&el._deg;if(!deg)return pt;"
        f"var rect=el.getBoundingClientRect();"
        f"var cx=rect.width/2,cy=rect.height/2,dx=pt.x-cx,dy=pt.y-cy;"
        f"var r=-deg*Math.PI/180;"
        f"return new L.Point(cx+dx*Math.cos(r)-dy*Math.sin(r),cy+dx*Math.sin(r)+dy*Math.cos(r));"
        f"}};}}"
        f"if(L.Draggable&&!L.Draggable.prototype._rotDrag){{"
        f"L.Draggable.prototype._rotDrag=true;"
        f"var origOM=L.Draggable.prototype._onMove;"
        f"L.Draggable.prototype._onMove=function(e){{"
        f"var el=this._element&&this._element.closest&&this._element.closest('.leaflet-container');"
        f"var deg=el&&el._deg;"
        f"if(!deg||!this._startPoint)return origOM.call(this,e);"
        f"var f=(e.touches&&e.touches.length===1?e.touches[0]:e);"
        f"var dx=f.clientX-this._startPoint.x,dy=f.clientY-this._startPoint.y;"
        f"var r=-deg*Math.PI/180,rx=dx*Math.cos(r)-dy*Math.sin(r),ry=dx*Math.sin(r)+dy*Math.cos(r);"
        f"return origOM.call(this,{{"
        f"clientX:this._startPoint.x+rx,clientY:this._startPoint.y+ry,"
        f"touches:e.touches?[{{clientX:this._startPoint.x+rx,clientY:this._startPoint.y+ry}}]:undefined,"
        f"preventDefault:function(){{if(e.preventDefault)e.preventDefault();}},target:e.target"
        f"}});}};}}"
        f"if(L.Tooltip&&!L.Tooltip.prototype._rotTooltip){{"
        f"L.Tooltip.prototype._rotTooltip=true;"
        f"var origSetPos=L.Tooltip.prototype._setPosition;"
        f"L.Tooltip.prototype._setPosition=function(pos){{"
        f"var mp=this._map,el=mp&&mp.getContainer(),deg=(el&&el._deg)||0;"
        f"if(!deg||!this._container){{"
        f"if(this._container){{this._container.style.transformOrigin='';}}"
        f"return origSetPos.call(this,pos);"
        f"}}"
        f"var panePos=mp._getMapPanePos();"
        f"var ux=pos.x+panePos.x,uy=pos.y+panePos.y;"
        f"var W=el.clientWidth||800,H=el.clientHeight||560;"
        f"var cx=W/2,cy=H/2;"
        f"var rf=deg*Math.PI/180,cf=Math.cos(rf),sf=Math.sin(rf);"
        f"var dx=ux-cx,dy=uy-cy;"
        f"var sx=cx+dx*cf-dy*sf,sy=cy+dx*sf+dy*cf;"
        f"var tw=this._container.offsetWidth||150,th=this._container.offsetHeight||36;"
        f"var tx=sx+12;"
        f"if(tx+tw>W-12)tx=sx-tw-12;"
        f"tx=Math.max(12,Math.min(tx,Math.max(12,W-tw-12)));"
        f"var ty=Math.max(12,Math.min(sy-th/2,Math.max(12,H-th-12)));"
        f"var rb=-rf,cb=Math.cos(rb),sb=Math.sin(rb);"
        f"var sdx=tx-cx,sdy=ty-cy;"
        f"var tux=cx+sdx*cb-sdy*sb,tuy=cy+sdx*sb+sdy*cb;"
        f"var px=Math.round(tux-panePos.x),py=Math.round(tuy-panePos.y);"
        f"this._container.style.transformOrigin='0 0';"
        f"this._container.style.transform='translate3d('+px+'px, '+py+'px, 0px) rotate('+(-deg)+'deg)';"
        f"}};}}"
        f"if(L.Draw&&L.Draw.Tooltip&&!L.Draw.Tooltip.prototype._rotDrawTooltip){{"
        f"L.Draw.Tooltip.prototype._rotDrawTooltip=true;"
        f"var origDrawUpdatePos=L.Draw.Tooltip.prototype.updatePosition;"
        f"L.Draw.Tooltip.prototype.updatePosition=function(ll){{"
        f"var mp=this._map,el=mp&&mp.getContainer(),deg=(el&&el._deg)||0;"
        f"if(!deg||!this._container){{"
        f"if(this._container){{this._container.style.marginLeft='';this._container.style.marginTop='';this._container.style.transformOrigin='';}}"
        f"return origDrawUpdatePos.call(this,ll);"
        f"}}"
        f"var pos=mp.latLngToLayerPoint(ll);"
        f"this._container.style.visibility='inherit';"
        f"this._container.style.marginLeft='0px';"
        f"this._container.style.marginTop='0px';"
        f"var r=-deg*Math.PI/180,c=Math.cos(r),s=Math.sin(r);"
        f"var ox=18,oy=-12;"
        f"var px=Math.round(pos.x+(ox*c-oy*s));"
        f"var py=Math.round(pos.y+(ox*s+oy*c));"
        f"this._container.style.transformOrigin='0 0';"
        f"this._container.style.transform='translate3d('+px+'px, '+py+'px, 0px) rotate('+(-deg)+'deg)';"
        f"return this;"
        f"}};}}"
        f"if(L.Draw&&L.Draw.Rectangle&&!L.Draw.Rectangle.prototype._rotRect){{"
        f"L.Draw.Rectangle.prototype._rotRect=true;"
        f"L.Draw.Rectangle.prototype._drawShape=function(ll){{"
        f"var mp=this._map,el=mp.getContainer(),deg=el._deg||0;"
        f"var p1=mp.latLngToContainerPoint(this._startLatLng),p2=mp.latLngToContainerPoint(ll);"
        f"var cs;"
        f"if(!deg){{"
        f"cs=[mp.containerPointToLatLng(L.point(p1.x,p1.y)),mp.containerPointToLatLng(L.point(p2.x,p1.y)),"
        f"mp.containerPointToLatLng(L.point(p2.x,p2.y)),mp.containerPointToLatLng(L.point(p1.x,p2.y))];"
        f"}}else{{"
        f"var rf=deg*Math.PI/180,rb=-rf,cf=Math.cos(rf),sf=Math.sin(rf),cb=Math.cos(rb),sb=Math.sin(rb);"
        f"var rect=el.getBoundingClientRect(),cx=rect.width/2,cy=rect.height/2;"
        f"function toS(p){{var dx=p.x-cx,dy=p.y-cy;return L.point(cx+dx*cf-dy*sf,cy+dx*sf+dy*cf);}}"
        f"function frS(s){{var dx=s.x-cx,dy=s.y-cy;return L.point(cx+dx*cb-dy*sb,cy+dx*sb+dy*cb);}}"
        f"var s1=toS(p1),s2=toS(p2);"
        f"cs=[mp.containerPointToLatLng(frS(L.point(s1.x,s1.y))),mp.containerPointToLatLng(frS(L.point(s2.x,s1.y))),"
        f"mp.containerPointToLatLng(frS(L.point(s2.x,s2.y))),mp.containerPointToLatLng(frS(L.point(s1.x,s2.y)))];"
        f"}}"
        f"if(!this._shape){{this._shape=new L.Polygon(cs,this.options.shapeOptions);mp.addLayer(this._shape);}}"
        f"else{{this._shape.setLatLngs(cs);}}"
        f"}};"
        f"L.Draw.Rectangle.prototype._fireCreatedEvent=function(){{"
        f"var poly=new L.Polygon(this._shape.getLatLngs(),this.options.shapeOptions);"
        f"L.Draw.Feature.prototype._fireCreatedEvent.call(this,poly);"
        f"}};}}"
        f"}}"
        f"applyPatches();"
        f"var tries=0;"
        f"var timer=setInterval(function(){{"
        f"tries++;applyPatches();"
        f"var el=document.querySelector('.leaflet-container');"
        f"var pane=el&&el.querySelector('.leaflet-map-pane');"
        f"if(!el||!pane){{if(tries>60)clearInterval(timer);return;}}"
        f"clearInterval(timer);"
        f"var ldr=document.getElementById('mapLoader');if(ldr)ldr.style.display='none';"
        f"function getMapObj(){{"
        f"if(el._leafletMap)return el._leafletMap;"
        f"if(el.id&&window[el.id]){{el._leafletMap=window[el.id];return el._leafletMap;}}"
        f"for(var k in window){{"
        f"try{{if(window[k]&&window[k] instanceof L.Map&&window[k].getContainer()===el){{el._leafletMap=window[k];return el._leafletMap;}}}}catch(e){{}}"
        f"}}"
        f"return null;"
        f"}}"
        f"function bindMapView(){{"
        f"var mapObj=getMapObj();"
        f"if(!mapObj)return false;"
        f"if(mapObj._renderer&&mapObj._renderer.options){{"
        f"mapObj._renderer.options.padding=2.5;"
        f"if(mapObj._renderer._update)mapObj._renderer._update();"
        f"}}"
        f"if(!mapObj._viewBound){{"
        f"mapObj._viewBound=true;"
        f"if(host.__greeneryView&&host.__greeneryView.srcId===srcId){{"
        f"mapObj.setView([host.__greeneryView.lat,host.__greeneryView.lng],host.__greeneryView.zoom,{{animate:false}});"
        f"}}else if(initBounds){{"
        f"mapObj.fitBounds(initBounds,{{animate:false}});"
        f"var c0=mapObj.getCenter();"
        f"host.__greeneryView={{srcId:srcId,lat:c0.lat,lng:c0.lng,zoom:mapObj.getZoom()}};"
        f"}}"
        f"mapObj.on('moveend zoomend',function(){{"
        f"var c=mapObj.getCenter();"
        f"host.__greeneryView={{srcId:srcId,lat:c.lat,lng:c.lng,zoom:mapObj.getZoom()}};"
        f"}});"
        f"}}"
        f"window.__fitGreeneryBounds=function(){{"
        f"host.__greeneryView=null;"
        f"if(initBounds){{"
        f"mapObj.fitBounds(initBounds,{{animate:true}});"
        f"var c1=mapObj.getCenter();"
        f"host.__greeneryView={{srcId:srcId,lat:c1.lat,lng:c1.lng,zoom:mapObj.getZoom()}};"
        f"}}"
        f"}};"
        f"return true;"
        f"}}"
        f"if(!bindMapView()){{"
        f"var mTries=0;"
        f"var mTimer=setInterval(function(){{mTries++;if(bindMapView()||mTries>50)clearInterval(mTimer);}},80);"
        f"}}"
        f"var wrap=el.querySelector('.custom-map-rotator');"
        f"if(!wrap){{"
        f"wrap=document.createElement('div');wrap.className='custom-map-rotator';"
        f"wrap.style.cssText='position:absolute;left:0;top:0;width:100%;height:100%;transform-origin:50% 50%;overflow:visible;';"
        f"pane.parentNode.insertBefore(wrap,pane);wrap.appendChild(pane);"
        f"}}"
        f"var badge=el.querySelector('.map-angle-badge');"
        f"if(!badge){{"
        f"badge=document.createElement('div');badge.className='map-angle-badge';"
        f"badge.title='Нажмите, чтобы сбросить поворот на 0° (Север)';"
        f"el.appendChild(badge);"
        f"}}"
        f"function setB(d){{"
        f"var n=norm(d);el._deg=n;"
        f"host.__greeneryBearing=n;"
        f"wrap.style.transform=n?('rotate('+n+'deg)'):'none';"
        f"el.classList.toggle('map-is-rotated',n!==0);"
        f"badge.innerHTML='🧭 <b>'+n+'°</b> · ПКМ (клик — 0°)';"
        f"}}"
        f"setB(host.__greeneryBearing||0);"
        f"function syncBrushUI(brushObj){{"
        f"var tb=el.querySelector('.leaflet-draw');"
        f"var ctrl=window.__greeneryDrawCtrl;"
        f"if(!brushObj){{"
        f"if(tb)tb.style.display='none';"
        f"if(ctrl&&ctrl._toolbars&&ctrl._toolbars.draw&&ctrl._toolbars.draw.disable){{"
        f"ctrl._toolbars.draw.disable();"
        f"}}"
        f"return;"
        f"}}"
        f"if(tb)tb.style.display='block';"
        f"if(ctrl&&ctrl.setDrawingOptions){{"
        f"ctrl.setDrawingOptions({{"
        f"polygon:{{shapeOptions:{{color:brushObj.stroke,fillColor:brushObj.fill}}}},"
        f"rectangle:{{shapeOptions:{{color:brushObj.stroke,fillColor:brushObj.fill}}}}"
        f"}});"
        f"}}"
        f"}}"
        f"window.__setGreeneryBrush=syncBrushUI;"
        f"syncBrushUI(host.__greeneryBrush||null);"
        f"if(!el._rotBound){{"
        f"el._rotBound=true;"
        f"badge.addEventListener('click',function(e){{e.stopPropagation();setB(0);}});"
        f"el.addEventListener('contextmenu',function(e){{e.preventDefault();}});"
        f"var rot=false,lastX=0,curDeg=0;"
        f"el.addEventListener('mousedown',function(e){{"
        f"if(e.button!==2)return;e.preventDefault();e.stopPropagation();"
        f"lastX=e.clientX;curDeg=el._deg||0;rot=true;"
        f"}},true);"
        f"window.addEventListener('mousemove',function(e){{"
        f"if(!rot)return;"
        f"var dx=e.clientX-lastX;lastX=e.clientX;"
        f"var speed=e.shiftKey?0.1:0.35;"
        f"curDeg+=dx*speed;"
        f"setB(curDeg);"
        f"}});"
        f"window.addEventListener('mouseup',function(e){{"
        f"if(rot&&e.button===2){{rot=false;setB(norm(curDeg));}}"
        f"}});"
        f"}}"
        f"}},80);"
        f"}})('{safe_source_id}',{v_seq},{bounds_js});"
    )

    m.get_root().html.add_child(
        folium.Element(
            f"""
            <style>
                .leaflet-container {{ background: #e8ecef !important; }}
                .leaflet-tile-pane {{ filter: grayscale(75%) opacity(0.65); }}
                .leaflet-overlay-pane svg {{ overflow: visible !important; }}
                .leaflet-draw {{ display: none; }}
                .map-is-rotated .leaflet-tooltip::before {{ display: none !important; }}
                .leaflet-editing-icon {{
                    width: 6px !important;
                    height: 6px !important;
                    margin-left: -3px !important;
                    margin-top: -3px !important;
                    border-radius: 50% !important;
                }}
                .leaflet-container.leaflet-crosshair .leaflet-overlay-pane svg,
                .leaflet-container.leaflet-crosshair .leaflet-overlay-pane path {{
                    pointer-events: none !important;
                }}
                .leaflet-tooltip, .leaflet-draw-tooltip {{
                    white-space: nowrap;
                    z-index: 2000 !important;
                }}
                .map-angle-badge {{
                    position: absolute;
                    bottom: 24px;
                    right: 14px;
                    z-index: 1000;
                    background: rgba(255, 255, 255, 0.95);
                    border: 1px solid #d0d7de;
                    border-radius: 8px;
                    padding: 6px 11px;
                    font-size: 12px;
                    font-family: 'Helvetica Neue', Arial, sans-serif;
                    color: #2c3e50;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.16);
                    cursor: pointer;
                    user-select: none;
                }}
                .map-loading-overlay {{
                    position: fixed;
                    inset: 0;
                    z-index: 10000;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    background: rgba(238, 242, 245, 0.92);
                    font-family: 'Helvetica Neue', Arial, sans-serif;
                    color: #2c3e50;
                }}
                .map-loading-card {{
                    display: flex;
                    align-items: center;
                    gap: 12px;
                    background: #ffffff;
                    border: 1px solid #d0d7de;
                    border-radius: 10px;
                    padding: 14px 20px;
                    font-size: 14px;
                    font-weight: 500;
                    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
                }}
                .map-loading-spinner {{
                    width: 18px;
                    height: 18px;
                    border: 2.5px solid #d0d7de;
                    border-top-color: #2e7d32;
                    border-radius: 50%;
                    animation: spinLoader 0.8s linear infinite;
                }}
                @keyframes spinLoader {{
                    to {{ transform: rotate(360deg); }}
                }}
            </style>
            <div id="mapLoader" class="map-loading-overlay">
                <div class="map-loading-card">
                    <div class="map-loading-spinner"></div>
                    <span>Отрисовка слоёв и посадочного плана на карте...</span>
                </div>
            </div>
            <img src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
                 style="display:none"
                 onload="{onload_js}" />
            """
        )
    )

    base_styles = {
        "buildings": {"fillColor": "#90a4ae", "color": "#546e7a", "fillOpacity": 0.75, "weight": 1},
        "yards": {"fillColor": "#e3f2fd", "color": "#90caf9", "fillOpacity": 0.25, "weight": 0.8},
        "roads": {"color": "#fb8c00", "weight": 2.5},
        "parks": {"fillColor": "#e8f5e9", "color": "#a5d6a7", "fillOpacity": 0.3, "weight": 0.8},
        "grass": {"fillColor": "#f1f8e9", "color": "#c5e1a5", "fillOpacity": 0.25, "weight": 0.5},
        "networks": {"color": "#e53935", "weight": 1.8, "dashArray": "5, 5", "opacity": 0.85},
    }
    layer_titles = {
        "buildings": "Здания и сооружения",
        "yards": "Дворовые территории",
        "roads": "Улично-дорожная сеть",
        "parks": "Парки и скверы",
        "grass": "Исходные газоны",
        "networks": "Инженерные сети (СП 42.13330)",
    }

    plan_web = _get_cached_plan_web_layers(source_id, data_version, result) if result is not None else {}
    display_web_layers = dict(base_web)
    if plan_web.get("networks"):
        display_web_layers["networks"] = plan_web["networks"]

    for name, geojson_data in display_web_layers.items():
        if not geojson_data:
            continue
        style = base_styles.get(name, {"color": "#607d8b", "weight": 1})
        folium.GeoJson(
            geojson_data,
            name=layer_titles.get(name, name),
            style_function=lambda x, s=style: s,
            show=True,
        ).add_to(m)

    if result is not None:
        if plan_web.get("grass"):
            folium.GeoJson(
                plan_web["grass"],
                name="Газон (План)",
                style_function=lambda x: {
                    "fillColor": "#81c784",
                    "color": "#43a047",
                    "fillOpacity": 0.45,
                    "weight": 1.0,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["species", "area_m2"],
                    aliases=["Тип газона:", "Площадь (м²):"],
                ),
            ).add_to(m)

        if plan_web.get("flowerbeds"):
            folium.GeoJson(
                plan_web["flowerbeds"],
                name="Цветники (743-ПП п. 3.9.11)",
                style_function=lambda x: {
                    "fillColor": "#ec407a",
                    "color": "#ad1457",
                    "fillOpacity": 0.85,
                    "weight": 1.5,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["species", "area_m2", "seedlings_pcs"],
                    aliases=["Ассортимент:", "Площадь (м²):", "Рассада (шт.):"],
                ),
            ).add_to(m)

        if plan_web.get("shrubs"):
            folium.GeoJson(
                plan_web["shrubs"],
                name="Кустарники (План)",
                marker=folium.CircleMarker(
                    radius=4.0,
                    color="#00695c",
                    weight=1.2,
                    fill=True,
                    fill_color="#26a69a",
                    fill_opacity=0.88,
                ),
                tooltip=folium.GeoJsonTooltip(fields=["species", "reason"], aliases=["Порода:", "Зона:"]),
            ).add_to(m)

        if plan_web.get("trees"):
            folium.GeoJson(
                plan_web["trees"],
                name="Деревья (План)",
                marker=folium.CircleMarker(
                    radius=5.8,
                    color="#0d3b12",
                    weight=1.5,
                    fill=True,
                    fill_color="#2e7d32",
                    fill_opacity=0.95,
                ),
                tooltip=folium.GeoJsonTooltip(fields=["species", "reason"], aliases=["Порода:", "Зона:"]),
            ).add_to(m)

    if custom_zones:
        zone_rows = []
        for idx, z in enumerate(custom_zones):
            meta = ZONE_META.get(z["zone_type"], ZONE_META["exclude"])
            zone_rows.append({
                "zone_label": f"#{idx + 1}: {meta['label']}",
                "fill": meta["fill"],
                "stroke": meta["stroke"],
                "geometry": z["geom"],
            })
        zones_gdf = gpd.GeoDataFrame(zone_rows, crs=METRIC_CRS)
        folium.GeoJson(
            _to_web_geojson(zones_gdf, simplify_tol=0.3),
            name="Пользовательские зоны (правка)",
            style_function=lambda feat: {
                "fillColor": feat["properties"]["fill"],
                "color": feat["properties"]["stroke"],
                "fillOpacity": 0.28,
                "weight": 2.2,
                "dashArray": "5, 5",
            },
            tooltip=folium.GeoJsonTooltip(fields=["zone_label"], aliases=["Выделенная зона:"]),
        ).add_to(m)

    init_style = ZONE_META["exclude"]
    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
            "polygon": {
                "showArea": False,
                "shapeOptions": {"color": init_style["stroke"], "fillColor": init_style["fill"]},
            },
            "rectangle": {
                "showArea": False,
                "shapeOptions": {"color": init_style["stroke"], "fillColor": init_style["fill"]},
            },
        },
        edit_options={"edit": False, "remove": False},
    ).add_to(m)

    legend_html = """
    <div style="
        position: fixed;
        bottom: 24px; left: 16px; width: 235px;
        background-color: rgba(255, 255, 255, 0.94);
        z-index: 9999; border: 1px solid #dcdcdc; border-radius: 10px;
        padding: 12px; font-size: 12px; font-family: 'Helvetica Neue', Arial, sans-serif;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.15);
    ">
        <b style="font-size: 13px; color: #2c3e50; display: block; margin-bottom: 7px;">Легенда мастер-плана</b>
        <div style="margin-bottom: 4px;"><span style="background:#90a4ae; width:12px; height:12px; display:inline-block; border-radius:2px; margin-right:6px; vertical-align:middle;"></span> Здания</div>
        <div style="margin-bottom: 4px;"><span style="background:#fb8c00; width:12px; height:3px; display:inline-block; margin-right:6px; vertical-align:middle;"></span> Дороги (УДС)</div>
        <div style="margin-bottom: 4px;"><span style="border-top:2px dashed #e53935; width:14px; display:inline-block; margin-right:6px; vertical-align:middle;"></span> Инженерные сети</div>
        <div style="margin-bottom: 4px;"><span style="background:rgba(255,23,68,0.28); border:1px dashed #b71c1c; width:12px; height:12px; display:inline-block; border-radius:2px; margin-right:6px; vertical-align:middle;"></span> Зона исключения</div>
        <hr style="margin: 6px 0; border:0; border-top: 1px solid #eee;">
        <div style="margin-bottom: 5px;"><span style="width:11px; height:11px; background:#2e7d32; border:2px solid #0d3b12; border-radius:50%; display:inline-block; margin-right:7px; vertical-align:middle;"></span> <b>Деревья</b> (743-ПП)</div>
        <div style="margin-bottom: 5px;"><span style="width:7px; height:7px; background:#26a69a; border:1px solid #00695c; border-radius:50%; display:inline-block; margin-left:2px; margin-right:9px; vertical-align:middle;"></span> <b>Кустарники</b> (743-ПП)</div>
        <div style="margin-bottom: 5px;"><span style="width:11px; height:11px; background:#ec407a; border:1.5px solid #ad1457; border-radius:50%; display:inline-block; margin-right:7px; vertical-align:middle;"></span> <b>Цветники</b> (п. 3.9.11)</div>
        <div><span style="width:12px; height:12px; background:rgba(129,199,132,0.55); border:1px solid #43a047; border-radius:2px; display:inline-block; margin-right:7px; vertical-align:middle;"></span> <b>Газон</b> (п. 3.8)</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    folium.LayerControl(position="topright").add_to(m)
    return m


# ==========================================
# БОКОВАЯ ПАНЕЛЬ (ЗАГРУЗКА ДАННЫХ И ПРАВКИ)
# ==========================================
with st.sidebar:
    st.header("1. Исходный чертеж / ГИС-слои")
    source_mode = st.radio(
        "Источник подосновы:",
        options=["Встроенный участок (Москва)", "Загрузить свой файл (.dxf / .geojson)"],
    )

    layers: dict[str, gpd.GeoDataFrame] = {}
    current_source_id = None
    debug_msg = ""

    if source_mode == "Загрузить свой файл (.dxf / .geojson)":
        uploaded_file = st.file_uploader(
            "Выберите файл чертежа (.dxf) или контур (.geojson)",
            type=["dxf", "geojson", "json"],
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            current_source_id = f"upload_{uploaded_file.name}_{len(raw_bytes)}"
            if uploaded_file.name.lower().endswith(".dxf"):
                layers = load_cached_dxf_bytes(raw_bytes)
            else:
                layers = load_cached_geojson_bytes(raw_bytes)
            debug_msg = f"Файл {uploaded_file.name} ({len(raw_bytes)} байт)"
        else:
            st.info("Загрузите многослойный .dxf или полигон участка в .geojson.")
    else:
        sample_dxfs = sorted(DATA_SAMPLES.glob("*.dxf"))
        sample_options = ["Демо-квартал (data/raw GeoJSON)"] + [f.name for f in sample_dxfs]
        selected_sample = st.selectbox("Тестовый набор данных:", sample_options)

        if selected_sample == "Демо-квартал (data/raw GeoJSON)":
            current_source_id = "default_raw_geojson"
            layers = load_cached_dir_layers(str(DATA_RAW))
        else:
            sample_path = DATA_SAMPLES / selected_sample
            current_source_id = f"sample_{selected_sample}"
            layers = load_cached_dxf_path(str(sample_path), sample_path.stat().st_mtime)
            debug_msg = f"Файл {sample_path.name} ({sample_path.stat().st_size} байт)"

    if current_source_id != st.session_state.active_source_id:
        st.session_state.active_source_id = current_source_id
        st.session_state.custom_zones = []
        st.session_state.pipeline_result = None
        st.session_state.locked_base = None
        st.session_state.active_brush = None
        st.session_state.last_handled_drawing = None
        st.session_state.pop("cached_networks", None)
        st.session_state.view_reset_seq += 1
        st.session_state.map_data_version += 1

    if layers:
        st.caption(f"Загруженные слои: {', '.join(layers.keys())}")

    st.divider()
    st.header("2. Инженерные ограничения")
    gen_networks = st.checkbox(
        "Смоделировать подземные сети (СП 42.13330), если их нет в файле",
        value=True,
    )

    st.divider()
    st.header("3. Зоны, заданные на карте")
    if st.session_state.custom_zones:
        st.caption(
            f"Удаление зон (активно: {len(st.session_state.custom_zones)}) — "
            "дважды нажмите на нужную строку ниже:"
        )
        for idx, z in enumerate(st.session_state.custom_zones):
            meta = ZONE_META.get(z["zone_type"], ZONE_META["exclude"])
            area_m2 = round(z["geom"].area, 1)
            if st.button(
                f"#{idx + 1} · {meta['label']} ({area_m2} м²)",
                key=f"del_zone_{idx}_{st.session_state.map_data_version}",
                width="stretch",
            ):
                st.session_state.custom_zones.pop(idx)
                st.session_state.pipeline_result = None
                st.session_state.map_data_version += 1
                st.rerun()

        if len(st.session_state.custom_zones) > 1:
            if st.button("Удалить все зоны", width="stretch"):
                st.session_state.custom_zones = []
                st.session_state.pipeline_result = None
                st.session_state.map_data_version += 1
                st.rerun()
    else:
        st.caption("Выберите тип зоны над картой и обведите контур на карте.")

# ==========================================
# ОСНОВНАЯ ОБЛАСТЬ ИНТЕРФЕЙСА
# ==========================================
st.title("ИИ-сервис проектирования городского озеленения")
st.caption(
    "Автоматическая рассадка деревьев, кустарников, газонов и цветников с проверкой "
    "Постановления Правительства Москвы № 743-ПП и СП 42.13330.2016"
)

if not layers:
    info_suffix = f" ({debug_msg})" if debug_msg else ""
    st.warning(f"Нет загруженных геоданных{info_suffix}. Выберите встроенный участок или загрузите файл слева.")
    st.stop()

presets = {
    "Аллеи у улиц + клумбы во дворе": (
        "Хочу больше деревьев вдоль улиц, во дворе — кустарники, газон и клумбы, "
        "без высоких деревьев у окон"
    ),
    "Уютный сквер с цветниками": (
        "Сделай сквер с цветниками и плотной посадкой деревьев и кустарников"
    ),
    "Только кустарники и газон": (
        "Высади только кустарники вдоль домов и дорог и засей газон, без деревьев"
    ),
    "Только газон и цветники": (
        "Сделай только газон и цветники без деревьев и кустарников"
    ),
}

cols_preset = st.columns(len(presets))
for idx, (label, text_val) in enumerate(presets.items()):
    if cols_preset[idx].button(label, width="stretch"):
        st.session_state.prompt_text = text_val
        st.session_state.locked_base = None
        st.session_state.pipeline_result = None

prompt_input = st.text_area(
    "Опишите пожелания по озеленению на естественном языке:",
    key="prompt_text",
    height=75,
)

# 1. Сначала выполняем расчёт, если план ещё не построен
if st.session_state.pipeline_result is None:
    with st.spinner("Выполняется пространственный анализ и проверка нормативов 743-ПП..."):
        t0 = time.time()
        try:
            calc_layers = dict(layers)
            if (
                gen_networks
                and (calc_layers.get("networks") is None or calc_layers["networks"].empty)
                and "cached_networks" in st.session_state
            ):
                calc_layers["networks"] = st.session_state.cached_networks

            if st.session_state.locked_base is not None:
                res = apply_manual_edits_to_locked_plan(
                    layers=calc_layers,
                    locked_base=st.session_state.locked_base,
                    custom_zones=st.session_state.custom_zones,
                    generate_utilities_if_missing=gen_networks,
                )
            else:
                res = run_planning_pipeline(
                    layers=calc_layers,
                    prompt=prompt_input,
                    generate_utilities_if_missing=gen_networks,
                    custom_zones=st.session_state.custom_zones,
                )
            if gen_networks and res.get("networks") is not None and not res["networks"].empty:
                st.session_state.cached_networks = res["networks"]
            res["elapsed_sec"] = round(time.time() - t0, 2)
            st.session_state.pipeline_result = res
            st.session_state.map_data_version += 1
        except Exception as exc:
            st.warning(
                f"Не удалось построить план с заданными параметрами на данной территории ({exc}). "
                "Попробуйте смягчить ограничения в запросе или выбрать другой участок."
            )
            st.stop()

result = st.session_state.pipeline_result
metrics = result["metrics"]

# 2. Отрисовываем кнопки и статус
col_run, col_lock, col_info = st.columns([1.2, 1.2, 2.6])
with col_run:
    if st.button("Сгенерировать план озеленения", type="primary", width="stretch"):
        st.session_state.locked_base = None
        st.session_state.pipeline_result = None
        st.rerun()

with col_lock:
    is_locked = st.session_state.locked_base is not None
    if not is_locked:
        if st.button(
            "🔒 Зафиксировать текущий план",
            width="stretch",
            disabled=st.session_state.pipeline_result is None,
            help="Заморозить авто-рассадку: новые зоны на карте будут добавляться точечно без перестройки всего плана",
        ):
            cur = st.session_state.pipeline_result
            st.session_state.locked_base = {
                "params": cur["params"],
                "plan": cur["plan"].copy(),
                "flowerbeds": cur["flowerbeds"].copy(),
                "grass": cur["grass"].copy(),
                "networks": cur["networks"].copy(),
            }
            st.rerun()
    else:
        if st.button(
            "🔓 Разблокировать авто-генерацию",
            width="stretch",
            help="Вернуть полную автоматическую перестройку плана при изменениях",
        ):
            st.session_state.locked_base = None
            st.session_state.pipeline_result = None
            st.rerun()

with col_info:
    if st.session_state.locked_base is not None:
        st.success(
            f"🔒 **План зафиксирован:** фоновые посадки заморожены, применяются только ручные правки на карте "
            f"*(обновлено за {result.get('elapsed_sec', 0)} сек)*"
        )
    else:
        st.info(f"**Интерпретация ИИ:** {result['params'].explanation} *(расчет за {result.get('elapsed_sec', 0)} сек)*")

for warn_text in result.get("warnings", []):
    st.warning(f"ℹ️ {warn_text}")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Деревья", f"{metrics.get('trees_count', 0)} шт.")
m2.metric("Кустарники", f"{metrics.get('shrubs_count', 0)} шт.")
m3.metric("Газон", f"{metrics.get('grass_area_m2', 0):,.0f} м²".replace(",", " "))
m4.metric(
    "Цветники / рассада",
    f"{metrics.get('flowerbeds_area_m2', 0):.1f} м²",
    f"{metrics.get('seedlings_count', 0)} шт.",
)
m5.metric(
    "Нарушения норм",
    f"{metrics.get('violations', 0)}",
    f"Сети ≥ {metrics.get('min_dist_networks_m', '—')} м",
)

if metrics.get("violations", 0) == 0:
    st.success(
        f"✅ {metrics.get('status')} | Мин. отступ от сетей: {metrics.get('min_dist_networks_m', '—')} м, "
        f"от зданий: {metrics.get('min_dist_buildings_m', '—')} м, от дорог: {metrics.get('min_dist_roads_m', '—')} м."
    )
else:
    st.error(f"⚠️ {metrics.get('status')}")

col_brush, col_view = st.columns([4.2, 0.9])
with col_brush:
    active_brush = st.radio(
        "Режим рисования контура на карте:",
        options=list(ZONE_META.keys()),
        index=None,
        key="active_brush",
        format_func=lambda k: ZONE_META[k]["label"],
        horizontal=True,
    )
with col_view:
    st.write("")
    st.button(
        "✋ Просмотр",
        width="stretch",
        disabled=active_brush is None,
        on_click=_clear_brush,
        help="Отключить кисть и вернуться в режим безопасного просмотра и поворота карты",
    )

col_hint, col_fit = st.columns([4.2, 0.9])
with col_hint:
    st.caption(
        "🧭 **Поворот карты:** зажмите правую кнопку мыши и тяните влево/вправо (с Shift — точнее); "
        "клик по индикатору угла в правом нижнем углу карты возвращает 0° (Север)."
    )
with col_fit:
    st.button(
        "🔍 Весь участок",
        width="stretch",
        on_click=_reset_view,
        help="Вернуть масштаб карты ко всему участку",
    )

# Передаём цвет кисти и команду «Весь участок» во фрейм карты без её перезагрузки
brush_payload = (
    json.dumps({"stroke": ZONE_META[active_brush]["stroke"], "fill": ZONE_META[active_brush]["fill"]})
    if active_brush is not None
    else "null"
)
st.iframe(
    f"""
    <script>
    (function() {{
        var host = window.parent || window;
        var vSeq = {int(st.session_state.view_reset_seq)};
        var brush = {brush_payload};
        host.__greeneryBrush = brush;

        var tries = 0;
        var timer = setInterval(function() {{
            tries++;
            var done = false;
            try {{
                var iframes = host.document.querySelectorAll('iframe');
                for (var i = 0; i < iframes.length; i++) {{
                    var cw = iframes[i].contentWindow;
                    if (cw && typeof cw.__setGreeneryBrush === 'function') {{
                        cw.__setGreeneryBrush(brush);
                        if (host.__greeneryVSeq !== vSeq) {{
                            host.__greeneryVSeq = vSeq;
                            if (typeof cw.__fitGreeneryBounds === 'function') {{
                                cw.__fitGreeneryBounds();
                            }}
                        }}
                        done = true;
                    }}
                }}
            }} catch (e) {{}}
            if (done || tries > 30) clearInterval(timer);
        }}, 50);
    }})();
    </script>
    """,
    height=1,
)

fmap = build_interactive_map(
    layers,
    result,
    st.session_state.custom_zones,
    source_id=str(st.session_state.active_source_id),
    data_version=st.session_state.map_data_version,
    view_reset_seq=st.session_state.view_reset_seq,
)
map_state = st_folium(
    fmap,
    key=f"greenery_map_{st.session_state.active_source_id}_{st.session_state.map_data_version}",
    height=560,
    use_container_width=True,
    returned_objects=["last_active_drawing"],
)

if active_brush is not None and map_state and map_state.get("last_active_drawing"):
    feat = map_state["last_active_drawing"]
    if feat.get("geometry"):
        raw_geom_key = json.dumps(feat["geometry"], sort_keys=True)
        if raw_geom_key != st.session_state.last_handled_drawing:
            st.session_state.last_handled_drawing = raw_geom_key

            drawn_wgs = shape(feat["geometry"])
            drawn_metric = gpd.GeoSeries([drawn_wgs], crs=WEB_CRS).to_crs(METRIC_CRS).iloc[0]
            if not drawn_metric.is_valid:
                drawn_metric = make_valid(drawn_metric)

            all_bounds = [g.total_bounds for g in layers.values() if g is not None and not g.empty]
            if all_bounds and not drawn_metric.is_empty:
                site_clip = box(
                    min(b[0] for b in all_bounds) - 25.0,
                    min(b[1] for b in all_bounds) - 25.0,
                    max(b[2] for b in all_bounds) + 25.0,
                    max(b[3] for b in all_bounds) + 25.0,
                )
                drawn_metric = drawn_metric.intersection(site_clip)

            if drawn_metric.geom_type in ("Polygon", "MultiPolygon") and drawn_metric.area >= 1.0:
                already_added = any(
                    z["geom"].symmetric_difference(drawn_metric).area < 0.5
                    for z in st.session_state.custom_zones
                )
                if not already_added:
                    st.session_state.custom_zones.append({
                        "zone_type": active_brush,
                        "geom": drawn_metric,
                    })
                    st.session_state.pipeline_result = None
                    st.session_state.map_data_version += 1
                    st.rerun()

st.subheader("Экспорт чертежа и ведомость посадочного материала")

dxf_bytes, geojson_bytes = _get_cached_exports(
    str(st.session_state.active_source_id),
    st.session_state.map_data_version,
    result,
    layers,
)

col_dl1, col_dl2, _ = st.columns([1, 1, 2])
with col_dl1:
    st.download_button(
        label="⬇️ Скачать проект в DXF (AutoCAD)",
        data=dxf_bytes,
        file_name="greenery_masterplan.dxf",
        mime="application/dxf",
        width="stretch",
    )

with col_dl2:
    st.download_button(
        label="⬇️ Скачать проект в GeoJSON",
        data=geojson_bytes,
        file_name="greenery_masterplan.geojson",
        mime="application/geo+json",
        width="stretch",
    )

spec_rows = []
if not result["plan"].empty:
    grouped = (
        result["plan"]
        .groupby(["category", "species"], as_index=False)
        .agg(count=("species", "count"))
    )
    for _, r in grouped.iterrows():
        cat = r["category"]
        spec_rows.append({
            "Тип": PLANT_CATALOG.get(cat, {}).get("title", cat),
            "Порода / ассортимент": r["species"],
            "Объем / количество": f"{r['count']} шт.",
            "Норматив / ГОСТ": PLANT_CATALOG.get(cat, {}).get("gost_spec", "743-ПП"),
        })

if not result["flowerbeds"].empty:
    for species_name, grp in result["flowerbeds"].groupby("species"):
        spec_rows.append({
            "Тип": "Цветник",
            "Порода / ассортимент": species_name,
            "Объем / количество": f"{grp['area_m2'].sum():.1f} м² ({int(grp['seedlings_pcs'].sum())} шт. рассады)",
            "Норматив / ГОСТ": PLANT_CATALOG.get("flowerbed", {}).get("gost_spec", "743-ПП п. 3.9.11"),
        })

if not result["grass"].empty:
    spec_rows.append({
        "Тип": "Газон",
        "Порода / ассортимент": result["grass"]["species"].iloc[0],
        "Объем / количество": f"{result['grass']['area_m2'].sum():,.1f} м²".replace(",", " "),
        "Норматив / ГОСТ": PLANT_CATALOG.get("grass", {}).get("gost_spec", "743-ПП п. 3.8"),
    })

if spec_rows:
    st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)
    