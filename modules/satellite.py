"""
modules/satellite.py — Adquisición satelital + detección + corrección de coordenadas

Flujo:
  1. Descargar imagen satelital (Google Static Maps 1280×1280 px)
  2. Correr modelo satelital (si está disponible) → detecta torres/postes
  3. Corregir coordenadas: el centroide de cada bbox → lat/lon real
  4. Comparar con OSM → añadir torres no reportadas, corregir existentes
  5. Retornar lista de coordenadas corregidas/nuevas con tipo (tower/pole)

Modos del modelo satelital:
  A. PATH local al .pt  → ultralytics local (rápido, sin red)
  B. Roboflow model_id  → HTTP API (sin instalar paquetes extra)
  C. Ninguno            → OSM como confirmador (placeholder)

CUOTA: cada descarga de Static Maps consume 1 unidad de la cuota mensual
'static_maps' (ver config.STATIC_MAPS_MONTHLY_CAP / utils.quota.Quota).
Si la cuota está agotada, se omite la descarga y se cae a modo placeholder/OSM.
"""

import math
import requests
import base64
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import osmnx as ox
    OSMNX_OK = True
except ImportError:
    OSMNX_OK = False

try:
    import ee
    EE_OK = True
except ImportError:
    EE_OK = False

from config import (
    GOOGLE_API_KEY, GEE_PROJECT_ID,
    STATIC_MAP_ZOOM, STATIC_MAP_SCALE, STATIC_MAP_SIZE,
    OSM_SEARCH_RADIUS_M,
    SAT_MODEL_PATH, SAT_MODEL_ID, SAT_MODEL_CONFIDENCE,
    SAT_CLASSES, SAT_CLASES_POSITIVAS, SAT_CLASS_TO_OSM_TYPE,
    ROBOFLOW_API_KEY, IMAGES_DIR,
    STATIC_MAPS_MONTHLY_CAP, QUOTA_FILE,
)
from utils.logger import log
from utils.quota import Quota

_quota_static = Quota("static_maps", STATIC_MAPS_MONTHLY_CAP, QUOTA_FILE)

# ---------------------------------------------------------------------------
# CONSTANTES DE CONVERSIÓN DE PÍXELES A COORDENADAS
# ---------------------------------------------------------------------------
# Google Static Maps zoom=20, scale=2 → 1280×1280 px
# A lat ~38.9° el tile de zoom 20 mide ~0.1486 m/px

def _metros_por_pixel(lat: float, zoom: int = 20) -> float:
    """Resolución en metros por píxel para Google Static Maps."""
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom) / STATIC_MAP_SCALE


def _bbox_px_a_latlon(cx_px: float, cy_px: float,
                       img_w: int, img_h: int,
                       lat_centro: float, lon_centro: float,
                       zoom: int = 20) -> tuple[float, float]:
    """
    Convierte el centroide de un bbox en píxeles a coordenadas geográficas.
    cx_px, cy_px: centroide del bbox relativo a la imagen (0,0 = esquina sup-izq)
    Retorna (lat, lon) de ese punto en el mundo real.
    """
    mpp = _metros_por_pixel(lat_centro, zoom)
    dx_px = cx_px - img_w / 2
    dy_px = cy_px - img_h / 2

    delta_lon = (dx_px * mpp) / (111_320 * math.cos(math.radians(lat_centro)))
    delta_lat = -(dy_px * mpp) / 111_320   # y+ hacia abajo en imagen = lat-

    return round(lat_centro + delta_lat, 7), round(lon_centro + delta_lon, 7)


# ---------------------------------------------------------------------------
# GEE
# ---------------------------------------------------------------------------

_gee_initialized = False

def inicializar_gee():
    global _gee_initialized
    if _gee_initialized or not EE_OK:
        return
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
        log("ok", f"GEE conectado ({GEE_PROJECT_ID})")
        _gee_initialized = True
    except Exception:
        try:
            ee.Authenticate()
            ee.Initialize(project=GEE_PROJECT_ID)
            _gee_initialized = True
        except Exception as e:
            log("warn", f"GEE no disponible: {e}")


# ---------------------------------------------------------------------------
# OSM — validación y comparación
# ---------------------------------------------------------------------------

def _consultar_osm(lat: float, lon: float) -> dict:
    """
    Busca infraestructura eléctrica en OSM alrededor del punto.
    Retorna {"confirmado": bool, "tipos": list, "nodos_osm": list}
    """
    if not OSMNX_OK:
        log("warn", "osmnx no instalado — saltando validación OSM")
        return {"confirmado": False, "tipos": [], "nodos_osm": []}

    tags = {"power": ["tower", "pole", "portal", "terminal"]}
    try:
        data = ox.features_from_point((lat, lon), tags=tags, dist=OSM_SEARCH_RADIUS_M)
        if not data.empty:
            tipos = list(data["power"].dropna().unique())
            nodos = []
            for _, row in data.iterrows():
                geom = row.geometry
                if hasattr(geom, "centroid"):
                    geom = geom.centroid
                nodos.append({
                    "lat": round(geom.y, 7),
                    "lon": round(geom.x, 7),
                    "tipo": row.get("power", "unknown"),
                })
            log("ok", f"OSM: {len(nodos)} nodo(s) eléctrico(s) → {tipos}")
            return {"confirmado": True, "tipos": tipos, "nodos_osm": nodos}
        log("warn", f"OSM: sin infraestructura en {OSM_SEARCH_RADIUS_M}m")
        return {"confirmado": False, "tipos": [], "nodos_osm": []}
    except Exception as e:
        if "No elements" in str(e):
            log("warn", "OSM: sin resultados")
        else:
            log("warn", f"OSM error: {str(e)[:100]}")
        return {"confirmado": False, "tipos": [], "nodos_osm": []}


# ---------------------------------------------------------------------------
# GOOGLE STATIC MAPS
# ---------------------------------------------------------------------------

def _descargar_static_map(lat: float, lon: float, point_dir: Path) -> Path | None:
    if not _quota_static.disponible(1):
        log("warn", f"Cuota Static Maps agotada ({_quota_static.estado()}) — se omite descarga")
        return None

    url = (
        f"https://maps.googleapis.com/maps/api/staticmap?"
        f"center={lat},{lon}&zoom={STATIC_MAP_ZOOM}"
        f"&size={STATIC_MAP_SIZE}&scale={STATIC_MAP_SCALE}"
        f"&maptype=satellite&format=png32&key={GOOGLE_API_KEY}"
    )
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200 or "image" not in r.headers.get("Content-Type", ""):
            log("error", f"Static Maps HTTP {r.status_code}")
            return None
        path = point_dir / f"static_z{STATIC_MAP_ZOOM}_{lat}_{lon}.png"
        path.write_bytes(r.content)
        _quota_static.consumir(1)
        log("sat", f"Static Maps → {path.name} ({len(r.content)//1024} KB) "
                   f"[{_quota_static.estado()}]")
        return path
    except Exception as e:
        log("error", f"Static Maps excepción: {e}")
        return None


# ---------------------------------------------------------------------------
# MODELO SATELITAL — carga y detección
# ---------------------------------------------------------------------------

_sat_model       = None
_sat_model_tipo  = None   # "ultralytics" | "roboflow_api" | None

def _cargar_modelo_satelital():
    global _sat_model, _sat_model_tipo
    if _sat_model_tipo is not None:
        return _sat_model, _sat_model_tipo

    # Opción A: archivo .pt local
    if SAT_MODEL_PATH and Path(SAT_MODEL_PATH).exists():
        try:
            from ultralytics import YOLO
            _sat_model = YOLO(SAT_MODEL_PATH)
            _sat_model_tipo = "ultralytics"
            log("model", f"Modelo satelital LOCAL cargado: {SAT_MODEL_PATH}")
            return _sat_model, _sat_model_tipo
        except Exception as e:
            log("warn", f"No se pudo cargar .pt local: {e}")

    # Opción B: Roboflow HTTP API
    if SAT_MODEL_ID:
        parts   = SAT_MODEL_ID.rsplit("/", 1)
        slug    = parts[0]
        version = parts[1] if len(parts) > 1 else "1"
        _sat_model = f"https://detect.roboflow.com/{slug}/{version}?api_key={ROBOFLOW_API_KEY}"
        _sat_model_tipo = "roboflow_api"
        log("model", f"Modelo satelital vía Roboflow API: {SAT_MODEL_ID}")
        return _sat_model, _sat_model_tipo

    # Opción C: placeholder
    _sat_model_tipo = "placeholder"
    log("info", "Modelo satelital: placeholder activo (usando OSM)")
    return None, "placeholder"


def _inferir_satelital(imagen_path: Path) -> list:
    """
    Corre el modelo sobre la imagen satelital.
    Retorna lista de dicts:
      [{"class": str, "confidence": float, "cx_px": int, "cy_px": int,
        "w_px": int, "h_px": int}, ...]
    """
    modelo, tipo = _cargar_modelo_satelital()

    if tipo == "placeholder" or modelo is None:
        return []

    try:
        if tipo == "ultralytics":
            results = modelo(str(imagen_path), conf=SAT_MODEL_CONFIDENCE, verbose=False)
            detecciones = []
            for r in results:
                for box in r.boxes:
                    cls_idx = int(box.cls[0])
                    cls_name = SAT_CLASSES[cls_idx] if cls_idx < len(SAT_CLASSES) else f"class_{cls_idx}"
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detecciones.append({
                        "class":      cls_name,
                        "confidence": round(float(box.conf[0]), 3),
                        "cx_px":      int((x1 + x2) / 2),
                        "cy_px":      int((y1 + y2) / 2),
                        "w_px":       int(x2 - x1),
                        "h_px":       int(y2 - y1),
                    })
            return detecciones

        elif tipo == "roboflow_api":
            img  = cv2.imread(str(imagen_path))
            h, w = img.shape[:2]
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            b64  = base64.b64encode(buf).decode("utf-8")
            r    = requests.post(modelo, data=b64,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"},
                                 timeout=30)
            if r.status_code != 200:
                log("warn", f"Roboflow satelital HTTP {r.status_code}")
                return []
            detecciones = []
            for p in r.json().get("predictions", []):
                if float(p["confidence"]) < SAT_MODEL_CONFIDENCE:
                    continue
                detecciones.append({
                    "class":      p["class"],
                    "confidence": round(float(p["confidence"]), 3),
                    "cx_px":      int(p["x"]),
                    "cy_px":      int(p["y"]),
                    "w_px":       int(p.get("width", 0)),
                    "h_px":       int(p.get("height", 0)),
                })
            return detecciones

    except Exception as e:
        log("warn", f"Inferencia satelital falló: {e}")
        return []


# ---------------------------------------------------------------------------
# COMPARACIÓN CON OSM — detectar nuevas torres
# ---------------------------------------------------------------------------

def _comparar_con_osm(detectadas: list, nodos_osm: list,
                      umbral_m: float = 30.0) -> list:
    """
    Compara las torres detectadas por el modelo con las reportadas en OSM.
    Retorna lista de torres con campo "osm_status":
      "confirmada"   → ya existe en OSM (dentro de umbral_m metros)
      "nueva"        → detectada pero no está en OSM → candidata a subir
      "desplazada"   → existe en OSM pero coordenada difiere > umbral_m
    """
    def dist(a, b):
        dlat = (a["lat"] - b["lat"]) * 111_320
        dlon = (a["lon"] - b["lon"]) * 111_320 * math.cos(math.radians(a["lat"]))
        return math.sqrt(dlat**2 + dlon**2)

    resultado = []
    osm_usados = set()

    for det in detectadas:
        mejor_dist = float("inf")
        mejor_idx  = None
        for i, nodo in enumerate(nodos_osm):
            d = dist(det, nodo)
            if d < mejor_dist:
                mejor_dist = d
                mejor_idx  = i

        if mejor_idx is not None and mejor_dist <= umbral_m:
            det["osm_status"]   = "confirmada"
            det["dist_osm_m"]   = round(mejor_dist, 1)
            det["osm_lat"]      = nodos_osm[mejor_idx]["lat"]
            det["osm_lon"]      = nodos_osm[mejor_idx]["lon"]
            osm_usados.add(mejor_idx)
        elif mejor_idx is not None and mejor_dist <= umbral_m * 3:
            det["osm_status"]   = "desplazada"
            det["dist_osm_m"]   = round(mejor_dist, 1)
            det["osm_lat"]      = nodos_osm[mejor_idx]["lat"]
            det["osm_lon"]      = nodos_osm[mejor_idx]["lon"]
        else:
            det["osm_status"]   = "nueva"
            det["dist_osm_m"]   = None

        resultado.append(det)

    return resultado


# ---------------------------------------------------------------------------
# FUNCIÓN PRINCIPAL
# ---------------------------------------------------------------------------

def procesar_punto_satelital(lat: float, lon: float,
                              descargar_naip_flag: bool = False,
                              static_maps_activo: bool = True) -> dict:
    """
    Pipeline satelital completo para un punto.

    Retorna:
    {
      "confirmado":        bool,
      "fuente":            str,   # "modelo_satelital" | "osm" | "placeholder"
      "coord_original":    (lat, lon),
      "torres_detectadas": [
          {
            "lat": float, "lon": float,        # coordenada corregida por modelo
            "tipo_osm": str,                   # "tower" | "pole"
            "class": str,                      # clase del modelo satelital
            "confidence": float,
            "osm_status": str,                 # "confirmada"|"nueva"|"desplazada"
            "dist_osm_m": float | None,
          }, ...
      ],
      "imagen_path":       Path | None,
    }
    """
    point_dir = IMAGES_DIR / f"{lat}_{lon}"
    point_dir.mkdir(parents=True, exist_ok=True)

    resultado = {
        "confirmado":        False,
        "fuente":            "placeholder",
        "coord_original":    (lat, lon),
        "torres_detectadas": [],
        "imagen_path":       None,
    }

    # ── OSM (siempre, como referencia) ──
    osm = _consultar_osm(lat, lon)

    # ── Imagen satelital ──
    imagen_path = None
    if static_maps_activo:
        imagen_path = _descargar_static_map(lat, lon, point_dir)
        resultado["imagen_path"] = imagen_path

    # ── Modelo satelital ──
    _, tipo = _cargar_modelo_satelital()

    if tipo != "placeholder" and imagen_path:
        det_px = _inferir_satelital(imagen_path)

        # Leer dimensiones reales de la imagen
        img_cv = cv2.imread(str(imagen_path))
        img_h, img_w = img_cv.shape[:2] if img_cv is not None else (1280, 1280)

        torres = []
        for d in det_px:
            lat_det, lon_det = _bbox_px_a_latlon(
                d["cx_px"], d["cy_px"], img_w, img_h, lat, lon, STATIC_MAP_ZOOM
            )
            tipo_osm = SAT_CLASS_TO_OSM_TYPE.get(d["class"], "pole")
            torres.append({
                "lat":        lat_det,
                "lon":        lon_det,
                "tipo_osm":   tipo_osm,
                "class":      d["class"],
                "confidence": d["confidence"],
            })
            if d["class"] in SAT_CLASES_POSITIVAS:
                resultado["confirmado"] = True

        # Comparar con OSM
        torres = _comparar_con_osm(torres, osm["nodos_osm"])
        resultado["torres_detectadas"] = torres
        resultado["fuente"]            = "modelo_satelital"

        n_nuevas = sum(1 for t in torres if t["osm_status"] == "nueva")
        n_conf   = sum(1 for t in torres if t["osm_status"] == "confirmada")
        log("sat", f"Modelo detectó {len(torres)} estructura(s): "
                   f"{n_conf} en OSM, {n_nuevas} nuevas")

    else:
        # Placeholder: usar nodos OSM como torres detectadas
        if osm["confirmado"]:
            resultado["confirmado"] = True
            resultado["fuente"]     = "osm"
            for nodo in osm["nodos_osm"]:
                resultado["torres_detectadas"].append({
                    "lat":        nodo["lat"],
                    "lon":        nodo["lon"],
                    "tipo_osm":   nodo["tipo"],
                    "class":      "osm_confirmed",
                    "confidence": 1.0,
                    "osm_status": "confirmada",
                    "dist_osm_m": 0.0,
                })
            log("info", f"Placeholder: {len(osm['nodos_osm'])} nodo(s) OSM usados como referencia")
        else:
            # Sin modelo ni OSM → procesar igual (coords curadas manualmente)
            resultado["confirmado"] = True
            resultado["fuente"]     = "placeholder"
            resultado["torres_detectadas"].append({
                "lat":        lat,
                "lon":        lon,
                "tipo_osm":   "unknown",
                "class":      "no_model",
                "confidence": 0.0,
                "osm_status": "sin_datos",
                "dist_osm_m": None,
            })
            log("warn", "Sin modelo satelital ni datos OSM — usando coordenada original")

    return resultado
