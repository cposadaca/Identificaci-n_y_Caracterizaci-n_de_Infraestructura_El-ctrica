"""
modules/characterization.py — Caracterización con MÚLTIPLES modelos street-level

Cada imagen pasa SIEMPRE por todos los modelos definidos en CHAR_MODELS
(config.py). Las detecciones se combinan en un solo registro por imagen.

Modelos activos (ver config.CHAR_MODELS):
  structures  → PTTv1        → torre/poste
  elements    → TTPLA_V2-2   → torre genérica + cable
  insulators  → EI           → aisladores (1 clase: Electrical-insulators)
  utilities   → Utilitys     → componentes de poste (11 clases: postes,
                                crossarms, aisladores, transformador,
                                pararrayos, cutout, splice case, luminaria)

Agregar un modelo nuevo a este pipeline es SOLO cuestión de config.py:
sumar una entrada a CHAR_MODELS (con su "classes" en el orden exacto de
entrenamiento) y, si corresponde, sus tags en CHAR_OSM_TAGS_BY_CLASS. Este
módulo no necesita tocarse — itera CHAR_MODELS genéricamente.

Modo por modelo:
  A. PATH local al .pt  → ultralytics YOLO (sin red, rápido) — modo principal
  B. Roboflow HTTP API  → requests base64 (fallback opcional por modelo)
"""

import hashlib
import cv2
import numpy as np
import requests
import base64
from pathlib import Path
from datetime import datetime

from config import (
    ROBOFLOW_API_KEY, CHAR_MODELS,
    CHAR_OSM_TAGS_BY_CLASS, CHAR_OSM_TAG_DEFAULT_BY_MODEL,
)
from utils.logger import log

# ---------------------------------------------------------------------------
# CARGA DE MODELOS (singleton por id)
# ---------------------------------------------------------------------------

_modelos_cache = {}   # id → {"model", "tipo": ultralytics|roboflow_api|sin_modelo, "classes"}


def _leer_imagen(buffer_o_path):
    """Decodifica a array numpy BGR desde path o bytes. None si falla."""
    if isinstance(buffer_o_path, (str, Path)):
        return cv2.imread(str(buffer_o_path))
    nparr = np.frombuffer(buffer_o_path, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def _cargar_modelo(entry: dict) -> dict:
    """Carga (o reutiliza) un modelo individual. Retorna {'model','tipo','classes'}."""
    id_ = entry["id"]
    if id_ in _modelos_cache:
        return _modelos_cache[id_]

    resultado = {"model": None, "tipo": "sin_modelo", "classes": entry.get("classes") or []}
    path = entry.get("path")

    # Opción A: .pt local
    if path and Path(path).exists():
        try:
            from ultralytics import YOLO
            modelo = YOLO(path)
            clases = entry.get("classes")
            if not clases:
                # Clases dinámicas: se leen del propio checkpoint (útil para
                # modelos cuya nomenclatura aún no está fijada, p.ej. "insulators").
                nombres = modelo.names
                clases  = [nombres[i] for i in sorted(nombres)]
                log("info", f"Modelo '{id_}': clases cargadas desde model.names → {clases}")
            resultado = {"model": modelo, "tipo": "ultralytics", "classes": clases}
            log("model", f"Modelo '{id_}' LOCAL cargado: {path}")
            _modelos_cache[id_] = resultado
            return resultado
        except Exception as e:
            log("warn", f"Modelo '{id_}': no se pudo cargar .pt local: {e}")

    # Opción B: Roboflow HTTP API (fallback opcional por modelo)
    model_id = entry.get("model_id")
    if model_id:
        parts   = model_id.rsplit("/", 1)
        slug    = parts[0]
        version = parts[1] if len(parts) > 1 else "1"
        url     = f"https://detect.roboflow.com/{slug}/{version}?api_key={ROBOFLOW_API_KEY}"
        try:
            r = requests.get(
                f"https://api.roboflow.com/{slug}/{version}?api_key={ROBOFLOW_API_KEY}",
                timeout=10
            )
            if r.status_code == 200:
                clases = r.json().get("model", {}).get("classes", []) or entry.get("classes") or []
                log("model", f"Modelo '{id_}' Roboflow API: {model_id}"
                             + (f" | clases: {clases}" if clases else ""))
                resultado = {"model": url, "tipo": "roboflow_api", "classes": clases}
            elif r.status_code in (401, 404):
                log("error", f"Modelo '{id_}': Roboflow no encontrado o sin acceso (HTTP {r.status_code})")
            else:
                log("warn", f"Modelo '{id_}': Roboflow verificación HTTP {r.status_code} — intentando igual")
                resultado = {"model": url, "tipo": "roboflow_api", "classes": entry.get("classes") or []}
        except Exception as e:
            log("warn", f"Modelo '{id_}': no se pudo verificar Roboflow ({e}) — intentando inferencia")
            resultado = {"model": url, "tipo": "roboflow_api", "classes": entry.get("classes") or []}

        _modelos_cache[id_] = resultado
        return resultado

    log("warn", f"Modelo '{id_}' no disponible — se omite en la caracterización")
    _modelos_cache[id_] = resultado
    return resultado


def modelos_disponibles() -> dict:
    """id → bool disponible. Útil para mostrar estado en el menú (main.py)."""
    return {m["id"]: _cargar_modelo(m)["tipo"] != "sin_modelo" for m in CHAR_MODELS}


def modelo_disponible() -> bool:
    """True si AL MENOS UN modelo está disponible."""
    return any(_cargar_modelo(m)["tipo"] != "sin_modelo" for m in CHAR_MODELS)


# ---------------------------------------------------------------------------
# INFERENCIA POR MODELO INDIVIDUAL
# ---------------------------------------------------------------------------

def _imagen_a_base64(buffer_o_path) -> tuple[str | None, int, int]:
    """Convierte imagen a base64 JPEG. Retorna (b64, ancho, alto)."""
    try:
        img = _leer_imagen(buffer_o_path)
        if img is None:
            return None, 0, 0
        h, w = img.shape[:2]
        if max(h, w) > 1280:
            scale = 1280 / max(h, w)
            img   = cv2.resize(img, (int(w * scale), int(h * scale)))
            h, w  = img.shape[:2]
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buf).decode("utf-8"), w, h
    except Exception as e:
        log("warn", f"Error codificando imagen: {e}")
        return None, 0, 0


def _inferir_con_modelo(entry: dict, buffer_o_path) -> list:
    """Corre UN modelo sobre la imagen. Retorna detecciones crudas (sin agrupar),
    cada una etiquetada con 'modelo': entry['id']."""
    info = _cargar_modelo(entry)
    if info["tipo"] == "sin_modelo":
        return []

    clases   = info["classes"]
    conf_min = entry.get("confidence", 0.25)
    id_      = entry["id"]

    try:
        if info["tipo"] == "ultralytics":
            img = _leer_imagen(buffer_o_path)
            if img is None:
                return []
            results = info["model"](img, conf=conf_min, verbose=False)
            raw = []
            for r in results:
                for box in r.boxes:
                    cls_idx  = int(box.cls[0])
                    cls_name = clases[cls_idx] if cls_idx < len(clases) else f"class_{cls_idx}"
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    raw.append({
                        "class":      cls_name,
                        "modelo":     id_,
                        "confidence": round(float(box.conf[0]), 3),
                        "bbox": {"x": int((x1+x2)/2), "y": int((y1+y2)/2),
                                 "w": int(x2-x1), "h": int(y2-y1)},
                    })
            return raw

        elif info["tipo"] == "roboflow_api":
            b64, _, _ = _imagen_a_base64(buffer_o_path)
            if not b64:
                return []
            r = requests.post(
                info["model"], data=b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=30,
            )
            if r.status_code == 429:
                log("warn", f"Modelo '{id_}': límite de llamadas Roboflow (HTTP 429)")
                return []
            if r.status_code != 200:
                log("warn", f"Modelo '{id_}': Roboflow HTTP {r.status_code}: {r.text[:150]}")
                return []
            return [
                {
                    "class":      p["class"],
                    "modelo":     id_,
                    "confidence": round(float(p["confidence"]), 3),
                    "bbox":       {"x": int(p.get("x",0)), "y": int(p.get("y",0)),
                                   "w": int(p.get("width",0)), "h": int(p.get("height",0))},
                }
                for p in r.json().get("predictions", [])
                if float(p["confidence"]) >= conf_min
                and (not clases or p["class"] in clases)
            ]

        return []

    except requests.exceptions.Timeout:
        log("warn", f"Modelo '{id_}': timeout")
        return []
    except Exception as e:
        log("warn", f"Modelo '{id_}': inferencia excepción: {e}")
        return []


# ---------------------------------------------------------------------------
# INFERENCIA COMBINADA — TODOS LOS MODELOS
# ---------------------------------------------------------------------------

def inferir_imagen(buffer_o_path) -> list:
    """
    Corre TODOS los modelos de CHAR_MODELS sobre la imagen y combina resultados.
    Retorna detecciones agrupadas por (modelo, clase):
      [{"class", "modelo", "confidence", "count", "bbox"}, ...]
    """
    raw_total = []
    for entry in CHAR_MODELS:
        raw_total.extend(_inferir_con_modelo(entry, buffer_o_path))

    agrupadas = {}
    for d in raw_total:
        key = (d["modelo"], d["class"])
        if key not in agrupadas:
            agrupadas[key] = {
                "class": d["class"], "modelo": d["modelo"],
                "confidence": d["confidence"], "count": 1, "bbox": d["bbox"],
            }
        else:
            agrupadas[key]["count"] += 1
            if d["confidence"] > agrupadas[key]["confidence"]:
                agrupadas[key]["confidence"] = d["confidence"]
                agrupadas[key]["bbox"]        = d["bbox"]
    return list(agrupadas.values())


# ---------------------------------------------------------------------------
# CLASIFICAR TIPO (torre vs poste), combinando criterio de todos los modelos
# ---------------------------------------------------------------------------

def clasificar_tipo_estructura(detecciones: list) -> str:
    """
    A partir de las detecciones (de cualquier modelo) determina si la
    estructura es 'tower', 'pole' o 'unknown'.
    """
    for d in detecciones:
        for entry in CHAR_MODELS:
            if entry["id"] == d["modelo"] and d["class"] in entry.get("es_torre", set()):
                return "tower"
    for d in detecciones:
        for entry in CHAR_MODELS:
            if entry["id"] == d["modelo"] and d["class"] in entry.get("es_poste", set()):
                return "pole"
    return "unknown"


# ---------------------------------------------------------------------------
# ANOTACIÓN VISUAL
# ---------------------------------------------------------------------------

_COLORES_FIJOS = {
    "Small Transmission Tower": (0,  165, 255),
    "Transmission Tower":       (255, 80,  80),
    "tower":                    (255, 80,  80),
    "cable":                    (80, 200, 200),
}


def _color_para_clase(cls_name: str) -> tuple:
    """Color fijo si la clase es conocida; si no (p.ej. 'insulators' dinámico),
    color determinístico por hash para que sea estable entre corridas."""
    if cls_name in _COLORES_FIJOS:
        return _COLORES_FIJOS[cls_name]
    h = int(hashlib.md5(cls_name.encode("utf-8")).hexdigest()[:6], 16)
    return (h & 255, (h >> 8) & 255, (h >> 16) & 255)


def guardar_anotada(buffer_o_path, detecciones: list, filepath_original: Path) -> Path | None:
    if not detecciones:
        return None
    try:
        img = _leer_imagen(buffer_o_path)
        if img is None:
            return None
        for d in detecciones:
            b  = d.get("bbox", {})
            cx, cy = int(b.get("x",0)), int(b.get("y",0))
            w,  h  = int(b.get("w",0)), int(b.get("h",0))
            x1, y1 = cx - w//2, cy - h//2
            x2, y2 = cx + w//2, cy + h//2
            color  = _color_para_clase(d["class"])
            cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
            label = f"[{d['modelo']}] {d['class']} {d['confidence']:.0%}"
            if d["count"] > 1:
                label += f" x{d['count']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (x1, y1-th-8), (x1+tw+4, y1), color, -1)
            cv2.putText(img, label, (x1+2, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)
        out = filepath_original.parent / (filepath_original.stem + "_anotada.jpg")
        cv2.imwrite(str(out), img)
        return out
    except Exception as e:
        log("warn", f"Anotación fallida: {e}")
        return None


# ---------------------------------------------------------------------------
# CONSTRUCCIÓN DE REGISTRO Y FUNCIÓN PRINCIPAL
# ---------------------------------------------------------------------------

def _build_osm_tags(detecciones: list) -> dict:
    """Combina tags OSM de todas las detecciones. Clase sin entrada explícita
    en CHAR_OSM_TAGS_BY_CLASS usa el tag por defecto de su modelo (si existe)."""
    tags = {}
    for d in detecciones:
        tag = CHAR_OSM_TAGS_BY_CLASS.get(d["class"])
        if tag is None:
            tag = CHAR_OSM_TAG_DEFAULT_BY_MODEL.get(d["modelo"], {})
        tags.update(tag)
    return tags


def _resumen_modelos() -> str:
    """String compacto id=tipo por cada modelo, para trazabilidad en el registro."""
    partes = []
    for entry in CHAR_MODELS:
        info = _cargar_modelo(entry)
        partes.append(f"{entry['id']}={info['tipo']}")
    return "; ".join(partes)


def construir_registro(lat: float, lon: float, imagen_info: dict,
                        detecciones: list, tipo_estructura: str,
                        info_satelital: dict | None = None,
                        guardar_anotacion: bool = True) -> dict:
    if guardar_anotacion and detecciones:
        guardar_anotada(
            imagen_info.get("buffer") or imagen_info["path"],
            detecciones, imagen_info["path"],
        )
    try:
        rel = str(imagen_info["path"].relative_to(Path.cwd()))
    except ValueError:
        rel = str(imagen_info["path"])

    osm_tags = _build_osm_tags(detecciones)

    # Incorporar tipo de estructura confirmado por los modelos
    if tipo_estructura == "tower":
        osm_tags["power"] = "tower"
    elif tipo_estructura == "pole":
        osm_tags["power"] = "pole"

    # Contar componentes relevantes, agrupado por (modelo, clase)
    conteos = {f"{d['modelo']}:{d['class']}": d["count"] for d in detecciones}

    return {
        "lat":                 lat,
        "lon":                 lon,
        "source":              imagen_info.get("source", ""),
        "capture_date":        imagen_info.get("capture_date", ""),
        "image_path":          rel,
        "tipo_estructura":     tipo_estructura,
        "detections":          detecciones,
        "conteos":             conteos,
        "osm_tags":            osm_tags,
        "char_model_version":  _resumen_modelos(),
        "sat_fuente":          (info_satelital or {}).get("fuente", ""),
        "sat_osm_status":      (info_satelital or {}).get("osm_status", ""),
        "passed_cv_filter":    True,
        "timestamp_processed": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def caracterizar_imagenes(lat: float, lon: float,
                           imagenes: list,
                           info_satelital: dict | None = None,
                           guardar_anotacion: bool = True) -> list:
    if not imagenes:
        log("info", "Sin imágenes para caracterizar")
        return []

    if not modelo_disponible():
        log("warn", "Ningún modelo de caracterización disponible — registros sin detecciones")
        return [construir_registro(lat, lon, img, [], "unknown",
                                   info_satelital, False) for img in imagenes]

    registros = []
    for img_info in imagenes:
        src         = img_info.get("buffer") or img_info["path"]
        detecciones = inferir_imagen(src)
        tipo_estr   = clasificar_tipo_estructura(detecciones)
        nombre      = img_info["path"].name

        if detecciones:
            resumen = ", ".join(
                f"[{d['modelo']}]{d['class']}x{d['count']}({d['confidence']:.0%})"
                for d in detecciones
            )
            log("model", f"{nombre} [{tipo_estr}] → {resumen}")
        else:
            log("info", f"{nombre} → sin detecciones")

        registros.append(
            construir_registro(lat, lon, img_info, detecciones,
                               tipo_estr, info_satelital, guardar_anotacion)
        )

    con_det = sum(1 for r in registros if r["detections"])
    log("ok", f"Caracterización ({lat},{lon}): {con_det}/{len(registros)} con detecciones")
    return registros
