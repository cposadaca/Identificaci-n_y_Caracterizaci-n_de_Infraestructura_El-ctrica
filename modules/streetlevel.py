"""
modules/streetlevel.py — Adquisición street-level

Fuentes:
  - Mapillary (prioridad — si hay token válido, alta resolución hasta 4032px)
  - Google Street View (complementa siempre, 4 headings × 640px)

CUOTA: cada imagen descargada consume 1 unidad de la cuota mensual
correspondiente ('street_view' o 'mapillary'). Si se agota, se omite
la descarga y se continúa con la siguiente fuente disponible.

Retorna lista de dicts:
  [{"source": str, "path": Path, "capture_date": str, "buffer": bytes}, ...]
"""

import os
import math
import time
import requests
from pathlib import Path

from config import (
    GOOGLE_API_KEY, MAPILLARY_TOKEN,
    MAPILLARY_RADIO_M, MAPILLARY_MAX_IMGS,
    MAPILLARY_TOLERANCIA_ANGULO, MAPILLARY_RESOLUCION,
    SV_HEADINGS, SV_PITCH, SV_FOV,
    IMAGES_DIR,
    STREET_VIEW_MONTHLY_CAP, MAPILLARY_MONTHLY_CAP, QUOTA_FILE,
)
from utils.logger import log
from utils.quota import Quota
from utils.geo import bbox_from_point, bbox_str, angulo_hacia, diferencia_angular, distancia_m
from utils.image_filter import analizar_relevancia

GRAPH_URL = "https://graph.mapillary.com"
RADIOS_EXPANSION = [80, 150, 250, 400]

# Timeout (connect, read) — connect corto para fallar rápido si no hay ruta;
# read más largo por si el servidor tarda (redes con proxy/latencia alta).
MLY_TIMEOUT = (5, 25)


def _mly_session() -> requests.Session:
    """Sesión con reintentos automáticos ante fallos transitorios
    (timeout, 502/503/504) — útil en redes universitarias/corporativas
    con proxy o latencia alta hacia graph.mapillary.com."""
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    sesion = requests.Session()
    retry = Retry(
        total=3, backoff_factor=1.5,
        status_forcelist=[502, 503, 504],
        allowed_methods=["GET"],
    )
    sesion.mount("https://", HTTPAdapter(max_retries=retry))
    return sesion


_MLY_SESSION = _mly_session()

POWER_FEATURES = [
    "object--support--utility-pole",
    "object--support--utility-pole--power",
]

_quota_sv  = Quota("street_view", STREET_VIEW_MONTHLY_CAP, QUOTA_FILE)
_quota_mly = Quota("mapillary",   MAPILLARY_MONTHLY_CAP,   QUOTA_FILE)


# ===========================================================================
# MAPILLARY
# ===========================================================================

def testear_token_mapillary() -> bool:
    """
    Valida MAPILLARY_TOKEN contra la API. Diagnóstico ampliado: detecta
    espacios/saltos de línea sobrantes (error común al copiar el token) y
    distingue explícitamente el caso "Client Token" vs "User Access Token"
    (causa más común de 401 con un token que "se ve" correcto).
    """
    token = (MAPILLARY_TOKEN or "").strip()

    if MAPILLARY_TOKEN and token != MAPILLARY_TOKEN:
        log("warn", "MAPILLARY_TOKEN tiene espacios/saltos de línea sobrantes "
                    "en config.py — se usó la versión sin espacios para esta prueba")

    if not token or token == "MLY|TU_TOKEN_AQUI":
        log("warn", "MAPILLARY_TOKEN no configurado en config.py — Mapillary desactivado")
        return False
    if not token.startswith("MLY|"):
        log("error", "MAPILLARY_TOKEN con formato incorrecto (debe empezar con MLY|)")
        return False

    masked = f"{token[:8]}...{token[-4:]}" if len(token) > 12 else "***"
    log("info", f"Mapillary: probando token {masked} (longitud={len(token)})")

    headers = {"Authorization": f"OAuth {token}"}

    # /me solo funciona con "User Access Token" (login OAuth de un usuario).
    # Un "Client Token" (formato MLY|app_id|secret, como el tuyo) es válido
    # para leer imágenes/tiles pero /me le devuelve error 2500 a propósito —
    # no significa que el token esté roto, solo que no representa un usuario.
    try:
        r = _MLY_SESSION.get(f"{GRAPH_URL}/me", params={"fields": "id,username"},
                             headers=headers, timeout=MLY_TIMEOUT)

        if r.status_code == 200:
            data = r.json()
            log("ok", f"Mapillary autenticado como: {data.get('username', data.get('id', '?'))}")
            return True

        cuerpo = r.text[:300]
        es_client_token = r.status_code == 400 and '"code":2500' in cuerpo

        if not es_client_token:
            if r.status_code == 401:
                log("error", "Mapillary: HTTP 401 — token inválido, expirado o revocado")
                log("warn",  "  → Ve a https://www.mapillary.com/dashboard/developers y regenerá el token")
                log("warn",  f"  → Respuesta cruda: {cuerpo}")
                return False
            elif r.status_code == 403:
                log("error", f"Mapillary: HTTP 403 — token sin scope 'read' — {cuerpo}")
                return False
            else:
                log("error", f"Mapillary respondió HTTP {r.status_code}: {cuerpo}")
                return False

        # Es un Client Token válido (formato MLY|app_id|secret) — confirmamos
        # con una consulta real de solo-lectura, que es el uso real del pipeline.
        # Bbox MÍNIMO (~150m) para no disparar el HTTP 500 "reduce the amount
        # of data" que devuelve /images con áreas grandes, incluso con limit=1.
        log("info", "Mapillary: token de tipo Client Token detectado — validando con /images")
        r2 = _MLY_SESSION.get(
            f"{GRAPH_URL}/images",
            params={"fields": "id", "limit": 1,
                    "bbox": "-77.0366,38.8950,-77.0350,38.8962"},  # ~150m, centro DC, con cobertura conocida
            headers=headers, timeout=MLY_TIMEOUT,
        )
        if r2.status_code == 200:
            log("ok", "Mapillary: Client Token válido — lectura de imágenes funciona")
            return True

        cuerpo2 = r2.text[:200]
        if r2.status_code == 500 and "reduce the amount of data" in cuerpo2:
            log("error", "Mapillary: /images sigue rechazando el bbox de prueba por tamaño "
                         "— esto es inusual con ~150m, puede ser un cambio de límites en la API")
            log("warn",  f"  → Respuesta cruda: {cuerpo2}")
            return False

        log("error", f"Mapillary: Client Token responde HTTP {r2.status_code} en /images "
                     f"— {cuerpo2}")
        return False

    except requests.exceptions.SSLError as e:
        log("error", "Mapillary: error SSL — típico de proxy institucional con "
                     "inspección de certificados (universidad/corporativo)")
        log("warn",  f"  → Detalle: {e}")
        log("warn",  "  → Probá con la VPN de la universidad desconectada, o configurá "
                     "el certificado del proxy en requests (variable REQUESTS_CA_BUNDLE)")
        return False
    except requests.exceptions.ProxyError as e:
        log("error", f"Mapillary: error de proxy — {e}")
        return False
    except requests.exceptions.ConnectionError:
        log("error", "Mapillary: sin conexión a internet o firewall bloqueando graph.mapillary.com")
        log("warn",  "  → Probá: curl -v --max-time 10 https://graph.mapillary.com/me?fields=id")
        log("warn",  "  → Si tu red es de la universidad, puede estar bloqueando el dominio")
        return False
    except requests.exceptions.Timeout:
        log("error", f"Mapillary: timeout tras reintentos (>{MLY_TIMEOUT[1]}s de espera)")
        log("warn",  "  → El dominio no responde desde tu red — probable bloqueo de firewall/proxy")
        log("warn",  "  → Probá desde otra red (datos móviles) para confirmar si es de red o del servidor")
        return False
    except Exception as e:
        log("error", f"Error conectando Mapillary: {e}")
        return False


def _verificar_cobertura_mapillary(lat: float, lon: float) -> dict:
    headers  = {"Authorization": f"OAuth {MAPILLARY_TOKEN}"}
    radios   = [MAPILLARY_RADIO_M] + [r for r in RADIOS_EXPANSION if r > MAPILLARY_RADIO_M]
    resultado = {"tiene_imagenes": False, "tiene_postes": False,
                 "total_imagenes": 0, "radio_efectivo": MAPILLARY_RADIO_M}

    for radio in radios:
        bbox = bbox_from_point(lat, lon, radio)
        try:
            r = _MLY_SESSION.get(
                f"{GRAPH_URL}/images",
                params={"bbox": bbox_str(bbox), "fields": "id", "limit": 20},
                headers=headers, timeout=MLY_TIMEOUT,
            )
            if r.status_code == 401:
                log("error", "Mapillary: token inválido (HTTP 401)")
                return resultado
            if r.status_code != 200:
                log("warn", f"Mapillary HTTP {r.status_code} radio {radio}m")
                continue
            data = r.json().get("data", [])
            if data:
                resultado.update({"tiene_imagenes": True, "total_imagenes": len(data),
                                   "radio_efectivo": radio})
                if radio > MAPILLARY_RADIO_M:
                    log("info", f"Mapillary: cobertura en radio expandido {MAPILLARY_RADIO_M}→{radio}m")
                break
            else:
                log("info", f"Mapillary: sin imágenes en {radio}m, expandiendo...")
        except Exception as e:
            log("warn", f"Mapillary error radio {radio}m: {e}")

    if not resultado["tiene_imagenes"]:
        return resultado

    # Verificar postes detectados
    bbox = bbox_from_point(lat, lon, resultado["radio_efectivo"])
    try:
        r = _MLY_SESSION.get(
            f"{GRAPH_URL}/map_features",
            params={"bbox": bbox_str(bbox), "fields": "id,object_value",
                    "object_values": ",".join(POWER_FEATURES), "limit": 10},
            headers=headers, timeout=MLY_TIMEOUT,
        )
        if r.status_code == 200:
            data = r.json().get("data", [])
            resultado["tiene_postes"] = len(data) > 0
            if data:
                tipos = list({f.get("object_value", "") for f in data})
                log("ok", f"Mapillary detectó postes: {tipos}")
    except Exception as e:
        log("warn", f"Mapillary error verificando postes: {e}")

    return resultado


def _buscar_imagenes_mapillary(lat: float, lon: float, radio_m: float) -> list:
    bbox    = bbox_from_point(lat, lon, radio_m)
    headers = {"Authorization": f"OAuth {MAPILLARY_TOKEN}"}
    campos  = "id,computed_compass_angle,computed_geometry,captured_at,is_pano"

    try:
        r = _MLY_SESSION.get(
            f"{GRAPH_URL}/images",
            params={"bbox": bbox_str(bbox), "fields": campos, "limit": 100},
            headers=headers, timeout=MLY_TIMEOUT,
        )
        if r.status_code != 200:
            log("error", f"Mapillary /images error {r.status_code}")
            return []

        features = r.json().get("data", [])
        if not features:
            return []

        anotadas = []
        sin_geom  = 0
        for img in features:
            geom = img.get("computed_geometry", {})
            if not geom:
                sin_geom += 1
                continue
            coords = geom.get("coordinates", [None, None])
            lon_cam, lat_cam = coords[0], coords[1]
            if lat_cam is None:
                sin_geom += 1
                continue
            ang_ideal  = angulo_hacia(lat_cam, lon_cam, lat, lon)
            ang_camara = img.get("computed_compass_angle") or 0
            err_ang    = diferencia_angular(ang_camara, ang_ideal)
            dist       = distancia_m(lat_cam, lon_cam, lat, lon)
            anotadas.append({
                "id": img["id"], "captured_at": img.get("captured_at", 0),
                "is_pano": img.get("is_pano", False),
                "angulo_camara": ang_camara, "angulo_ideal": ang_ideal,
                "error_angular": err_ang, "distancia_m": round(dist, 1),
                "lat_camara": lat_cam, "lon_camara": lon_cam,
            })

        if not anotadas:
            log("warn", f"Mapillary: {len(features)} imágenes sin geometría válida")
            return []

        # Expansión progresiva de tolerancia angular
        tolerancias = [MAPILLARY_TOLERANCIA_ANGULO] + [t for t in [90, 120] if t > MAPILLARY_TOLERANCIA_ANGULO]
        candidatas  = []
        tol_usada   = MAPILLARY_TOLERANCIA_ANGULO
        for tol in tolerancias:
            candidatas = [a for a in anotadas if a["error_angular"] <= tol]
            tol_usada  = tol
            if len(candidatas) >= 2:
                break
            if tol < tolerancias[-1]:
                idx = tolerancias.index(tol)
                log("info", f"Mapillary: {len(candidatas)} img con {tol}° → ampliando a {tolerancias[idx+1]}°")

        candidatas.sort(key=lambda x: x["error_angular"])
        log("info", f"Mapillary: {len(features)} en bbox ({sin_geom} sin geom) "
                    f"→ {len(candidatas)} candidatas (tol: {tol_usada}°)")
        return candidatas[:MAPILLARY_MAX_IMGS * 3]

    except Exception as e:
        log("error", f"Mapillary buscar imágenes excepción: {e}")
        return []


def _obtener_url_mapillary(img_id: str) -> tuple[str | None, str]:
    campo   = "thumb_original_url" if MAPILLARY_RESOLUCION == "original" else "thumb_2048_url"
    headers = {"Authorization": f"OAuth {MAPILLARY_TOKEN}"}
    try:
        r = _MLY_SESSION.get(f"{GRAPH_URL}/{img_id}", params={"fields": campo},
                             headers=headers, timeout=MLY_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            url  = data.get(campo)
            if url:
                return url, campo
            # fallback a 2048
            url = data.get("thumb_2048_url")
            if url:
                return url, "thumb_2048_url"
        else:
            log("warn", f"Mapillary URL {img_id}: HTTP {r.status_code}")
    except Exception as e:
        log("warn", f"Mapillary URL {img_id} excepción: {e}")
    return None, ""


def descargar_mapillary(lat: float, lon: float, point_dir: Path) -> list:
    """
    Descarga imágenes Mapillary para el punto (fuente prioritaria).
    Retorna lista de registros de imagen.
    """
    cobertura = _verificar_cobertura_mapillary(lat, lon)
    if not cobertura["tiene_imagenes"]:
        log("info", "Sin cobertura Mapillary — continuando con Street View")
        return []

    if cobertura["tiene_postes"]:
        log("ok", "Mapillary confirmó postes eléctricos en la zona")
    else:
        log("info", "Mapillary tiene imágenes en la zona (sin detección de postes)")

    candidatas = _buscar_imagenes_mapillary(lat, lon, cobertura["radio_efectivo"])
    if not candidatas:
        return []

    resultados = []
    guardadas  = 0

    for img_data in candidatas:
        if guardadas >= MAPILLARY_MAX_IMGS:
            break

        if not _quota_mly.disponible(1):
            log("warn", f"Cuota Mapillary agotada ({_quota_mly.estado()}) — se detiene esta fuente")
            break

        img_id  = img_data["id"]
        dist    = img_data["distancia_m"]
        err_a   = img_data["error_angular"]
        es_pano = img_data.get("is_pano", False)

        res_tag  = "orig" if MAPILLARY_RESOLUCION == "original" else "2048"
        pano_tag = "_pano" if es_pano else ""
        filename = f"mly_{res_tag}{pano_tag}_{img_id}_{lat}_{lon}.jpg"
        filepath = point_dir / filename

        if filepath.exists():
            log("skip", f"Ya existe: {filename}")
            # BUGFIX: antes este bloque hacía `continue` sin agregar el
            # registro a `resultados`, así que una imagen ya descargada en
            # una corrida anterior quedaba "contada" en el resumen de log
            # pero NUNCA se caracterizaba en la corrida actual. Como el
            # pipeline reutiliza las mismas coordenadas entre corridas,
            # esto iba acumulando cada vez más imágenes fantasma fuera del
            # análisis. Ahora se agrega igual (buffer=None → se lee desde
            # `path` en characterization.py, mismo patrón que usa
            # main.py:_cargar_existentes para imágenes ya en disco).
            resultados.append({
                "source":       "mapillary",
                "path":         filepath,
                "capture_date": "",
                "buffer":       None,
            })
            guardadas += 1
            continue

        url, campo_usado = _obtener_url_mapillary(img_id)
        if not url:
            continue

        if campo_usado == "thumb_2048_url" and MAPILLARY_RESOLUCION == "original":
            filename = f"mly_2048{pano_tag}_{img_id}_{lat}_{lon}.jpg"
            filepath = point_dir / filename

        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                log("error", f"Mapillary descarga HTTP {r.status_code} para {img_id}")
                continue

            pasa, razon = analizar_relevancia(r.content)
            if not pasa:
                log("discard", f"Mapillary {img_id}: {razon}")
                continue

            filepath.write_bytes(r.content)
            _quota_mly.consumir(1)
            size_kb  = len(r.content) // 1024
            tipo_str = "panorámica" if es_pano else "plana"
            log("street", f"{filename} ({size_kb} KB | {dist}m | {err_a:.1f}° | {tipo_str}) "
                          f"[{_quota_mly.estado()}]")

            # Fecha de captura (epoch ms → YYYY-MM-DD)
            cap_at  = img_data.get("captured_at", 0)
            cap_str = ""
            if cap_at:
                from datetime import datetime
                cap_str = datetime.fromtimestamp(cap_at / 1000).strftime("%Y-%m-%d")

            resultados.append({
                "source":       "mapillary",
                "path":         filepath,
                "capture_date": cap_str,
                "buffer":       r.content,
            })
            guardadas += 1

        except Exception as e:
            log("error", f"Mapillary descarga {img_id} excepción: {e}")

        time.sleep(0.2)

    log("info", f"Mapillary: {guardadas} imágenes guardadas")
    return resultados


# ===========================================================================
# STREET VIEW
# ===========================================================================

def _obtener_metadata_sv(lat: float, lon: float) -> dict:
    params = {
        "location": f"{lat},{lon}",
        "radius":   50,
        "key":      GOOGLE_API_KEY,
        "source":   "outdoor",
    }
    try:
        r = requests.get(
            "https://maps.googleapis.com/maps/api/streetview/metadata",
            params=params, timeout=10
        )
        data = r.json()
        if data.get("status") == "OK":
            return {
                "found":    True,
                "pano_id":  data.get("pano_id", ""),
                "date":     data.get("date", ""),
                "location": data.get("location", {}),
            }
        log("warn", f"Street View sin cobertura ({data.get('status')})")
        return {"found": False}
    except Exception as e:
        log("error", f"Street View metadata excepción: {e}")
        return {"found": False}


def descargar_street_view(lat: float, lon: float, point_dir: Path) -> list:
    """
    Descarga imágenes Street View (4 headings, pitch hacia arriba).
    Retorna lista de registros de imagen.
    """
    sv_meta = _obtener_metadata_sv(lat, lon)
    if not sv_meta["found"]:
        log("info", "Sin cobertura Street View en este punto")
        return []

    pano_id   = sv_meta.get("pano_id", "")
    fecha_tag = sv_meta.get("date", "").replace("-", "")
    loc_param = {"pano": pano_id} if pano_id else {"location": f"{lat},{lon}"}

    resultados = []
    for h in SV_HEADINGS:
        if not _quota_sv.disponible(1):
            log("warn", f"Cuota Street View agotada ({_quota_sv.estado()}) — se detiene esta fuente")
            break

        params = {
            "size":              "640x640",
            "heading":           h,
            "pitch":             SV_PITCH,
            "fov":               SV_FOV,
            "key":               GOOGLE_API_KEY,
            "source":            "outdoor",
            "return_error_code": "true",
            **loc_param,
        }
        try:
            r = requests.get(
                "https://maps.googleapis.com/maps/api/streetview",
                params=params, timeout=15
            )
            if r.status_code == 404:
                log("warn", f"Street View sin cobertura h={h}")
                continue
            if r.status_code != 200:
                log("error", f"Street View HTTP {r.status_code} h={h}")
                continue

            pasa, razon = analizar_relevancia(r.content)
            if not pasa:
                log("discard", f"Street View h={h}: {razon}")
                continue

            tag      = f"_{fecha_tag}" if fecha_tag else ""
            filename = f"sv{tag}_h{h}_{lat}_{lon}.jpg"
            filepath = point_dir / filename
            filepath.write_bytes(r.content)
            _quota_sv.consumir(1)

            log("street", f"{filename} ({len(r.content)//1024} KB) [{_quota_sv.estado()}]")
            resultados.append({
                "source":       "street_view",
                "path":         filepath,
                "capture_date": sv_meta.get("date", ""),
                "buffer":       r.content,
            })
            time.sleep(0.15)

        except Exception as e:
            log("error", f"Street View h={h} excepción: {e}")

    log("info", f"Street View: {len(resultados)} imágenes guardadas")
    return resultados


# ===========================================================================
# FUNCIÓN PRINCIPAL
# ===========================================================================

def procesar_punto_streetlevel(lat: float, lon: float,
                                mapillary_activo: bool = True,
                                street_view_activo: bool = True) -> list:
    """
    Descarga imágenes street-level del punto.
    Mapillary tiene prioridad (mayor resolución); Street View complementa.
    Cada fuente respeta su propia cuota mensual independiente.

    Retorna lista de registros:
      [{"source", "path", "capture_date", "buffer"}, ...]
    """
    point_dir = IMAGES_DIR / f"{lat}_{lon}"
    point_dir.mkdir(parents=True, exist_ok=True)

    imagenes = []

    if mapillary_activo:
        imagenes += descargar_mapillary(lat, lon, point_dir)
    else:
        log("skip", "Mapillary desactivado")

    if street_view_activo:
        imagenes += descargar_street_view(lat, lon, point_dir)
    else:
        log("skip", "Street View desactivado — sin consumo de tokens Google")

    return imagenes
