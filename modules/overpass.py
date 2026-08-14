"""
modules/overpass.py — Descubrimiento de puntos semilla vía Overpass API

Flujo:
  1. Recibe un bbox (lat_min, lon_min, lat_max, lon_max).
  2. Descarga todos los nodos power=tower / power=pole ya reportados en OSM
     dentro de ese bbox.
  3. Reduce la nube de puntos a 1 por celda de grilla (para no exceder cuotas
     de imágenes al escanear áreas grandes).
  4. Retorna coordenadas semilla: el pipeline satelital escanea alrededor de
     cada una y compara contra OSM (ver _comparar_con_osm en satellite.py)
     para detectar estructuras NO reportadas ("nueva").

No requiere autenticación. Usa servidores públicos con fallback y backoff.

Nota sobre HTTP 406: los servidores Overpass rechazan requests sin un
User-Agent identificable (algunos, detrás de Varnish/nginx, devuelven 406
"Not Acceptable" en vez de 403). Por eso se envía siempre un User-Agent.
"""

import time
import math
import random
import requests

from config import OVERPASS_SERVERS, OVERPASS_TIMEOUT
from utils.logger import log

_HEADERS = {
    "User-Agent": "pipeline-torres-electricas/1.0 (uso personal, script Python)",
    "Accept":     "*/*",
}


def _construir_query(bbox: tuple, timeout: int) -> str:
    lat_min, lon_min, lat_max, lon_max = bbox
    return f"""
[out:json][timeout:{timeout}];
(
  node["power"="tower"]({lat_min},{lon_min},{lat_max},{lon_max});
  node["power"="pole"]({lat_min},{lon_min},{lat_max},{lon_max});
);
out body;
""".strip()


def consultar_overpass(bbox: tuple, max_reintentos_por_servidor: int = 2) -> list:
    """
    Descarga nodos power=tower/pole en el bbox.
    Prueba servidores en orden; en 429 espera y reintenta el mismo servidor
    antes de pasar al siguiente (Retry-After si el servidor lo manda).
    Retorna [{"lat","lon","tipo","osm_id"}, ...]
    """
    query = _construir_query(bbox, OVERPASS_TIMEOUT)

    for url in OVERPASS_SERVERS:
        intento = 0
        while intento <= max_reintentos_por_servidor:
            intento += 1
            try:
                log("info", f"Overpass: consultando {url} (intento {intento})")
                r = requests.post(
                    url, data={"data": query},
                    headers=_HEADERS, timeout=OVERPASS_TIMEOUT + 15,
                )

                if r.status_code == 429:
                    espera = int(r.headers.get("Retry-After", 5)) or 5
                    log("warn", f"Overpass {url}: rate limit (429) — "
                                f"esperando {espera}s antes de reintentar")
                    time.sleep(espera)
                    continue

                if r.status_code == 406:
                    log("warn", f"Overpass {url}: HTTP 406 — body: {r.text[:300]!r}")
                    break

                if r.status_code != 200:
                    log("warn", f"Overpass {url}: HTTP {r.status_code} — "
                                f"{r.text[:150] if r.text else ''}")
                    break

                data = r.json()
                nodos = []
                for el in data.get("elements", []):
                    if el.get("type") != "node":
                        continue
                    tags = el.get("tags", {})
                    nodos.append({
                        "lat":    el["lat"],
                        "lon":    el["lon"],
                        "tipo":   tags.get("power", "unknown"),
                        "osm_id": el.get("id"),
                    })
                log("ok", f"Overpass: {len(nodos)} nodo(s) power=tower/pole en el bbox")
                return nodos

            except requests.exceptions.Timeout:
                log("warn", f"Overpass {url}: timeout (intento {intento})")
            except Exception as e:
                log("warn", f"Overpass {url}: error {e}")
                break
        time.sleep(1)

    log("error", "Overpass: todos los servidores fallaron")
    return []


def _snap_a_grilla(lat: float, lon: float, grid_m: float) -> tuple:
    """Redondea una coordenada a la celda de grilla más cercana (tamaño en metros)."""
    lat_cell = round(lat * 111_320 / grid_m) * grid_m / 111_320
    mpp_lon  = 111_320 * math.cos(math.radians(lat))
    lon_cell = round(lon * mpp_lon / grid_m) * grid_m / mpp_lon
    return round(lat_cell, 6), round(lon_cell, 6)


def generar_puntos_semilla(bbox: tuple, grid_m: float, max_puntos: int = None) -> list:
    """
    Descarga nodos existentes en el bbox y los reduce a 1 punto por celda
    de grilla. Si el resultado excede max_puntos (por cuota), recorta
    aleatoriamente para dar cobertura dispersa en vez de concentrada.

    Retorna lista de tuplas (lat, lon).
    """
    nodos = consultar_overpass(bbox)
    if not nodos:
        log("warn", "Overpass sin resultados — sin puntos semilla para este bbox")
        return []

    celdas = {}
    for n in nodos:
        celda = _snap_a_grilla(n["lat"], n["lon"], grid_m)
        celdas.setdefault(celda, (n["lat"], n["lon"]))

    puntos = list(celdas.values())
    log("info", f"Overpass: {len(nodos)} nodos OSM → {len(puntos)} puntos semilla "
                f"(grilla de {grid_m}m)")

    if max_puntos is not None and len(puntos) > max_puntos:
        log("warn", f"Puntos semilla ({len(puntos)}) exceden la cuota disponible "
                    f"({max_puntos}) — recortando de forma dispersa")
        random.shuffle(puntos)
        puntos = puntos[:max_puntos]

    return puntos
