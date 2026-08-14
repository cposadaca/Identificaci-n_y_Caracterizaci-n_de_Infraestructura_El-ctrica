"""
utils/geocode.py — Geocodifica un nombre de ciudad/región a un bounding box
usando Nominatim (OpenStreetMap). Gratis; requiere User-Agent identificable
(política de uso de Nominatim: https://operations.osmfoundation.org/policies/nominatim/).
"""

import requests
from utils.logger import log

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "pipeline-torres-electricas/1.0 (uso personal)"}


def geocodificar_ciudad(nombre: str):
    """
    Retorna bbox (lat_min, lon_min, lat_max, lon_max) o None si no se encuentra.
    """
    try:
        r = requests.get(
            NOMINATIM_URL,
            params={"q": nombre, "format": "json", "limit": 1},
            headers=HEADERS, timeout=15,
        )
        if r.status_code != 200:
            log("error", f"Nominatim HTTP {r.status_code}")
            return None

        resultados = r.json()
        if not resultados:
            log("warn", f"Nominatim: sin resultados para '{nombre}'")
            return None

        item = resultados[0]
        bbox_raw = item.get("boundingbox")  # [south, north, west, east] (strings)
        if not bbox_raw:
            return None

        lat_min, lat_max = float(bbox_raw[0]), float(bbox_raw[1])
        lon_min, lon_max = float(bbox_raw[2]), float(bbox_raw[3])

        log("ok", f"Nominatim: '{nombre}' → {item.get('display_name', nombre)}")
        return (lat_min, lon_min, lat_max, lon_max)

    except requests.exceptions.Timeout:
        log("error", "Nominatim: timeout")
        return None
    except Exception as e:
        log("error", f"Nominatim excepción: {e}")
        return None
