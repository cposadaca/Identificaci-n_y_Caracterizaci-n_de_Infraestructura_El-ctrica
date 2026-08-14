"""
utils/geo.py — Utilidades geográficas compartidas entre módulos
"""

import math


def bbox_from_point(lat: float, lon: float, radio_m: float) -> dict:
    """Calcula bounding box cuadrada centrada en (lat, lon) con radio en metros."""
    delta_lat = radio_m / 111_320
    delta_lon = radio_m / (111_320 * math.cos(math.radians(lat)))
    return {
        "west":  lon - delta_lon,
        "south": lat - delta_lat,
        "east":  lon + delta_lon,
        "north": lat + delta_lat,
    }


def bbox_str(bbox: dict) -> str:
    return f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}"


def angulo_hacia(lat_cam: float, lon_cam: float,
                 lat_obj: float, lon_obj: float) -> float:
    """Bearing desde la cámara hacia el objeto (0–360°, norte = 0)."""
    d_lon = math.radians(lon_obj - lon_cam)
    lat1  = math.radians(lat_cam)
    lat2  = math.radians(lat_obj)
    x = math.sin(d_lon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def diferencia_angular(a1: float, a2: float) -> float:
    """Diferencia angular mínima entre dos ángulos (0–180°)."""
    diff = abs(a1 - a2) % 360
    return diff if diff <= 180 else 360 - diff


def distancia_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia aproximada en metros entre dos puntos (plana, válida para <5 km)."""
    dlat = (lat2 - lat1) * 111_320
    dlon = (lon2 - lon1) * 111_320 * math.cos(math.radians(lat1))
    return math.sqrt(dlat**2 + dlon**2)
