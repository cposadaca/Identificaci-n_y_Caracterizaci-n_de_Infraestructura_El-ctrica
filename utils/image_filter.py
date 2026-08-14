"""
utils/image_filter.py — Filtro de relevancia de imágenes (OpenCV)
Se aplica ANTES del modelo Roboflow para descartar imágenes vacías
sin gastar llamadas a la API de inferencia.
"""

import numpy as np
import cv2

from config import OPENCV_STD_MIN, OPENCV_EDGE_RATIO_MIN


def analizar_relevancia(buffer_imagen: bytes) -> tuple[bool, str | None]:
    """
    Analiza si una imagen tiene suficiente contenido estructural
    para valer la pena pasarla al modelo.

    Retorna:
      (True,  None)        → pasa el filtro, enviar al modelo
      (False, razon:str)   → descartar, no gastar llamada al modelo
    """
    nparr = np.frombuffer(buffer_imagen, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return False, "Error de decodificación"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Filtro 1 — varianza baja → cielo uniforme o pared lisa
    if gray.std() < OPENCV_STD_MIN:
        return False, f"Cielo/Vacío (std={gray.std():.1f} < {OPENCV_STD_MIN})"

    # Filtro 2 — densidad de bordes (estructuras tipo torre: 1.2% – 15%)
    edges = cv2.Canny(gray, 50, 150)
    ratio = (np.sum(edges > 0) / gray.size) * 100

    if ratio < OPENCV_EDGE_RATIO_MIN:
        return False, f"Poca estructura (edges={ratio:.2f}% < {OPENCV_EDGE_RATIO_MIN}%)"

    return True, None


def decode_image(buffer_imagen: bytes):
    """Decodifica bytes a array numpy BGR. Retorna None si falla."""
    nparr = np.frombuffer(buffer_imagen, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
