"""
modules/exporter.py — Exportación final: prepara los registros caracterizados
para subirlos a plataformas que reciben información de infraestructura eléctrica.

Plataformas evaluadas y por qué se eligieron estos formatos:

  • OpenStreetMap (JOSM, vía .osm XML)
    Es la única plataforma pública, editable y con API abierta para power=tower/
    pole/insulator. OSM prohíbe subir datos generados automáticamente
    directo a la API sin revisión humana (ver Power_networks/Guidelines e
    Import/Guidelines en el wiki de OSM) — por eso el formato de salida es
    un .osm XML con IDs negativos, pensado para abrir en JOSM, revisar
    visualmente contra imagen satelital/Mapillary, y recién ahí subir con el
    botón "Upload" de JOSM. Nunca se hace push directo a la API desde acá.

  • Notas OSM (texto plano, hashtag #mapyourgrid)
    Para puntos de baja confianza o cuando no tenés cuenta/experiencia en
    JOSM: MapYourGrid (proyecto oficial de mapeo de redes eléctricas en OSM)
    recomienda dejar una nota con ese hashtag — la revisa un mapeador
    experimentado antes de tocar la base de datos. Ruta de menor fricción.

  • GeoJSON
    Formato universal: QGIS, Felt, kepler.gl, Google My Maps, ArcGIS Online,
    Mapbox Studio, y el propio iD de OSM (plugins de import) lo aceptan tal
    cual. Sirve además como respaldo/backup independiente de OSM.

  • CSV
    Fallback universal para Excel/Sheets o cualquier sistema interno de la
    universidad que reciba tablas planas.

Todas las funciones son independientes — si una falla, no rompe las demás.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from config import (
    CHAR_MODELS, CHAR_OSM_TAGS_BY_CLASS, CHAR_OSM_TAG_DEFAULT_BY_MODEL,
    CHAR_CONSENSO_CONF_ALTA, CHAR_CONSENSO_MIN_IMAGENES,
    CHAR_CONSENSO_OVERRIDES_POR_CLASE,
)
from utils.logger import log

# ---------------------------------------------------------------------------
# AGRUPACIÓN POR PUNTO FÍSICO
# Varias imágenes (Street View + Mapillary, distintos headings) puede haber
# para la MISMA estructura → se agrupan por coordenada redondeada (~11 cm)
# para no crear nodos OSM duplicados.
# ---------------------------------------------------------------------------

PRECISION_DECIMALES = 6   # ~0.11 m de resolución


def _clave_punto(lat: float, lon: float) -> tuple:
    return (round(lat, PRECISION_DECIMALES), round(lon, PRECISION_DECIMALES))


# ---------------------------------------------------------------------------
# EVIDENCIA MULTI-IMAGEN
# Un punto físico puede tener varias imágenes (Street View en varios headings
# + Mapillary). Antes de decidir qué "existe" en el punto, se junta TODA la
# evidencia cruda (por clase, de todas las imágenes) — recién después se
# aplica la política de consenso.
# ---------------------------------------------------------------------------

def _evidencia_por_punto(registros_punto: list) -> dict:
    """
    Combina las detecciones de todas las imágenes de un mismo punto físico.
    Retorna {(modelo, clase): {"confidence_max", "confidence_sum",
                                "n_imagenes_deteccion", "count_max"}}
    """
    evidencia = {}
    for r in registros_punto:
        for d in r.get("detections", []):
            key = (d["modelo"], d["class"])
            if key not in evidencia:
                evidencia[key] = {
                    "confidence_max":       d["confidence"],
                    "confidence_sum":       d["confidence"],
                    "n_imagenes_deteccion": 1,
                    "count_max":            d.get("count", 1),
                }
            else:
                e = evidencia[key]
                e["confidence_max"]       = max(e["confidence_max"], d["confidence"])
                e["confidence_sum"]      += d["confidence"]
                e["n_imagenes_deteccion"] += 1
                e["count_max"]            = max(e["count_max"], d.get("count", 1))
    return evidencia


def _umbral_para_clase(clase: str) -> tuple:
    """Devuelve (conf_alta, min_imagenes) — override por clase o default global."""
    ov = CHAR_CONSENSO_OVERRIDES_POR_CLASE.get(clase, {})
    return (ov.get("conf_alta", CHAR_CONSENSO_CONF_ALTA),
            ov.get("min_imagenes", CHAR_CONSENSO_MIN_IMAGENES))


def _clasificar_confirmacion(evidencia: dict, n_imagenes_totales: int) -> tuple:
    """
    Aplica la política de consenso a cada (modelo, clase) detectada en el
    punto. Que un objeto NO aparezca en alguna imagen no cuenta como
    evidencia en contra (puede quedar fuera del ángulo de esa toma) — por
    eso NUNCA se exige verlo en todas las imágenes, solo:

      confirmado = confianza_máxima >= umbral_alto
                   OR
                   nº_imágenes_donde_aparece >= mínimo_imágenes

    Retorna (confirmadas, descartadas): listas de dicts con el detalle
    completo de evidencia, para trazabilidad y revisión manual.
    """
    confirmadas, descartadas = [], []
    for (modelo, clase), e in evidencia.items():
        n_img    = e["n_imagenes_deteccion"]
        conf_max = e["confidence_max"]
        conf_alta, min_imagenes = _umbral_para_clase(clase)

        item = {
            "modelo":               modelo,
            "class":                clase,
            "confidence_max":       round(conf_max, 3),
            "confidence_promedio":  round(e["confidence_sum"] / n_img, 3),
            "n_imagenes_deteccion": n_img,
            "n_imagenes_totales":   n_imagenes_totales,
            "cobertura_pct":        round(100 * n_img / max(1, n_imagenes_totales), 1),
            "count_estimado":       e["count_max"],
        }
        item["confirmado"] = (conf_max >= conf_alta) or (n_img >= min_imagenes)
        (confirmadas if item["confirmado"] else descartadas).append(item)

    return confirmadas, descartadas


def _tipo_estructura_desde_confirmadas(confirmadas: list) -> tuple:
    """
    tower > pole > unknown — usando SOLO clases ya confirmadas por consenso
    (no cualquier detección cruda de una sola imagen). Retorna
    (tipo_estructura, confianza_max_de_esa_clase | None).
    """
    conf_por_clave = {(c["modelo"], c["class"]): c["confidence_max"] for c in confirmadas}

    for entry in CHAR_MODELS:
        vistas = [conf_por_clave[(entry["id"], cls)]
                  for cls in entry.get("es_torre", set())
                  if (entry["id"], cls) in conf_por_clave]
        if vistas:
            return "tower", round(max(vistas), 3)

    for entry in CHAR_MODELS:
        vistas = [conf_por_clave[(entry["id"], cls)]
                  for cls in entry.get("es_poste", set())
                  if (entry["id"], cls) in conf_por_clave]
        if vistas:
            return "pole", round(max(vistas), 3)

    return "unknown", None


def _tags_desde_confirmadas(confirmadas: list) -> dict:
    """
    Reconstruye osm_tags SOLO a partir de clases confirmadas por consenso.
    Si dos clases confirmadas compiten por la misma llave (p.ej. dos
    materiales de poste distintos vistos en imágenes distintas del mismo
    punto), gana la de mayor confianza — se aplican en orden ascendente
    para que la más confiable quede escribiendo último.
    """
    tags = {}
    for c in sorted(confirmadas, key=lambda c: c["confidence_max"]):
        base = CHAR_OSM_TAGS_BY_CLASS.get(c["class"])
        if base is None:
            base = CHAR_OSM_TAG_DEFAULT_BY_MODEL.get(c["modelo"], {})
        tags.update(base)
    return tags


def agrupar_por_punto(registros: list) -> list:
    """
    Combina TODOS los registros (uno por imagen) de la misma coordenada
    física en un solo punto exportable, contrastando la evidencia de todas
    las imágenes disponibles (Street View + Mapillary, distintos headings)
    antes de decidir qué detecciones se reportan como reales.

    Retorna lista de dicts:
      [{"lat","lon","tipo_estructura","confianza_estructura","osm_tags",
        "conteos","detecciones_confirmadas","detecciones_descartadas",
        "n_imagenes","sources","char_model_version","sat_osm_status",
        "con_detecciones"}, ...]
    """
    grupos = {}
    for r in registros:
        clave = _clave_punto(r["lat"], r["lon"])
        grupos.setdefault(clave, []).append(r)

    puntos = []
    for (lat, lon), regs in grupos.items():
        n_imagenes = len(regs)
        evidencia  = _evidencia_por_punto(regs)
        confirmadas, descartadas = _clasificar_confirmacion(evidencia, n_imagenes)

        tipo_estructura, confianza_estructura = _tipo_estructura_desde_confirmadas(confirmadas)
        osm_tags = _tags_desde_confirmadas(confirmadas)
        if tipo_estructura == "tower":
            osm_tags["power"] = "tower"
        elif tipo_estructura == "pole":
            osm_tags["power"] = "pole"

        conteos = {f"{c['modelo']}:{c['class']}": c["count_estimado"] for c in confirmadas}

        sources = {r["source"] for r in regs if r.get("source")}
        status_vistos = {r["sat_osm_status"] for r in regs if r.get("sat_osm_status")}
        sat_osm_status = "nueva" if "nueva" in status_vistos else next(iter(status_vistos), "")

        confianza_promedio = (round(sum(c["confidence_max"] for c in confirmadas) / len(confirmadas), 3)
                              if confirmadas else None)

        puntos.append({
            "lat": lat, "lon": lon,
            "tipo_estructura":          tipo_estructura,
            "confianza_estructura":     confianza_estructura,
            "confianza_promedio":       confianza_promedio,
            "osm_tags":                 osm_tags,
            "conteos":                  conteos,
            "detecciones_confirmadas":  confirmadas,
            "detecciones_descartadas":  descartadas,
            "n_imagenes":               n_imagenes,
            "sources":                  sources,
            "char_model_version":       regs[0].get("char_model_version", ""),
            "sat_osm_status":           sat_osm_status,
            "con_detecciones":          bool(confirmadas),
        })

    if puntos:
        n_descartes = sum(len(p["detecciones_descartadas"]) for p in puntos)
        if n_descartes:
            log("info", f"Consenso multi-imagen: {n_descartes} detección(es) de baja "
                        f"evidencia descartada(s) (ver 'detecciones_descartadas' en el JSON/GeoJSON)")

    return puntos


# ---------------------------------------------------------------------------
# .OSM XML — para abrir y revisar en JOSM antes de subir
# ---------------------------------------------------------------------------

def _escapar_xml(texto: str) -> str:
    return (str(texto).replace("&", "&amp;").replace('"', "&quot;")
                       .replace("<", "&lt;").replace(">", "&gt;"))


def exportar_osm_xml(puntos: list, path: Path) -> Path | None:
    """
    Genera un .osm XML con un <node> por punto, IDs negativos (convención
    estándar para datos aún no subidos — ver wiki OSM 'Import/Software').
    Abrir en JOSM: File → Open → revisar contra imagería → Upload.
    """
    if not puntos:
        log("warn", "Exportar OSM: sin puntos para exportar")
        return None

    fecha = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lineas = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<osm version="0.6" generator="pipeline-torres-electricas-unal">',
        f'  <note>Datos generados por pipeline de detección (satelital + street-level '
        f'+ modelos YOLO). REVISAR en JOSM contra imagen antes de subir a OSM. '
        f'Generado {fecha}.</note>',
    ]

    for i, p in enumerate(puntos, start=1):
        nid = -i
        tags = dict(p["osm_tags"])

        # Metadata de trazabilidad — no oficiales de OSM, pero útiles para
        # que el revisor sepa qué originó el punto (no se sube "as-is": el
        # mapeador puede borrarlas en JOSM antes de subir).
        tags.setdefault("fixme", "Verificar — punto generado automáticamente, "
                                  "confirmar tipo y posición antes de confirmar edición")
        tags["source"] = "street-level imagery (Mapillary/Street View) + detección YOLO"
        if p.get("confianza_estructura") is not None:
            tags["fixme"] += (f" | tipo_estructura confirmado con confianza "
                               f"{p['confianza_estructura']:.0%} "
                               f"({p['n_imagenes']} imagen(es) contrastada(s))")
        if p.get("detecciones_descartadas"):
            n_desc = len(p["detecciones_descartadas"])
            tags["fixme"] += (f" | {n_desc} elemento(s) con evidencia insuficiente "
                               f"NO incluido(s) en los tags (ver detalle en el JSON/GeoJSON)")
        if p.get("sat_osm_status") == "nueva":
            tags["note"] = "Posible estructura NO reportada previamente en OSM"

        lineas.append(f'  <node id="{nid}" lat="{p["lat"]}" lon="{p["lon"]}" version="1">')
        for k, v in tags.items():
            if v:
                lineas.append(f'    <tag k="{_escapar_xml(k)}" v="{_escapar_xml(v)}"/>')
        lineas.append('  </node>')

    lineas.append('</osm>')

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lineas), encoding="utf-8")
    log("export", f".osm XML (JOSM) → {path} ({len(puntos)} nodos)")
    return path


# ---------------------------------------------------------------------------
# GEOJSON — universal (QGIS, Felt, kepler.gl, ArcGIS, My Maps, iD import)
# ---------------------------------------------------------------------------

def exportar_geojson(puntos: list, path: Path) -> Path | None:
    if not puntos:
        log("warn", "Exportar GeoJSON: sin puntos para exportar")
        return None

    features = []
    for p in puntos:
        props = dict(p["osm_tags"])
        props.update({
            "tipo_estructura":         p["tipo_estructura"],
            "confianza_estructura":    p["confianza_estructura"],
            "confianza_promedio":      p["confianza_promedio"],
            "n_imagenes":              p["n_imagenes"],
            "con_detecciones":         p["con_detecciones"],
            "sources":                 sorted(p["sources"]),
            "conteos":                 p["conteos"],
            "detecciones_confirmadas": p["detecciones_confirmadas"],
            "detecciones_descartadas": p["detecciones_descartadas"],
            "char_model_version":      p["char_model_version"],
            "sat_osm_status":          p["sat_osm_status"],
        })
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]},
            "properties": props,
        })

    fc = {"type": "FeatureCollection", "features": features}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")
    log("export", f"GeoJSON → {path} ({len(features)} puntos)")
    return path


# ---------------------------------------------------------------------------
# CSV — fallback universal (Excel/Sheets/sistemas internos)
# ---------------------------------------------------------------------------

def exportar_csv(puntos: list, path: Path) -> Path | None:
    if not puntos:
        log("warn", "Exportar CSV: sin puntos para exportar")
        return None

    columnas_tags = sorted({k for p in puntos for k in p["osm_tags"]})
    columnas = (["lat", "lon", "tipo_estructura", "confianza_estructura",
                 "confianza_promedio", "n_imagenes", "con_detecciones",
                 "clases_confirmadas", "clases_descartadas",
                 "sources", "sat_osm_status", "char_model_version"]
                + columnas_tags)

    def _resumen_clases(items: list) -> str:
        # "modelo:clase(confianza_max%, vista en n/N img)"
        return "|".join(
            f"{c['modelo']}:{c['class']}({c['confidence_max']:.0%}, "
            f"{c['n_imagenes_deteccion']}/{c['n_imagenes_totales']}img)"
            for c in items
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()
        for p in puntos:
            fila = {
                "lat": p["lat"], "lon": p["lon"],
                "tipo_estructura": p["tipo_estructura"],
                "confianza_estructura": p["confianza_estructura"],
                "confianza_promedio": p["confianza_promedio"],
                "n_imagenes": p["n_imagenes"],
                "con_detecciones": p["con_detecciones"],
                "clases_confirmadas": _resumen_clases(p["detecciones_confirmadas"]),
                "clases_descartadas": _resumen_clases(p["detecciones_descartadas"]),
                "sources": "|".join(sorted(p["sources"])),
                "sat_osm_status": p["sat_osm_status"],
                "char_model_version": p["char_model_version"],
            }
            for k in columnas_tags:
                fila[k] = p["osm_tags"].get(k, "")
            writer.writerow(fila)

    log("export", f"CSV → {path} ({len(puntos)} filas)")
    return path


# ---------------------------------------------------------------------------
# NOTAS OSM — ruta de menor fricción (sin cuenta/JOSM), revisadas por
# la comunidad #mapyourgrid antes de tocar la base de datos.
# ---------------------------------------------------------------------------

def exportar_notas(puntos: list, path: Path) -> Path | None:
    if not puntos:
        return None

    lineas = [
        "Notas OSM sugeridas — pegar manualmente en https://www.openstreetmap.org",
        "(clic derecho en el mapa → 'Add a note here', pegar el texto)",
        "Incluye #mapyourgrid para que un mapeador experimentado lo revise rápido.",
        "=" * 70, "",
    ]
    for p in puntos:
        tipo = {"tower": "torre de transmisión", "pole": "poste eléctrico",
                "unknown": "estructura eléctrica sin clasificar"}.get(p["tipo_estructura"], "estructura eléctrica")
        extra = ""
        if p.get("sat_osm_status") == "nueva":
            extra = " Posiblemente no reportada aún en OSM."
        lineas.append(f"[{p['lat']}, {p['lon']}]")
        lineas.append(
            f"Posible {tipo} detectada por imagen street-level (modelo YOLO).{extra} "
            f"#mapyourgrid"
        )
        lineas.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lineas), encoding="utf-8")
    log("export", f"Notas OSM (texto) → {path} ({len(puntos)} notas)")
    return path


# ---------------------------------------------------------------------------
# JSON crudo — respaldo con el detalle completo (todos los registros,
# sin agrupar), por si se necesita auditar imagen por imagen.
# ---------------------------------------------------------------------------

def exportar_json_crudo(registros: list, path: Path) -> Path | None:
    if not registros:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registros, indent=2, ensure_ascii=False, default=str),
                     encoding="utf-8")
    log("export", f"JSON crudo (detalle por imagen) → {path} ({len(registros)} registros)")
    return path


# ---------------------------------------------------------------------------
# ORQUESTADOR
# ---------------------------------------------------------------------------

def export_all(registros: list, output_root: Path) -> dict:
    """
    Punto de entrada usado por main.py. Genera todos los formatos y retorna
    {"osm": Path|None, "geojson": Path|None, "csv": Path|None,
     "notas": Path|None, "json_crudo": Path|None}.
    """
    if not registros:
        log("warn", "Exportar: sin registros — nada que exportar")
        return {"osm": None, "geojson": None, "csv": None, "notas": None, "json_crudo": None}

    exports_dir = Path(output_root) / "exports"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    puntos = agrupar_por_punto(registros)
    log("info", f"Exportar: {len(registros)} registros → {len(puntos)} puntos físicos agrupados")

    resultados = {}
    resultados["osm"]        = exportar_osm_xml(puntos, exports_dir / f"torres_{ts}.osm")
    resultados["geojson"]    = exportar_geojson(puntos, exports_dir / f"torres_{ts}.geojson")
    resultados["csv"]        = exportar_csv(puntos, exports_dir / f"torres_{ts}.csv")
    resultados["notas"]      = exportar_notas(puntos, exports_dir / f"notas_osm_{ts}.txt")
    resultados["json_crudo"] = exportar_json_crudo(registros, exports_dir / f"detalle_{ts}.json")

    log("ok", f"Exportación completa: {len(puntos)} puntos, {len(registros)} registros")
    return resultados
