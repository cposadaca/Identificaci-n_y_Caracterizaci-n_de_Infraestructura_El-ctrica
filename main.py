"""
main.py — Pipeline de detección y caracterización de torres eléctricas

Flujo completo:
  1. Origen de puntos: ciudad/bbox (Overpass genera semillas) o lista fija
  2. Satelital: descarga imagen → detecta torres → corrige coordenadas vs OSM
  3. Street-level: por cada coordenada corregida → Street View + Mapillary
  4. Caracterización: modelo street-level → tipo, componentes, conteos
  5. Exportación: CSV, XLSX, GeoJSON, OSM XML
"""

import sys, time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    COORDINATES, OUTPUT_ROOT, LOGS_DIR, IMAGES_DIR,
    SAT_MODEL_PATH, SAT_MODEL_ID,
    CHAR_MODELS,
    MAPILLARY_TOKEN,
    DEFAULT_BBOX, SEED_GRID_SPACING_M,
    STATIC_MAPS_MONTHLY_CAP, STREET_VIEW_MONTHLY_CAP, MAPILLARY_MONTHLY_CAP,
    QUOTA_FILE,
)
from utils.logger import setup_logger, log, section, get_log_file
from utils.quota import Quota, resumen

# ---------------------------------------------------------------------------
# MENÚ
# ---------------------------------------------------------------------------

def _sep(c="─", n=62): print(f"\033[90m{c*n}\033[0m")
def _titulo(t): _sep("═"); print(f"\033[1m  {t}\033[0m"); _sep("═")
def _op(num, txt, nota=""): print(f"  \033[96m[{num}]\033[0m  {txt}" + (f"  \033[90m{nota}\033[0m" if nota else ""))
def _inp(p): return input(f"\n\033[93m  → {p}: \033[0m").strip()
def _ok(p): return _inp(f"{p} [s/N]").lower() in ("s","si","sí","y","yes")

def _estado_modelo(path, model_id, nombre):
    if path and Path(path).exists():
        return f"\033[92m{nombre}: .pt local ✓\033[0m"
    elif model_id:
        return f"\033[93m{nombre}: Roboflow API\033[0m"
    return f"\033[90m{nombre}: placeholder (OSM)\033[0m"


def _estado_modelo_char(entry: dict) -> str:
    nombre = entry["id"]
    path   = entry.get("path")
    if path and Path(path).exists():
        return f"\033[92mModelo street-level '{nombre}': .pt local ✓\033[0m"
    elif entry.get("model_id"):
        return f"\033[93mModelo street-level '{nombre}': Roboflow API\033[0m"
    return f"\033[90mModelo street-level '{nombre}': no disponible\033[0m"


def _elegir_puntos() -> list:
    """
    Origen de las coordenadas a procesar:
      1. Ciudad/región por nombre (Nominatim → bbox → Overpass → semillas)
      2. Bbox manual
      3. Bbox por defecto (Washington D.C.)
      4. Lista fija en config.py
    """
    from modules.overpass import generar_puntos_semilla
    from utils.geocode import geocodificar_ciudad

    _sep(); print("  \033[1mORIGEN DE PUNTOS\033[0m"); _sep()
    _op("1", "Ciudad/región por nombre", "geocodifica con Nominatim (OSM)")
    _op("2", "Bbox manual", "lat_min,lon_min,lat_max,lon_max")
    _op("3", "Bbox por defecto", f"Washington D.C. {DEFAULT_BBOX}")
    _op("4", "Lista fija en config.py", f"{len(COORDINATES)} puntos")
    origen = _inp("Elige origen [Enter = 4]") or "4"

    if origen == "4" or origen not in ("1", "2", "3"):
        return list(COORDINATES)

    if origen == "1":
        nombre = _inp("Nombre de ciudad/región (ej: 'Washington, DC, USA')")
        bbox = geocodificar_ciudad(nombre)
        if not bbox:
            print("  \033[91mNo se pudo geocodificar — usando bbox por defecto\033[0m")
            bbox = DEFAULT_BBOX
    elif origen == "2":
        raw = _inp("Bbox como lat_min,lon_min,lat_max,lon_max")
        try:
            partes = [float(x.strip()) for x in raw.split(",")]
            bbox = tuple(partes[:4])
            if len(bbox) != 4:
                raise ValueError
        except Exception:
            print("  \033[91mFormato inválido — usando bbox por defecto\033[0m")
            bbox = DEFAULT_BBOX
    else:
        bbox = DEFAULT_BBOX

    print(f"  → Bbox: {bbox}")

    q_static = Quota("static_maps", STATIC_MAPS_MONTHLY_CAP, QUOTA_FILE)
    q_sv     = Quota("street_view", STREET_VIEW_MONTHLY_CAP, QUOTA_FILE)
    q_mly    = Quota("mapillary",   MAPILLARY_MONTHLY_CAP,   QUOTA_FILE)

    # Cada punto consume ~1 static map + hasta 4 street view + hasta 4 mapillary.
    # Usamos el más restrictivo entre los tres, en unidades de "puntos".
    tope_static = q_static.restante
    tope_sv     = q_sv.restante // max(1, len(__import__("config").SV_HEADINGS))
    tope_mly    = q_mly.restante // max(1, __import__("config").MAPILLARY_MAX_IMGS)
    max_puntos  = min(tope_static, tope_sv, tope_mly)

    if max_puntos <= 0:
        print("  \033[91m⚠️  Cuota mensual agotada — no se pueden generar puntos nuevos este mes\033[0m")
        return []

    puntos = generar_puntos_semilla(bbox, SEED_GRID_SPACING_M, max_puntos=max_puntos)
    print(f"  → {len(puntos)} puntos semilla generados (tope por cuota: {max_puntos})")
    return puntos


def menu() -> dict:
    _titulo("Pipeline Torres Eléctricas")
    print(f"\n  Puntos fijos en config.py: \033[1m{len(COORDINATES)}\033[0m")
    print(f"  {_estado_modelo(SAT_MODEL_PATH,  SAT_MODEL_ID,  'Modelo satelital')}")
    for _entry in CHAR_MODELS:
        print(f"  {_estado_modelo_char(_entry)}")
    print(f"  Cuotas usadas este mes: {resumen(QUOTA_FILE, ['static_maps','street_view','mapillary'])}")
    print()

    _sep()
    print("  \033[1mETAPAS\033[0m")
    _sep()
    _op("1", "Pipeline completo",     "satelital → coords → street-level → caracterización → exportar")
    _op("2", "Solo satelital",        "descarga imágenes + detecta/corrige coordenadas")
    _op("3", "Solo street-level",     "descarga imágenes (sin caracterización)")
    _op("4", "Solo caracterización",  "sobre imágenes ya descargadas")
    _op("5", "Solo exportar",         "regenera outputs desde resultados existentes")
    _op("0", "Salir")
    print()

    etapa = _inp("Elige etapa")
    if etapa == "0":
        print("\n  Hasta luego.\n"); sys.exit(0)
    if etapa not in ("1","2","3","4","5"):
        etapa = "1"

    puntos = _elegir_puntos() if etapa in ("1","2") else list(COORDINATES)

    cfg = {
        "etapa":             etapa,
        "static_maps":       True,
        "street_view":       True,
        "mapillary":         True,
        "naip":              False,
        "guardar_anotacion": True,
        "puntos":            puntos,
        "solo_con_deteccion": False,
    }

    _sep(); print("  \033[1mFUENTES DE IMAGEN\033[0m"); _sep()

    if etapa in ("1","2"):
        cfg["static_maps"] = _ok("¿Descargar imágenes satelitales (Google Static Maps)?")
        if not cfg["static_maps"]:
            print("  ℹ️  Static Maps desactivado")

    if etapa in ("1","3"):
        cfg["street_view"] = _ok("¿Descargar Street View? (consume tokens Google)")
        mly_ok = MAPILLARY_TOKEN and MAPILLARY_TOKEN != "MLY|TU_TOKEN_AQUI"
        if mly_ok:
            cfg["mapillary"] = _ok("¿Usar Mapillary? (alta resolución, prioridad sobre Street View)")
        else:
            print("  ⚠️  MAPILLARY_TOKEN no configurado")
            cfg["mapillary"] = False
        if not cfg["street_view"] and not cfg["mapillary"]:
            print("\n  \033[93m⚠️  Sin fuentes street-level activas\033[0m")
            if not _ok("¿Continuar de todas formas?"):
                sys.exit(0)

    _sep(); print("  \033[1mPROCESAMIENTO\033[0m"); _sep()

    if etapa in ("1","2"):
        cfg["naip"] = _ok("¿Descargar NAIP histórico desde GEE? (lento)")
    if etapa in ("1","3","4"):
        cfg["guardar_anotacion"] = _ok("¿Guardar imágenes anotadas con bounding boxes?")

    if not (etapa in ("1","2") and cfg["puntos"] is not COORDINATES):
        _sep()
        print(f"  {len(cfg['puntos'])} coordenadas a procesar")
        sub = _inp("¿Cuántas procesar? [Enter = todas]")
        if sub.isdigit():
            cfg["puntos"] = cfg["puntos"][:int(sub)]
            print(f"  → Procesando {int(sub)} coordenadas")

    if etapa in ("1","4","5"):
        cfg["solo_con_deteccion"] = _ok("¿Exportar solo puntos con detecciones?")

    _sep(); print("  \033[1mResumen\033[0m"); _sep()
    print(f"  Etapa:          {etapa}")
    print(f"  Puntos:         {len(cfg['puntos'])}")
    print(f"  Static Maps:    {'sí' if cfg.get('static_maps') else 'NO'}")
    print(f"  Street View:    {'sí' if cfg.get('street_view') else 'NO'}")
    print(f"  Mapillary:      {'sí' if cfg['mapillary'] else 'no'}")
    print(f"  NAIP:           {'sí' if cfg['naip'] else 'no'}")
    print(f"  Anotaciones:    {'sí' if cfg['guardar_anotacion'] else 'no'}")
    print()

    if not cfg["puntos"]:
        print("  \033[91mSin puntos para procesar — cancelado.\033[0m\n")
        sys.exit(0)

    if not _ok("¿Iniciar?"):
        print("\n  Cancelado.\n"); sys.exit(0)
    return cfg

# ---------------------------------------------------------------------------
# PIPELINE POR PUNTO
# ---------------------------------------------------------------------------

def procesar_punto(lat: float, lon: float, cfg: dict,
                   mapillary_activo: bool) -> list:
    from modules.satellite        import procesar_punto_satelital
    from modules.streetlevel      import procesar_punto_streetlevel
    from modules.characterization import caracterizar_imagenes

    registros = []

    # ── 1. SATELITAL ─────────────────────────────────────────────────────────
    sat_result = None
    if cfg["etapa"] in ("1","2"):
        sat_result = procesar_punto_satelital(
            lat, lon,
            descargar_naip_flag=cfg["naip"],
            static_maps_activo=cfg.get("static_maps", True),
        )
        if cfg["etapa"] == "2":
            return []   # Solo satelital → no continuar

    # ── 2. DETERMINAR COORDENADAS A PROCESAR ─────────────────────────────────
    # Si el modelo satelital detectó torres, usamos sus coordenadas corregidas.
    # Si no, usamos la coordenada original.
    if sat_result and sat_result.get("torres_detectadas"):
        coords_a_procesar = [
            (t["lat"], t["lon"], t)
            for t in sat_result["torres_detectadas"]
        ]
        n_nuevas = sum(1 for t in sat_result["torres_detectadas"]
                       if t.get("osm_status") == "nueva")
        if n_nuevas:
            log("info", f"{n_nuevas} coordenada(s) nueva(s) detectadas no reportadas en OSM")
    else:
        coords_a_procesar = [(lat, lon, {})]

    # ── 3. STREET-LEVEL + CARACTERIZACIÓN por cada coordenada ────────────────
    for lat_t, lon_t, info_torre in coords_a_procesar:

        imagenes = []
        if cfg["etapa"] in ("1","3"):
            usar_sv  = cfg.get("street_view", True)
            usar_mly = mapillary_activo
            if usar_sv or usar_mly:
                imagenes = procesar_punto_streetlevel(
                    lat_t, lon_t,
                    mapillary_activo=usar_mly,
                    street_view_activo=usar_sv,
                )

        # Solo street-level → registros sin caracterización
        if cfg["etapa"] == "3":
            for img in imagenes:
                registros.append({
                    "lat": lat_t, "lon": lon_t,
                    "source": img["source"],
                    "capture_date": img["capture_date"],
                    "image_path": str(img["path"]),
                    "tipo_estructura": info_torre.get("tipo_osm", "unknown"),
                    "detections": [], "conteos": {}, "osm_tags": {},
                    "char_model_version": "sin_modelo",
                    "sat_fuente": (sat_result or {}).get("fuente",""),
                    "sat_osm_status": info_torre.get("osm_status",""),
                    "passed_cv_filter": True,
                    "timestamp_processed": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
            continue

        # Caracterización
        if cfg["etapa"] in ("1","4"):
            if cfg["etapa"] == "4" and not imagenes:
                imagenes = _cargar_existentes(lat_t, lon_t)

            # Pasar info satelital de la torre específica al registro
            info_sat_para_reg = {
                "fuente":     (sat_result or {}).get("fuente","placeholder"),
                "osm_status": info_torre.get("osm_status",""),
            }
            regs = caracterizar_imagenes(
                lat_t, lon_t, imagenes,
                info_satelital=info_sat_para_reg,
                guardar_anotacion=cfg["guardar_anotacion"],
            )
            registros.extend(regs)

    return registros


def _cargar_existentes(lat: float, lon: float) -> list:
    point_dir = IMAGES_DIR / f"{lat}_{lon}"
    if not point_dir.exists():
        log("warn", f"Sin imágenes locales para ({lat},{lon})")
        return []
    imgs = []
    for ext in ("*.jpg","*.jpeg","*.png"):
        for p in sorted(point_dir.glob(ext)):
            if "_anotada" in p.name:
                continue
            source = "mapillary" if p.name.startswith("mly_") else "street_view"
            imgs.append({"source": source, "path": p, "capture_date": "", "buffer": None})
    log("info", f"Imágenes locales: {len(imgs)}")
    return imgs

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    logger  = setup_logger(LOGS_DIR)
    log_path = get_log_file()
    cfg     = menu()

    from modules.streetlevel import testear_token_mapillary
    mapillary_activo = False
    if cfg["mapillary"]:
        mapillary_activo = testear_token_mapillary()
        if not mapillary_activo:
            log("warn", "Mapillary desactivado — solo Street View")

    # Chequeo REAL post-validación: si el usuario contaba con Mapillary y el
    # token falló en runtime, y además Street View está desactivado, el
    # pipeline procesaría todos los puntos en silencio sin generar ni un
    # registro. Se avisa acá (no alcanza con el aviso del menú, que se hace
    # ANTES de probar el token).
    if cfg["etapa"] in ("1", "3") and not cfg.get("street_view") and not mapillary_activo:
        print()
        print("  \033[91m⚠️  Sin ninguna fuente street-level activa "
              "(Street View desactivado + Mapillary no disponible)\033[0m")
        print("  \033[91m   El pipeline correría igual pero NO generaría ningún registro.\033[0m")
        if not _ok("¿Continuar de todas formas?"):
            print("\n  Cancelado.\n")
            sys.exit(0)

    if cfg["naip"]:
        from modules.satellite import inicializar_gee
        inicializar_gee()

    section("Iniciando pipeline")
    todos_registros = []
    ok = err = 0
    t0 = time.time()

    for i, (lat, lon) in enumerate(cfg["puntos"], 1):
        section(f"Punto {i}/{len(cfg['puntos'])}", lat=lat, lon=lon)
        try:
            regs = procesar_punto(lat, lon, cfg, mapillary_activo)
            todos_registros.extend(regs)
            ok += 1
        except Exception as e:
            log("error", f"Error en ({lat},{lon}): {e}")
            import traceback
            logger.debug(traceback.format_exc())
            err += 1

    if cfg["solo_con_deteccion"]:
        antes = len(todos_registros)
        todos_registros = [r for r in todos_registros if r.get("detections")]
        log("info", f"Filtro: {antes} → {len(todos_registros)} con detecciones")

    if cfg["etapa"] != "2":
        from modules.exporter import export_all
        section("Exportando resultados")
        paths = export_all(todos_registros, OUTPUT_ROOT)
        print()
        _sep("═")
        print("\033[1m  Archivos generados:\033[0m")
        for fmt, p in paths.items():
            if p:
                print(f"  📄  {fmt:<14} → {p}")

    elapsed = time.time() - t0
    _sep("═")
    print("\033[1m  Pipeline finalizado\033[0m"); _sep()
    print(f"  Puntos procesados:    {ok+err}")
    print(f"  ✅ Exitosos:           {ok}")
    print(f"  ❌ Con errores:        {err}")
    print(f"  📊 Registros totales:  {len(todos_registros)}")
    con_det = sum(1 for r in todos_registros if r.get("detections"))
    print(f"  🤖 Con detecciones:   {con_det}")
    print(f"  ⏱️  Tiempo:            {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  💳 Cuotas este mes:   {resumen(QUOTA_FILE, ['static_maps','street_view','mapillary'])}")
    if log_path:
        print(f"  📋 Log:              {log_path}")
    _sep("═"); print()

if __name__ == "__main__":
    main()
