"""
config.py — Configuración central del pipeline de torres eléctricas

Todas las credenciales y rutas de modelos se leen EXCLUSIVAMENTE de variables
de entorno (ver .env.example). No hay valores reales hardcodeados: si falta
una variable, el pipeline arranca en modo degradado (placeholder/OSM) en vez
de fallar, y lo reporta por log.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv es opcional; sin él, usa variables de entorno del sistema

BASE_DIR    = Path(__file__).parent
OUTPUT_ROOT = BASE_DIR / "outputs"
IMAGES_DIR  = OUTPUT_ROOT / "images"
LOGS_DIR    = OUTPUT_ROOT / "logs"
MODELS_DIR  = Path(os.getenv("MODELS_DIR", BASE_DIR / "Modelos"))

for _d in [OUTPUT_ROOT, IMAGES_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CREDENCIALES — sin fallback. Si no están en el entorno, quedan en None/"" y
# cada módulo cae a su modo placeholder (ver satellite.py / streetlevel.py).
# ---------------------------------------------------------------------------

GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY", "")
MAPILLARY_TOKEN  = os.getenv("MAPILLARY_TOKEN", "")
GEE_PROJECT_ID   = os.getenv("GEE_PROJECT_ID", "")
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")

if not GOOGLE_API_KEY:
    print("⚠️  GOOGLE_API_KEY no configurada (ver .env.example) — Static Maps/Street View desactivados")
if not MAPILLARY_TOKEN:
    print("⚠️  MAPILLARY_TOKEN no configurado (ver .env.example) — Mapillary desactivado")

# ---------------------------------------------------------------------------
# MODELO SATELITAL
# Detecta torres desde imagen aérea → corrige coordenadas vs OSM
# Ruta configurable vía MODELS_DIR o SAT_MODEL_PATH; si no existe el .pt,
# cae automáticamente a Roboflow API (si hay SAT_MODEL_ID) o a placeholder OSM.
# ---------------------------------------------------------------------------

SAT_MODEL_PATH       = os.getenv("SAT_MODEL_PATH", str(MODELS_DIR / "Satelital" / "train-2" / "weights" / "best.pt"))
SAT_MODEL_ID         = os.getenv("SAT_MODEL_ID", None)
SAT_MODEL_CONFIDENCE = 0.35

SAT_CLASSES = [
    "Electrical_satelital_pole",
    "Electrical_satelital_pole_shadow",
    "Electrical_satelital_tower",
    "Electrical_satelital_tower_shadow",
    "Satelital_view_detection",
]

SAT_CLASES_POSITIVAS = {
    "Electrical_satelital_pole",
    "Electrical_satelital_tower",
    "Satelital_view_detection",
}

SAT_CLASS_TO_OSM_TYPE = {
    "Electrical_satelital_pole":         "pole",
    "Electrical_satelital_pole_shadow":  "pole",
    "Electrical_satelital_tower":        "tower",
    "Electrical_satelital_tower_shadow": "tower",
    "Satelital_view_detection":          "tower",
}

# ---------------------------------------------------------------------------
# MODELOS STREET-LEVEL — MULTI-MODELO
# Cada imagen street-level pasa por TODOS estos modelos, combinando detecciones.
#   structures  → PTTv1        → torre/poste (estructura principal)
#   elements    → TTPLA_V2-2   → torre genérica + cable
#   insulators  → EI           → aisladores (nomenclatura ya fijada: 1 clase)
#   utilities   → Utilitys     → componentes de poste/estructura (11 clases)
#
# IMPORTANTE — orden de "classes": debe coincidir EXACTO con el orden de
# entrenamiento del checkpoint (índice 0,1,2… tal como lo reporta model.names
# en Ultralytics). Si un modelo cambia de versión, actualizar acá el orden.
# ---------------------------------------------------------------------------

CHAR_CONFIDENCE_MIN = 0.25   # default; cada modelo puede sobrescribir con "confidence"

CHAR_MODELS = [
    {
        "id":         "structures",
        "path":       os.getenv("STRUCTURES_MODEL_PATH", str(MODELS_DIR / "PTTv1" / "best.pt")),
        "model_id":   os.getenv("STRUCTURES_MODEL_ID", None),   # fallback Roboflow (opcional)
        "confidence": 0.25,
        "classes":    ["Small Transmission Tower", "Transmission Tower"],  # orden fijo de entrenamiento
        "es_torre":   {"Transmission Tower"},
        "es_poste":   {"Small Transmission Tower"},
    },
    {
        "id":         "elements",
        "path":       os.getenv("ELEMENTS_MODEL_PATH", str(MODELS_DIR / "TTPLA_V2-2" / "best.pt")),
        "model_id":   os.getenv("ELEMENTS_MODEL_ID", None),
        "confidence": 0.25,
        "classes":    ["tower", "cable"],   # orden fijo de entrenamiento
        "es_torre":   {"tower"},
        "es_poste":   set(),
    },
    {
        "id":         "insulators",
        "path":       os.getenv("INSULATORS_MODEL_PATH", str(MODELS_DIR / "EI" / "best.pt")),
        "model_id":   os.getenv("INSULATORS_MODEL_ID", None),
        "confidence": 0.25,
        # Nomenclatura ya fijada por el modelo entrenado: {0: 'Electrical-insulators'}
        "classes":    ["Electrical-insulators"],
        "es_torre":   set(),
        "es_poste":   set(),
    },
    {
        "id":         "utilities",
        "path":       os.getenv("UTILITIES_MODEL_PATH", str(MODELS_DIR / "UtilityPoles" / "best.pt")),
        "model_id":   os.getenv("UTILITIES_MODEL_ID", None),
        "confidence": 0.25,
        # Orden EXACTO reportado por el checkpoint:
        # {0:'concrete pole',1:'cutout',2:'double crossarm',3:'insulator',
        #  4:'lightning arrester',5:'single crossarm',6:'splice case',
        #  7:'steel pole',8:'street light',9:'transformer',10:'wood pole'}
        "classes": [
            "concrete pole", "cutout", "double crossarm", "insulator",
            "lightning arrester", "single crossarm", "splice case",
            "steel pole", "street light", "transformer", "wood pole",
        ],
        # Los 3 tipos de poste de este modelo SÍ definen la estructura principal
        # (igual que "Small Transmission Tower" del modelo structures).
        "es_torre":   set(),
        "es_poste":   {"concrete pole", "steel pole", "wood pole"},
    },
]

# ── Tags OSM conocidos por clase ───────────────────────────────────────────
# Clases sin entrada explícita reciben el tag por defecto de su modelo
# (ver CHAR_OSM_TAG_DEFAULT_BY_MODEL).
#
# NOTA: varias de estas etiquetas (cutout, crossarm, lightning arrester,
# splice case) no tienen un tag 100% estandarizado en OSM — se usa la
# convención informal ya adoptada por el proyecto para "power=insulator".
# Todas quedan marcadas igual con "fixme" en el .osm XML para revisión
# manual en JOSM antes de subir.
CHAR_OSM_TAGS_BY_CLASS = {
    # structures (PTTv1)
    "Small Transmission Tower": {"power": "pole",  "voltage": "high"},
    "Transmission Tower":       {"power": "tower", "structure": "lattice"},

    # elements (TTPLA_V2-2)
    "tower": {"power": "tower"},
    "cable": {"power": "line"},

    # insulators (EI) — nomenclatura fija de 1 clase
    "Electrical-insulators": {"power": "insulator"},

    # utilities (Utilitys) — componentes de poste/estructura
    "concrete pole":      {"power": "pole", "material": "concrete"},
    "steel pole":          {"power": "pole", "material": "steel"},
    "wood pole":           {"power": "pole", "material": "wood"},
    "cutout":              {"power": "cutout"},
    "double crossarm":     {"crossarm": "double"},
    "single crossarm":     {"crossarm": "single"},
    "insulator":           {"power": "insulator"},
    "lightning arrester":  {"power": "arrester"},
    "splice case":         {"power": "cable_splice"},
    "street light":        {"highway": "street_lamp"},
    "transformer":         {"power": "transformer"},
}

# ── Tag por defecto según modelo, para clases no listadas arriba ─────────
CHAR_OSM_TAG_DEFAULT_BY_MODEL = {
    "insulators": {"power": "insulator"},
    "utilities":  {},   # cada clase de "utilities" ya tiene tag explícito arriba
}

# ---------------------------------------------------------------------------
# CONSENSO MULTI-IMAGEN — decide qué detecciones se reportan como "reales"
# en un punto físico, contrastando TODAS las imágenes de ese punto (Street
# View + Mapillary, distintos headings).
#
# Premisa clave: que un objeto NO aparezca en una imagen no es evidencia de
# que no exista — puede estar simplemente fuera del ángulo/FOV de esa toma.
# Por eso NO se exige ver el objeto en todas las imágenes del punto. La regla
# de confirmación es:
#
#   confirmado = (confianza_máxima_vista >= CHAR_CONSENSO_CONF_ALTA)
#                OR
#                (nº de imágenes distintas donde aparece >= CHAR_CONSENSO_MIN_IMAGENES)
#
# Es decir: una sola detección muy confiable ya alcanza; una detección más
# dudosa necesita repetirse en 2+ imágenes distintas del mismo punto para
# no reportarse como ruido de un solo frame.
# ---------------------------------------------------------------------------

CHAR_CONSENSO_CONF_ALTA    = 0.60   # confianza que por sí sola ya confirma
CHAR_CONSENSO_MIN_IMAGENES = 2      # nº mínimo de imágenes si no llega a esa confianza

# Overrides por clase — para objetos pequeños/con más falsos positivos
# (cutout, lightning arrester, splice case) conviene exigir más evidencia
# que el default. Clases no listadas usan CHAR_CONSENSO_CONF_ALTA /
# CHAR_CONSENSO_MIN_IMAGENES tal cual.
CHAR_CONSENSO_OVERRIDES_POR_CLASE = {
    "cutout":             {"conf_alta": 0.70, "min_imagenes": 2},
    "lightning arrester": {"conf_alta": 0.70, "min_imagenes": 2},
    "splice case":        {"conf_alta": 0.75, "min_imagenes": 3},
}

# ---------------------------------------------------------------------------
# PARÁMETROS ADQUISICIÓN
# ---------------------------------------------------------------------------

STATIC_MAP_ZOOM         = 20
STATIC_MAP_SCALE        = 2
STATIC_MAP_SIZE         = "640x640"
OSM_SEARCH_RADIUS_M     = 50

MAPILLARY_RADIO_M           = 80
MAPILLARY_MAX_IMGS          = 4
MAPILLARY_TOLERANCIA_ANGULO = 45
MAPILLARY_RESOLUCION        = "original"

SV_PITCH    = 50
SV_FOV      = 70
SV_HEADINGS = [0, 90, 180, 270]

OPENCV_STD_MIN        = 20
OPENCV_EDGE_RATIO_MIN = 1.2

# ---------------------------------------------------------------------------
# BBOX Y OVERPASS — descubrimiento dinámico de puntos semilla
# ---------------------------------------------------------------------------

# Bbox por defecto: Washington D.C. (lat_min, lon_min, lat_max, lon_max)
# Buena cobertura Street View + Mapillary + satelital de alta resolución.
DEFAULT_BBOX = (38.7916, -77.1198, 38.9955, -76.9094)

OVERPASS_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
OVERPASS_TIMEOUT = 25

# Separación de grilla (metros) al reducir nodos OSM a puntos semilla.
# ~ cobertura real de una imagen Static Maps a zoom20/scale2 (evita solapar).
SEED_GRID_SPACING_M = 120

# ---------------------------------------------------------------------------
# CUOTAS MENSUALES
# Ajustá los *_MONTHLY_LIMIT al límite real de tu plan/facturación de Google.
#
# IMPORTANTE (verificado ago-2026): desde marzo de 2025 Google Maps Platform
# reemplazó el crédito plano de 200 USD/mes por umbrales gratuitos INDEPEN-
# DIENTES por SKU, sin acumularse entre sí: 10,000 eventos/mes gratis para
# SKUs "Essentials" (incluye Static Maps) y 5,000 eventos/mes gratis para
# SKUs "Pro" (incluye Street View). No asumas ~28,000 imágenes/mes gratis:
# ese número corresponde al esquema de precios anterior a marzo de 2025.
# Ver: https://developers.google.com/maps/billing-and-pricing/faq
#
# El pipeline nunca usa más de QUOTA_FRACTION de tu límite configurado.
# ---------------------------------------------------------------------------

QUOTA_FRACTION = 0.25  # usar como máximo 1/4 del límite mensual real

STATIC_MAPS_MONTHLY_LIMIT = int(os.getenv("STATIC_MAPS_MONTHLY_LIMIT", "10000"))
STREET_VIEW_MONTHLY_LIMIT = int(os.getenv("STREET_VIEW_MONTHLY_LIMIT", "5000"))
MAPILLARY_MONTHLY_LIMIT   = int(os.getenv("MAPILLARY_MONTHLY_LIMIT", "100000"))  # Mapillary no cobra; autolímite

STATIC_MAPS_MONTHLY_CAP = int(STATIC_MAPS_MONTHLY_LIMIT * QUOTA_FRACTION)
STREET_VIEW_MONTHLY_CAP = int(STREET_VIEW_MONTHLY_LIMIT * QUOTA_FRACTION)
MAPILLARY_MONTHLY_CAP   = int(MAPILLARY_MONTHLY_LIMIT * QUOTA_FRACTION)

QUOTA_FILE = OUTPUT_ROOT / "quota_usage.json"

# ---------------------------------------------------------------------------
# COORDENADAS — fallback manual (usado solo si eliges "lista fija" en el menú)
# Coordenadas de ejemplo en Washington D.C. — reemplazar por tu propia zona.
# ---------------------------------------------------------------------------

COORDINATES = [
    (38.8890241, -77.0932228),
    (38.8933008, -77.1002661),
    (38.8947316, -77.0993485),
    (38.8882693, -77.1078155),
    (38.8856537, -77.1140902),
    (38.8929101, -77.1196897),
    (38.7996237, -77.0710285),
    (38.9449095, -76.9471832),
    (38.9729446, -76.9896161),
    (38.9826356, -76.9739125),
    (38.9851530, -76.9590856),
    (38.9714647, -76.9918357),
    (38.9696178, -76.9980784),
    (38.9906673, -76.9893003),
    (38.9837606, -76.9779725),
    (38.9605112, -77.0969680),
    (38.9593400, -77.0955688),
    (38.9560193, -77.0917207),
    (38.8044107, -76.9790677),
    (38.7951281, -76.9980559),
    (38.7920770, -76.9980279),
    (38.7979815, -76.9975342),
    (38.8033254, -76.9917770),
    (38.8031415, -76.9908372),
]
