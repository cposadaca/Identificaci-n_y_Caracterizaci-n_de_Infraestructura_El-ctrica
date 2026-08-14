# Pipeline de detección de infraestructura eléctrica

Detecta y caracteriza postes, torres, aisladores y componentes de red eléctrica
a partir de imágenes satelitales (Google Static Maps) y de nivel de calle
(Mapillary + Google Street View), usando modelos YOLO, y exporta el resultado
a formatos geoespaciales abiertos (OSM XML, GeoJSON, CSV).

## Arquitectura (resumen)

```
Coordenadas semilla (Overpass/OSM, geocodificación o lista fija)
        │
        ▼
Etapa 1 — Satelital (secuencial)
  Google Static Maps → modelo YOLO satelital → corrección de coordenadas vs OSM
        │
        ▼
Etapa 2 — Nivel de calle (4 modelos en PARALELO sobre cada imagen)
  Mapillary (prioridad) + Google Street View (complemento)
        │
        ├─ PTTv1        (structures) → poste vs. torre
        ├─ TTPLA_V2-2   (elements)   → torre genérica + cable
        ├─ EI           (insulators) → aisladores
        └─ UtilityPoles (utilities)  → 11 componentes de poste
        │
        ▼
Consenso multi-imagen → confirma detecciones por punto físico
        │
        ▼
Exportación: .osm XML (JOSM) | GeoJSON | CSV | notas #mapyourgrid | JSON crudo
```

Los 4 modelos de la etapa 2 son **independientes entre sí** (no una cascada
secuencial): cada imagen pasa por los 4 en paralelo y sus detecciones se
combinan por votación de consenso en `modules/exporter.py`.

## Estructura del repositorio

```
├── modules/
│   ├── overpass.py         # descubrimiento de puntos semilla (Overpass API)
│   ├── satellite.py        # adquisición + detección satelital
│   ├── streetlevel.py      # adquisición Mapillary + Street View
│   ├── characterization.py # inferencia con los 4 modelos street-level
│   └── exporter.py         # consenso multi-imagen + exportación
├── utils/
│   ├── geo.py               # utilidades geográficas (bbox, bearing, distancia)
│   ├── geocode.py           # geocodificación de ciudad → bbox (Nominatim)
│   ├── image_filter.py      # filtro OpenCV pre-inferencia
│   ├── logger.py            # logging centralizado
│   └── quota.py             # control de cuotas mensuales
├── Modelos/                  # pesos .pt (NO versionados — ver .gitignore)
├── config.py                 # configuración central (lee todo de .env)
├── main.py                   # punto de entrada / menú interactivo
├── requirements.txt
├── .env.example
└── .gitignore
```

## Requisitos

- Python 3.10+
- Una API key de Google Maps Platform con **Static Maps API** y
  **Street View Static API** habilitadas
- Un Client Token de Mapillary (gratuito)
- Los 5 archivos de pesos (`.pt`) entrenados, o sus `model_id` de Roboflow
  como alternativa

## Instalación

```bash
git clone <url-de-tu-repo>
cd <repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Configuración

1. Copiar la plantilla de variables de entorno:
   ```bash
   cp .env.example .env
   ```
2. Completar `.env` con tus credenciales reales (ver detalle de cada variable
   dentro del propio archivo). **Nunca** commitees `.env` — ya está en
   `.gitignore`.

### Descargar los pesos entrenados

Los 5 modelos (`.pt`) no están versionados en este repo (ver `.gitignore`) por su
tamaño. Descargalos desde
[Releases → v1.0-modelos](https://github.com/cposadaca/Identificaci-n_y_Caracterizaci-n_de_Infraestructura_El-ctrica/releases/tag/v1.0-modelos)
y descomprimí `Modelos.zip` en la raíz del repo, de forma que quede:

```
Modelos/
├── Satelital/train-2/weights/best.pt
├── PTTv1/best.pt
├── TTPLA_V2-2/best.pt
├── EI/best.pt
└── UtilityPoles/best.pt
```

O por línea de comandos:
```bash
curl -LO https://github.com/cposadaca/Identificaci-n_y_Caracterizaci-n_de_Infraestructura_El-ctrica/releases/download/v1.0-modelos/Modelos.zip
```

Si no tenés alguno de los `.pt`, el pipeline funciona igual configurando las
variables `*_MODEL_ID` en `.env` (fallback a la API de Roboflow) o, en su
ausencia, cae a un modo placeholder basado solo en OSM — no se detiene.

## Uso

```bash
python main.py
```

El menú interactivo permite elegir:

| Etapa | Qué hace |
|---|---|
| 1 — Pipeline completo | satelital → coordenadas → nivel de calle → caracterización → exportar |
| 2 — Solo satelital | descarga + detecta/corrige coordenadas |
| 3 — Solo nivel de calle | descarga imágenes sin caracterizar |
| 4 — Solo caracterización | sobre imágenes ya descargadas en disco |
| 5 — Solo exportar | regenera outputs desde resultados existentes |

El origen de las coordenadas puede ser una ciudad por nombre (geocodificada vía
Nominatim), un bbox manual, el bbox de ejemplo (Washington D.C.) o la lista fija
en `config.py`.

### Salidas

Todo se escribe en `outputs/` (excluido del repo):

- `outputs/exports/*.osm` — para abrir en JOSM, revisar visualmente contra
  imagen satelital/Mapillary y recién ahí subir manualmente a OpenStreetMap.
  **Nunca se hace push automático a la API de OSM.**
- `outputs/exports/*.geojson` — importable en QGIS, kepler.gl, Felt, ArcGIS, iD.
- `outputs/exports/*.csv` — fallback plano.
- `outputs/exports/notas_osm_*.txt` — notas con `#mapyourgrid` para revisión
  comunitaria, sin necesidad de cuenta/experiencia en JOSM.
- `outputs/exports/detalle_*.json` — detalle crudo por imagen, para auditoría.

## Costos y límites — leer antes de escalar

Desde marzo de 2025, Google Maps Platform reemplazó el crédito plano de
200 USD/mes por umbrales gratuitos **independientes por SKU, no acumulables**:

- Static Maps (SKU Essentials): **10,000 eventos gratis/mes**
- Street View (SKU Pro): **5,000 eventos gratis/mes**

Esto es sustancialmente menor a cifras de ~28,000 imágenes/mes que pueden
circular en documentación previa a ese cambio. Verificar siempre contra
[developers.google.com/maps/billing-and-pricing/faq](https://developers.google.com/maps/billing-and-pricing/faq)
antes de dimensionar una corrida grande. Mapillary, en cambio, no cobra por uso.

`config.py` autolimita el consumo a `QUOTA_FRACTION` (25 % por defecto) de los
límites mensuales configurados en `.env` — ajustá `STATIC_MAPS_MONTHLY_LIMIT` /
`STREET_VIEW_MONTHLY_LIMIT` a tu plan real de facturación, no al valor de
ejemplo.

## Aviso legal sobre las imágenes descargadas

Las imágenes de Street View / Static Maps descargadas por este pipeline son
contenido de Google Maps Platform. Sus Términos de Servicio prohíben
explícitamente: exportarlas/redistribuirlas fuera de los Services, cachearlas
más allá de lo permitido, y usarlas para entrenar o afinar (*fine-tune*)
modelos de machine learning. **No subir `outputs/images/` a este ni a ningún
repositorio público.** Las imágenes de Mapillary, en cambio, están licenciadas
CC BY-SA 4.0 y sí permiten derivación con atribución.

## Licencia

Sin especificar — agregar antes de hacer público el repositorio.
