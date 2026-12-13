# IAO — Trabajo Final

Implementación para agrupar juegos de Steam mediante características
estructurales y de texto.

**Grupo 2** · Práctica Final IAO (2026/27)

La [memoria experimental de cierre 4K](docs/experimento_4k.md) recoge la comparación con reajuste, la validación estadística, el caso de uso y el registro de cambios respecto a la comparación inicial.

## Estado actual

Los resultados se organizan en subcarpetas paralelas **`2k/`** (muestra inicial congelada de 2.000 juegos) y **`4k/`** (dataset ampliado con los 4.365 juegos elegibles completos):

- Listado oficial de **199.314 juegos** obtenido con `IStoreService/GetAppList`.
- **40.134** juegos únicos con `appdetails` resumidos en `data/processed/appdetails_summary.csv`.
- **4.365 aptos** tras aplicar los filtros (10,9 %).
- **Datasets paralelos (`--dataset {2k,4k}`, por defecto `4k`):**
  - **`2k` (`data/interim/2k/final_sample.csv`):** 2.000 juegos seleccionados al azar con semilla `20261109`.
  - **`4k` (`data/interim/4k/final_sample.csv`):** los **4.365 juegos elegibles** completos (superconjunto estricto de `2k`, sin filtrar por Metacritic).
- **Modelo A (metadatos):**
  - `2k`: Ward, `k=2` (2.000 juegos, 85 variables; silhouette `0,1527`, DB `2,619`).
  - `4k`: **K-Means, `k=2`** (4.365 juegos, 86 variables; silhouette `0,1123`, DB `2,567`, ARI estabilidad `1,000`; persiste `modelo_A.pkl`).
- **Modelo B (metadatos + texto):**
  - `2k`: K-Means, `k=2` (1.942 juegos con ≥10 reseñas, 187 variables; silhouette `0,0542`, DB `4,095`, ARI estabilidad `0,963`).
  - `4k`: **K-Means, `k=2`** (4.236 juegos con ≥10 reseñas y 370.962 reseñas únicas, 188 variables; silhouette `0,0554`, DB `4,048`, ARI estabilidad `0,990`; persiste `modelo_B.pkl`).
- **Comparación A × B (`modelos/<dataset>/comparacion_A_B/`):**
  - `2k`: 1.942 juegos alineados, ARI `-0,0018`.
  - `4k`: **4.236 juegos alineados, ARI `0,0049`** (concordancia ajustada por azar cercana a cero).
- **Validación externa (`modelos/<dataset>/validacion_externa/`):** SteamSpy al **100 %** (4.365/4.365 en `4k`, 2.000/2.000 en `2k`) y Metacritic (**17,0 %** en `4k`, **16,9 %** en `2k`).
- **Experimento controlado de cierre (`modelos/4k/experimento_controlado/`, [docs/experimento_4k.md](docs/experimento_4k.md)):** reajuste común de `A` y `B` sobre los **4.236 juegos** (`ARI = 0,0051`), ablaciones (`A_stats`, `A_texto`), sensibilidad al peso textual (`B_mitad`, `B_doble`), contraste de densidad con `HDBSCAN` (`94,3 %` ruido), validación estadística con corrección de Bonferroni y $\delta$ de Cliff, y caso de uso de posicionamiento con *Left 4 Dead 2* (`appid 550`).
- **Figuras (`modelos/<dataset>/figuras/`):** 6 figuras en `2k` y 7 figuras en `4k` (incluyendo el resumen visual del experimento controlado).

## Requisitos

- Python 3.13 / 3.14 (probado con 3.13.15 y 3.14).
- Dependencias del entorno virtual:

```bash
.venv/bin/pip install requests beautifulsoup4 lxml python-dateutil python-dotenv numpy scipy scikit-learn joblib threadpoolctl matplotlib
```

Estas dependencias se encuentran en `requirements.txt`. Para instalar:

- Windows:

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

- macOS / Linux:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## Configuración

1. Copia la plantilla y rellena la clave:

```bash
cp .env.example .env
```

2. Consigue una Steam Web API key gratuita en

   <https://steamcommunity.com/dev/apikey> y pégala en `.env`:

```text
STEAM_API_KEY=tu_clave_aqui
```

`.env` está en `.gitignore`; `.env.example` sí se sube.

## Estructura

```text
scripts/
  games_ids.py            # lista de appids (IStoreService)
  games_appdetails.py     # descarga appdetails por tandas/shards
  games_reviews.py        # descarga reseñas en inglés (IUserReviewsService)
  appdetails_summary.py   # JSONL raw -> CSV legible
  analyze_candidates.py   # embudo de filtros y cobertura por estrato
  select_sample.py        # fija muestra final en data/interim/<dataset>/final_sample.csv
  eda.py                  # informe exploratorio HTML de la muestra
  modelo_A/               # preparación y clustering con metadatos (--dataset {2k,4k})
  modelo_B/               # preparación de texto y clustering con metadatos + texto (--dataset {2k,4k})
  compare_models.py       # comparación de asignaciones A_sub × B (ARI y tabla cruzada)
  fetch_steamspy.py       # descarga de propietarios estimados (SteamSpy)
  external_validation.py  # validación externa (SteamSpy + Metacritic) por cluster
  experimento_4k.py       # experimento controlado 4K (ablaciones, pesos, HDBSCAN, caso L4D2)
  generate_figures.py     # genera las figuras en modelos/<dataset>/figuras/
data/
  steam_appids.csv        # 199.314 appids
  raw/                    # respuestas de Steam y SteamSpy sin tocar (JSONL)
  interim/
    eligible_candidates.csv
    2k/final_sample.csv   # muestra congelada de 2.000 juegos
    4k/final_sample.csv   # dataset ampliado con los 4.365 juegos elegibles
  processed/
    appdetails_summary.csv
    2k/                   # EDA.html y features procesadas (modelo_A, modelo_B) de 2k
    4k/                   # features procesadas (modelo_A, modelo_B) de 4k
modelos/
  2k/                     # modelo_A, modelo_B, comparacion_A_B, validacion_externa, figuras (2k)
  4k/                     # modelo_A, modelo_B, comparacion_A_B, validacion_externa, experimento_controlado, figuras (4k)
docs/
  Propuesta_Tema_Practica_Final_IAO-1.pdf
  experimento_4k.md       # memoria experimental de cierre 4K y registro de cambios
memoria/
  main.tex                # memoria final del proyecto en LaTeX (UC3M)
  referencias.bib         # bibliografía en formato BibTeX
  main.pdf                # memoria compilada en PDF
```

## Uso

### 1. Listado de appids

```bash
.venv/bin/python scripts/games_ids.py
```

Genera `data/steam_appids.csv`. Tarda unos segundos (4 peticiones).

### 2. Descargar appdetails

Por tandas:

```bash
.venv/bin/python scripts/games_appdetails.py --limit 2000
```

O repartido entre varias personas:

```bash
.venv/bin/python scripts/games_appdetails.py --limit 5000 --shard 1/3
.venv/bin/python scripts/games_appdetails.py --limit 5000 --shard 2/3
.venv/bin/python scripts/games_appdetails.py --limit 5000 --shard 3/3
```

Cada juego tarda ~1,5 s (límite de Steam). El script es reanudable: al
relanzarlo salta los appids ya descargados.

### 3. Generar el CSV resumen

```bash
.venv/bin/python scripts/appdetails_summary.py
```

### 4. Ver filtros y cobertura por estrato

```bash
.venv/bin/python scripts/analyze_candidates.py
```

La tabla muestra el número de juegos aptos por estrato como descripción de
la cobertura; no se aplican cuotas de selección por estrato.

### 5. Selección de muestra (`2k` / `4k`)

Las muestras `data/interim/2k/final_sample.csv` (2.000 juegos, semilla `20261109`) y `data/interim/4k/final_sample.csv` (los 4.365 elegibles completos) ya están fijadas y `scripts/select_sample.py` impide sobrescribirlas por accidente. Todos los scripts posteriores aceptan `--dataset 4k` (por defecto) o `--dataset 2k`.

### 6. Reseñas, Modelos A/B, Comparación y Validación externa

```bash
.venv/bin/python scripts/games_reviews.py --dataset 4k
.venv/bin/python scripts/modelo_A/prepare_features.py --dataset 4k
.venv/bin/python scripts/modelo_A/cluster_metadata.py --dataset 4k
.venv/bin/python scripts/modelo_B/prepare_features.py --dataset 4k
.venv/bin/python scripts/modelo_B/cluster_metadata_text.py --dataset 4k
.venv/bin/python scripts/compare_models.py --dataset 4k
.venv/bin/python scripts/fetch_steamspy.py --dataset 4k
.venv/bin/python scripts/external_validation.py --dataset 4k
```

### 7. Experimento controlado de cierre (4K)

```bash
.venv/bin/python scripts/experimento_4k.py
```

Reproduce desde las características 4K congeladas (sin llamadas a APIs) el reajuste común sobre 4.236 juegos, las ablaciones, la sensibilidad al peso textual, `HDBSCAN`, los contrastes estadísticos con Bonferroni y el caso de uso de *Left 4 Dead 2* en `modelos/4k/experimento_controlado/`.

### 8. Generar figuras para la memoria

```bash
.venv/bin/python scripts/generate_figures.py --dataset 4k
```
## Criterios del dataset
El dataset final se construyó con una **muestra aleatoria de elegibles**, sin
cuotas fijas por estrato. Criterios aplicados:

- Universo: `type = game`, de pago (precio original > 0), lanzado, sin Early
  Access, con metadata mínima y al menos 100 reseñas totales.
- Mercado España (`cc=es`), precios en EUR.
- Semilla de muestreo: `20261109`.
- Metacritic y propietarios (SteamSpy) quedan fuera de la selección y del
  clustering; se reservan para validaciones externas.
- La API de Steam no ofrece un recuento fiable para el intervalo de 50–99
  reseñas; por eso no se utilizó una muestra de contraste en ese rango.
- **No filtrar por Metacritic.** Se guarda como columna y se usa solo después
del clustering, junto con SteamSpy. Los juegos sin nota quedan fuera de las
comparaciones que la requieran, pero sí entran en el clustering.
- Muestras fijadas: 2.000 juegos elegibles seleccionados con semilla `20261109` (`2k`) y el conjunto completo de 4.365 juegos elegibles (`4k`).
  Los estratos de precio/edad describen la cobertura, no determinan el tamaño
  de cada celda.
- Reseñas: se recopilaron hasta 100 reseñas en inglés por juego; el Modelo B
  incluye los juegos con al menos 10 reseñas utilizables.
- Clustering: modelo A (metadatos) y modelo B (metadatos + texto); silhouette,
Davies-Bouldin y estabilidad entre semillas.
- Análisis externo: Metacritic y SteamSpy solo después de fijar los grupos.
Reportar cobertura por cluster y repetir el análisis en el subconjunto con
Metacritic como comprobación de robustez.



## Capas de datos

| Capa | Formato | Uso |
|---|---|---|
| Raw | JSONL | Copia fiel de Steam. Nunca se modifica. |
| Interim | CSV | Candidatos aptos, estrato y muestra final. |
| Processed | CSV | Resúmenes para inspección y análisis. |

El JSONL es la copia de seguridad cara de obtener; los CSV se pueden
regenerar en segundos sin volver a llamar a Steam.

## Seguimiento

El estado y las tareas específicas de cada modelo se mantienen por separado:

- [Modelo A: metadatos](scripts/modelo_A/README.md).
- [Modelo B: metadatos y texto](scripts/modelo_B/README.md).
- [Memoria experimental de cierre 4K](docs/experimento_4k.md).

Tareas generales del proyecto:

- [x] Completar la descarga de metadatos y fijar las muestras `2k` (2.000 juegos, semilla `20261109`) y `4k` (4.365 elegibles completos).
- [x] Extraer reseñas en inglés (hasta 100 por juego) y auditar el umbral de ≥10 reseñas para el Modelo B (1.942 juegos en `2k`; 4.236 juegos y 370.962 reseñas únicas en `4k`).
- [x] **Modelo A (metadatos):** preparación y clustering (`Ward, k=2` en `2k`; `K-Means, k=2`, estabilidad `ARI = 1,000` y `modelo_A.pkl` en `4k`).
- [x] **Modelo B (metadatos + texto):** TF-IDF de reseñas (documento por juego) y descripción, estadísticas de reseñas, SVD y clustering (`K-Means, k=2`, estabilidad `ARI = 0,990` y `modelo_B.pkl` en `4k`).
- [x] **Modelo A_sub y comparación A × B:** `scripts/compare_models.py` (`ARI = -0,0018` en `2k`; `ARI = 0,0049` en `4k`) y reajuste controlado sobre los 4.236 juegos comunes en `scripts/experimento_4k.py` (`ARI = 0,0051`).
- [x] **Ablaciones, sensibilidad y densidad:** evaluación de `A_stats`, `A_texto`, `B_mitad`, `B_doble` y `HDBSCAN` en `modelos/4k/experimento_controlado/`.
- [x] **Validaciones externas y significación estadística:** cobertura al 100 % en SteamSpy y análisis de cobertura/nota de Metacritic con contrastes Mann–Whitney ajustados por Bonferroni y $\delta$ de Cliff.
- [x] **Figuras para la memoria:** generación reproducible en `modelos/<dataset>/figuras/` (selección de `k`, heatmap de perfiles, precio/edad, términos TF-IDF, cruce `A × B`, validación externa y experimento controlado).
- [x] **Caso de uso, limitaciones y conclusiones:** identificación de competidores con *Left 4 Dead 2*, sesgo anglófono, sesgo de cobertura de Metacritic, supuesto de independencia entre franquicias y registro de cambios documentados en [docs/experimento_4k.md](docs/experimento_4k.md).
