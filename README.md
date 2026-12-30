# Avalanche Accident Risk Analysis

ZHAW Data Analytics final project: link **SLF avalanche bulletins**, **IMIS snow-station measurements**, and **EnviDat accident records** to study how accident probability varies by danger level, region and weekend vs. weekday — and whether measured snow/weather data improve prediction beyond the bulletin.

## Research question

> How does the probability of an avalanche accident differ between forecasted danger levels, regions and weekends vs. weekdays, and do measured snow and weather data improve the prediction of accident days beyond the official avalanche bulletin?

## Setup

Requires Python 3.12 (`.python-version`). With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # Windows
# uv pip install --python .venv/bin/python -r requirements.txt         # macOS / Linux
```

Or with plain `venv` + `pip`:

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows  (source .venv/bin/activate on macOS / Linux)
pip install -r requirements.txt
```

### Run the pipeline

```bash
python scripts/run_pipeline.py            # download -> integrate -> SQLite
python scripts/run_pipeline.py --help     # all options (--skip-download, --no-weather, --db)
```

Raw downloads are cached under `data/raw/`, integrated tables are written to
`data/processed/` (Parquet + `avalanche.sqlite`) together with
`integration_log.json`, which documents records lost or gained at each join.

### PostgreSQL (optional)

SQLite is the default and needs no setup. To use PostgreSQL instead, start a local
server on port **5433** with an empty database `avalanche`, using one of these variants.

**Native installation:** install PostgreSQL 17 from
[postgresql.org](https://www.postgresql.org/download/), set the port to 5433 in the
installer and choose a password for the user `postgres`. Then, in PowerShell:

```powershell
$env:PGPASSWORD = "<your password>"      # only for this terminal session
& "C:\Program Files\PostgreSQL\17\bin\createdb.exe" -h localhost -p 5433 -U postgres avalanche
```

On macOS / Linux use `export PGPASSWORD=...` and `createdb` with the same options.

**Docker:** the container is reachable from this computer only, so it runs without a password:

```bash
docker run -d --name avalanche-pg -p 127.0.0.1:5433:5432 -e POSTGRES_DB=avalanche -e POSTGRES_HOST_AUTH_METHOD=trust postgres:17
```

**Load and query** (from the same terminal):

```bash
python scripts/run_pipeline.py --skip-download --db postgres
jupyter notebook notebooks/04_postgresql.ipynb
```

The default connection is `postgresql+psycopg2://postgres@localhost:5433/avalanche`. Set
`AVALANCHE_POSTGRES_URL` to use another user, host or database. Do not write a password
into the code or the notebook; `PGPASSWORD` or a
[pgpass file](https://www.postgresql.org/docs/current/libpq-pgpass.html) is picked up
automatically. Every load rebuilds all tables in one transaction, so it can be repeated.

## Data sources (collected by the group)

The data collection modules are located in `src/collect/`.
Each module is responsible for retrieving, caching, parsing and
standardizing data from its respective external data source.

| Python file | Data source | Purpose |
|-------------|-------------|---------|
| `accidents.py` | SLF / EnviDat CSV | Collects historical Swiss avalanche accident records since 1970, including accident locations, reported danger levels, terrain characteristics, activities and casualties. |
| `bulletin.py` | EAWS JSON archive / SLF live API | Collects historical and live avalanche bulletins, including regional danger levels, avalanche problems, critical slope aspects and elevation boundaries. |
| `holidays.py` | OpenHolidays API | Collects Swiss public holidays as an additional indicator of recreational activity and potential avalanche exposure. |
| `imis.py` | SLF IMIS Measurement API / Data Archive | Collects snow station metadata, snow depth, new snow, air temperature and wind measurements. Aggregates historical measurements into daily station-level features. |
| `regions.py` | EAWS GeoJSON | Collects Swiss avalanche warning region geometries, extracts major region identifiers and calculates geographical centroids for spatial analysis. |
| `weather.py` | Open-Meteo Archive API | Collects historical daily weather data for warning region centroids, including temperature, precipitation, snowfall, wind speed and sunshine duration. |

### Supporting utilities

| Python file | Purpose |
|-------------|---------|
| `http_utils.py` | Provides shared HTTP utilities for downloading, caching and retrying external data requests. |
| `src/paths.py` | Defines centralized project paths, storage directories, study periods and avalanche danger level mappings. |

### Data collection approach

- Automated data retrieval from external APIs and downloadable datasets.
- Local caching to reduce redundant downloads and API requests.
- Standardization of column names, data types and date formats.
- Handling of missing values and unavailable data sources.
- Temporal aggregation of weather and snow measurements.
- Spatial processing of geographical coordinates and warning regions.
- Storage of raw data in CSV, JSON and GeoJSON formats.
- Storage of processed features in Parquet format.