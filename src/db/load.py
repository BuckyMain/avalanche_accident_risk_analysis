"""Load cleaned tables into SQLite and/or PostgreSQL."""
from __future__ import annotations

import re
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import Integer, create_engine, inspect, text

from src.paths import POSTGRES_URL, SQLITE_PATH, SQLITE_URL, SRC

SCHEMA_PATH = SRC / "db" / "schema.sql"

# Columns that are left out on purpose because the database already has them:
# weather_day: major_region and its mean centroid follow from ``regions``;
# region_day: bulletin metadata is stored in ``bulletin_region_day``.
REDUNDANT_COLUMNS = {
    "weather_day": ["major_region", "lat", "lon"],
    "region_day": ["bulletin_id", "publication_time"],
}


def get_engine(kind: str = "sqlite"):
    if kind == "sqlite":
        SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(SQLITE_URL)
    if kind == "postgres":
        return create_engine(POSTGRES_URL)
    raise ValueError(f"Unknown engine kind: {kind}")


@contextmanager
def _transaction(kind: str):
    """Yield a connection whose whole block, including DDL, is atomic."""
    engine = get_engine(kind)
    try:
        with engine.begin() as conn:
            if kind == "sqlite":
                # sqlite3 only opens a transaction before DML, so DROP/CREATE
                # would be committed immediately without an explicit BEGIN.
                conn.exec_driver_sql("BEGIN")
            yield conn
    finally:
        engine.dispose()


def _schema_statements() -> dict[str, list[str]]:
    """Map each table in schema.sql to its CREATE TABLE/INDEX statements."""
    # Remove comments first, they may contain semicolons.
    sql = re.sub(r"--[^\n]*", "", SCHEMA_PATH.read_text(encoding="utf-8"))
    statements: dict[str, list[str]] = {}
    for stmt in filter(None, (part.strip() for part in sql.split(";"))):
        match = re.match(
            r"CREATE\s+(?:TABLE|INDEX\s+IF\s+NOT\s+EXISTS\s+\w+\s+ON)\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)",
            stmt,
            flags=re.IGNORECASE,
        )
        if match is None:
            raise ValueError(f"Unsupported statement in {SCHEMA_PATH.name}: {stmt[:60]}")
        statements.setdefault(match.group(1), []).append(stmt)
    return statements


def _create_table(conn, name: str, statements: list[str], reset: bool = False) -> None:
    if reset:
        conn.exec_driver_sql(f"DROP TABLE IF EXISTS {name}")
    for stmt in statements:
        conn.exec_driver_sql(stmt)


def init_schema(kind: str = "sqlite") -> None:
    """Create missing tables and indexes; existing tables are left as they are."""
    with _transaction(kind) as conn:
        for name, statements in _schema_statements().items():
            _create_table(conn, name, statements)


def _dates_to_objects(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with datetime columns as plain dates (missing = None)."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            dates = out[col].dt.date.astype(object)
            out[col] = dates.where(out[col].notna(), None)
    return out


def _to_integer(values: pd.Series, name: str) -> pd.Series:
    """Convert booleans and floats with gaps to nullable integers (0/1, NULL)."""
    try:
        if values.dtype == object:
            # Booleans with gaps arrive as object columns.
            values = pd.to_numeric(values.replace({True: 1, False: 0}))
        return values.astype("Int64")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column {name}.{values.name} is INTEGER but holds other values: {exc}") from exc


def _append(conn, df: pd.DataFrame, name: str) -> int:
    """Append a DataFrame to an existing schema table."""
    if df is None or df.empty:
        return 0
    types = {col["name"]: col["type"] for col in inspect(conn).get_columns(name)}
    out = df.drop(columns=REDUNDANT_COLUMNS.get(name, []), errors="ignore")
    unknown = [col for col in out.columns if col not in types]
    if unknown:
        raise ValueError(
            f"Columns {unknown} of '{name}' are not in the schema; "
            "add them to schema.sql or to REDUNDANT_COLUMNS"
        )
    out = _dates_to_objects(out)
    for col in out.columns:
        if isinstance(types[col], Integer):
            out[col] = _to_integer(out[col], name)
    if name == "bulletin_problem" and "id" not in out.columns:
        # Explicit running number works the same in SQLite and PostgreSQL.
        last = conn.exec_driver_sql("SELECT COALESCE(MAX(id), 0) FROM bulletin_problem").scalar()
        out.insert(0, "id", range(last + 1, last + 1 + len(out)))
    _insert(conn, out, name, "append")
    return len(out)


def _insert(conn, df: pd.DataFrame, name: str, if_exists: str) -> None:
    # No method="multi": sqlite3 is much faster with a plain executemany, and
    # SQLAlchemy already batches it into multi-row INSERTs for psycopg2.
    df.to_sql(name, conn, if_exists=if_exists, index=False, chunksize=10_000)


def write_table(
    df: pd.DataFrame,
    name: str,
    kind: str = "sqlite",
    if_exists: str = "replace",
) -> int:
    """Write one table; tables from schema.sql always keep their schema."""
    if df is None or df.empty:
        return 0
    statements = _schema_statements().get(name)
    with _transaction(kind) as conn:
        if statements is None:
            _insert(conn, _dates_to_objects(df), name, if_exists)
            return len(df)
        if if_exists not in ("fail", "replace", "append"):
            raise ValueError(f"Invalid if_exists: {if_exists}")
        if if_exists == "fail" and inspect(conn).has_table(name):
            raise ValueError(f"Table '{name}' already exists")
        _create_table(conn, name, statements, reset=if_exists == "replace")
        return _append(conn, df, name)


def load_all(tables: dict[str, pd.DataFrame], kind: str = "sqlite") -> dict[str, int]:
    """Rebuild every schema table from ``tables`` and return the row counts.

    The tables are dropped and recreated, because CREATE TABLE IF NOT EXISTS
    does not repair outdated ones and all rows are reproducible. Everything
    runs in one transaction: on an error the previous content stays. Entries
    that are not schema tables (e.g. ``log``) are ignored.
    """
    schema = _schema_statements()
    missing = [name for name in schema if name not in tables]
    if missing:
        raise ValueError(f"Missing tables: {missing}")
    with _transaction(kind) as conn:
        for name, statements in schema.items():
            _create_table(conn, name, statements, reset=True)
        return {name: _append(conn, tables[name], name) for name in schema}


def run_sql(sql: str, kind: str = "sqlite", params: dict | None = None) -> pd.DataFrame:
    engine = get_engine(kind)
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})
