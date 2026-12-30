"""End-to-end pipeline: collect -> integrate -> load into SQLite.

Usage (from the project root, inside the virtual environment):

    python scripts/run_pipeline.py                 # full run with cached downloads
    python scripts/run_pipeline.py --skip-download # reuse local raw files only
    python scripts/run_pipeline.py --no-weather    # skip the Open-Meteo requests
    python scripts/run_pipeline.py --db postgres   # load into PostgreSQL instead

Every step is idempotent: downloads are cached under ``data/raw`` and the
integration rewrites ``data/processed``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Make ``src`` importable when the script is started from anywhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.integrate import INTEGRATION_LOG, build_integrated_tables  # noqa: E402
from src.collect.bulletin import download_bulletin_range  # noqa: E402
from src.db.load import load_all, run_sql  # noqa: E402
from src.paths import BULLETIN_START, STUDY_END  # noqa: E402

# Example query, also serves as a smoke test of the loaded database.
ACCIDENT_RATE_SQL = """
SELECT danger_level,
       COUNT(*) AS region_days,
       SUM(accident_occurred) AS accident_days,
       ROUND(100.0 * SUM(accident_occurred) / COUNT(*), 3) AS accident_rate_pct
FROM region_day
GROUP BY danger_level
ORDER BY danger_level
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=BULLETIN_START, help="first bulletin day (YYYY-MM-DD)")
    parser.add_argument("--end", default=STUDY_END, help="last bulletin day (YYYY-MM-DD)")
    parser.add_argument("--skip-download", action="store_true", help="do not fetch bulletin archive files")
    parser.add_argument("--no-weather", action="store_true", help="skip Open-Meteo requests, reuse cache")
    parser.add_argument("--db", choices=["sqlite", "postgres", "none"], default="sqlite", help="target database")
    return parser.parse_args(argv)


def step(title: str):
    print(f"\n=== {title} ===", flush=True)
    return time.perf_counter()


def done(t0: float) -> None:
    print(f"    ({time.perf_counter() - t0:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.skip_download:
        t0 = step(f"1/3 Download bulletin archive {args.start} .. {args.end}")
        stats = download_bulletin_range(start=args.start, end=args.end)
        print(f"    bulletins ok={stats['ok']} missing={stats['missing']}")
        done(t0)
    else:
        print("\n=== 1/3 Download skipped (--skip-download) ===")

    t0 = step("2/3 Integrate sources into region-day fact table")
    tables = build_integrated_tables(start=args.start, end=args.end, fetch_weather=not args.no_weather)
    log = json.loads(INTEGRATION_LOG.read_text())
    for key, value in log.items():
        print(f"    {key:<32} {value}")
    done(t0)

    if args.db == "none":
        print("\n=== 3/3 Database load skipped (--db none) ===")
        return 0

    t0 = step(f"3/3 Load tables into {args.db}")
    for name, n in load_all(tables, args.db).items():
        print(f"    {name:<22} {n:>8} rows")
    done(t0)

    print("\nAccident rate per danger level (region-days with at least one accident):")
    print(run_sql(ACCIDENT_RATE_SQL, args.db).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
