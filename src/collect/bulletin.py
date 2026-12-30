"""Collect SLF / EAWS avalanche bulletins (archive + live).

The archive contains three generations of the bulletin format:

- 2021-12-01 to 2022-04-19: aspects and elevation belong to the danger
  rating. Days with a morning and an afternoon map list each region twice.
- 2022-04-20 to 2023-04-30: aspects, elevation and (from 2022/23) the danger
  level detail are stored in ``customData``. In April 2022 regions use the key
  ``regionId`` and ratings may be split into ``earlier`` and ``later``. In
  2022/23 days with separate dry and wet bulletins list each region twice.
- From 2023/24: aspects and elevation belong to each avalanche problem.

Not available in the source and therefore left empty: problem types
(``problem_types`` is "" and ``n_problems`` is 0) and ``danger_subdivision``
for the whole winter 2021/22, as well as aspects and elevation per individual
avalanche problem in 2022/23.
"""

# Postpone the evaluation of type annotations
from __future__ import annotations

import json
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.collect.http_utils import get_bytes, get_json
from src.paths import LIVE, RAW, BULLETIN_START, STUDY_END, DANGER_MAP

# API endpoints for historical and live avalanche bulletins.
ARCHIVE_TMPL = (
    "https://static.avalanche.report/eaws_bulletins/{d}/{d}-CH.json"
)
LIVE_URL = "https://aws.slf.ch/api/bulletin/caaml/en/json"

# Local storage directories for historical and live bulletin files.
ARCHIVE_DIR = RAW / "bulletin"
LIVE_DIR = LIVE / "bulletin"

# Slope aspects in clockwise order.
ASPECTS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# Danger level details of 2022/23 mapped to the subdivision labels
# used from 2023/24 onwards.
LEVEL_DETAIL_MAP = {
    "LEVDET_MINUS": "minus",
    "LEVDET_NEUTRAL": "neutral",
    "LEVDET_PLUS": "plus",
}


def _daterange(start: str, end: str) -> Iterable[date]:
    """Generate all dates within an inclusive date range."""

    # Convert the input strings into date objects.
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()

    # Iterate through the date range one day at a time.
    cur = s
    while cur <= e:
        yield cur
        cur += timedelta(days=1)


def archive_path(day: date | str) -> Path:
    """Return the local archive file path for a specific date."""

    d = day if isinstance(day, str) else day.isoformat()
    return ARCHIVE_DIR / f"{d}-CH.json"


def download_bulletin_day(day: date | str, force: bool = False) -> Path | None:
    """Download and cache the historical bulletin for a specific date."""

    d = day if isinstance(day, str) else day.isoformat()
    path = archive_path(d)

    # Reuse the existing file unless a new download is requested.
    if path.exists() and not force:
        return path

    # Construct the archive URL for the requested date.
    url = ARCHIVE_TMPL.format(d=d)
    try:
        get_bytes(url, cache_path=path, force=force, timeout=30, retries=2)
        return path
    except Exception:
        return None


def download_bulletin_range(
    start: str = BULLETIN_START,
    end: str = STUDY_END,
    force: bool = False,
) -> dict:
    """Download historical bulletins and return download statistics."""

    ok, missing = 0, 0
    for day in _daterange(start, end):

        # Restrict collection to the winter season (October–April)
        # to reduce the amount of downloaded data.
        if day.month not in {10, 11, 12, 1, 2, 3, 4}:
            continue

        # Track successful and failed downloads.
        result = download_bulletin_day(day, force=force)
        if result is None:
            missing += 1
        else:
            ok += 1
    return {"ok": ok, "missing": missing}


def download_live_bulletin(force: bool = False) -> Path:
    """Download the current SLF avalanche bulletin."""

    # Store the live bulletin using the current date as its filename.
    today = date.today().isoformat()
    path = LIVE_DIR / f"{today}-CH.json"
    get_bytes(LIVE_URL, cache_path=path, force=force, timeout=30)
    return path


def _parse_elevation(elev: dict | None) -> tuple[float | None, float | None]:
    """Extract and normalize lower and upper elevation boundaries."""

    # Missing elevation information represents undefined boundaries.
    if not elev:
        return None, None
    lower = elev.get("lowerBound")
    upper = elev.get("upperBound")

    # Convert the lower boundary into a numeric value.
    # Invalid or missing values are represented by None.
    try:
        lower = float(lower) if lower not in (None, "") else None
    except (TypeError, ValueError):
        lower = None

    # Apply the same normalization to the upper boundary.
    try:
        upper = float(upper) if upper not in (None, "") else None
    except (TypeError, ValueError):
        upper = None
    return lower, upper


def _parse_legacy_location(
    bulletin: dict,
    rating: dict,
) -> tuple[list[str], float | None, float | None]:
    """Extract critical aspects and elevation from the formats before 2023/24."""

    # Until 2022-04-19 the location is part of the danger rating.
    aspects = rating.get("aspect")
    elevation = rating.get("elevation")

    # Afterwards it is part of the custom data, stored under "SLF" or,
    # from 2022-12-08 to 2022-12-11, under "CH".
    custom = bulletin.get("customData")
    if isinstance(custom, dict):
        for provider in ("SLF", "CH"):
            location = (custom.get(provider) or {}).get("avalancheProneLocation")
            if location:
                aspects = location.get("aspects")
                elevation = location.get("elevation")
                break

    # Expand a clockwise range such as NW to E into single aspects.
    if isinstance(aspects, dict):
        first = ASPECTS.index(aspects["from"])
        steps = (ASPECTS.index(aspects["to"]) - first) % len(ASPECTS)
        aspects = [ASPECTS[(first + i) % len(ASPECTS)] for i in range(steps + 1)]

    # April 2022 provides only the altitude above which the danger applies.
    if isinstance(elevation, str):
        elevation = {"lowerBound": elevation}

    # 2022/23 combines an altitude with an indicator. "ALL" has no altitude
    # and results in undefined boundaries.
    elif elevation and "indicator" in elevation:
        bound = {"ABOVE": "lowerBound", "BELOW": "upperBound"}.get(
            elevation["indicator"]
        )
        elevation = {bound: elevation.get("altitude")} if bound else None

    lower, upper = _parse_elevation(elevation)
    return aspects or [], lower, upper


def _parse_subdivision(bulletin: dict, rating: dict) -> str | None:
    """Extract the danger level subdivision (minus, neutral or plus)."""

    # From 2023/24 the subdivision is part of the danger rating.
    custom = rating.get("customData")
    if isinstance(custom, dict) and custom:
        return (custom.get("CH") or {}).get("subdivision")

    # In 2022/23 it is part of the bulletin's custom data.
    custom = bulletin.get("customData")
    if not isinstance(custom, dict):
        return None
    detail = (custom.get("SLF") or {}).get("dangerLevelDetail") or (
        (custom.get("CH") or {}).get("dangerlevel") or {}
    ).get("level_detail")
    return LEVEL_DETAIL_MAP.get(detail)


def _danger_level(rating: dict) -> int:
    """Return the numeric danger level of a rating, or 0 if unknown."""

    return DANGER_MAP.get((rating.get("mainValue") or "").lower(), 0)


def _merge_region_day(parts: list[dict]) -> dict:
    """Combine all bulletins covering the same region on the same day.

    The bulletin with the highest danger level determines the danger level.
    Problem types, aspects and elevations are combined across all bulletins.
    """

    # The first bulletin is retained if several share the highest level.
    top = max(parts, key=lambda p: p["danger_level"] or 0)

    # Wet-snow ratings have no subdivision. Use the one of another
    # bulletin with the same danger level if available.
    subdivision = next(
        (
            p["danger_subdivision"]
            for p in parts
            if p["danger_level"] == top["danger_level"] and p["danger_subdivision"]
        ),
        None,
    )

    problem_types = sorted(set().union(*(p["problem_types"] for p in parts)))
    aspects = sorted(set().union(*(p["aspects"] for p in parts)))
    lowers = [lo for p in parts for lo in p["elev_lowers"]]
    uppers = [up for p in parts for up in p["elev_uppers"]]

    return {
        "bulletin_id": top["bulletin_id"],
        "danger_level": top["danger_level"],
        "danger_label": top["danger_label"],
        "danger_subdivision": subdivision,
        "n_problems": len(problem_types),
        "problem_types": "|".join(problem_types),
        "critical_aspects": "|".join(aspects),

        # A missing boundary represents an open-ended elevation range.
        # Example: above 2400 m has no upper boundary.
        "critical_elev_min": min(lowers) if lowers else None,
        "critical_elev_max": max(uppers) if uppers else None,
        "publication_time": top["publication_time"],
    }


def parse_bulletin_file(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one bulletin JSON into region-day and problem tables.

    The danger level is the highest level of the day across all danger ratings
    and all bulletins covering a region. This includes ratings that only apply
    later in the day, such as wet-snow avalanches in the afternoon.
    """

    # Load the raw bulletin data from the local JSON file.
    data = json.loads(path.read_text(encoding="utf-8"))
    bulletins = data.get("bulletins") or []

    # Store the bulletins of each region and individual
    # avalanche problems in separate collections.
    region_parts: dict[str, list[dict]] = {}
    problem_rows: list[dict] = []

    # Infer the bulletin date from the filename.
    # Fall back to the bulletin's validity period if necessary.
    stem = path.name.replace("-CH.json", "")
    try:
        bulletin_date = datetime.strptime(stem, "%Y-%m-%d").date()
    except ValueError:
        bulletin_date = None

    # Process each bulletin contained in the JSON file.
    for b in bulletins:
        valid = b.get("validTime") or {}
        start_time = valid.get("startTime")

        # Extract the date from the validity timestamp if the
        # filename does not contain a valid date.
        if bulletin_date is None and start_time:
            bulletin_date = datetime.fromisoformat(
                start_time.replace("Z", "+00:00")
            ).date()

        # Extract the avalanche danger ratings.
        danger_ratings = b.get("dangerRatings") or []

        # Use the highest rating of the day.
        # Prefer the all-day rating if several share the highest level.
        rating = max(
            danger_ratings,
            key=lambda r: (_danger_level(r), r.get("validTimePeriod") == "all_day"),
            default={},
        )

        # Convert the textual danger rating into its numeric level.
        main_value = (rating.get("mainValue") or "").lower()
        danger_level = DANGER_MAP.get(main_value)

        # Extract all reported avalanche problems.
        problems = b.get("avalancheProblems") or []

        # Collect unique problem types.
        problem_types = {p.get("problemType") for p in problems if p.get("problemType")}

        # Collect critical slope aspects and elevation boundaries
        # across all avalanche problems in the bulletin. Older formats
        # provide a single location for the entire bulletin instead.
        legacy_aspects, lo, up = _parse_legacy_location(b, rating)
        all_aspects: set[str] = set(legacy_aspects)
        elev_lowers: list[float] = [lo] if lo is not None else []
        elev_uppers: list[float] = [up] if up is not None else []

        for p in problems:

            # Use a set to prevent duplicate slope aspects.
            for a in p.get("aspects") or []:
                all_aspects.add(a)

            # Extract the elevation boundaries of the current problem.
            lo, up = _parse_elevation(p.get("elevation"))
            if lo is not None:
                elev_lowers.append(lo)
            if up is not None:
                elev_uppers.append(up)

        part = {
            "bulletin_id": b.get("bulletinID"),
            "danger_level": danger_level,
            "danger_label": main_value,
            "danger_subdivision": _parse_subdivision(b, rating),
            "problem_types": problem_types,
            "aspects": all_aspects,
            "elev_lowers": elev_lowers,
            "elev_uppers": elev_uppers,
            "publication_time": b.get("publicationTime"),
        }

        # A single bulletin can apply to multiple warning regions.
        # Assign it to each affected region.
        for region in b.get("regions") or []:
            region_id = (
                region.get("regionID") or region.get("regionId") or region.get("id")
            )

            # Skip regions without a valid identifier.
            if not region_id:
                continue

            region_parts.setdefault(region_id, []).append(part)

            # Create a detailed record for every avalanche problem
            # associated with the current region.
            for p in problems:
                lo, up = _parse_elevation(p.get("elevation"))

                problem_rows.append(
                    {
                        "date": bulletin_date,
                        "region_id": region_id,
                        "bulletin_id": b.get("bulletinID"),
                        "problem_type": p.get("problemType"),
                        "aspects": "|".join(p.get("aspects") or []),
                        "elev_min": lo,
                        "elev_max": up,
                        "valid_time_period": p.get("validTimePeriod"),
                    }
                )

    # Create exactly one aggregated record per region and day.
    region_rows = [
        {"date": bulletin_date, "region_id": region_id, **_merge_region_day(parts)}
        for region_id, parts in region_parts.items()
    ]

    # Convert the collected records into pandas DataFrames.
    region_df = pd.DataFrame(region_rows)
    problem_df = pd.DataFrame(problem_rows)

    if not region_df.empty:
        # Normalize the date column for filtering and analysis.
        region_df["date"] = pd.to_datetime(region_df["date"])

    if not problem_df.empty:
        # Normalize dates while retaining individual problem records.
        problem_df["date"] = pd.to_datetime(problem_df["date"])

    return region_df, problem_df


def load_bulletin_tables(
    start: str = BULLETIN_START,
    end: str = STUDY_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and combine historical bulletin data for the given date range."""

    # Collect individual DataFrames before concatenating them.
    region_parts: list[pd.DataFrame] = []
    problem_parts: list[pd.DataFrame] = []

    # Record files that cannot be parsed or contain no regions.
    skipped: list[str] = []

    for day in _daterange(start, end):
        # Only process dates within the defined winter season.
        if day.month not in {10, 11, 12, 1, 2, 3, 4}:
            continue
        path = archive_path(day)

        # Skip dates for which no local bulletin file exists.
        if not path.exists():
            continue

        try:
            rdf, pdf = parse_bulletin_file(path)
        except Exception as exc:
            # Skip malformed or unreadable files without
            # interrupting the entire data loading process.
            skipped.append(f"{path.name} ({type(exc).__name__})")
            continue
        if rdf.empty:
            skipped.append(f"{path.name} (no regions)")

        # Only collect DataFrames that contain actual records.
        if not rdf.empty:
            region_parts.append(rdf)
        if not pdf.empty:
            problem_parts.append(pdf)

    if skipped:
        warnings.warn(
            f"Skipped {len(skipped)} bulletin file(s): {', '.join(skipped)}",
            stacklevel=2,
        )

    # Combine all regional bulletin records into a single DataFrame.
    region_df = (
        pd.concat(region_parts, ignore_index=True)
        if region_parts
        else pd.DataFrame()
    )

    # Combine all individual avalanche problem records.
    problem_df = (
        pd.concat(problem_parts, ignore_index=True)
        if problem_parts
        else pd.DataFrame()
    )
    return region_df, problem_df


def load_live_bulletin_json(path: Path | None = None) -> dict:
    """Load the raw JSON data of a live avalanche bulletin."""

    # Download the current bulletin if no local file is provided.
    if path is None:
        path = download_live_bulletin()
    return json.loads(path.read_text(encoding="utf-8"))
