"""Exploratory analysis: accident-day rates and core Kennzahlen plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from statsmodels.stats.proportion import proportion_confint

from src.paths import FIGURES, PROCESSED

# Descriptive names of the first digit of the warning region ID.
MAJOR_REGIONS = {
    "1": "1 Western & Bernese Alps",
    "2": "2 Central Switzerland",
    "3": "3 Glarus & Alpstein",
    "4": "4 Valais",
    "5": "5 North & Central Grisons",
    "6": "6 Ticino & Moesa",
    "7": "7 Engadine & southern valleys",
    "8": "8 Jura",
}
MONTHS = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr"}
CORE_MONTHS = ["Dec", "Jan", "Feb", "Mar", "Apr"]
ASPECTS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
ELEVATION_BINS = [0, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 5000]

# Rates based on less than this are marked as uncertain.
MIN_EVENTS = 10
MIN_REGION_DAYS = 1000

# Colour-blind safe colours: single-hue ramps for ordered values, two hues
# for groups.
LEVEL_COLORS = {1: "#84b9f3", 2: "#338ced", 3: "#1b64be", 4: "#0e3d7e"}
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#9dc8f7", "#338ced", "#0e3d7e"]
)
SOURCE = "Source: SLF/EAWS bulletin archive, EnviDat avalanche accidents, 2021/22-2024/25"
SOURCE_SNOW = SOURCE + ", SLF IMIS, Open-Meteo"


def accident_rate_by(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Compute accident-day rates grouped by one or more columns.

    Groups ``region_day`` rows by ``by`` and returns:

    - ``n_region_days``: number of region-day observations
    - ``n_accident_days``: sum of ``accident_occurred``
    - ``rate``: accident days / region-days
    """

    g = (
        df.groupby(by, dropna=False)
        .agg(
            n_region_days=("accident_occurred", "size"),
            n_accident_days=("accident_occurred", "sum"),
        )
        .reset_index()
    )
    g["rate"] = g["n_accident_days"] / g["n_region_days"]
    return g


def kennzahlen_summaries(
    df: pd.DataFrame,
    *,
    top_n_regions: int = 10,
    print_tables: bool = True,
) -> dict[str, pd.DataFrame]:
    """Required first-slice Kennzahlen from ``region_day``.

    Returns rate tables for danger level, weekend vs weekday, and the
    top ``top_n_regions`` major regions by accident-day rate.
    """

    by_danger = accident_rate_by(
        df.dropna(subset=["danger_level"]),
        "danger_level",
    ).sort_values("danger_level")

    by_weekend = accident_rate_by(df, "is_weekend").sort_values("is_weekend")

    by_major = (
        accident_rate_by(df.dropna(subset=["major_region"]), "major_region")
        .sort_values("rate", ascending=False)
        .head(top_n_regions)
        .reset_index(drop=True)
    )

    summaries = {
        "by_danger_level": by_danger,
        "by_is_weekend": by_weekend,
        "by_major_region_top": by_major,
    }

    if print_tables:
        print("=== Rate by danger_level ===")
        print(by_danger.to_string(index=False))
        print("\n=== Rate by is_weekend ===")
        print(by_weekend.to_string(index=False))
        print(f"\n=== Top {top_n_regions} rates by major_region ===")
        print(by_major.to_string(index=False))

    return summaries


def plot_rate_by_danger(df: pd.DataFrame, out: Path | None = None) -> Path:
    """Bar chart: accident-day rate vs forecast danger level."""

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = out or FIGURES / "eda_rate_by_danger.png"

    rates = accident_rate_by(
        df.dropna(subset=["danger_level"]),
        "danger_level",
    ).sort_values("danger_level")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        rates["danger_level"].astype(int).astype(str),
        rates["rate"],
        color="#c0392b",
    )
    ax.set_xlabel("Danger level")
    ax.set_ylabel("Accident-day rate")
    ax.set_title("Accident probability per region-day by danger level")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_weekend_effect(df: pd.DataFrame, out: Path | None = None) -> Path:
    """Line chart: weekday vs weekend accident-day rate by danger level."""

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = out or FIGURES / "eda_weekend_effect.png"

    rates = accident_rate_by(
        df.dropna(subset=["danger_level"]),
        ["danger_level", "is_weekend"],
    ).sort_values(["is_weekend", "danger_level"])

    fig, ax = plt.subplots(figsize=(8, 4))
    for weekend, label, color in [
        (0, "Weekday", "#2980b9"),
        (1, "Weekend", "#e67e22"),
    ]:
        sub = rates[rates["is_weekend"] == weekend]
        ax.plot(
            sub["danger_level"],
            sub["rate"],
            marker="o",
            label=label,
            color=color,
        )
    ax.set_xlabel("Danger level")
    ax.set_ylabel("Accident-day rate")
    ax.set_title("Weekend vs weekday accident rate by danger level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_kennzahlen(
    region_day: pd.DataFrame | None = None,
    *,
    top_n_regions: int = 10,
) -> dict[str, pd.DataFrame]:
    """Load ``region_day``, print Kennzahlen, and write the two core plots."""

    if region_day is None:
        path = PROCESSED / "region_day.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run src.analysis.integrate.build_integrated_tables first."
            )
        region_day = pd.read_parquet(path)

    summaries = kennzahlen_summaries(
        region_day,
        top_n_regions=top_n_regions,
        print_tables=True,
    )
    danger_path = plot_rate_by_danger(region_day)
    weekend_path = plot_weekend_effect(region_day)
    print(f"\nWrote {danger_path}")
    print(f"Wrote {weekend_path}")
    return summaries


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``winter`` (hydrological year, starting in October) and ``month``."""

    df = df.copy()
    date = pd.to_datetime(df["date"])
    start = date.dt.year - (date.dt.month < 10)
    df["winter"] = start.astype(str) + "/" + ((start + 1) % 100).astype(str)
    df["month"] = pd.Categorical(
        date.dt.month.map(MONTHS), categories=list(MONTHS.values()), ordered=True
    )
    return df


def load_eda_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``region_day`` and ``accidents`` prepared for the analysis.

    Problem types and subdivision are set to missing for 2021/22, where the
    source does not provide them. Accidents receive the bulletin danger level
    of their region-day; ``has_bulletin`` is False if there is none.
    """

    rd = add_calendar(pd.read_parquet(PROCESSED / "region_day.parquet"))
    rd["major_name"] = rd["major_region"].map(MAJOR_REGIONS)
    unknown = rd["winter"] == "2021/22"
    rd["n_problems"] = rd["n_problems"].astype(float).mask(unknown)
    rd["problem_types"] = rd["problem_types"].mask(unknown)
    rd["critical_aspects"] = rd["critical_aspects"].replace("", np.nan)

    acc = add_calendar(pd.read_parquet(PROCESSED / "accidents.parquet"))
    keys = ["date", "region_id"]
    acc = acc.merge(
        rd[keys + ["danger_level", "major_name", "is_weekend"]],
        on=keys, how="left", validate="many_to_one",
    )
    acc["danger_level"] = acc["danger_level"].astype("Int64")
    acc["has_bulletin"] = acc["danger_level"].notna()
    acc["aspect"] = pd.Categorical(acc["aspect"], categories=ASPECTS, ordered=True)
    acc["elevation_band"] = pd.cut(
        acc["elevation"], ELEVATION_BINS, right=False,
        labels=["< 1800"]
        + [f"{a}-{b - 1}" for a, b in zip(ELEVATION_BINS[1:-2], ELEVATION_BINS[2:-1])]
        + [">= 3000"],
    )
    return rd, acc


def missing_share(df: pd.DataFrame, by: str = "winter") -> pd.DataFrame:
    """Share of missing values per column, overall and per group in percent."""

    cols = [c for c in df.columns if c != by]
    out = df[cols].isna().groupby(df[by]).mean().T
    out.insert(0, "overall", df[cols].isna().mean())
    return (out[out["overall"] > 0] * 100).sort_values("overall", ascending=False)


def rate_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Accident-day rates with Wilson 95% intervals and a reliability note.

    The intervals treat region-days as independent. Neighbouring regions and
    consecutive days are correlated, so the true uncertainty is larger.
    """

    t = accident_rate_by(df, by)
    t = t[t["n_region_days"] > 0].reset_index(drop=True)
    t["ci_low"], t["ci_high"] = proportion_confint(
        t["n_accident_days"], t["n_region_days"], method="wilson"
    )
    t["note"] = np.select(
        [
            t["n_accident_days"] == 0,
            t["n_region_days"] < MIN_REGION_DAYS,
            t["n_accident_days"] < MIN_EVENTS,
        ],
        ["no accidents", "few region-days", "few accidents"],
        default="",
    )
    return t


def format_rates(t: pd.DataFrame) -> pd.DataFrame:
    """Rate table with rate and interval in percent for display."""

    out = t.drop(columns=["rate", "ci_low", "ci_high", "note"])
    out["rate_%"] = (t["rate"] * 100).round(2)
    out["ci95_%"] = [
        f"{lo * 100:.2f}-{hi * 100:.2f}" for lo, hi in zip(t["ci_low"], t["ci_high"])
    ]
    out["note"] = t["note"]
    return out


def accident_counts(acc: pd.DataFrame, by: str) -> pd.DataFrame:
    """Accidents and casualties per category.

    Shares refer to accidents with a bulletin day. Accidents without one are
    listed in a separate column.
    """

    key = acc[by]
    if isinstance(key.dtype, pd.CategoricalDtype):
        key = key.cat.add_categories("unknown")
    else:
        key = key.astype(object)
    key = key.fillna("unknown")
    main = acc["has_bulletin"]
    out = (
        acc[main].groupby(key[main], observed=False)
        .agg(
            accidents=("avalanche_id", "size"),
            caught=("n_caught", "sum"),
            dead=("n_dead", "sum"),
            fatal_accidents=("n_dead", lambda s: int((s > 0).sum())),
        )
    )
    out.insert(1, "share_%", (out["accidents"] / main.sum() * 100).round(1))
    rest = acc[~main].groupby(key[~main], observed=False).size()
    return (
        out.assign(no_bulletin_day=rest).fillna({"no_bulletin_day": 0})
        .astype({"no_bulletin_day": int})
    )


def _style(ax: plt.Axes, grid: str = "x") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig: plt.Figure, name: str, title: str, source: str = SOURCE) -> plt.Figure:
    """Add title and source, save as PNG in ``data/figures`` and return it."""

    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, -0.01, source, fontsize=8, color=MUTED, ha="left", va="top")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_level_distribution(df: pd.DataFrame) -> plt.Figure:
    """Stacked bars: share of danger levels per winter (December to April)."""

    core = df[df["month"].isin(CORE_MONTHS)]
    share = pd.crosstab(core["winter"], core["danger_level"], normalize="index") * 100
    n = core.groupby("winter").size()
    fig, ax = plt.subplots(figsize=(8.5, 3.3), layout="constrained")
    left = np.zeros(len(share))
    for level in share.columns:
        ax.barh(share.index, share[level], left=left, height=0.6,
                color=LEVEL_COLORS[level], edgecolor="white", linewidth=1.5,
                label=f"Level {level}")
        for y, (start, width) in enumerate(zip(left, share[level])):
            if width >= 4:
                ax.text(start + width / 2, y, f"{width:.0f}%", ha="center", va="center",
                        fontsize=9, color=INK if level == 1 else "white")
        left += share[level].to_numpy()
    ax.set_yticks(range(len(n)), [f"{w}\n(n = {k:,})" for w, k in n.items()])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of region-days (%)")
    ax.set_ylabel("Winter")
    _style(ax)
    fig.legend(loc="outside right center", frameon=False)
    return finish(fig, "eda_level_distribution",
                  "Danger levels per winter, December to April")


def plot_rates(t: pd.DataFrame, by: str, title: str, ylabel: str, name: str) -> plt.Figure:
    """Dot plot of accident-day rates with 95% intervals and counts.

    Hollow markers indicate rates with a reliability note.
    """

    y = np.arange(len(t))
    rate = t["rate"] * 100
    fig, ax = plt.subplots(figsize=(8.5, 1.4 + 0.42 * len(t)), layout="constrained")
    ax.hlines(y, t["ci_low"] * 100, t["ci_high"] * 100, color=BLUE, linewidth=2)
    ax.scatter(rate, y, s=60, zorder=3, linewidth=1.8, edgecolor=BLUE,
               color=np.where(t["note"] == "", BLUE, "white"), clip_on=False)
    for i, row in enumerate(t.itertuples()):
        ax.text(1.02, i, f"{row.n_accident_days} / {row.n_region_days:,}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=MUTED)
    ax.text(1.02, -0.75, "accident days / region-days", fontsize=8, color=MUTED,
            transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(y, t[by].astype(str))
    ax.set_ylim(len(t) - 0.5, -0.6)
    ax.set_xlim(left=0)
    source = SOURCE
    if (t["note"] != "").any():
        source = (f"Hollow marker: < {MIN_EVENTS} accident days or "
                  f"< {MIN_REGION_DAYS:,} region-days\n{SOURCE}")
    ax.set_xlabel("Accident-day rate (% of region-days, 95% Wilson interval)")
    ax.set_ylabel(ylabel)
    _style(ax)
    ax.tick_params(axis="y", pad=9)
    return finish(fig, name, title, source)


def plot_region_month_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Heatmap: accident-day rate per major region and month with counts."""

    t = rate_table(df, ["major_name", "month"])
    rate = t.pivot(index="major_name", columns="month", values="rate") * 100
    days = t.pivot(index="major_name", columns="month", values="n_region_days")
    events = t.pivot(index="major_name", columns="month", values="n_accident_days")
    winters = df.groupby("month", observed=False)["winter"].nunique()
    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(rate), cmap=BLUES, vmin=0, aspect="auto")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            if pd.isna(rate.iat[i, j]):
                ax.text(j, i, "no data", ha="center", va="center", fontsize=8, color=MUTED)
                continue
            dark = rate.iat[i, j] > 0.5 * np.nanmax(rate)
            mark = "*" if events.iat[i, j] < MIN_EVENTS else ""
            ax.text(j, i, f"{rate.iat[i, j]:.2f}%{mark}\n"
                    f"{events.iat[i, j]:.0f}/{days.iat[i, j]:,.0f}",
                    ha="center", va="center", fontsize=8, color="white" if dark else INK)
    ax.set_xticks(range(rate.shape[1]),
                  [f"{m}\n({winters[m]} winters)" for m in rate.columns])
    ax.set_yticks(range(rate.shape[0]), rate.index)
    ax.set_xticks(np.arange(rate.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rate.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Month (winters with bulletins)")
    ax.set_ylabel("Major region")
    fig.colorbar(im, ax=ax, label="Accident-day rate (%)", shrink=0.8).outline.set_visible(False)
    return finish(fig, "eda_heatmap_region_month",
                  "Accident-day rate by major region and month "
                  "(accident days / region-days)",
                  f"* fewer than {MIN_EVENTS} accident days, uncertain\n{SOURCE}")


def plot_weekend_by_level(df: pd.DataFrame) -> plt.Figure:
    """Dot plot: weekday and weekend rates per danger level with intervals."""

    t = rate_table(df, ["danger_level", "is_weekend"])
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    for weekend, label, color, marker in [
        (0, "Weekday (Mon-Fri)", BLUE, "o"), (1, "Weekend (Sat-Sun)", ORANGE, "s")
    ]:
        sub = t[t["is_weekend"] == weekend]
        x = sub["danger_level"] + (0.12 if weekend else -0.12)
        ax.vlines(x, sub["ci_low"] * 100, sub["ci_high"] * 100, color=color, linewidth=2)
        ax.scatter(x, sub["rate"] * 100, s=60, marker=marker, zorder=3, linewidth=1.8,
                   edgecolor=color, color=np.where(sub["note"] == "", color, "white"),
                   clip_on=False)
        ax.scatter([], [], s=60, marker=marker, color=color, label=label)
        for xi, row in zip(x, sub.itertuples()):
            ax.annotate(f"{row.n_accident_days}/{row.n_region_days:,}",
                        (xi, row.ci_high * 100), xytext=(0, 5), textcoords="offset points",
                        ha="left" if weekend else "right", fontsize=8, color=MUTED)
    ax.set_xticks([1, 2, 3, 4], ["1 low", "2 moderate", "3 considerable", "4 high"])
    ax.set_xlim(0.4, 4.6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Danger level (highest of the day)")
    ax.set_ylabel("Accident-day rate (%), 95% interval")
    ax.legend(frameon=False, loc="upper left",
              title=f"Hollow: < {MIN_EVENTS} accident days or < {MIN_REGION_DAYS:,} region-days",
              title_fontsize=8)
    _style(ax, "y")
    return finish(fig, "eda_weekend_by_level",
                  "Accident-day rate by danger level, weekday vs. weekend")


def plot_snow_boxplots(df: pd.DataFrame) -> plt.Figure:
    """Boxplots of new snow by accident occurrence, overall and per level.

    The symlog axis is linear below 1 cm, so zeros remain visible. Level 1 is
    only part of "all" due to its few accident days.
    """

    groups = [("All levels", df)] + [
        (f"Level {k}", df[df["danger_level"] == k]) for k in (2, 3, 4)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, (col, label) in zip(axes, [
        ("hn_3d_mean", "3-day new snow, IMIS stations (hn_3d)"),
        ("snowfall", "Snowfall of the day, Open-Meteo (snowfall)"),
    ]):
        for hit, color in [(0, BLUE), (1, ORANGE)]:
            ax.boxplot(
                [g.loc[g["accident_occurred"] == hit, col].dropna() for _, g in groups],
                positions=np.arange(len(groups)) + (0.2 if hit else -0.2),
                widths=0.32, whis=(5, 95), showfliers=False, patch_artist=True,
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.75},
                medianprops={"color": INK, "linewidth": 2},
                whiskerprops={"color": color}, capprops={"color": color},
            )
        ticks = [
            f"{name}\nn = {(g['accident_occurred'] == 0).sum():,}"
            f"\nvs. {(g['accident_occurred'] == 1).sum()}" for name, g in groups
        ]
        ax.set_xticks(range(len(groups)), ticks)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-0.1, 150)
        ax.set_yticks([0, 1, 3, 10, 30, 100], ["0", "1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Danger level (region-days without vs. with accident)")
        _style(ax, "y")
    axes[0].set_ylabel("Snow (cm, log scale above 1 cm)")
    fig.legend(handles=[Patch(color=BLUE, alpha=0.75, label="No accident"),
                        Patch(color=ORANGE, alpha=0.75, label="Accident day")],
               loc="outside lower right", ncols=2, frameon=False)
    return finish(fig, "eda_snow_boxplots",
                  "New snow on region-days with and without accident "
                  "(whiskers: 5th-95th percentile)", SOURCE_SNOW)


def plot_accident_profile(acc: pd.DataFrame) -> plt.Figure:
    """Bar charts: accidents by activity, aspect, elevation and persons caught."""

    acc = acc[acc["has_bulletin"]].assign(
        activity=lambda d: d["activity"].replace("transportation.corridor", "transport route"),
        caught=lambda d: pd.cut(d["n_caught"], [0, 1, 2, 3, 99], labels=["1", "2", "3", "4+"]),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for ax, (col, label) in zip(axes.flat, [
        ("activity", "Activity"), ("aspect", "Aspect of the start zone"),
        ("elevation_band", "Elevation of the start zone (m a.s.l.)"),
        ("caught", "Persons caught per accident"),
    ]):
        counts = acc[col].value_counts(sort=col == "activity")
        if col != "activity":
            counts = counts.sort_index()
        bars = ax.bar(counts.index.astype(str), counts, width=0.62, color=BLUE)
        ax.bar_label(bars, fontsize=8, color=MUTED, padding=2)
        missing = int(acc[col].isna().sum())
        ax.set_title(f"n = {counts.sum()}" + (f", {missing} unknown" if missing else ""),
                     fontsize=9, color=MUTED, loc="right")
        ax.set_xlabel(label)
        ax.set_ylabel("Accidents")
        ax.margins(y=0.12)
        _style(ax, "y")
        if col == "elevation_band":
            ax.tick_params(axis="x", labelsize=8, rotation=25)
    return finish(fig, "eda_accident_profile",
                  "Recorded accidents with persons caught, region-days with bulletin")


if __name__ == "__main__":
    run_kennzahlen()
