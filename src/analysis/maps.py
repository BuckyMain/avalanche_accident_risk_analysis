"""Static (geopandas) and interactive (folium) maps of accidents and regions."""

from __future__ import annotations

from html import escape
from pathlib import Path

import branca.colormap as cm
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.analysis.eda import (
    BLUE, BLUES, LEVEL_COLORS, MAJOR_REGIONS, MUTED, ORANGE, SOURCE, finish, rate_table,
)
from src.collect.regions import load_regions
from src.paths import FIGURES, PROCESSED

SWISS_CRS = 2056
NO_DATA = "#f3f3f3"
TILES = (
    "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/"
    "3857/{z}/{x}/{y}.jpeg"
)
# Regions with fewer region-days have no meaningful rate.
MIN_DAYS_MAP = 300
# Regions with fewer accident days are hatched.
MIN_EVENTS_MAP = 5
# Orange ramp for points, distinct from the blue region rates.
POINT_COLORS = {1: "#f5a47a", 2: "#e8641f", 3: "#b04310", 4: "#6b2606"}


def region_rates(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Region polygons with accident-day rate, interval and snow source.

    The rate is missing for regions with fewer than ``MIN_DAYS_MAP`` region-days.
    """

    t = rate_table(df, "region_id").drop(columns="note")
    own = df.groupby("region_id")["station_source"].agg(lambda s: (s == "inside").any())
    gdf = load_regions().merge(t, on="region_id", how="left")
    gdf["own_station"] = gdf["region_id"].map(own)
    gdf["major_name"] = gdf["major_region"].map(MAJOR_REGIONS)
    few = ~(gdf["n_region_days"] >= MIN_DAYS_MAP)
    gdf.loc[few, ["rate", "ci_low", "ci_high"]] = None
    return gdf


def load_snow_stations() -> gpd.GeoDataFrame:
    """IMIS stations that deliver daily snow values."""

    st = pd.read_parquet(PROCESSED / "stations.parquet")
    used = pd.read_parquet(PROCESSED / "station_day.parquet", columns=["station_code"])
    st = st[st["station_code"].isin(used["station_code"])]
    return _points(st)


def _points(df: pd.DataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs=4326
    )


def _map_axes(ax: plt.Axes) -> None:
    ax.set_xlabel("Easting LV95 (km)")
    ax.set_ylabel("Northing LV95 (km)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.spines[:].set_visible(False)


def plot_rate_map(regions: gpd.GeoDataFrame) -> plt.Figure:
    """Choropleth of the accident-day rate; uncertain regions are hatched."""

    g = regions.to_crs(SWISS_CRS).assign(pct=lambda d: d["rate"] * 100)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    g.plot(ax=ax, color=NO_DATA, edgecolor="white", linewidth=0.6)
    g.dropna(subset=["pct"]).plot(
        ax=ax, column="pct", cmap=BLUES, vmin=0, edgecolor="white", linewidth=0.6,
        legend=True, legend_kwds={"label": "Accident-day rate (% of region-days)",
                                  "shrink": 0.7},
    )
    few = g[g["pct"].notna() & (g["n_accident_days"] < MIN_EVENTS_MAP)]
    few.plot(ax=ax, facecolor="none", edgecolor="#9a9a9a", hatch="////", linewidth=0)
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor="#9a9a9a", hatch="////",
              label=f"0 to {MIN_EVENTS_MAP - 1} accident days (uncertain)"),
        Patch(facecolor=NO_DATA, edgecolor="#c2c2c2",
              label=f"< {MIN_DAYS_MAP} region-days or no bulletin"),
    ], loc="upper left", frameon=False, fontsize=8)
    _map_axes(ax)
    return finish(fig, "map_region_rates", "Accident-day rate per warning region",
                  SOURCE + "; regions: EAWS")


def plot_accident_map(regions: gpd.GeoDataFrame, acc: pd.DataFrame) -> plt.Figure:
    """Accident locations, one panel per bulletin danger level."""

    g = regions.to_crs(SWISS_CRS)
    pts = _points(acc).to_crs(SWISS_CRS)
    panels = [(f"Level {k}", pts[pts["danger_level"] == k], LEVEL_COLORS[3])
              for k in LEVEL_COLORS]
    panels += [("No bulletin that day", pts[~pts["has_bulletin"]], ORANGE),
               ("All accidents with bulletin", pts[pts["has_bulletin"]], LEVEL_COLORS[3])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (title, sub, color) in zip(axes.flat, panels):
        g.plot(ax=ax, color="#ececec", edgecolor="white", linewidth=0.4)
        ax.scatter(sub.geometry.x, sub.geometry.y, s=20, color=color, alpha=0.75,
                   edgecolor="white", linewidth=0.5)
        ax.set_title(f"{title} (n = {len(sub)})", fontsize=10, loc="left")
        _map_axes(ax)
        ax.label_outer()
    return finish(fig, "map_accidents_by_level", "Accident locations by danger level",
                  SOURCE + "; regions: EAWS")


def plot_station_map(regions: gpd.GeoDataFrame, stations: gpd.GeoDataFrame) -> plt.Figure:
    """IMIS snow stations and regions without a station of their own."""

    g = regions.to_crs(SWISS_CRS)
    st = stations.to_crs(SWISS_CRS)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    styles = {
        "Region with own snow station": (g["own_station"].eq(True), "#cce3fd"),
        "Region using the nearest station": (g["own_station"].eq(False), "#d9d9d9"),
        "No bulletin in the study period": (g["own_station"].isna(), NO_DATA),
    }
    handles = []
    for label, (mask, color) in styles.items():
        g[mask].plot(ax=ax, color=color, edgecolor="white", linewidth=0.6)
        handles.append(Patch(facecolor=color, edgecolor="#c2c2c2",
                             label=f"{label} ({mask.sum()})"))
    ax.scatter(st.geometry.x, st.geometry.y, s=28, marker="^", color=LEVEL_COLORS[4],
               edgecolor="white", linewidth=0.5)
    handles.append(Line2D([], [], marker="^", linestyle="", color=LEVEL_COLORS[4],
                          label=f"IMIS station with daily snow data ({len(st)})"))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
    _map_axes(ax)
    return finish(fig, "map_imis_stations", "IMIS snow stations and warning regions",
                  "Source: SLF IMIS; regions: EAWS")


def build_interactive_map(
    regions: gpd.GeoDataFrame,
    acc: pd.DataFrame,
    stations: gpd.GeoDataFrame,
    out: Path | None = None,
) -> Path:
    """Write a folium map with switchable layers to ``data/figures``."""

    out = out or FIGURES / "accident_map.html"
    out.parent.mkdir(parents=True, exist_ok=True)

    g = regions.copy()
    g["geometry"] = g.to_crs(SWISS_CRS).simplify_coverage(100).to_crs(4326)
    g["pct"] = g["rate"] * 100
    g["rate_txt"] = [
        "not shown (too few region-days)" if pd.isna(r.rate) else
        f"{r.rate * 100:.2f}% (95% CI {r.ci_low * 100:.2f}-{r.ci_high * 100:.2f}%)"
        + (", uncertain" if r.n_accident_days < MIN_EVENTS_MAP else "")
        for r in g.itertuples()
    ]
    g["n_txt"] = [
        "0 region-days" if pd.isna(r.n_region_days) else
        f"{r.n_accident_days:.0f} accident days / {r.n_region_days:.0f} region-days"
        for r in g.itertuples()
    ]
    g["major_name"] = g["major_name"].fillna("9 Central Plateau")

    fmap = folium.Map(location=[46.75, 8.4], zoom_start=8, max_zoom=18, tiles=None)
    folium.TileLayer(TILES, attr="&copy; swisstopo", max_zoom=18, control=False).add_to(fmap)
    top = float(g["pct"].max())
    scale = cm.LinearColormap(
        ["#eef5fe", "#9dc8f7", "#338ced", "#0e3d7e"], vmin=0, vmax=top,
        caption="Accident-day rate per warning region (% of region-days)",
    )

    def style(feature: dict) -> dict:
        pct = feature["properties"]["pct"]
        return {
            "fillColor": "#bdbdbd" if pct is None else scale(pct),
            "fillOpacity": 0.3 if pct is None else 0.7,
            "color": "#ffffff", "weight": 1,
        }

    cols = ["region_id", "major_name", "rate_txt", "n_txt", "pct", "geometry"]
    data = g[cols].astype({"pct": object})
    data["pct"] = data["pct"].where(data["pct"].notna(), None)
    folium.GeoJson(
        data, name="Accident-day rate per region", style_function=style,
        tooltip=folium.GeoJsonTooltip(
            ["region_id", "major_name", "rate_txt", "n_txt"],
            aliases=["Region", "Major region", "Rate", "Counts"],
        ),
    ).add_to(fmap)
    scale.add_to(fmap)

    layers = [(f"Accidents, level {k}", acc[acc["danger_level"] == k], color)
              for k, color in POINT_COLORS.items()]
    layers.append(("Accidents without bulletin", acc[~acc["has_bulletin"]], "#8c8c8c"))
    for name, sub, color in layers:
        label = f'<span style="color:{color}">&#9679;</span> {name} ({len(sub)})'
        group = folium.FeatureGroup(name=label).add_to(fmap)
        for r in sub.itertuples():
            level = "none" if pd.isna(r.danger_level) else f"{r.danger_level:.0f}"
            activity = "unknown" if pd.isna(r.activity) else escape(str(r.activity))
            folium.CircleMarker(
                [r.lat, r.lon], radius=5, color="white", weight=1,
                fill=True, fill_color=color, fill_opacity=0.9,
                tooltip=f"{r.date:%Y-%m-%d}, danger level {level}<br>{activity}, "
                        f"caught {r.n_caught}, dead {r.n_dead}",
            ).add_to(group)

    group = folium.FeatureGroup(
        name=f'<span style="color:{BLUE}">&#9650;</span> IMIS snow stations '
             f"({len(stations)})", show=False,
    ).add_to(fmap)
    for r in stations.itertuples():
        folium.RegularPolygonMarker(
            [r.lat, r.lon], number_of_sides=3, rotation=30, radius=6, color="white",
            weight=1, fill=True, fill_color=BLUE, fill_opacity=0.9,
            tooltip=f"{escape(r.station_code)} {escape(r.label)}, {r.elevation} m",
        ).add_to(group)

    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:22px;left:10px;z-index:999;background:white;'
        'padding:6px 10px;font:12px sans-serif;max-width:430px">'
        "<b>Avalanche accidents in Switzerland, 2021/22-2024/25</b><br>"
        f"{escape(SOURCE)}, SLF IMIS; regions: EAWS. Only recorded accidents with "
        "persons caught; rates do not account for the number of people on tour.</div>"
    ))
    fmap.save(out)
    return out
