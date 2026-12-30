"""k-means clusters of region-days by snow and weather conditions.

Accidents and danger level never enter the clustering. They only describe the
clusters afterwards.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.analysis.model import INK, MUTED, SEED, SET_COLORS, TARGET, _finish, _style

FEATURES = {
    "hs_mean": "Snow depth (cm)",
    "hn_1d_mean": "New snow 1 day (cm)",
    "hn_3d_mean": "New snow 3 days (cm)",
    "snowfall": "Snowfall, model (cm)",
    "t_max": "Max. temperature (°C)",
    "t_min": "Min. temperature (°C)",
    "wind_max": "Max. wind (km/h)",  # Open-Meteo default unit
    "sunshine_s": "Sunshine (h)",
}
SKEWED = ["hs_mean", "hn_1d_mean", "hn_3d_mean", "snowfall"]
LEVEL_COLORS = {1: "#b6d5f8", 2: "#6aabf1", 3: "#257de0", 4: "#0e3d7e"}
SOURCE = "Source: IMIS, Open-Meteo, SLF bulletin, EnviDat accidents; own analysis"


def scale_features(df: pd.DataFrame, features: Sequence[str] = tuple(FEATURES)) -> pd.DataFrame:
    """Log-transform skewed snow amounts and standardise. Incomplete rows are dropped."""

    X = df[list(features)].dropna().astype(float)
    skewed = [c for c in SKEWED if c in X]
    X[skewed] = np.log1p(X[skewed])
    return pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=X.columns)


def fit_labels(Z: pd.DataFrame, k: int, seed: int = SEED) -> tuple[np.ndarray, KMeans]:
    """Fit k-means and return labels with the fitted model."""

    model = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Z.to_numpy())
    return model.labels_, model


def choose_k(
    Z: pd.DataFrame,
    ks: Sequence[int] = range(2, 9),
    n_seeds: int = 3,
    sample: int = 5000,
) -> pd.DataFrame:
    """Unexplained variance, silhouette (sample) and agreement between seeds per k."""

    idx = np.random.default_rng(SEED).choice(len(Z), min(sample, len(Z)), replace=False)
    rows = []
    for k in ks:
        fits = [fit_labels(Z, k, SEED + s) for s in range(n_seeds)]
        labels, model = fits[0]
        ari = [adjusted_rand_score(a[0], b[0]) for a, b in combinations(fits, 2)]
        rows.append(
            {
                "k": k,
                "unexplained variance": model.inertia_ / Z.size,
                "silhouette": silhouette_score(Z.to_numpy()[idx], labels[idx]),
                "ARI seeds (min)": min(ari),
                "ARI seeds (mean)": np.mean(ari),
            }
        )
    return pd.DataFrame(rows).set_index("k")


def assign_clusters(df: pd.DataFrame, k: int) -> pd.Series:
    """Cluster number per region-day, ordered from most to least new snow (3 days)."""

    Z = scale_features(df)
    labels = pd.Series(fit_labels(Z, k)[0], index=Z.index)
    order = df.loc[Z.index, "hn_3d_mean"].groupby(labels).mean().sort_values(ascending=False)
    numbers = {old: new for new, old in enumerate(order.index, start=1)}
    return labels.map(numbers).rename("cluster")


def agreement_checks(df: pd.DataFrame, k: int, focus: int) -> pd.DataFrame:
    """Compare the main clusters with refits on other data or features.

    Reports the adjusted Rand index and, for the ``focus`` cluster, how well its
    closest counterpart overlaps (Jaccard index) and the accident-day rate there.
    """

    Z = scale_features(df)
    main = assign_clusters(df, k).to_numpy()
    y = df.loc[Z.index, TARGET].to_numpy()
    refits = {}
    for w in df["winter"].unique():
        rest = df.loc[Z.index, "winter"] != w
        refits[f"fitted without {w}"] = fit_labels(Z[rest], k)[1].predict(Z.to_numpy())
    for dropped in ("hn_1d_mean", "hn_3d_mean", "snowfall"):
        refits[f"without {dropped}"] = fit_labels(Z.drop(columns=dropped), k)[0]

    rows = {}
    for name, labels in {"main clusters": main, **refits}.items():
        target = main == focus
        overlap = {
            c: (target & (labels == c)).sum() / (target | (labels == c)).sum()
            for c in np.unique(labels)
        }
        best = max(overlap, key=overlap.get)
        rows[name] = {
            "ARI": adjusted_rand_score(main, labels),
            f"overlap with cluster {focus}": overlap[best],
            "per 100 there": 100 * y[labels == best].mean(),
            "per 100 elsewhere": 100 * y[labels != best].mean(),
        }
    return pd.DataFrame(rows).T


def cluster_profile(df: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    """Mean of each feature per cluster in original units."""

    d = df.loc[clusters.index, list(FEATURES)].copy()
    d["sunshine_s"] /= 3600
    return d.groupby(clusters).mean().rename(columns=FEATURES)


def accident_rates(
    df: pd.DataFrame, clusters: pd.Series, n_boot: int = 1000
) -> pd.DataFrame:
    """Accident days per 100 region-days, with a 95 % CI from resampling whole days."""

    d = df.loc[clusters.index]
    days, labels = pd.factorize(d["date"])
    k = len(labels)
    counts = np.random.default_rng(SEED).multinomial(k, np.full(k, 1 / k), n_boot)
    rows = {}
    for name in clusters.cat.categories:
        member = (clusters == name).to_numpy()
        y = d.loc[member, TARGET].to_numpy()
        n = counts @ np.bincount(days[member], minlength=k)
        events = counts @ np.bincount(days[member], weights=y, minlength=k)
        low, high = np.nanpercentile(100 * events / np.where(n > 0, n, np.nan), [2.5, 97.5])
        rows[name] = {
            "region-days": len(y),
            "accident days": y.sum(),
            "per 100": 100 * y.mean(),
            "low": low,
            "high": high,
        }
    return pd.DataFrame(rows).T.astype({"region-days": int, "accident days": int})


def adjusted_odds(
    df: pd.DataFrame, clusters: pd.Series, reference: str
) -> tuple[pd.DataFrame, float]:
    """Cluster odds ratios given level, weekend, region, month and winter.

    Major region 8 has no accident days and is dropped. Standard errors are
    clustered by day. Also returns the joint p-value of all clusters.
    """

    d = df.loc[clusters.index].assign(cluster=clusters.astype(str))
    d = d[d["major_region"].astype(str) != "8"]
    d["month"] = d["date"].dt.month.replace({10: 11})
    result = smf.logit(
        f"{TARGET} ~ C(cluster, Treatment('{reference}')) + C(danger_level) + is_weekend"
        " + is_holiday + C(major_region) + C(month) + C(winter)",
        d,
    ).fit(
        disp=0, maxiter=100, cov_type="cluster", cov_kwds={"groups": pd.factorize(d["date"])[0]}
    )
    names = list(result.params.index)
    terms = [n for n in names if n.startswith("C(cluster")]
    ci = result.conf_int().loc[terms]
    table = pd.DataFrame(
        {
            "OR": np.exp(result.params[terms]),
            "low": np.exp(ci[0]),
            "high": np.exp(ci[1]),
            "p": result.pvalues[terms],
        }
    )
    table.index = [t.split("[T.")[1].rstrip("]") for t in terms]
    joint = np.eye(len(names))[[names.index(t) for t in terms]]
    return table, float(result.wald_test(joint, scalar=True).pvalue)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_choose_k(table: pd.DataFrame, k: int) -> plt.Figure:
    """Elbow and silhouette curves with the chosen k marked."""

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, label in (
        (axes[0], "unexplained variance", "Unexplained share of variance"),
        (axes[1], "silhouette", "Mean silhouette (sample of 5000)"),
    ):
        ax.plot(table.index, table[column], "-o", color=SET_COLORS["A"], linewidth=2, markersize=7)
        ax.axvline(k, color=MUTED, linestyle="--", linewidth=1)
        ax.annotate(f"chosen k = {k}", (k, table[column].max()), (5, 0),
                    textcoords="offset points", fontsize=9, color=INK, va="top")
        ax.set(xlabel="Number of clusters k", ylabel=label, ylim=(0, None))
        ax.set_xticks(table.index)
        _style(ax)
    return _finish(fig, "Choosing the number of clusters", SOURCE)


def plot_profiles(df: pd.DataFrame, clusters: pd.Series) -> plt.Figure:
    """Heatmap of standardised cluster means, labelled with the original units."""

    z = scale_features(df.loc[clusters.index]).groupby(clusters).mean()[list(FEATURES)]
    means = cluster_profile(df, clusters)
    cmap = LinearSegmentedColormap.from_list("bgr", ["#257de0", "#efefef", "#ec4647"])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    image = ax.imshow(z, cmap=cmap, vmin=-1.6, vmax=1.6, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{means.iloc[i, j]:.1f}", ha="center", va="center",
                    fontsize=10, color=INK)
    ax.set_xticks(range(z.shape[1]), [fill(c, 13) for c in means.columns], fontsize=8)
    ax.set_yticks(range(z.shape[0]), z.index)
    ax.tick_params(length=0, colors=INK)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, pad=0.01)
    bar.set_label("Cluster mean, standardised\n(0 = average region-day)", fontsize=8)
    bar.outline.set_visible(False)
    return _finish(fig, "Cluster profiles (cell labels: mean in original units)", SOURCE)


def plot_levels_and_rates(
    levels: pd.DataFrame, rates: dict[str, pd.DataFrame]
) -> plt.Figure:
    """Danger level mix per cluster next to accident-day rates with day-based CI."""

    fig, axes = plt.subplots(
        1, 1 + len(rates), figsize=(13, 4.2), sharey=True, width_ratios=[1.2] + [1] * len(rates)
    )
    pos = np.arange(len(levels))[::-1]
    left = np.zeros(len(levels))
    for level in levels.columns:
        axes[0].barh(pos, levels[level], left=left, height=0.6, color=LEVEL_COLORS[level],
                     edgecolor="white", linewidth=1.5, label=f"{level}")
        left += levels[level].to_numpy()
    axes[0].set_xlabel("Share of region-days (%)")
    axes[0].set_title("Danger level", loc="left", fontsize=10, pad=22)
    axes[0].legend(fontsize=8, frameon=False, ncols=4, loc="lower left",
                   bbox_to_anchor=(-0.02, 0.98), handlelength=1, columnspacing=1)
    axes[0].set_yticks(pos, levels.index)
    limit = 1.05 * max(t["high"].max() for t in rates.values())
    for ax, (name, t) in zip(axes[1:], rates.items()):
        ax.hlines(pos, t["low"], t["high"], color=SET_COLORS["A"], linewidth=2)
        ax.plot(t["per 100"], pos, "o", color=SET_COLORS["A"], markersize=8)
        for y, r in zip(pos, t["per 100"]):
            ax.annotate(f"{r:.2f}", (r, y), (0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
        ax.set_xlim(-0.05 * limit, limit)
        ax.set_xlabel("Accident days per 100 region-days\n(95 % CI over days)")
        ax.set_title(name, loc="left", fontsize=10)
    for ax in axes:
        _style(ax)
        ax.set_ylim(-0.6, len(levels) - 0.4)
    return _finish(fig, "Danger level and accident-day rate by cluster", SOURCE)
