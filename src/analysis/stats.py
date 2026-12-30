"""Hypothesis tests on accident days, with variants that respect dependence.

Region-days of the same date share weather, bulletin and visitors. Classical
tests treat them as independent and give p-values that are too small. Each test
is therefore accompanied by a variant that treats whole dates as the unit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

SEED = 42
N_PERM = 99_999

SPEARMAN_FEATURES = [
    "danger_level", "is_weekend", "hs_mean", "hn_1d_mean", "hn_3d_mean", "snowfall",
    "precip", "t_min", "t_max", "wind_max", "sunshine_s",
]


def prepare(rd: pd.DataFrame) -> pd.DataFrame:
    """Add snow variables as log2(1 + cm) and cluster identifiers.

    One unit of the log variables is a doubling of 1 + snow in cm.
    """

    return rd.assign(
        log_hn_3d=np.log2(1 + rd["hn_3d_mean"]),
        log_snowfall=np.log2(1 + rd["snowfall"]),
        date_id=rd["date"].factorize()[0],
        week_id=rd["date"].dt.to_period("W-SUN").factorize()[0],
        region_code=rd["region_id"].factorize()[0],
    )


def cluster_fit(df: pd.DataFrame, formula: str, cluster: str | list[str] = "date_id",
                kind: str = "logit"):
    """Fit a logit or OLS model with cluster-robust standard errors."""

    used = [c for c in df.columns if c in formula]
    df = df.dropna(subset=used)
    model = getattr(smf, kind)(formula, df)
    options = {"disp": 0} if kind == "logit" else {}
    return model.fit(
        cov_type="cluster", cov_kwds={"groups": df[cluster].to_numpy()}, **options
    )


def joint_p(result, term: str) -> float:
    """P-value of the joint Wald test of all coefficients containing ``term``."""

    names = [n for n in result.params.index if term in n]
    contrast = np.eye(len(result.params))[[result.params.index.get_loc(n) for n in names]]
    return float(result.wald_test(contrast, use_f=False, scalar=True).pvalue)


def weekend_permutation(df: pd.DataFrame, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Permutation test of the weekend effect, stratified by danger level.

    The statistic is the Mantel-Haenszel excess: accident days on weekends minus
    the number expected if the rate only depended on the level. Under the null
    hypothesis the weekday has no meaning, so the pair of weekend days is moved
    to a random (cyclic) position within each calendar week. Whole dates stay
    together, and weeks with more snow or danger are only compared to themselves.
    """

    base = df.groupby("danger_level")["accident_occurred"].transform("mean")
    excess = (df["accident_occurred"] - base).groupby(df["date"]).sum()
    days = pd.DataFrame({
        "week": excess.index.to_period("W-SUN"),
        "weekday": excess.index.dayofweek,
        "excess": excess.to_numpy(),
    })
    grid = days.pivot(index="week", columns="weekday", values="excess").fillna(0).to_numpy()
    # shifted[:, k]: excess on the weekend moved by k days; k = 0 is the real one.
    shifted = np.stack(
        [grid[:, (5 + k) % 7] + grid[:, (6 + k) % 7] for k in range(7)], axis=1
    )
    observed = shifted[:, 0].sum()
    center = shifted.mean(axis=1).sum()
    rng = np.random.default_rng(seed)
    weeks = np.arange(len(grid))
    null = np.array([
        shifted[weeks, rng.integers(0, 7, len(grid))].sum() for _ in range(n_perm)
    ])
    extreme = np.abs(null - center) >= np.abs(observed - center) - 1e-9
    return {
        "excess": observed, "null_mean": center, "null_sd": null.std(),
        "weeks": len(grid), "p": (extreme.sum() + 1) / (n_perm + 1),
    }


def _row(hypothesis: str, test: str, stat: float, df: str, p: float, measure: str,
         effect: float, p_cluster: float, variant: str) -> dict:
    return {
        "hypothesis": hypothesis, "test": test, "statistic": stat, "df": df, "p": p,
        "effect_measure": measure, "effect": effect, "p_clustered": p_cluster,
        "clustered_variant": variant,
    }


def expected_counts(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Expected frequencies of the chi-square test of accident day x ``by``."""

    table = pd.crosstab(df[by], df["accident_occurred"])
    return pd.DataFrame(
        stats.chi2_contingency(table, correction=False).expected_freq,
        index=table.index, columns=["no accident", "accident day"],
    )


def _chi2_row(df: pd.DataFrame, by: str, hypothesis: str, label: str,
              p_cluster: float, variant: str) -> dict:
    table = pd.crosstab(df[by], df["accident_occurred"])
    res = stats.chi2_contingency(table, correction=False)
    cramers_v = np.sqrt(res.statistic / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return _row(hypothesis, f"Chi-square: accident x {label}", res.statistic,
                str(res.dof), res.pvalue, "Cramer's V", cramers_v, p_cluster, variant)


def _snow_rows(df: pd.DataFrame, col: str, log_col: str) -> list[dict]:
    d = df.dropna(subset=[col])
    d = d.assign(rank_x=stats.rankdata(d[col]))
    no, yes = (d[d["accident_occurred"] == k] for k in (0, 1))
    n = len(d)

    kw = stats.kruskal(no[col], yes[col])
    u = stats.mannwhitneyu(yes[col], no[col]).statistic
    p_rank = cluster_fit(d, "rank_x ~ accident_occurred", kind="ols").pvalues.iloc[1]
    rows = [_row("H4", f"Kruskal-Wallis: {col} by accident", kw.statistic, "1", kw.pvalue,
                 "rank-biserial r", 2 * u / (len(yes) * len(no)) - 1, p_rank,
                 "rank regression, SE clustered by date")]

    f = stats.f_oneway(no[log_col], yes[log_col])
    p_log = cluster_fit(d, f"{log_col} ~ accident_occurred", kind="ols").pvalues.iloc[1]
    rows.append(_row("H4", f"ANOVA: log2(1 + {col}) by accident", f.statistic, f"1; {n - 2}",
                     f.pvalue, "eta squared", f.statistic / (f.statistic + n - 2), p_log,
                     "OLS, SE clustered by date"))

    formula = f"accident_occurred ~ {log_col} + C(danger_level)"
    fit = smf.logit(formula, d).fit(disp=0)
    p_adj = cluster_fit(d, formula).pvalues[log_col]
    rows.append(_row("H4", f"Logit: log2(1 + {col}), adjusted for level",
                     fit.tvalues[log_col] ** 2, "1", fit.pvalues[log_col], "odds ratio",
                     np.exp(fit.params[log_col]), p_adj, "logit, SE clustered by date"))
    return rows


def critical_aspect_data(rd: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    """Accidents with known aspect and bulletin aspects, with the expected share.

    ``expected`` is the number of named aspects divided by eight: the chance of
    a match if accidents were spread evenly over all aspects.
    """

    keys = ["date", "region_id"]
    d = acc.dropna(subset=["in_critical_aspect"]).merge(
        rd[keys + ["critical_aspects"]], on=keys, validate="many_to_one"
    )
    d["n_named"] = d["critical_aspects"].str.split("|").str.len()
    d["expected"] = d["n_named"] / 8
    return d


def poisson_binomial_p(probabilities: np.ndarray, observed: int) -> float:
    """Exact P(X >= observed) for independent trials with unequal probabilities."""

    dist = np.ones(1)
    for prob in probabilities:
        dist = np.convolve(dist, [1 - prob, prob])
    return float(min(dist[observed:].sum(), 1.0))


def critical_aspect_tests(rd: pd.DataFrame, acc: pd.DataFrame,
                          n_perm: int = N_PERM, seed: int = SEED) -> tuple[dict, dict]:
    """Test whether accidents match the named aspects more often than expected.

    Only days with one to seven named aspects are informative, since a match is
    certain if all eight are named. Two references are used:

    - even: all aspects are equally common (exact Poisson-binomial test, and a
      one-sided test of the excess with standard errors clustered by date)
    - observed: accident aspects are shuffled between the accidents. This keeps
      their overall distribution and only tests the link to the bulletin.

    Returns the summary and the row for the result table.
    """

    d = critical_aspect_data(rd, acc)
    d = d[d["n_named"] < 8].reset_index(drop=True)
    hits = int(d["in_critical_aspect"].sum())
    p_exact = poisson_binomial_p(d["expected"].to_numpy(), hits)

    excess = d["in_critical_aspect"] - d["expected"]
    fit = smf.ols("excess ~ 1", pd.DataFrame({"excess": excess})).fit(
        cov_type="cluster", cov_kwds={"groups": d["date"].factorize()[0]}
    )
    z = float(fit.tvalues.iloc[0])
    p_cluster = float(stats.norm.sf(z))

    categories = {a: i for i, a in enumerate(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])}
    named = np.zeros((len(d), 8), dtype=bool)
    for i, text in enumerate(d["critical_aspects"]):
        named[i, [categories[a] for a in text.split("|")]] = True
    aspect = d["aspect"].map(categories).astype(int).to_numpy()
    rows = np.arange(len(d))
    rng = np.random.default_rng(seed)
    null = np.array([named[rows, rng.permutation(aspect)].sum() for _ in range(n_perm)])

    share, expected = hits / len(d), d["expected"].mean()
    summary = {
        "accidents": len(d), "dates": d["date"].nunique(), "matches": hits,
        "observed share": share, "expected share (even)": expected,
        "expected share (observed aspects)": null.mean() / len(d),
        "p exact (even)": p_exact, "p clustered (even)": p_cluster,
        "p permutation (observed aspects)": ((null >= hits).sum() + 1) / (n_perm + 1),
    }
    row = _row("H3", "Poisson-binomial: match with named aspects", hits, "-", p_exact,
               "observed - expected share", share - expected, p_cluster,
               "excess share, SE clustered by date")
    return summary, row


def critical_shares(acc: pd.DataFrame) -> pd.DataFrame:
    """Share of accidents in the critical aspect, elevation and zone per winter."""

    d = acc[acc["has_bulletin"]]
    rows = []
    for col in ["in_critical_aspect", "in_critical_elevation", "in_critical_zone"]:
        for winter, g in [("all", d), *d.groupby("winter")]:
            known = g[col].dropna()
            lo, hi = proportion_confint(known.sum(), len(known), method="wilson")
            rows.append({
                "criterion": col, "winter": winter, "known": len(known),
                "inside": int(known.sum()), "unknown": int(g[col].isna().sum()),
                "share_%": round(known.mean() * 100, 1),
                "ci95_%": f"{lo * 100:.1f}-{hi * 100:.1f}",
            })
    return pd.DataFrame(rows)


def test_table(rd: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    """All tests of H1 to H4 with classical and date-based p-values.

    Both p-value columns are corrected for multiple testing (Holm).
    """

    df = prepare(rd)
    level = cluster_fit(df, "accident_occurred ~ C(danger_level)")
    weekend = cluster_fit(df, "accident_occurred ~ is_weekend")
    rows = [
        _chi2_row(df, "danger_level", "H1", "danger level", joint_p(level, "danger_level"),
                  "logit, SE clustered by date"),
        _chi2_row(df, "is_weekend", "H2", "weekend", weekend.pvalues["is_weekend"],
                  "logit, SE clustered by date"),
    ]

    strata = [
        pd.crosstab(g["is_weekend"], g["accident_occurred"]).loc[[1, 0], [1, 0]].to_numpy()
        for _, g in df.groupby("danger_level")
    ]
    cmh = StratifiedTable(strata)
    null, equal = cmh.test_null_odds(correction=False), cmh.test_equal_odds()
    rows.append(_row("H2", "Cochran-Mantel-Haenszel: weekend within level", null.statistic,
                     "1", null.pvalue, "pooled odds ratio", cmh.oddsratio_pooled,
                     weekend_permutation(df)["p"], "weekend moved within weeks (permutation)"))
    interaction = cluster_fit(df, "accident_occurred ~ is_weekend * C(danger_level)")
    rows.append(_row("H2", "Breslow-Day: weekend effect equal in all levels",
                     equal.statistic, str(len(strata) - 1), equal.pvalue, "-", np.nan,
                     joint_p(interaction, "is_weekend:"), "logit interaction, clustered by date"))

    rows.append(critical_aspect_tests(rd, acc)[1])
    rows += _snow_rows(df, "hn_3d_mean", "log_hn_3d")
    rows += _snow_rows(df, "snowfall", "log_snowfall")

    out = pd.DataFrame(rows)
    out.insert(5, "p_holm", multipletests(out["p"], method="holm")[1])
    out.insert(9, "p_clustered_holm", multipletests(out["p_clustered"], method="holm")[1])
    return out


def odds_ratios(rd: pd.DataFrame) -> pd.DataFrame:
    """Odds ratios with 95% intervals and p-values for several cluster choices.

    One model per snow variable, both including danger level and weekend. The
    intervals use clusters by date.
    """

    df = prepare(rd)
    clusters = {"date": "date_id", "week": "week_id",
                "date_and_region": ["date_id", "region_code"]}
    level = "C(danger_level, Treatment(2))"
    base = f"accident_occurred ~ {level} + is_weekend"
    specs = [
        (base, {f"{level}[T.{k}]": f"level {k} vs. 2" for k in (1, 3, 4)}
         | {"is_weekend": "weekend vs. weekday"}),
        (base + " + log_hn_3d", {"log_hn_3d": "hn_3d: doubling of 1 + cm"}),
        (base + " + log_snowfall", {"log_snowfall": "snowfall: doubling of 1 + cm"}),
    ]
    rows = []
    for formula, terms in specs:
        fits = {name: cluster_fit(df, formula, c) for name, c in clusters.items()}
        ci = np.exp(fits["date"].conf_int())
        for term, label in terms.items():
            rows.append({
                "term": label, "odds_ratio": np.exp(fits["date"].params[term]),
                "ci_low": ci.loc[term, 0], "ci_high": ci.loc[term, 1],
                **{f"p_{name}": fit.pvalues[term] for name, fit in fits.items()},
            })
    return pd.DataFrame(rows)


def spearman_table(rd: pd.DataFrame, features: list[str] = SPEARMAN_FEATURES) -> pd.DataFrame:
    """Spearman correlation of each feature with ``accident_occurred``.

    The clustered p-value comes from a regression between the ranks with
    standard errors clustered by date. Both p-values are Holm-corrected.
    """

    df = prepare(rd)
    rows = []
    for col in features:
        d = df.dropna(subset=[col])
        rho, p = stats.spearmanr(d[col], d["accident_occurred"])
        d = d.assign(rank_x=stats.rankdata(d[col]))
        fit = cluster_fit(d, "rank_x ~ accident_occurred", kind="ols")
        rows.append({"feature": col, "n": len(d), "rho": rho, "p": p,
                     "p_clustered": fit.pvalues["accident_occurred"]})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    out["p_clustered_holm"] = multipletests(out["p_clustered"], method="holm")[1]
    return out.sort_values("rho", key=abs, ascending=False).reset_index(drop=True)


def format_p(table: pd.DataFrame) -> pd.DataFrame:
    """Format all p-value columns for display."""

    out = table.copy()
    for col in [c for c in out.columns if c == "p" or c.startswith("p_")]:
        out[col] = [
            "< 1e-16" if p < 1e-16 else f"{p:.1e}" if p < 0.001 else f"{p:.3f}"
            for p in table[col]
        ]
    return out
