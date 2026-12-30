"""Accident-day classification: feature sets, winter-based validation, evaluation.

Target is ``accident_occurred`` per region-day. Winters 2021/22 to 2023/24 are
used for training and every choice (hyperparameters, recalibration, threshold),
always by leaving out one winter at a time. Winter 2024/25 is only scored.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.special import logit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.proportion import proportion_confint

from src.paths import MODELS, PROCESSED

# scikit-learn 1.10 renames C to alpha; C still works in all versions we support.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

TARGET = "accident_occurred"
TRAIN_WINTERS = ["2021/22", "2022/23", "2023/24"]
TEST_WINTER = "2024/25"
SEED = 42
N_JOBS = 4

PROBLEMS = [
    "new_snow",
    "wind_slab",
    "persistent_weak_layers",
    "wet_snow",
    "gliding_snow",
    "no_distinct_avalanche_problem",
]
MEASURED = [
    "hs_mean",
    "hn_1d_mean",
    "hn_3d_mean",
    "t_max",
    "t_min",
    "precip",
    "snowfall",
    "wind_max",
    "sunshine_s",
]
# Right-skewed amounts, log-transformed for the linear model (trees do not care).
SKEWED = ["hs_mean", "hn_1d_mean", "hn_3d_mean", "precip", "snowfall"]

# Who is where and when. Part of every set, so that sets differ only in what
# they know about avalanche conditions.
CONTEXT = ["major_region", "month", "is_weekend", "is_holiday"]
BULLETIN_LEVEL = ["danger_level"]
# Fields that 2021/22 lacks (subdivision, problems) or fills more sparsely.
BULLETIN_DETAIL = [
    "subdivision",
    *[f"problem_{p}" for p in PROBLEMS],
    "problems_unknown",
    "n_critical_aspects",
    "critical_elev_min",
    "no_critical_elev",
]
SNOW = ["hs_mean", "hn_1d_mean", "hn_3d_mean"]
WEATHER = [c for c in MEASURED if c not in SNOW]

FEATURE_SETS = {
    "Context": CONTEXT,
    "A": CONTEXT + BULLETIN_LEVEL + BULLETIN_DETAIL,
    "B": CONTEXT + MEASURED,
    "C": CONTEXT + BULLETIN_LEVEL + BULLETIN_DETAIL + MEASURED,
}
SET_LABELS = {
    "Context": "Context only",
    "A": "A: bulletin",
    "B": "B: measurements",
    "C": "C: both",
}
REGION_NAMES = {
    "2": "Central",
    "3": "Northeast",
    "4": "Valais",
    "5": "N/C Grisons",
    "6": "Ticino",
    "7": "Engadin/S Grisons",
}
MODEL_LABELS = {"logreg": "Logistic regression", "rf": "Random forest"}

PARAM_GRID = {
    "logreg": [{"C": c} for c in (0.0001, 0.001, 0.01, 0.1)],
    "rf": [{"min_samples_leaf": leaf} for leaf in (60, 150, 300)],
}

# Columns permuted together, since they carry overlapping information.
IMPORTANCE_GROUPS = {
    "Danger level + subdivision": ["danger_level", "subdivision"],
    "Avalanche problems": [f"problem_{p}" for p in PROBLEMS] + ["problems_unknown"],
    "Critical aspects + elevation": [
        "n_critical_aspects",
        "critical_elev_min",
        "no_critical_elev",
    ],
    "Major region": ["major_region"],
    "Month": ["month"],
    "Weekend + holiday": ["is_weekend", "is_holiday"],
    "Snow depth": ["hs_mean"],
    "New snow + precipitation": ["hn_1d_mean", "hn_3d_mean", "precip", "snowfall"],
    "Temperature": ["t_max", "t_min"],
    "Wind": ["wind_max"],
    "Sunshine": ["sunshine_s"],
}

# Colour-blind safe, fixed per feature set.
SET_COLORS = {"Context": "#8a8a8a", "A": "#257de0", "B": "#f47230", "C": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SOURCE = "Source: SLF bulletin and IMIS, Open-Meteo, EnviDat accidents; own analysis"


# ---------------------------------------------------------------------------
# Data and features
# ---------------------------------------------------------------------------


def load_region_day() -> pd.DataFrame:
    """Load ``region_day`` and add the winter label (e.g. '2021/22')."""

    df = pd.read_parquet(PROCESSED / "region_day.parquet")
    start = df["date"].dt.year - (df["date"].dt.month < 8)
    df["winter"] = start.astype(str) + "/" + ((start + 1) % 100).astype(str)
    return df.sort_values(["date", "region_id"], ignore_index=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model features row by row (nothing is fitted here).

    Fields the source does not deliver in 2021/22 become an explicit 'unknown'
    instead of 'no problem'. Station metadata, bulletin ids and accident counts
    are left out on purpose.
    """

    X = pd.DataFrame(index=df.index)
    X["major_region"] = df["major_region"].astype(str)
    # October has no accident days in training, so it is joined with November.
    X["month"] = df["date"].dt.month.replace({10: 11}).astype(str)
    X["is_weekend"] = df["is_weekend"]
    X["is_holiday"] = df["is_holiday"]

    X["danger_level"] = df["danger_level"]
    unknown = df["problem_types"].fillna("") == ""
    X["subdivision"] = (
        df["danger_subdivision"].fillna("none").where(~unknown, "unknown").astype(str)
    )
    listed = df["problem_types"].fillna("").str.split("|")
    for p in PROBLEMS:
        X[f"problem_{p}"] = listed.map(lambda items, p=p: p in items).astype(int)
    X["problems_unknown"] = unknown.astype(int)
    X["n_critical_aspects"] = (
        df["critical_aspects"].fillna("").map(lambda s: len(s.split("|")) if s else 0)
    )
    X["critical_elev_min"] = df["critical_elev_min"]
    X["no_critical_elev"] = df["critical_elev_min"].isna().astype(int)

    for c in MEASURED:
        X[c] = np.log1p(df[c]) if c in SKEWED else df[c]
    return X


def lag_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """Replace measurements by those of the previous day in the same region.

    Same-day values are not known when the bulletin is issued. Days without a
    bulletin on the day before get missing values.
    """

    prev = df[["date", "region_id", *MEASURED]].copy()
    prev["date"] += pd.Timedelta(days=1)
    out = df.drop(columns=MEASURED).merge(prev, on=["date", "region_id"], how="left")
    out.index = df.index
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def make_model(
    kind: str,
    features: Sequence[str],
    params: dict,
    class_weight: str | None = "balanced",
) -> Pipeline:
    """Build preprocessing plus classifier; everything is fitted on train only."""

    categorical = [c for c in ("major_region", "month", "subdivision") if c in features]
    if kind == "logreg" and "danger_level" in features:
        categorical.append("danger_level")  # no linear trend assumed
    numeric = [c for c in features if c not in categorical]

    scaler = [("scale", StandardScaler())] if kind == "logreg" else []
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), *scaler]),
                numeric,
            ),
        ],
        sparse_threshold=0,
    )
    if kind == "logreg":
        clf = LogisticRegression(
            class_weight=class_weight, max_iter=2000, **params
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=200,
            max_samples=0.3,  # faster, and trees differ more
            class_weight=class_weight,
            random_state=SEED,
            n_jobs=N_JOBS,
            **params,
        )
    return Pipeline([("prep", prep), ("clf", clf)])


def leave_one_winter_out(
    X: pd.DataFrame,
    y: pd.Series,
    winter: pd.Series,
    kind: str,
    features: Sequence[str],
    params: dict,
) -> pd.Series:
    """Out-of-fold scores, each winter predicted by a model of the others."""

    oof = pd.Series(np.nan, index=X.index)
    for w in winter.unique():
        held = winter == w
        model = make_model(kind, features, params).fit(X.loc[~held, features], y[~held])
        oof[held] = model.predict_proba(X.loc[held, features])[:, 1]
    return oof


def tune(
    X: pd.DataFrame, y: pd.Series, winter: pd.Series
) -> tuple[pd.DataFrame, dict, dict]:
    """Choose hyperparameters by mean ROC AUC over the held-out winters.

    Returns the full search table, the best parameters and their out-of-fold
    scores, both keyed by ``(model, feature set)``.
    """

    rows, best, oof = [], {}, {}
    for name, features in FEATURE_SETS.items():
        for kind, grid in PARAM_GRID.items():
            top = -np.inf
            for params in grid:
                scores = leave_one_winter_out(X, y, winter, kind, features, params)
                folds = [
                    roc_auc_score(y[winter == w], scores[winter == w])
                    for w in winter.unique()
                ]
                rows.append(
                    {
                        "model": kind,
                        "set": name,
                        "params": ", ".join(f"{k}={v}" for k, v in params.items()),
                        **{f"AUC {w}": a for w, a in zip(winter.unique(), folds)},
                        "mean AUC": np.mean(folds),
                    }
                )
                if np.mean(folds) > top:
                    top = np.mean(folds)
                    best[kind, name], oof[kind, name] = params, scores
    return pd.DataFrame(rows), best, oof


def _to_logit(p: np.ndarray | pd.Series) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)).reshape(-1, 1)


class RecalibratedModel:
    """Balanced classifier, mapped back to real probabilities.

    ``class_weight='balanced'`` inflates probabilities to a 50 % base rate. A
    logistic curve fitted on out-of-fold training scores undoes this. The
    mapping is monotone, so rankings (ROC, PR) do not change. The alarm
    threshold flags the given share of out-of-fold training region-days.
    """

    def __init__(self, kind: str, features: Sequence[str], params: dict):
        self.features = list(features)
        self.model = make_model(kind, features, params)
        self.calibrator = LogisticRegression(C=np.inf)
        self.threshold = np.nan

    def fit(
        self, X: pd.DataFrame, y: pd.Series, oof: pd.Series, alarm_share: float
    ) -> RecalibratedModel:
        self.model.fit(X[self.features], y)
        self.calibrator.fit(_to_logit(oof), y)
        calibrated = self.calibrator.predict_proba(_to_logit(oof))[:, 1]
        self.threshold = float(np.quantile(calibrated, 1 - alarm_share))
        return self

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(_to_logit(self.raw_score(X)))[:, 1]


def save_models(models: dict[tuple[str, str], RecalibratedModel]) -> None:
    """Store fitted models under ``models/`` (not versioned)."""

    MODELS.mkdir(parents=True, exist_ok=True)
    for (kind, name), model in models.items():
        joblib.dump(model, MODELS / f"{kind}_{name.lower()}.joblib", compress=3)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def score_table(
    y: pd.Series,
    probs: dict,
    thresholds: dict,
    base_rate: float,
    raw: dict | None = None,
) -> pd.DataFrame:
    """Metrics per model. ``base_rate`` (train) is the Brier reference."""

    y = np.asarray(y)
    reference = np.mean((y - base_rate) ** 2)
    rows = {}
    for key, p in probs.items():
        p = np.asarray(p)
        flagged = p >= thresholds[key] if thresholds.get(key) is not None else None
        brier = np.mean((y - p) ** 2)
        rows[key] = {
            "ROC AUC": roc_auc_score(y, p),
            "PR AUC": average_precision_score(y, p),
            "Recall": np.nan if flagged is None else y[flagged].sum() / y.sum(),
            "Precision": np.nan if flagged is None else y[flagged].mean(),
            "Flagged": np.nan if flagged is None else flagged.mean(),
            "Brier x1000": 1000 * brier,
            "Brier skill": 1 - brier / reference,
            "Raw Brier x1000": 1000 * np.mean((y - raw[key]) ** 2)
            if raw and key in raw
            else np.nan,
        }
    return pd.DataFrame(rows).T


def bootstrap_metrics(
    y: pd.Series,
    probs: dict,
    groups: pd.Series,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Bootstrap ROC AUC, PR AUC and Brier by resampling whole groups (days).

    All models see the same resamples, so differences between columns of the
    returned frames are paired.
    """

    y = np.asarray(y, dtype=float)
    codes, labels = pd.factorize(np.asarray(groups))
    k = len(labels)
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), n_boot).T
    pos = np.flatnonzero(y == 1)
    w_pos = counts[codes[pos]]  # weight of each positive (rows) per resample
    n_pos = w_pos.sum(axis=0)
    n_neg = np.bincount(codes, weights=1 - y, minlength=k) @ counts
    n_all = np.bincount(codes, minlength=k) @ counts

    def per_group(mask: np.ndarray) -> np.ndarray:
        return np.bincount(codes[mask], minlength=k)

    out = {m: {} for m in ("ROC AUC", "PR AUC", "Brier")}
    for key, p in probs.items():
        p = np.asarray(p, dtype=float)
        negative = y == 0
        # Per positive: rows ranked at or above it, by group. Only these counts
        # change between resamples, which avoids re-sorting all rows.
        above = np.array([per_group(negative & (p > p[i])) for i in pos]) @ counts
        tied = np.array([per_group(negative & (p == p[i])) for i in pos]) @ counts
        hits = np.array([per_group(~negative & (p >= p[i])) for i in pos]) @ counts
        flagged = above + tied + hits
        precision = np.divide(hits, flagged, out=np.zeros(hits.shape), where=flagged > 0)
        out["ROC AUC"][key] = 1 - (w_pos * (above + tied / 2)).sum(axis=0) / (n_pos * n_neg)
        out["PR AUC"][key] = (w_pos * precision).sum(axis=0) / n_pos
        out["Brier"][key] = np.bincount(codes, weights=(y - p) ** 2, minlength=k) @ counts / n_all
    return {m: pd.DataFrame(v) for m, v in out.items()}


def compare(
    y: pd.Series,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    groups: pd.Series,
    n_boot: int = 1000,
    seed: int = SEED,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Difference in ROC AUC and PR AUC (new minus ref) with 95 % CI and draws."""

    boot = bootstrap_metrics(y, {"new": p_new, "ref": p_ref}, groups, n_boot, seed)
    out, draws = {}, {}
    for m, f in (("ROC AUC", roc_auc_score), ("PR AUC", average_precision_score)):
        draws[m] = boot[m]["new"] - boot[m]["ref"]
        low, high = np.percentile(draws[m], [2.5, 97.5])
        out |= {f"d {m}": f(y, p_new) - f(y, p_ref), f"{m} low": low, f"{m} high": high}
    return out, pd.DataFrame(draws)


def gain_by_winter(
    df: pd.DataFrame, oof: dict, test_probs: dict, new: str = "C", ref: str = "A"
) -> pd.DataFrame:
    """Gain of one feature set over another in every held-out winter.

    Training winters use out-of-fold scores. The last row averages the four
    winters, with winters bootstrapped independently of each other.
    """

    rows = []
    for kind in MODEL_LABELS:
        diffs, draws = [], []
        for i, w in enumerate([*TRAIN_WINTERS, TEST_WINTER]):
            part = df[df["winter"] == w]
            if w == TEST_WINTER:
                p_new, p_ref = test_probs[kind, new], test_probs[kind, ref]
            else:
                p_new, p_ref = oof[kind, new][part.index], oof[kind, ref][part.index]
            res, draw = compare(part[TARGET], p_new, p_ref, part["date"], seed=SEED + i)
            label = f"{w} (test)" if w == TEST_WINTER else f"{w} (CV)"
            rows.append({"model": kind, "winter": label, **res})
            diffs.append(res)
            draws.append(draw)
        mean = {"model": kind, "winter": "Mean of 4 winters"}
        for m in ("ROC AUC", "PR AUC"):
            low, high = np.percentile(sum(d[m] for d in draws) / len(draws), [2.5, 97.5])
            mean |= {
                f"d {m}": np.mean([d[f"d {m}"] for d in diffs]),
                f"{m} low": low,
                f"{m} high": high,
            }
        rows.append(mean)
    return pd.DataFrame(rows)


def sensitivity(df: pd.DataFrame, best: dict, test_probs: dict) -> pd.DataFrame:
    """Gain C minus A on the test winter under alternative, prespecified choices.

    Hyperparameters stay as tuned for the main models.
    """

    base = FEATURE_SETS["A"]
    level = CONTEXT + BULLETIN_LEVEL
    lagged = lag_measurements(df)
    # name: (data, first training winter, reference features, new features)
    variants = {
        "Training without 2021/22": (df, 1, base, base + MEASURED),
        "Bulletin reduced to danger level": (df, 0, level, level + MEASURED),
        "Measurements of the previous day": (lagged, 0, base, base + MEASURED),
        "Only snow added (IMIS)": (df, 0, base, base + SNOW),
        "Only weather added (Open-Meteo)": (df, 0, base, base + WEATHER),
    }
    test = df["winter"] == TEST_WINTER
    y, days = df[TARGET], df["date"]
    weeks = days.dt.to_period("W").astype(str)

    rows = []
    for kind in MODEL_LABELS:
        main = test_probs[kind, "C"], test_probs[kind, "A"]
        pairs = {
            "Main result": (*main, days),
            "Bootstrap over weeks instead of days": (*main, weeks),
        }
        for name, (data, first, ref, new) in variants.items():
            X = build_features(data)
            train = data["winter"].isin(TRAIN_WINTERS[first:])
            p = [
                make_model(kind, feats, best[kind, s])
                .fit(X.loc[train, feats], y[train])
                .predict_proba(X.loc[test, feats])[:, 1]
                for feats, s in ((new, "C"), (ref, "A"))
            ]
            pairs[name] = (*p, days)
        for name, (p_new, p_ref, groups) in pairs.items():
            res, _ = compare(y[test], p_new, p_ref, groups[test])
            rows.append(
                {
                    "model": kind,
                    "variant": name,
                    "AUC reference": roc_auc_score(y[test], p_ref),
                    "AUC with measurements": roc_auc_score(y[test], p_new),
                    **res,
                }
            )
    return pd.DataFrame(rows)


def recall_at_budget(
    y: pd.Series, probs: dict, shares: Sequence[float] = (0.05, 0.10, 0.20, 0.30)
) -> pd.DataFrame:
    """Recall if the given share of region-days with the highest scores is flagged."""

    y = np.asarray(y)
    rows = {}
    for key, p in probs.items():
        hits = np.cumsum(y[np.argsort(-np.asarray(p), kind="stable")]) / y.sum()
        rows[key] = {f"top {s:.0%}": hits[int(s * len(y)) - 1] for s in shares}
    return pd.DataFrame(rows).T


def permutation_importance_by_winter(
    X: pd.DataFrame,
    y: pd.Series,
    winter: pd.Series,
    kind: str,
    params: dict,
    set_name: str = "C",
    n_repeats: int = 2,
) -> pd.DataFrame:
    """Drop in ROC AUC on each held-out winter when a feature group is shuffled."""

    features = FEATURE_SETS[set_name]
    rng = np.random.default_rng(SEED)
    out = {}
    for w in winter.unique():
        held = winter == w
        model = make_model(kind, features, params).fit(X.loc[~held, features], y[~held])
        Xw, yw = X.loc[held, features], y[held]
        base = roc_auc_score(yw, model.predict_proba(Xw)[:, 1])
        out[w] = {}
        for group, cols in IMPORTANCE_GROUPS.items():
            drops = []
            for _ in range(n_repeats):
                shuffled = Xw.copy()
                shuffled[cols] = Xw[cols].iloc[rng.permutation(len(Xw))].to_numpy()
                drops.append(base - roc_auc_score(yw, model.predict_proba(shuffled)[:, 1]))
            out[w][group] = np.mean(drops)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Odds ratios (statsmodels)
# ---------------------------------------------------------------------------


def fit_odds_model(df: pd.DataFrame, interaction: bool = False, cluster: str = "date"):
    """Logit for level, weekend and major region, adjusted for month and winter.

    Standard errors are clustered by ``date`` (or by date and region with
    ``cluster='both'``). Major region 8 has no accident days: its odds ratio is
    zero with an infinite interval, so its rows carry no information on the
    other coefficients and are dropped.
    """

    d = df[df["major_region"].astype(str) != "8"].copy()
    d["month"] = d["date"].dt.month.replace({10: 11})
    term = " * " if interaction else " + "
    formula = (
        f"{TARGET} ~ C(danger_level, Treatment(2)){term}is_weekend + is_holiday"
        " + C(major_region, Treatment('1')) + C(month, Treatment(1)) + C(winter)"
    )
    groups = pd.factorize(d["date"])[0]
    if cluster == "both":
        groups = np.column_stack([groups, pd.factorize(d["region_id"])[0]])
    return smf.logit(formula, d).fit(
        disp=0, maxiter=100, cov_type="cluster", cov_kwds={"groups": groups}
    )


def odds_ratios(result) -> pd.DataFrame:
    """Odds ratios of level, weekend, holiday and region with 95 % CI and p-value."""

    ci = result.conf_int()
    table = pd.DataFrame(
        {
            "OR": np.exp(result.params),
            "low": np.exp(ci[0]),
            "high": np.exp(ci[1]),
            "p": result.pvalues,
        }
    )
    table = table[~table.index.str.contains("Intercept|month|winter")]
    table.index = (
        table.index.str.replace(r"C\(danger_level.*?\)\)\[T\.(\d)\]", r"Level \1 vs 2", regex=True)
        .str.replace(
            r"C\(major_region.*?\)\)\[T\.(\d)\]",
            lambda hit: f"Region {hit[1]} ({REGION_NAMES[hit[1]]}) vs 1",
            regex=True,
        )
        .str.replace("is_weekend", "Weekend vs weekday")
        .str.replace("is_holiday", "Public holiday")
    )
    return table


def level_contrast(result, level: int, versus: int) -> pd.Series:
    """Odds ratio between two danger levels of a main-effects model (level 2 is the reference)."""

    names = list(result.params.index)
    contrast = np.zeros(len(names))
    for lv, sign in ((level, 1), (versus, -1)):
        if lv != 2:
            contrast[names.index(f"C(danger_level, Treatment(2))[T.{lv}]")] = sign
    test = result.t_test(contrast)
    low, high = np.exp(test.conf_int()[0])
    return pd.Series(
        {"OR": np.exp(test.effect[0]), "low": low, "high": high, "p": float(test.pvalue)},
        name=f"Level {level} vs {versus}",
    )


def weekend_effect_by_level(result) -> tuple[pd.DataFrame, float]:
    """Weekend odds ratio within each danger level and joint interaction p-value."""

    names = list(result.params.index)
    inter = [n for n in names if ":is_weekend" in n]
    rows = {}
    for level in (1, 2, 3, 4):
        contrast = np.zeros(len(names))
        contrast[names.index("is_weekend")] = 1
        for n in inter:
            if f"[T.{level}]" in n:
                contrast[names.index(n)] = 1
        est = contrast @ result.params.to_numpy()
        se = np.sqrt(contrast @ result.cov_params().to_numpy() @ contrast)
        rows[f"Level {level}"] = {
            "OR": np.exp(est),
            "low": np.exp(est - 1.96 * se),
            "high": np.exp(est + 1.96 * se),
            "p": 2 * norm.sf(abs(est / se)),
        }
    joint = np.zeros((len(inter), len(names)))
    for i, n in enumerate(inter):
        joint[i, names.index(n)] = 1
    p_joint = float(result.wald_test(joint, scalar=True).pvalue)
    return pd.DataFrame(rows).T, p_joint


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _finish(fig: plt.Figure, title: str, source: str = SOURCE) -> plt.Figure:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, -0.01, source, fontsize=8, color=MUTED, va="top")
    fig.tight_layout()
    return fig


def plot_odds(tables: Sequence[tuple[str, pd.DataFrame]], title: str) -> plt.Figure:
    """Forest plots of odds ratios with 95 % CI on a log axis."""

    fig, axes = plt.subplots(1, len(tables), figsize=(12, 4.8), squeeze=False)
    for ax, (name, t) in zip(axes[0], tables):
        pos = np.arange(len(t))[::-1]
        ax.hlines(pos, t["low"], t["high"], color=SET_COLORS["A"], linewidth=2)
        ax.plot(t["OR"], pos, "o", color=SET_COLORS["A"], markersize=8)
        for y, (_, r) in zip(pos, t.iterrows()):
            ax.annotate(
                f"{r['OR']:.2f}", (r["OR"], y), (0, 7), textcoords="offset points",
                ha="center", fontsize=8, color=INK,
            )
        ax.axvline(1, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ticks = [v for v in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)
                 if t["low"].min() * 0.9 <= v <= t["high"].max() * 1.1]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.set_yticks(pos, t.index)
        ax.set_ylim(-0.6, len(t) - 0.3)
        ax.set_xlabel("Odds ratio, log scale (95 % CI, clustered by day and region)", color=INK)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        _style(ax)
    return _finish(fig, title)


def plot_curves(y: pd.Series, probs: dict, level_prob: np.ndarray) -> plt.Figure:
    """ROC (top) and precision-recall curves (bottom) per model type."""

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    for col, kind in enumerate(MODEL_LABELS):
        roc, pr = axes[0, col], axes[1, col]
        for name in FEATURE_SETS:
            p = probs[kind, name]
            style = {
                "color": SET_COLORS[name],
                "linewidth": 2,
                "linestyle": ":" if name == "Context" else "-",
            }
            fpr, tpr, _ = roc_curve(y, p)
            roc.plot(fpr, tpr, label=f"{SET_LABELS[name]} ({roc_auc_score(y, p):.3f})", **style)
            prec, rec, _ = precision_recall_curve(y, p)
            pr.plot(
                rec, prec, drawstyle="steps-post",
                label=f"{SET_LABELS[name]} ({average_precision_score(y, p):.3f})", **style,
            )
        # The bulletin level alone gives only a few operating points.
        marker = {"color": INK, "marker": "D", "markersize": 6, "linestyle": "none"}
        fpr, tpr, _ = roc_curve(y, level_prob)
        roc.plot(fpr[1:-1], tpr[1:-1], label="Danger level alone (cut-offs)", **marker)
        prec, rec, _ = precision_recall_curve(y, level_prob)
        pr.plot(rec[:-1], prec[:-1], label="Danger level alone (cut-offs)", **marker)

        roc.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Chance (0.500)")
        pr.axhline(np.mean(y), color=MUTED, linestyle="--", linewidth=1,
                   label=f"Base rate ({np.mean(y):.4f})")
        roc.set(xlabel="False positive rate", ylabel="Recall (true positive rate)")
        pr.set(xlabel="Recall", ylabel="Precision (axis cut at 0.1)", ylim=(0, 0.1), xlim=(0, 1.01))
        roc.set_title(f"{MODEL_LABELS[kind]}: ROC (AUC)", loc="left", fontsize=10)
        pr.set_title(f"{MODEL_LABELS[kind]}: precision-recall (PR AUC)", loc="left", fontsize=10)
        roc.legend(fontsize=8, frameon=False, loc="lower right")
        pr.legend(fontsize=8, frameon=False, loc="upper right")
        _style(roc)
        _style(pr)
    return _finish(fig, "Ranking of region-days in the test winter 2024/25")


def calibration_table(y: pd.Series, p: np.ndarray, bins: int = 6) -> pd.DataFrame:
    """Predicted vs observed rate in bins of equal expected accident days."""

    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p")
    share = d["p"].cumsum() / d["p"].sum()
    d["bin"] = np.minimum((share * bins).astype(int), bins - 1)
    t = d.groupby("bin").agg(n=("y", "size"), events=("y", "sum"), predicted=("p", "mean"))
    t["observed"] = t["events"] / t["n"]
    t["low"], t["high"] = proportion_confint(t["events"], t["n"], method="wilson")
    return t


def plot_calibration(y: pd.Series, probs: dict) -> plt.Figure:
    """Reliability of the recalibrated probabilities on log axes."""

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, kind in zip(axes, MODEL_LABELS):
        ax.plot([1e-4, 1], [1e-4, 1], color=MUTED, linestyle="--", linewidth=1,
                label="Perfect calibration")
        for name, marker in (("A", "o"), ("B", "s"), ("C", "^")):
            t = calibration_table(y, probs[kind, name])
            ax.errorbar(
                t["predicted"], t["observed"],
                yerr=[t["observed"] - t["low"], t["high"] - t["observed"]],
                color=SET_COLORS[name], marker=marker, markersize=7, linewidth=2,
                elinewidth=1, label=SET_LABELS[name],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlim=(6e-4, 0.09), ylim=(6e-4, 0.09))
        ax.set_xticks([1e-3, 3e-3, 1e-2, 3e-2])
        ax.set_yticks([1e-3, 3e-3, 1e-2, 3e-2])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1%}"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Predicted probability per region-day (log scale)")
        ax.set_title(MODEL_LABELS[kind], loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        _style(ax)
    axes[0].set_ylabel("Observed share of accident days (log scale)")
    return _finish(fig, "Calibration in the test winter 2024/25 (Wilson 95 % CI per bin)")


def plot_gain(table: pd.DataFrame) -> plt.Figure:
    """ROC AUC and PR AUC gain of C over A per held-out winter, both models."""

    winters = list(dict.fromkeys(table["winter"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, metric in zip(axes, ("ROC AUC", "PR AUC")):
        for kind, shift, color, marker in (
            ("logreg", 0.13, INK, "o"), ("rf", -0.13, "#6a4ce2", "s"),
        ):
            t = table[table["model"] == kind].set_index("winter").loc[winters]
            pos = np.arange(len(winters))[::-1] + shift
            ax.hlines(pos, t[f"{metric} low"], t[f"{metric} high"], color=color, linewidth=2)
            ax.plot(t[f"d {metric}"], pos, marker, color=color, markersize=8,
                    label=MODEL_LABELS[kind])
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1)
        ax.set_yticks(np.arange(len(winters))[::-1], winters)
        ax.set_ylim(-0.5, len(winters) - 0.5)
        ax.set_xlabel(f"Difference in {metric}, C minus A (95 % CI over days)")
        _style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False,
               loc="upper right", ncols=2)
    return _finish(fig, "Gain from adding measurements to the bulletin")


def plot_importance(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    """Mean permutation importance, with one dot per held-out winter."""

    order = sum(t.mean(axis=1) for t in tables.values()).sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, sharex=True)
    markers = ("o", "s", "^")
    for ax, (kind, t) in zip(axes, tables.items()):
        t = t.loc[order]
        ax.barh(t.index, t.mean(axis=1), color=SET_COLORS["A"], height=0.6, label="Mean")
        for w, marker in zip(t.columns, markers):
            ax.plot(t[w], t.index, marker, color=INK, markerfacecolor="white",
                    markersize=5, linestyle="none", label=f"Held out {w}")
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_xlabel("Drop in ROC AUC when the group is shuffled")
        ax.set_title(MODEL_LABELS[kind], loc="left", fontsize=10)
        _style(ax)
        ax.grid(axis="y", visible=False)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    return _finish(fig, "Permutation importance by feature group (set C, training winters)")
