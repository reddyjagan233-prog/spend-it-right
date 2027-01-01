"""EnCode 2027 'Spend It Right' — Step 1: ER model + greedy knapsack recommender.

Design choices (honest & leak-free):
- Target: engagement rate (er, in %), trained on log1p(er).
  NEVER predicts potential_reach (~30% of followers -> leakage).
- Ranking cost: non-leaky follower-tier CPM estimate (ranking_cost_inr),
  anchored on day1.py's Rs 200 / 1k followers baseline.
  The CSV's original est_cost_inr depends on actual ER, so ranking by
  pred_eng / est_cost_inr would be circular (followers cancel out and it
  just rewards rows where the model overpredicted ER). est_cost_inr is kept
  for display/comparison only and clearly labelled as an estimate.
- Confidence band: empirical 10th and 90th percentile residuals from the
  held-out 20% test split (day1.py split, seed 42), per platform when
  n_test >= 50, otherwise global.
- Catalog scoring: 5-fold out-of-fold predictions so no creator is scored
  by a model trained on its own observed ER.
- Explanations: top 2 feature drivers from leave-one-feature-at-baseline
  deltas on the fitted HistGradientBoosting pipeline.

Run directly to verify validation parity and test sample budgets:
    python recommender.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
DEFAULT_CSV = HERE / "creators_clean.csv"
FEATURES = ["log_followers", "platform", "niche", "country"]
RANDOM_STATE = 42
MIN_PLATFORM_RESIDUALS = 50

# Illustrative follower-tier CPM (INR per 1,000 followers) — NOT real pricing.
# Anchored on day1.py's Rs 200 / 1k base rate (mid tier).
# Strictly independent of actual ER to avoid circularity/leakage in ranking.
TIER_CPM_INR: list[tuple[float, float, str]] = [
    (100_000, 250.0, "micro (<100K)"),
    (1_000_000, 200.0, "mid (100K-1M)"),
    (10_000_000, 150.0, "macro (1M-10M)"),
    (float("inf"), 100.0, "mega (10M+)"),
]

VALID_GOALS = ("engagement", "awareness", "balanced")


@dataclass
class ResidualBands:
    global_low: float
    global_high: float
    global_mae: float
    global_n: int
    by_platform: dict[str, tuple[float, float, int]]

    def band_for(self, platform: str, pred_er: float) -> tuple[float, float, str]:
        """Return (low, high, source_label) clipped at ER >= 0."""
        if platform in self.by_platform:
            q_lo, q_hi, _ = self.by_platform[platform]
            source = f"{platform} held-out residuals"
        else:
            q_lo, q_hi = self.global_low, self.global_high
            source = "global held-out residuals"
        low = max(0.0, float(pred_er) + q_lo)
        high = max(low, float(pred_er) + q_hi)
        return low, high, source


@dataclass
class RecommenderArtifacts:
    catalog: pd.DataFrame
    model: Pipeline
    baseline_row: dict[str, object]
    validation_table: pd.DataFrame
    residuals: ResidualBands
    test_eval_df: pd.DataFrame
    train_median_er: float


def _build_pipeline(estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), ["log_followers"]),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), ["platform", "niche", "country"]),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def assign_tier_cost(followers: float) -> tuple[str, float, float]:
    """Return (tier_label, cpm_inr, ranking_cost_inr) from followers only."""
    for upper, cpm, label in TIER_CPM_INR:
        if followers < upper:
            cost = round(followers / 1000.0 * cpm)
            return label, cpm, float(cost)
    _, cpm, label = TIER_CPM_INR[-1]
    return label, cpm, float(round(followers / 1000.0 * cpm))


def _evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "model": name,
        "MAE (ER pts)": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "Median AE": round(float(median_absolute_error(y_true, y_pred)), 3),
    }


def _compute_residual_bands(
    platforms: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> ResidualBands:
    """Empirical 10th-90th percentile residuals (80% interval) on test split."""
    errors = y_true - y_pred
    global_low = float(np.quantile(errors, 0.10))
    global_high = float(np.quantile(errors, 0.90))
    global_mae = float(mean_absolute_error(y_true, y_pred))

    by_platform: dict[str, tuple[float, float, int]] = {}
    for plat in sorted(platforms.unique()):
        mask = (platforms == plat).to_numpy()
        n = int(mask.sum())
        if n >= MIN_PLATFORM_RESIDUALS:
            e = errors[mask]
            by_platform[plat] = (
                float(np.quantile(e, 0.10)),
                float(np.quantile(e, 0.90)),
                n,
            )

    return ResidualBands(
        global_low=global_low,
        global_high=global_high,
        global_mae=global_mae,
        global_n=int(len(errors)),
        by_platform=by_platform,
    )


def _predict_er(pipe: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    return np.expm1(pipe.predict(frame[FEATURES])).clip(min=0.0)


def fit_recommender(csv_path: Path | str = DEFAULT_CSV) -> RecommenderArtifacts:
    """Load creators_clean.csv, validate models, calibrate bands, score catalog."""
    df = pd.read_csv(csv_path).copy()
    required = {"name", "platform", "country", "topic", "niche",
                "followers", "log_followers", "er", "est_cost_inr"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    # 1. Reproduce day1.py 80/20 held-out validation table & residual bands.
    train, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    train_median_er = float(train["er"].median())
    y_test = test["er"].to_numpy()

    val_rows = [
        _evaluate(
            "Baseline (median ER)",
            y_test,
            np.full(len(test), train_median_er),
        )
    ]

    fitted_hgb = None
    hgb_test_pred = None
    for label, est in [
        ("Ridge", Ridge()),
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ]:
        pipe = _build_pipeline(est)
        pipe.fit(train[FEATURES], np.log1p(train["er"]))
        pred = _predict_er(pipe, test)
        val_rows.append(_evaluate(label, y_test, pred))
        if label == "HistGradientBoosting":
            fitted_hgb = pipe
            hgb_test_pred = pred

    validation_table = pd.DataFrame(val_rows)
    residuals = _compute_residual_bands(test["platform"], y_test, hgb_test_pred)
    test_eval_df = pd.DataFrame({
        "y_true": y_test,
        "y_pred": hgb_test_pred,
        "residual": y_test - hgb_test_pred,
        "platform": test["platform"].to_numpy(),
        "niche": test["niche"].to_numpy(),
    })

    # 2. Out-of-fold predicted ER for the full catalog (avoids in-sample optimism).
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = np.zeros(len(df), dtype=float)
    for tr_idx, va_idx in kf.split(df):
        fold_pipe = _build_pipeline(
            HistGradientBoostingRegressor(random_state=RANDOM_STATE)
        )
        fold_pipe.fit(df.iloc[tr_idx][FEATURES], np.log1p(df.iloc[tr_idx]["er"]))
        oof_pred[va_idx] = _predict_er(fold_pipe, df.iloc[va_idx])

    df["pred_er"] = oof_pred

    # 3. Non-leaky follower-tier CPM cost for ranking & budget fill.
    tier_info = df["followers"].map(assign_tier_cost)
    df["follower_tier"] = tier_info.map(lambda x: x[0])
    df["cpm_inr"] = tier_info.map(lambda x: x[1])
    df["ranking_cost_inr"] = tier_info.map(lambda x: x[2])

    # 4. Confidence bands & expected engagements.
    lows, highs, sources = [], [], []
    for plat, pred in zip(df["platform"], df["pred_er"]):
        lo, hi, src = residuals.band_for(plat, pred)
        lows.append(lo)
        highs.append(hi)
        sources.append(src)
    df["pred_er_low"] = lows
    df["pred_er_high"] = highs
    df["band_source"] = sources

    df["expected_engagements"] = df["followers"] * df["pred_er"] / 100.0
    df["expected_eng_low"] = df["followers"] * df["pred_er_low"] / 100.0
    df["expected_eng_high"] = df["followers"] * df["pred_er_high"] / 100.0

    # Unit efficiency metrics (strictly on non-leaky ranking_cost_inr).
    df["eng_per_rupee"] = df["expected_engagements"] / df["ranking_cost_inr"]
    df["reach_per_rupee"] = df["followers"] / df["ranking_cost_inr"]

    # Descriptive data-quality flag only — NEVER used for ranking.
    df["low_er_data_flag"] = df["er"] <= 0.05

    # Training baseline row for leave-one-feature-at-baseline explanations.
    baseline_row = {
        "log_followers": float(train["log_followers"].median()),
        "platform": str(train["platform"].mode().iloc[0]),
        "niche": str(train["niche"].mode().iloc[0]),
        "country": str(train["country"].mode().iloc[0]),
    }

    # Refit final explanation model on all data? No — keep the exact 80/20
    # fitted_hgb so explanations stay strictly consistent with the reported table.
    return RecommenderArtifacts(
        catalog=df,
        model=fitted_hgb,
        baseline_row=baseline_row,
        validation_table=validation_table,
        residuals=residuals,
        test_eval_df=test_eval_df,
        train_median_er=train_median_er,
    )


def _format_followers(count: float) -> str:
    if count >= 1e6:
        return f"{count / 1e6:.1f}M"
    if count >= 1e3:
        return f"{count / 1e3:.0f}K"
    return f"{count:.0f}"


def _feature_label(feature: str, row: pd.Series) -> str:
    if feature == "log_followers":
        return f"audience size ({_format_followers(float(row['followers']))})"
    if feature == "platform":
        return f"{row['platform'].title()} platform"
    if feature == "niche":
        return f"{str(row['niche']).replace('_', ' ')} niche"
    if feature == "country":
        c_val = "Unknown" if pd.isna(row["country"]) else str(row["country"])
        return f"{c_val} market"
    return feature


def explain_creator(
    row: pd.Series,
    model: Pipeline,
    baseline_row: dict[str, object],
    goal: str,
) -> str:
    """Plain-language explanation from top leave-one-feature-at-baseline deltas."""
    base_input = pd.DataFrame([{f: row[f] for f in FEATURES}])
    full_pred = float(_predict_er(model, base_input)[0])

    # Batch all 4 single-feature perturbations into one predict call.
    perturbed_rows = []
    for feat in FEATURES:
        copy_row = {f: row[f] for f in FEATURES}
        copy_row[feat] = baseline_row[feat]
        perturbed_rows.append(copy_row)
    perturbed_preds = _predict_er(model, pd.DataFrame(perturbed_rows))

    deltas = []
    for feat, p_pred in zip(FEATURES, perturbed_preds):
        delta = full_pred - float(p_pred)
        if abs(delta) >= 0.05:
            deltas.append((feat, delta))
    deltas.sort(key=lambda item: abs(item[1]), reverse=True)

    goal_phrase = {
        "engagement": f"{row['eng_per_rupee']:.3f} est. engagements/Rs",
        "awareness": f"{row['reach_per_rupee']:.1f} followers/Rs",
        "balanced": (
            f"{row['eng_per_rupee']:.3f} est. eng/Rs & "
            f"{row['reach_per_rupee']:.1f} followers/Rs"
        ),
    }[goal]

    cost_lakh = float(row["ranking_cost_inr"]) / 1e5
    parts = [
        f"Strong {goal} value ({goal_phrase}) at ~Rs {cost_lakh:.2f}L "
        f"({row['follower_tier']} tier)."
    ]

    if deltas:
        driver_bits = []
        for feat, delta in deltas[:2]:
            direction = "lifts" if delta > 0 else "lowers"
            driver_bits.append(
                f"{_feature_label(feat, row)} {direction} pred ER by {abs(delta):.2f} pts"
            )
        baseline_label = (
            f"{str(baseline_row['platform']).title()}/"
            f"{str(baseline_row['niche']).replace('_', ' ')}"
        )
        parts.append(
            f"Top drivers (vs typical {baseline_label} baseline): "
            + "; ".join(driver_bits)
            + "."
        )
    else:
        parts.append("Predicted ER sits close to the training baseline across all features.")

    band_width = float(row["pred_er_high"] - row["pred_er_low"])
    if band_width >= 2.5:
        parts.append(f"Wide uncertainty band ({row['pred_er_low']:.2f}-{row['pred_er_high']:.2f}%).")
    if bool(row.get("low_er_data_flag", False)):
        parts.append("Note: source CSV lists ER <= 0.05% — verify account stats before booking.")

    return " ".join(parts)


def _normalize_filter(value: str | Iterable[str] | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() in ("", "all", "any"):
            return None
        return [value.strip()]
    items = [str(v).strip() for v in value if str(v).strip().lower() not in ("", "all", "any")]
    return items or None


def _minmax_norm(series: pd.Series) -> pd.Series:
    lo, hi = float(series.min()), float(series.max())
    if hi <= lo:
        return pd.Series(1.0, index=series.index)
    return (series - lo) / (hi - lo)


def _risk_label(rel_band_width: float) -> str:
    if rel_band_width <= 1.2:
        return "Moderate"
    if rel_band_width <= 2.2:
        return "High"
    return "Very High"


def _prepare_pool(
    artifacts: RecommenderArtifacts,
    budget_inr: float,
    niche: str | Iterable[str] | None = None,
    platform: str | Iterable[str] | None = None,
    country: str | None = "India",
    exclude_tiktok_in_india: bool = True,
    exclude_niches: str | Iterable[str] | None = None,
    min_followers: float = 0.0,
    cpm_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str | None, int]:
    """Filter catalog and apply simulated CPM multiplier cleanly."""
    if cpm_multiplier <= 0:
        raise ValueError("cpm_multiplier must be positive.")
    if min_followers < 0:
        raise ValueError("min_followers must be >= 0.")

    pool = artifacts.catalog.copy()
    country_norm = (
        None
        if (country is None or country.strip().lower() in ("", "all", "any"))
        else country.strip()
    )
    if country_norm is not None:
        pool = pool[pool["country"].str.lower() == country_norm.lower()]
        if country_norm.lower() == "india" and exclude_tiktok_in_india:
            pool = pool[pool["platform"].str.lower() != "tiktok"]

    platform_list = _normalize_filter(platform)
    if platform_list is not None:
        allowed = {p.lower() for p in platform_list}
        pool = pool[pool["platform"].str.lower().isin(allowed)]

    niche_list = _normalize_filter(niche)
    if niche_list is not None:
        allowed = {n.lower() for n in niche_list}
        pool = pool[pool["niche"].str.lower().isin(allowed)]

    excl_list = _normalize_filter(exclude_niches)
    if excl_list is not None:
        blocked = {n.lower() for n in excl_list}
        pool = pool[~pool["niche"].str.lower().isin(blocked)]

    if min_followers > 0:
        pool = pool[pool["followers"] >= float(min_followers)]

    # Apply simulated pricing multiplier (strictly independent of actual ER).
    if cpm_multiplier != 1.0:
        pool["cpm_inr"] = pool["cpm_inr"] * float(cpm_multiplier)
        pool["ranking_cost_inr"] = (pool["followers"] / 1000.0 * pool["cpm_inr"]).round()
        pool["eng_per_rupee"] = pool["expected_engagements"] / pool["ranking_cost_inr"]
        pool["reach_per_rupee"] = pool["followers"] / pool["ranking_cost_inr"]

    candidate_count = int(len(pool))
    affordable = pool[pool["ranking_cost_inr"] <= budget_inr].copy()
    return pool, affordable, country_norm, candidate_count


def _empty_summary(
    budget_inr: float,
    goal_key: str,
    country_norm: str | None,
    candidate_count: int,
    max_per_niche: int | None,
    cpm_multiplier: float,
    warnings: list[str],
) -> dict:
    return {
        "budget_inr": float(budget_inr),
        "total_cost_inr": 0.0,
        "remaining_budget_inr": float(budget_inr),
        "budget_used_pct": 0.0,
        "num_creators": 0,
        "candidate_pool_size": candidate_count,
        "affordable_pool_size": 0,
        "total_followers_reached": 0.0,
        "total_expected_engagements": 0.0,
        "expected_eng_low": 0.0,
        "expected_eng_high": 0.0,
        "weighted_pred_er": 0.0,
        "eng_per_lakh": 0.0,
        "risk_level": "N/A",
        "niche_mix": {},
        "platform_mix": {},
        "goal": goal_key,
        "country_scope": country_norm or "All",
        "max_per_niche": max_per_niche,
        "cap_relaxed": False,
        "final_niche_cap": max_per_niche,
        "pass2_creators_count": 0,
        "cpm_multiplier": float(cpm_multiplier),
        "cost_basis": (
            f"Simulated follower-tier CPM x{cpm_multiplier:.2f} "
            "(base: micro 250 / mid 200 / macro 150 / mega 100 INR per 1K) — NOT real pricing."
        ),
        "warnings": warnings,
    }


def _greedy_fill(
    affordable: pd.DataFrame,
    budget_inr: float,
    max_per_niche: int | None,
    max_creators: int | None,
) -> tuple[pd.DataFrame, float, int]:
    selected_indices: list[int] = []
    niche_counts: dict[str, int] = {}
    remaining = float(budget_inr)
    skipped_for_cap = 0

    for idx, row in affordable.iterrows():
        if max_creators is not None and len(selected_indices) >= max_creators:
            break
        cost = float(row["ranking_cost_inr"])
        if cost > remaining:
            continue
        row_niche = str(row["niche"])
        if max_per_niche is not None and niche_counts.get(row_niche, 0) >= max_per_niche:
            skipped_for_cap += 1
            continue
        selected_indices.append(idx)
        niche_counts[row_niche] = niche_counts.get(row_niche, 0) + 1
        remaining -= cost

    return affordable.loc[selected_indices].copy().reset_index(drop=True), remaining, skipped_for_cap


def _greedy_fill_two_pass(
    affordable: pd.DataFrame,
    budget_inr: float,
    max_per_niche: int | None,
    max_creators: int | None,
) -> tuple[pd.DataFrame, float, bool, int | None, int]:
    """Pass 1 respects max_per_niche. Pass 2 (if needed) relaxes ONLY max_per_niche by +1."""
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    selection_passes: list[int] = []
    applied_caps: list[int | None] = []
    niche_counts: dict[str, int] = {}
    remaining = float(budget_inr)

    # Pass 1: strict initial niche cap.
    for idx, row in affordable.iterrows():
        if max_creators is not None and len(selected_indices) >= max_creators:
            break
        cost = float(row["ranking_cost_inr"])
        if cost > remaining:
            continue
        row_niche = str(row["niche"])
        if max_per_niche is not None and niche_counts.get(row_niche, 0) >= max_per_niche:
            continue
        selected_indices.append(idx)
        selected_set.add(idx)
        selection_passes.append(1)
        applied_caps.append(max_per_niche)
        niche_counts[row_niche] = niche_counts.get(row_niche, 0) + 1
        remaining -= cost

    cap_relaxed = False
    final_cap = max_per_niche
    pass2_count = 0

    # Pass 2: only if unspent budget remains, cap is active, and at least one
    # unselected eligible creator actually fits within remaining budget.
    if max_per_niche is not None and remaining > 0:
        current_cap = max_per_niche
        while max_creators is None or len(selected_indices) < max_creators:
            fits_any = False
            for idx, row in affordable.iterrows():
                if idx not in selected_set and float(row["ranking_cost_inr"]) <= remaining:
                    fits_any = True
                    break
            if not fits_any:
                break

            current_cap += 1
            added_this_round = 0
            for idx, row in affordable.iterrows():
                if max_creators is not None and len(selected_indices) >= max_creators:
                    break
                if idx in selected_set:
                    continue
                cost = float(row["ranking_cost_inr"])
                if cost > remaining:
                    continue
                row_niche = str(row["niche"])
                if niche_counts.get(row_niche, 0) >= current_cap:
                    continue
                selected_indices.append(idx)
                selected_set.add(idx)
                selection_passes.append(2)
                applied_caps.append(current_cap)
                niche_counts[row_niche] = niche_counts.get(row_niche, 0) + 1
                remaining -= cost
                added_this_round += 1

            if added_this_round > 0:
                cap_relaxed = True
                final_cap = current_cap
                pass2_count += added_this_round

    shortlist = affordable.loc[selected_indices].copy().reset_index(drop=True)
    shortlist["selection_pass"] = selection_passes
    shortlist["applied_niche_cap"] = applied_caps
    return shortlist, remaining, cap_relaxed, final_cap, pass2_count


def recommend(
    artifacts: RecommenderArtifacts,
    budget_inr: float,
    goal: str = "engagement",
    niche: str | Iterable[str] | None = None,
    platform: str | Iterable[str] | None = None,
    country: str | None = "India",
    exclude_tiktok_in_india: bool = True,
    max_per_niche: int | None = 2,
    max_creators: int | None = None,
    exclude_niches: str | Iterable[str] | None = None,
    min_followers: float = 0.0,
    cpm_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Two-pass greedy knapsack under budget, niche cap, and brand-safety filters.

    Pass 1 strictly respects max_per_niche. Pass 2 runs only when unspent budget
    remains and another eligible creator fits, relaxing ONLY max_per_niche by +1
    at a time. Never exceeds budget or violates excluded niches, platforms,
    min_followers, or max_creators.

    Returns (shortlist_df, summary_dict).
    """
    if budget_inr <= 0:
        raise ValueError("budget_inr must be positive.")
    goal_key = goal.strip().lower()
    if goal_key not in VALID_GOALS:
        raise ValueError(f"goal must be one of {VALID_GOALS}, got {goal!r}.")
    if max_per_niche is not None and max_per_niche < 1:
        raise ValueError("max_per_niche must be >= 1 or None.")
    if max_creators is not None and max_creators < 1:
        raise ValueError("max_creators must be >= 1 or None.")

    _, affordable, country_norm, candidate_count = _prepare_pool(
        artifacts,
        budget_inr=budget_inr,
        niche=niche,
        platform=platform,
        country=country,
        exclude_tiktok_in_india=exclude_tiktok_in_india,
        exclude_niches=exclude_niches,
        min_followers=min_followers,
        cpm_multiplier=cpm_multiplier,
    )
    affordable_count = int(len(affordable))
    warnings: list[str] = []

    if affordable.empty:
        warnings.append(
            "No creators fit this budget and filter set using simulated tier CPM estimates. "
            "Try raising the budget, relaxing brand-safety/audience filters, or switching country to All."
        )
        return pd.DataFrame(), _empty_summary(
            budget_inr, goal_key, country_norm, candidate_count,
            max_per_niche, cpm_multiplier, warnings,
        )

    # Compute ranking objective over the affordable pool.
    if goal_key == "engagement":
        affordable["rank_score"] = affordable["eng_per_rupee"]
    elif goal_key == "awareness":
        affordable["rank_score"] = affordable["reach_per_rupee"]
    else:
        affordable["rank_score"] = (
            0.5 * _minmax_norm(affordable["eng_per_rupee"])
            + 0.5 * _minmax_norm(affordable["reach_per_rupee"])
        )

    affordable = affordable.sort_values(
        by=["rank_score", "expected_engagements", "ranking_cost_inr", "name"],
        ascending=[False, False, True, True],
    )

    shortlist, remaining, cap_relaxed, final_cap, pass2_count = _greedy_fill_two_pass(
        affordable, budget_inr, max_per_niche, max_creators
    )

    explanations = []
    for _, row in shortlist.iterrows():
        text = explain_creator(row, artifacts.model, artifacts.baseline_row, goal_key)
        if int(row["selection_pass"]) == 2:
            text += (
                f" Added in pass 2 after relaxing the niche cap from "
                f"{max_per_niche} to {int(row['applied_niche_cap'])} to use remaining budget."
            )
        explanations.append(text)
    shortlist["explanation"] = explanations

    out_cols = [
        "name", "platform", "country", "niche", "followers", "follower_tier",
        "cpm_inr", "ranking_cost_inr", "est_cost_inr",
        "pred_er", "pred_er_low", "pred_er_high", "band_source",
        "expected_engagements", "expected_eng_low", "expected_eng_high",
        "eng_per_rupee", "reach_per_rupee", "rank_score",
        "selection_pass", "applied_niche_cap",
        "low_er_data_flag", "explanation",
    ]
    shortlist = shortlist[out_cols]

    total_cost = float(shortlist["ranking_cost_inr"].sum())
    total_followers = float(shortlist["followers"].sum())
    total_eng = float(shortlist["expected_engagements"].sum())
    total_eng_low = float(shortlist["expected_eng_low"].sum())
    total_eng_high = float(shortlist["expected_eng_high"].sum())
    weighted_er = (total_eng / total_followers * 100.0) if total_followers > 0 else 0.0
    eng_per_lakh = (total_eng / (total_cost / 1e5)) if total_cost > 0 else 0.0
    rel_width = ((total_eng_high - total_eng_low) / total_eng) if total_eng > 0 else 0.0

    # Honest operational & statistical warnings.
    if country_norm is not None:
        warnings.append(
            f"Prediction error bands are calibrated on the global 20% held-out split "
            f"(n={artifacts.residuals.global_n:,}), not {country_norm} alone."
        )
    if cap_relaxed:
        warnings.append(
            f"Niche cap relaxed from {max_per_niche} to {final_cap} per niche in pass 2 "
            f"to use remaining budget ({pass2_count} creator(s) added). "
            "Excluded niches, platforms, min followers, and max creators stayed intact."
        )
    if int(shortlist["low_er_data_flag"].sum()) > 0:
        flagged = int(shortlist["low_er_data_flag"].sum())
        warnings.append(
            f"{flagged} selected creator(s) have ER <= 0.05% in the source CSV "
            "(possible data artifact). Ranking ignores actual ER; verify directly."
        )
    if (
        len(shortlist) == affordable_count
        and (budget_inr - total_cost) > budget_inr * 0.10
    ):
        tail = (
            f"{candidate_count - affordable_count} larger creator(s) exceed budget"
            if candidate_count > affordable_count
            else "all creators matching your filters are already selected"
        )
        warnings.append(
            f"Niche pool exhausted at this budget: all {affordable_count} affordable "
            f"creator(s) in scope were selected, leaving Rs {(budget_inr - total_cost)/1e5:.2f}L "
            f"unspent ({tail})."
        )
    if candidate_count < 20:
        warnings.append(
            f"Small candidate pool ({candidate_count} creators match filters). "
            "Treat shortlist as directional only."
        )

    summary = {
        "budget_inr": float(budget_inr),
        "total_cost_inr": total_cost,
        "remaining_budget_inr": float(budget_inr - total_cost),
        "budget_used_pct": round(total_cost / budget_inr * 100.0, 1),
        "num_creators": int(len(shortlist)),
        "candidate_pool_size": candidate_count,
        "affordable_pool_size": affordable_count,
        "total_followers_reached": total_followers,
        "total_expected_engagements": total_eng,
        "expected_eng_low": total_eng_low,
        "expected_eng_high": total_eng_high,
        "weighted_pred_er": round(weighted_er, 2),
        "eng_per_lakh": eng_per_lakh,
        "rel_band_width": round(rel_width, 2),
        "risk_level": _risk_label(rel_width),
        "band_aggregation_note": (
            "Portfolio low/high sums per-creator 10th-90th percentile bounds "
            "(conservative correlated-error range)."
        ),
        "niche_mix": shortlist["niche"].value_counts().to_dict(),
        "platform_mix": shortlist["platform"].value_counts().to_dict(),
        "goal": goal_key,
        "country_scope": country_norm or "All",
        "max_per_niche": max_per_niche,
        "cap_relaxed": cap_relaxed,
        "final_niche_cap": final_cap,
        "pass2_creators_count": pass2_count,
        "cpm_multiplier": float(cpm_multiplier),
        "cost_basis": (
            f"Simulated follower-tier CPM x{cpm_multiplier:.2f} "
            "(base: micro 250 / mid 200 / macro 150 / mega 100 INR per 1K) — NOT real pricing."
        ),
        "warnings": warnings,
    }
    return shortlist, summary


def recommend_baseline_largest(
    artifacts: RecommenderArtifacts,
    budget_inr: float,
    niche: str | Iterable[str] | None = None,
    platform: str | Iterable[str] | None = None,
    country: str | None = "India",
    exclude_tiktok_in_india: bool = True,
    max_per_niche: int | None = 2,
    max_creators: int | None = None,
    exclude_niches: str | Iterable[str] | None = None,
    min_followers: float = 0.0,
    cpm_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Naive baseline: pick biggest followers first under identical budget/filters/caps."""
    _, affordable, country_norm, candidate_count = _prepare_pool(
        artifacts,
        budget_inr=budget_inr,
        niche=niche,
        platform=platform,
        country=country,
        exclude_tiktok_in_india=exclude_tiktok_in_india,
        exclude_niches=exclude_niches,
        min_followers=min_followers,
        cpm_multiplier=cpm_multiplier,
    )
    if affordable.empty:
        return pd.DataFrame(), _empty_summary(
            budget_inr, "naive_largest", country_norm, candidate_count,
            max_per_niche, cpm_multiplier, [],
        )

    affordable = affordable.sort_values(
        by=["followers", "ranking_cost_inr", "name"],
        ascending=[False, True, True],
    )
    shortlist, _, cap_relaxed, final_cap, pass2_count = _greedy_fill_two_pass(
        affordable, budget_inr, max_per_niche, max_creators
    )
    total_cost = float(shortlist["ranking_cost_inr"].sum())
    total_followers = float(shortlist["followers"].sum())
    total_eng = float(shortlist["expected_engagements"].sum())
    total_eng_low = float(shortlist["expected_eng_low"].sum())
    total_eng_high = float(shortlist["expected_eng_high"].sum())
    eng_per_lakh = (total_eng / (total_cost / 1e5)) if total_cost > 0 else 0.0

    summary = {
        "budget_inr": float(budget_inr),
        "total_cost_inr": total_cost,
        "remaining_budget_inr": float(budget_inr - total_cost),
        "budget_used_pct": round(total_cost / budget_inr * 100.0, 1),
        "num_creators": int(len(shortlist)),
        "candidate_pool_size": candidate_count,
        "affordable_pool_size": int(len(affordable)),
        "total_followers_reached": total_followers,
        "total_expected_engagements": total_eng,
        "expected_eng_low": total_eng_low,
        "expected_eng_high": total_eng_high,
        "weighted_pred_er": round((total_eng / total_followers * 100.0) if total_followers > 0 else 0.0, 2),
        "eng_per_lakh": eng_per_lakh,
        "niche_mix": shortlist["niche"].value_counts().to_dict(),
        "platform_mix": shortlist["platform"].value_counts().to_dict(),
        "max_per_niche": max_per_niche,
        "cap_relaxed": cap_relaxed,
        "final_niche_cap": final_cap,
        "pass2_creators_count": pass2_count,
        "cpm_multiplier": float(cpm_multiplier),
    }
    return shortlist, summary


def main() -> None:
    print("Loading catalog and fitting ER model (80/20 validation + 5-fold OOF)...")
    artifacts = fit_recommender()

    print("\nHeld-out validation table (should match day1.py / README):")
    print(artifacts.validation_table.to_string(index=False))

    rb = artifacts.residuals
    print(
        f"\nGlobal held-out residuals (n={rb.global_n:,}): "
        f"q10={rb.global_low:+.3f} ER pts, q90={rb.global_high:+.3f} ER pts"
    )
    for plat, (qlo, qhi, n) in rb.by_platform.items():
        print(f"  {plat:<10} (n={n:>4}): q10={qlo:+.3f}, q90={qhi:+.3f} ER pts")

    # Sanity-check India non-TikTok catalog counts.
    india_df = artifacts.catalog[
        (artifacts.catalog["country"] == "India")
        & (artifacts.catalog["platform"] != "tiktok")
    ]
    print(
        f"\nCatalog sizes: all={len(artifacts.catalog):,} | "
        f"India (excl. TikTok)={len(india_df):,} "
        f"{india_df['platform'].value_counts().to_dict()}"
    )

    tests = [
        ("India | Rs 5L | engagement | cap=2", dict(budget_inr=500_000, goal="engagement", country="India", max_per_niche=2)),
        ("India | Rs 25L | balanced | cap=2", dict(budget_inr=2_500_000, goal="balanced", country="India", max_per_niche=2)),
        ("All | Rs 50L | awareness | sports+fitness | cap=2", dict(budget_inr=5_000_000, goal="awareness", country="All", niche=["sports", "fitness"], max_per_niche=2)),
    ]

    for title, kwargs in tests:
        print(f"\n{'=' * 72}\nScenario: {title}")
        shortlist, summary = recommend(artifacts, **kwargs)
        # Automated invariant assertions.
        assert summary["total_cost_inr"] <= kwargs["budget_inr"], "Budget exceeded!"
        if kwargs.get("max_per_niche") is not None and not shortlist.empty:
            assert max(summary["niche_mix"].values()) <= kwargs["max_per_niche"], "Niche cap exceeded!"
        if not shortlist.empty:
            assert (shortlist["pred_er_low"] >= 0).all(), "Negative ER bound!"
            assert (shortlist["pred_er_low"] <= shortlist["pred_er"]).all(), "low > pred_er!"
            assert (shortlist["pred_er"] <= shortlist["pred_er_high"]).all(), "pred_er > high!"
            if kwargs.get("country") == "India":
                assert "tiktok" not in shortlist["platform"].str.lower().values, "TikTok leaked into India!"

        print(
            f"Selected: {summary['num_creators']} creators "
            f"(pool={summary['candidate_pool_size']}, affordable={summary['affordable_pool_size']})"
        )
        print(
            f"Spend: Rs {summary['total_cost_inr']/1e5:.2f}L / "
            f"{summary['budget_inr']/1e5:.2f}L ({summary['budget_used_pct']}%) | "
            f"Exp. engagements: {summary['total_expected_engagements']:,.0f} "
            f"(range {summary['expected_eng_low']:,.0f} - {summary['expected_eng_high']:,.0f}) | "
            f"Risk: {summary['risk_level']}"
        )
        print(f"Niche mix: {summary['niche_mix']} | Platform mix: {summary['platform_mix']}")
        for i, row in shortlist.head(5).iterrows():
            print(
                f"  {i+1}. {row['name']} [{row['platform']}, {row['niche']}] "
                f"cost=Rs {row['ranking_cost_inr']/1e5:.2f}L "
                f"predER={row['pred_er']:.2f}% ({row['pred_er_low']:.2f}-{row['pred_er_high']:.2f}%)"
            )
            print(f"     Why: {row['explanation']}")
        if summary["warnings"]:
            print("  Warnings:")
            for w in summary["warnings"]:
                print(f"    - {w}")

    print("\nAll invariant assertions passed.")


if __name__ == "__main__":
    main()
