from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import PROPENSITY_CATEGORICAL_FEATURES, PROPENSITY_NUMERIC_FEATURES, one_hot_encode


@dataclass
class MatchingConfig:
    caliper: float = 0.03
    n_neighbors: int = 1
    bootstrap_iterations: int = 400
    seed: int = 42


@dataclass
class CausalArtifacts:
    modeled_data: pd.DataFrame
    matched_data: pd.DataFrame
    propensity_model: Pipeline
    summary: Dict[str, float]
    balance_table: pd.DataFrame
    segment_effects: pd.DataFrame


def build_design_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    x = df[PROPENSITY_NUMERIC_FEATURES + PROPENSITY_CATEGORICAL_FEATURES].copy()
    x = one_hot_encode(x, PROPENSITY_CATEGORICAL_FEATURES)
    return x, list(x.columns)


def fit_propensity_model(df: pd.DataFrame) -> Tuple[Pipeline, np.ndarray, List[str]]:
    x, feature_names = build_design_matrix(df)
    y = df["treatment_discount"].to_numpy()

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(x, y)
    propensity_scores = model.predict_proba(x)[:, 1]
    return model, propensity_scores, feature_names


def standardized_mean_difference(df: pd.DataFrame, treatment_col: str, feature: str) -> float:
    treated = df.loc[df[treatment_col] == 1, feature].astype(float)
    control = df.loc[df[treatment_col] == 0, feature].astype(float)
    numerator = treated.mean() - control.mean()
    pooled = np.sqrt((treated.var(ddof=1) + control.var(ddof=1)) / 2)
    if pooled == 0 or np.isnan(pooled):
        return 0.0
    return float(numerator / pooled)


def balance_table(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    rows = []
    encoded = one_hot_encode(df[PROPENSITY_NUMERIC_FEATURES + PROPENSITY_CATEGORICAL_FEATURES].copy(), PROPENSITY_CATEGORICAL_FEATURES)
    encoded = encoded.reindex(columns=features, fill_value=0)
    for feature in features:
        frame = pd.concat([encoded[[feature]], df[["treatment_discount"]]], axis=1)
        rows.append({"feature": feature, "smd": standardized_mean_difference(frame, "treatment_discount", feature)})
    return pd.DataFrame(rows).sort_values("smd", key=np.abs, ascending=False)


def nearest_neighbor_match(df: pd.DataFrame, config: MatchingConfig = MatchingConfig()) -> pd.DataFrame:
    treated = df[df["treatment_discount"] == 1].copy()
    control = df[df["treatment_discount"] == 0].copy()

    nbrs = NearestNeighbors(n_neighbors=config.n_neighbors, metric="euclidean")
    nbrs.fit(control[["propensity_score"]])
    distances, indices = nbrs.kneighbors(treated[["propensity_score"]])

    matched_rows = []
    used_control_indices = set()
    for treated_idx, (distance, idx_list) in enumerate(zip(distances[:, 0], indices[:, 0])):
        control_index = control.index[idx_list]
        if distance <= config.caliper and control_index not in used_control_indices:
            used_control_indices.add(control_index)
            matched_rows.append(df.loc[treated.index[treated_idx]])
            matched_rows.append(df.loc[control_index])

    matched_df = pd.DataFrame(matched_rows).reset_index(drop=True)
    return matched_df


def bootstrap_att(df: pd.DataFrame, outcome_col: str, config: MatchingConfig) -> Tuple[float, float, float]:
    rng = np.random.default_rng(config.seed)
    treated = df[df["treatment_discount"] == 1][outcome_col].to_numpy()
    control = df[df["treatment_discount"] == 0][outcome_col].to_numpy()
    n = min(len(treated), len(control))
    atts = []
    for _ in range(config.bootstrap_iterations):
        t_sample = rng.choice(treated, size=n, replace=True)
        c_sample = rng.choice(control, size=n, replace=True)
        atts.append(float(t_sample.mean() - c_sample.mean()))
    lower, upper = np.percentile(atts, [2.5, 97.5])
    return float(np.mean(atts)), float(lower), float(upper)


def outcome_stats(df: pd.DataFrame, outcome_col: str) -> Dict[str, float]:
    treated = df[df["treatment_discount"] == 1][outcome_col]
    control = df[df["treatment_discount"] == 0][outcome_col]
    t_stat, p_value = stats.ttest_ind(treated, control, equal_var=False)
    return {
        "treated_mean": float(treated.mean()),
        "control_mean": float(control.mean()),
        "absolute_lift": float(treated.mean() - control.mean()),
        "relative_lift_pct": float(((treated.mean() - control.mean()) / control.mean()) * 100) if control.mean() != 0 else np.nan,
        "p_value": float(p_value),
        "t_stat": float(t_stat),
    }


def segment_level_effects(df: pd.DataFrame, segment_col: str = "customer_segment") -> pd.DataFrame:
    rows = []
    for segment, group in df.groupby(segment_col):
        treated = group[group["treatment_discount"] == 1]
        control = group[group["treatment_discount"] == 0]
        if len(treated) < 30 or len(control) < 30:
            continue
        conv_t = treated["converted_30d"].mean()
        conv_c = control["converted_30d"].mean()
        rev_t = treated["revenue_30d"].mean()
        rev_c = control["revenue_30d"].mean()
        rows.append(
            {
                "segment": segment,
                "treated_n": int(len(treated)),
                "control_n": int(len(control)),
                "conversion_lift_pp": float((conv_t - conv_c) * 100),
                "revenue_lift": float(rev_t - rev_c),
                "treated_conversion": float(conv_t),
                "control_conversion": float(conv_c),
            }
        )
    return pd.DataFrame(rows).sort_values("conversion_lift_pp", ascending=False)


def run_psm_analysis(df: pd.DataFrame, config: MatchingConfig = MatchingConfig()) -> CausalArtifacts:
    modeled = df.copy()
    model, propensity_scores, encoded_features = fit_propensity_model(modeled)
    modeled["propensity_score"] = propensity_scores

    before_balance = balance_table(modeled, encoded_features)
    matched = nearest_neighbor_match(modeled, config)
    after_balance = balance_table(matched, encoded_features)
    balance = before_balance.merge(after_balance, on="feature", suffixes=("_before", "_after"))

    conv_stats = outcome_stats(matched, "converted_30d")
    rev_stats = outcome_stats(matched, "revenue_30d")
    att_conv_mean, att_conv_low, att_conv_high = bootstrap_att(matched, "converted_30d", config)
    att_rev_mean, att_rev_low, att_rev_high = bootstrap_att(matched, "revenue_30d", config)

    summary = {
        "n_total": int(len(modeled)),
        "n_treated": int((modeled["treatment_discount"] == 1).sum()),
        "n_control": int((modeled["treatment_discount"] == 0).sum()),
        "n_matched": int(len(matched)),
        "conversion_treated": conv_stats["treated_mean"],
        "conversion_control": conv_stats["control_mean"],
        "conversion_lift_pp": conv_stats["absolute_lift"] * 100,
        "conversion_lift_pct": conv_stats["relative_lift_pct"],
        "conversion_p_value": conv_stats["p_value"],
        "att_conversion_mean": att_conv_mean,
        "att_conversion_ci_low": att_conv_low,
        "att_conversion_ci_high": att_conv_high,
        "revenue_treated": rev_stats["treated_mean"],
        "revenue_control": rev_stats["control_mean"],
        "revenue_lift": rev_stats["absolute_lift"],
        "revenue_lift_pct": rev_stats["relative_lift_pct"],
        "revenue_p_value": rev_stats["p_value"],
        "att_revenue_mean": att_rev_mean,
        "att_revenue_ci_low": att_rev_low,
        "att_revenue_ci_high": att_rev_high,
        "max_abs_smd_before": float(balance["smd_before"].abs().max()),
        "max_abs_smd_after": float(balance["smd_after"].abs().max()),
    }

    segments = segment_level_effects(matched)

    return CausalArtifacts(
        modeled_data=modeled,
        matched_data=matched,
        propensity_model=model,
        summary=summary,
        balance_table=balance.sort_values("smd_after", key=np.abs, ascending=False),
        segment_effects=segments,
    )
