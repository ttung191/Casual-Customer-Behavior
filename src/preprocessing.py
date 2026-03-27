from __future__ import annotations

from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd


RAW_CATEGORICAL = ["gender", "region"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    filled = df.copy()
    for col in ["income", "avg_order_value", "email_opens_30d"]:
        filled[col] = filled[col].fillna(filled[col].median())
    return filled


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["is_new_customer"] = (data["tenure_months"] <= 6).astype(int)
    data["is_inactive"] = (data["days_since_last_purchase"] >= 45).astype(int)
    data["high_value_customer"] = (
        (data["avg_order_value"] >= data["avg_order_value"].median())
        & (data["prior_orders"] >= data["prior_orders"].median())
    ).astype(int)
    data["engagement_score"] = (
        0.45 * data["web_sessions_30d"] + 0.55 * data["email_opens_30d"]
    )
    data["estimated_ltv"] = (
        data["avg_order_value"] * (1 + data["prior_orders"]) * (1 + 0.10 * data["loyalty_member"])
    )
    data["income_band"] = pd.cut(
        data["income"],
        bins=[0, 40000, 70000, 100000, np.inf],
        labels=["Low", "Mid", "Upper-Mid", "High"],
        include_lowest=True,
    )
    data["customer_segment"] = np.select(
        [
            (data["is_new_customer"] == 1) & (data["discount_sensitivity"] >= 0.60),
            (data["premium_user"] == 1) & (data["prior_orders"] >= 8),
            (data["is_inactive"] == 1),
        ],
        ["New & Discount-Sensitive", "Premium Loyalists", "At-Risk Inactive"],
        default="Core Repeat",
    )
    return data


PROPENSITY_NUMERIC_FEATURES = [
    "age",
    "income",
    "loyalty_member",
    "app_user",
    "premium_user",
    "tenure_months",
    "prior_orders",
    "avg_order_value",
    "days_since_last_purchase",
    "web_sessions_30d",
    "email_opens_30d",
    "discount_sensitivity",
    "is_new_customer",
    "is_inactive",
    "high_value_customer",
    "engagement_score",
]

PROPENSITY_CATEGORICAL_FEATURES = ["gender", "region", "income_band", "customer_segment"]


DEFAULT_OUTCOMES = ["converted_30d", "revenue_30d"]


def prepare_modeling_data(df: pd.DataFrame) -> pd.DataFrame:
    return _feature_engineering(_fill_missing(df))


def one_hot_encode(df: pd.DataFrame, categorical_cols: Iterable[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=list(categorical_cols), drop_first=True)


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    raw = load_dataset(base / "data" / "marketing_campaign.csv")
    prepared = prepare_modeling_data(raw)
    prepared.to_csv(base / "data" / "marketing_campaign_prepared.csv", index=False)
