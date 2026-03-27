from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    n_customers: int = 12000
    seed: int = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_campaign_data(config: SyntheticConfig = SyntheticConfig()) -> pd.DataFrame:
    """
    Generate a realistic synthetic marketing-campaign dataset with confounding,
    heterogeneous treatment effects, and multiple business outcomes.
    """
    rng = np.random.default_rng(config.seed)
    n = config.n_customers

    age = np.clip(rng.normal(38, 11, n).round(), 18, 75).astype(int)
    gender = rng.choice(["Female", "Male"], size=n, p=[0.53, 0.47])
    region = rng.choice(["North", "South", "East", "West"], size=n, p=[0.23, 0.26, 0.27, 0.24])
    loyalty_member = rng.binomial(1, 0.42, n)
    app_user = rng.binomial(1, 0.58, n)
    premium_user = rng.binomial(1, 0.21 + 0.16 * loyalty_member, n)
    tenure_months = np.clip(rng.gamma(shape=3.2, scale=8.0, size=n), 1, 72).round().astype(int)
    prior_orders = np.clip(rng.poisson(4.5 + 0.04 * tenure_months), 0, 50)
    avg_order_value = np.clip(rng.normal(48 + 0.8 * premium_user * 18 + 0.35 * age, 18, n), 10, 260)
    days_since_last_purchase = np.clip(rng.gamma(shape=3.0, scale=14.0, size=n) - 0.10 * prior_orders, 1, 180)
    web_sessions_30d = np.clip(rng.poisson(5 + 1.1 * app_user + 0.05 * prior_orders), 0, 35)
    email_opens_30d = np.clip(rng.poisson(1.5 + 0.7 * loyalty_member + 0.4 * app_user), 0, 20)
    income = np.clip(rng.normal(55000 + 700 * age + 6500 * premium_user, 18000, n), 18000, 180000)
    discount_sensitivity = np.clip(
        0.45
        + 0.15 * (days_since_last_purchase > 45)
        + 0.12 * (income < 50000)
        + 0.10 * (premium_user == 0)
        + rng.normal(0, 0.12, n),
        0.05,
        0.95,
    )

    # Selection into treatment: campaign is more likely to target disengaged but still recoverable customers.
    treatment_logit = (
        -1.9
        + 0.014 * days_since_last_purchase
        - 0.045 * prior_orders
        + 0.11 * email_opens_30d
        + 0.60 * discount_sensitivity
        - 0.24 * premium_user
        - 0.012 * tenure_months
        + 0.18 * (region == "South")
        + 0.15 * (region == "West")
        + 0.10 * loyalty_member
        + rng.normal(0, 0.18, n)
    )
    propensity = sigmoid(treatment_logit)
    treatment = rng.binomial(1, propensity)

    # Baseline conversion if no discount is offered.
    base_conversion_logit = (
        -2.7
        + 0.06 * web_sessions_30d
        + 0.16 * email_opens_30d
        + 0.035 * prior_orders
        - 0.017 * days_since_last_purchase
        + 0.20 * loyalty_member
        + 0.16 * app_user
        + 0.24 * premium_user
        - 0.000004 * income
        + 0.09 * (region == "East")
        - 0.11 * (region == "South")
        + rng.normal(0, 0.28, n)
    )
    p_y0 = sigmoid(base_conversion_logit)

    # Heterogeneous treatment effect: bigger effect for new/inactive/price-sensitive customers.
    treatment_effect_logit = (
        0.25
        + 0.55 * (tenure_months <= 6)
        + 0.40 * (days_since_last_purchase >= 45)
        + 0.35 * (discount_sensitivity >= 0.60)
        - 0.22 * premium_user
        - 0.16 * (prior_orders >= 10)
        - 0.08 * (income >= 90000)
    )
    p_y1 = sigmoid(base_conversion_logit + treatment_effect_logit)

    conversion_probability = np.where(treatment == 1, p_y1, p_y0)
    converted_30d = rng.binomial(1, conversion_probability)

    # Revenue effects: discounts improve conversion but compress margin.
    basket_multiplier = 1 + 0.20 * premium_user + 0.05 * loyalty_member
    noise = rng.normal(0, 8, n)
    gross_revenue = converted_30d * (avg_order_value * basket_multiplier + noise).clip(0, None)
    discount_rate = np.where(treatment == 1, np.clip(0.08 + 0.07 * discount_sensitivity + rng.normal(0, 0.02, n), 0.04, 0.24), 0.0)
    revenue_30d = gross_revenue * (1 - discount_rate)

    df = pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "age": age,
            "gender": gender,
            "region": region,
            "income": income.round(2),
            "loyalty_member": loyalty_member,
            "app_user": app_user,
            "premium_user": premium_user,
            "tenure_months": tenure_months,
            "prior_orders": prior_orders,
            "avg_order_value": avg_order_value.round(2),
            "days_since_last_purchase": days_since_last_purchase.round(0).astype(int),
            "web_sessions_30d": web_sessions_30d,
            "email_opens_30d": email_opens_30d,
            "discount_sensitivity": discount_sensitivity.round(3),
            "treatment_discount": treatment,
            "true_propensity": propensity.round(4),
            "converted_30d": converted_30d,
            "revenue_30d": revenue_30d.round(2),
            "discount_rate": discount_rate.round(3),
        }
    )

    # Inject a small amount of missingness to simulate production data.
    missing_masks = {
        "income": rng.binomial(1, 0.02, n).astype(bool),
        "avg_order_value": rng.binomial(1, 0.015, n).astype(bool),
        "email_opens_30d": rng.binomial(1, 0.01, n).astype(bool),
    }
    for col, mask in missing_masks.items():
        df.loc[mask, col] = np.nan

    return df


def save_synthetic_data(output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_campaign_data()
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_synthetic_data(Path(__file__).resolve().parents[1] / "data" / "marketing_campaign.csv")
