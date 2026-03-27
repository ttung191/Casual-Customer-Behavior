from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.size"] = 10


def save_conversion_bar(summary: dict, path: str | Path) -> None:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(6, 4))
    values = [summary["conversion_control"] * 100, summary["conversion_treated"] * 100]
    ax.bar(["Matched Control", "Matched Treated"], values)
    ax.set_ylabel("Conversion rate (%)")
    ax.set_title("Discount campaign lifts conversion after matching")
    for i, val in enumerate(values):
        ax.text(i, val + 0.2, f"{val:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_propensity_distribution(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df.loc[df["treatment_discount"] == 1, "propensity_score"], bins=30, alpha=0.7, label="Treated")
    ax.hist(df.loc[df["treatment_discount"] == 0, "propensity_score"], bins=30, alpha=0.7, label="Control")
    ax.set_title("Overlap check: propensity score distribution")
    ax.set_xlabel("Estimated propensity score")
    ax.set_ylabel("Customers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_balance_love_plot(balance: pd.DataFrame, path: str | Path, top_n: int = 12) -> None:
    path = Path(path)
    subset = balance.copy().assign(abs_after=lambda x: x["smd_after"].abs()).sort_values("abs_after", ascending=False).head(top_n)
    y = np.arange(len(subset))
    fig, ax = plt.subplots(figsize=(8, max(5, len(subset) * 0.4)))
    ax.scatter(subset["smd_before"], y, label="Before matching")
    ax.scatter(subset["smd_after"], y, label="After matching")
    ax.axvline(0.1, linestyle="--")
    ax.axvline(-0.1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(subset["feature"])
    ax.set_xlabel("Standardized mean difference")
    ax.set_title("Covariate balance improved after propensity score matching")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_segment_effects(segment_effects: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ordered = segment_effects.sort_values("conversion_lift_pp")
    ax.barh(ordered["segment"], ordered["conversion_lift_pp"])
    ax.set_xlabel("Conversion lift (percentage points)")
    ax.set_title("Discount impact is not uniform across segments")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
