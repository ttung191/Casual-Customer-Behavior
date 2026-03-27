from __future__ import annotations

from pathlib import Path
from typing import Dict
import json
import pandas as pd


def create_storytelling_markdown(summary: Dict[str, float], segment_effects: pd.DataFrame) -> str:
    best_segment = segment_effects.iloc[0] if not segment_effects.empty else None
    worst_segment = segment_effects.iloc[-1] if not segment_effects.empty else None

    lines = [
        "# Causal Analysis Storytelling Report",
        "",
        "## 1) Business question",
        "Did the discount campaign actually cause higher conversion, or were treated customers already different from the control group?",
        "",
        "## 2) Why causal inference instead of plain correlation?",
        "The business intentionally targeted customers who looked recoverable, which creates selection bias. A raw treated-vs-control comparison would overstate or understate campaign impact depending on how those groups differ. To reduce that bias, the analysis estimated propensity scores from pre-treatment customer attributes and matched similar treated/control customers before measuring uplift.",
        "",
        "## 3) Executive answer",
        f"After matching, the discount campaign increased conversion by **{summary['conversion_lift_pp']:.2f} percentage points** ({summary['conversion_lift_pct']:.1f}% relative lift). The bootstrap ATT for conversion was **{summary['att_conversion_mean']:.3f}** with a 95% CI of **[{summary['att_conversion_ci_low']:.3f}, {summary['att_conversion_ci_high']:.3f}]**.",
        f"Revenue also changed by **{summary['revenue_lift']:.2f}** per customer in the matched sample, with a 95% CI of **[{summary['att_revenue_ci_low']:.2f}, {summary['att_revenue_ci_high']:.2f}]**.",
        "",
        "## 4) Quality checks",
        f"Maximum absolute standardized mean difference dropped from **{summary['max_abs_smd_before']:.3f}** before matching to **{summary['max_abs_smd_after']:.3f}** after matching, indicating materially better covariate balance.",
        "",
        "## 5) Segment story",
    ]
    if best_segment is not None:
        lines.append(
            f"The strongest incremental response came from **{best_segment['segment']}**, with a conversion lift of **{best_segment['conversion_lift_pp']:.2f} percentage points**."
        )
    if worst_segment is not None:
        lines.append(
            f"The weakest response came from **{worst_segment['segment']}**, where the lift was **{worst_segment['conversion_lift_pp']:.2f} percentage points**."
        )
    lines.extend(
        [
            "",
            "## 6) Recommendation",
            "Target discounts more selectively instead of broad campaign rollout. Prioritize customers who are new, disengaged, or visibly price-sensitive, and reduce blanket discounting for premium loyalists who already convert without incentives.",
        ]
    )
    return "\n".join(lines)


def save_json(data: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, indent=2))
