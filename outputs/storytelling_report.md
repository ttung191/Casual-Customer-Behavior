# Causal Analysis Storytelling Report

## 1) Business question
Did the discount campaign actually cause higher conversion, or were treated customers already different from the control group?

## 2) Why causal inference instead of plain correlation?
The business intentionally targeted customers who looked recoverable, which creates selection bias. A raw treated-vs-control comparison would overstate or understate campaign impact depending on how those groups differ. To reduce that bias, the analysis estimated propensity scores from pre-treatment customer attributes and matched similar treated/control customers before measuring uplift.

## 3) Executive answer
After matching, the discount campaign increased conversion by **2.40 percentage points** (34.0% relative lift). The bootstrap ATT for conversion was **0.024** with a 95% CI of **[0.007, 0.040]**.
Revenue also changed by **1.01** per customer in the matched sample, with a 95% CI of **[-0.17, 2.06]**.

## 4) Quality checks
Maximum absolute standardized mean difference dropped from **0.362** before matching to **0.040** after matching, indicating materially better covariate balance.

## 5) Segment story
The strongest incremental response came from **New & Discount-Sensitive**, with a conversion lift of **11.56 percentage points**.
The weakest response came from **Premium Loyalists**, where the lift was **2.15 percentage points**.

## 6) Recommendation
Target discounts more selectively instead of broad campaign rollout. Prioritize customers who are new, disengaged, or visibly price-sensitive, and reduce blanket discounting for premium loyalists who already convert without incentives.