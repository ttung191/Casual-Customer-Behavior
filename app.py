from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

from run_pipeline import run


st.set_page_config(page_title="Causal Analysis Dashboard", layout="wide")
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@st.cache_data
def load_or_build_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    required = [
        OUTPUT_DIR / "modeled_data.csv",
        OUTPUT_DIR / "matched_data.csv",
        OUTPUT_DIR / "balance_table.csv",
        OUTPUT_DIR / "segment_effects.csv",
        OUTPUT_DIR / "summary.json",
    ]
    if not all(path.exists() for path in required):
        run()
    modeled = pd.read_csv(OUTPUT_DIR / "modeled_data.csv")
    matched = pd.read_csv(OUTPUT_DIR / "matched_data.csv")
    balance = pd.read_csv(OUTPUT_DIR / "balance_table.csv")
    segment_effects = pd.read_csv(OUTPUT_DIR / "segment_effects.csv")
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text())
    return modeled, matched, balance, summary, segment_effects


modeled, matched, balance, summary, segment_effects = load_or_build_outputs()

st.title("Causal Analysis of Customer Behavior")
st.caption("A data science portfolio project: estimate the true effect of a discount campaign on conversion and revenue.")

with st.sidebar:
    st.header("Controls")
    selected_segment = st.selectbox(
        "Customer segment",
        options=["All"] + sorted(modeled["customer_segment"].dropna().unique().tolist()),
        index=0,
    )
    metric_choice = st.radio("Primary metric", ["converted_30d", "revenue_30d"], index=0)

if selected_segment != "All":
    modeled_view = modeled[modeled["customer_segment"] == selected_segment].copy()
    matched_view = matched[matched["customer_segment"] == selected_segment].copy()
else:
    modeled_view = modeled.copy()
    matched_view = matched.copy()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Matched sample size", f"{len(matched_view):,}")
col2.metric("Conversion lift", f"{summary['conversion_lift_pp']:.2f} pp")
col3.metric("Revenue lift", f"${summary['revenue_lift']:.2f}")
col4.metric("Max |SMD| after matching", f"{summary['max_abs_smd_after']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["Executive Story", "Campaign Impact", "Balance Diagnostics", "Segment Strategy"])

with tab1:
    st.subheader("Business story")
    st.markdown(
        f"""
**Question:** Did the discount campaign *cause* better customer outcomes, or did it simply target customers who already looked likely to respond?

**Method:** Propensity Score Matching using only pre-treatment features such as tenure, prior orders, engagement, recency, price sensitivity, and region.

**Answer:** After matching similar customers, treated users converted at **{summary['conversion_treated']*100:.1f}%** versus **{summary['conversion_control']*100:.1f}%** for controls, a lift of **{summary['conversion_lift_pp']:.2f} percentage points**. Revenue changed by **${summary['revenue_lift']:.2f} per customer** in the matched sample.

**Recommendation:** Keep discounts focused on customers who are new, at-risk, or price-sensitive. Pull back on blanket discounting for premium loyalists with naturally high baseline conversion.
        """
    )
    st.dataframe(
        pd.DataFrame(
            {
                "metric": [
                    "ATT conversion",
                    "ATT conversion CI low",
                    "ATT conversion CI high",
                    "ATT revenue",
                    "ATT revenue CI low",
                    "ATT revenue CI high",
                ],
                "value": [
                    summary["att_conversion_mean"],
                    summary["att_conversion_ci_low"],
                    summary["att_conversion_ci_high"],
                    summary["att_revenue_mean"],
                    summary["att_revenue_ci_low"],
                    summary["att_revenue_ci_high"],
                ],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.subheader("Observed impact after matching")
    outcome_grouped = (
        matched_view.groupby("treatment_discount")[["converted_30d", "revenue_30d"]]
        .mean()
        .rename(index={0: "Control", 1: "Treated"})
        .reset_index(names="group")
    )
    if metric_choice == "converted_30d":
        fig = px.bar(outcome_grouped, x="group", y="converted_30d", text_auto=".2%", title="Conversion rate in matched sample")
        fig.update_yaxes(tickformat=".0%")
    else:
        fig = px.bar(outcome_grouped, x="group", y="revenue_30d", text_auto=".2f", title="Revenue per customer in matched sample")
    st.plotly_chart(fig, use_container_width=True)

    overlap = px.histogram(
        modeled_view,
        x="propensity_score",
        color="treatment_discount",
        barmode="overlay",
        opacity=0.65,
        nbins=35,
        title="Propensity score overlap",
    )
    st.plotly_chart(overlap, use_container_width=True)

with tab3:
    st.subheader("Balance diagnostics")
    bal = balance.copy().assign(
        abs_after=lambda x: x["smd_after"].abs(),
        abs_before=lambda x: x["smd_before"].abs(),
    ).sort_values("abs_after", ascending=False).head(15)
    love = px.scatter(
        bal,
        x="smd_before",
        y="feature",
        title="Before matching",
        height=550,
    )
    love.add_scatter(x=bal["smd_after"], y=bal["feature"], mode="markers", name="After matching")
    love.add_vline(x=0.1, line_dash="dash")
    love.add_vline(x=-0.1, line_dash="dash")
    st.plotly_chart(love, use_container_width=True)
    st.dataframe(balance.sort_values("smd_after", key=lambda s: s.abs(), ascending=False), use_container_width=True)

with tab4:
    st.subheader("Where the campaign works best")
    if segment_effects.empty:
        st.info("No segment-level results available.")
    else:
        seg_fig = px.bar(
            segment_effects.sort_values("conversion_lift_pp"),
            x="conversion_lift_pp",
            y="segment",
            orientation="h",
            text_auto=".2f",
            title="Heterogeneous treatment effect by customer segment",
        )
        st.plotly_chart(seg_fig, use_container_width=True)
        st.dataframe(segment_effects, use_container_width=True, hide_index=True)

st.divider()
st.caption("Tip: replace the synthetic CSV in /data with your own marketing dataset and rerun `python run_pipeline.py`.")
