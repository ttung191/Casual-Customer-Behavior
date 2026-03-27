# Causal Analysis of Customer Behavior

A polished, portfolio-ready **Data Science project** that answers a business question most notebook projects ignore:

> **Did the discount campaign actually cause higher conversion, or were treated customers just different from the start?**

Instead of stopping at correlation, this project uses **Propensity Score Matching (PSM)** to estimate the treatment effect of a discount campaign on customer conversion and revenue.

---

## Why this project is strong on a CV

This is not just a prediction project.
It shows that you can:

- frame a business problem clearly
- think like a data scientist, not just a model trainer
- handle bias and selection effects
- build an end-to-end analysis pipeline
- present results through a **dashboard + storytelling report**

This is exactly the kind of project that differentiates a strong Data Scientist from someone who only knows how to train models.

---

## Project structure

```text
causal_customer_behavior_project/
├── app.py                         # Streamlit dashboard
├── run_pipeline.py                # End-to-end causal analysis pipeline
├── requirements.txt
├── README.md
├── data/
│   └── marketing_campaign.csv     # synthetic but realistic sample dataset
├── outputs/
│   ├── modeled_data.csv
│   ├── matched_data.csv
│   ├── balance_table.csv
│   ├── segment_effects.csv
│   ├── summary.json
│   ├── storytelling_report.md
│   └── *.png
└── src/
    ├── data_generation.py
    ├── preprocessing.py
    ├── causal.py
    ├── reporting.py
    └── visualization.py
```

---

## Business problem

Marketing teams often send discounts to customers who look recoverable.
That sounds good operationally, but it creates a major analytics problem:

- treated customers are **not randomly selected**
- a simple treated-vs-control comparison is biased
- we might confuse **targeting strategy** with **campaign effect**

So the real question becomes:

> If we compare *similar* customers, does the discount still improve outcomes?

---

## Methodology

### 1. Data preparation
The pipeline:
- handles missing values
- creates business-facing features such as:
  - new customer flag
  - inactive customer flag
  - engagement score
  - high-value customer flag
  - customer segment labels

### 2. Propensity score modeling
A logistic regression model estimates the probability of receiving treatment using only **pre-treatment covariates**.

### 3. Matching
Treated customers are matched to similar control customers using nearest-neighbor matching with a caliper.

### 4. Causal estimation
After matching, the project estimates:
- conversion lift
- revenue lift
- bootstrap confidence intervals
- segment-level heterogeneous treatment effects

### 5. Diagnostics
The project checks balance using **standardized mean differences (SMD)** before and after matching.

---

## Storytelling output

The project does not stop at technical metrics.
It produces an executive-style narrative:

- what the question was
- why correlation is misleading
- what causal inference changes
- what the business should do next

This report is saved automatically in:

```text
outputs/storytelling_report.md
```

---

## Dashboard

The Streamlit app includes:

- executive summary
- treated vs control impact after matching
- propensity score overlap
- covariate balance diagnostics
- segment-level treatment effects

Run it with:

```bash
streamlit run app.py
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run_pipeline.py
```

### 3. Launch dashboard

```bash
streamlit run app.py
```

---

## Using your own dataset

Replace `data/marketing_campaign.csv` with your own file and make sure it contains equivalents of:

- treatment indicator
- outcome(s)
- pre-treatment customer covariates

Then rerun:

```bash
python run_pipeline.py --data-path path/to/your_file.csv
```

---

## Suggested CV bullet

**Causal Analysis of Customer Behavior**
- Designed an end-to-end causal inference project to evaluate the true impact of discount campaigns on customer conversion and revenue
- Applied Propensity Score Matching to reduce treatment-selection bias and estimate average treatment effect on the treated (ATT)
- Built diagnostic framework using standardized mean differences and bootstrap confidence intervals to validate causal estimates
- Identified heterogeneous treatment effects across customer segments and translated findings into targeted campaign recommendations
- Developed an interactive Streamlit dashboard and executive storytelling report for stakeholder communication

---

## Important note

The included dataset is **synthetic by design** so the entire project runs out of the box.
That makes it portfolio-friendly while still showing the full data science workflow.
In a real interview, you can explain that the same framework is ready to be applied to production marketing or retention data.
