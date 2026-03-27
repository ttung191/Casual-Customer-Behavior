from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd

from src.data_generation import save_synthetic_data
from src.preprocessing import load_dataset, prepare_modeling_data
from src.causal import run_psm_analysis
from src.reporting import create_storytelling_markdown, save_json
from src.visualization import (
    save_balance_love_plot,
    save_conversion_bar,
    save_propensity_distribution,
    save_segment_effects,
)


def ensure_raw_data(data_path: Path) -> Path:
    if not data_path.exists():
        save_synthetic_data(data_path)
    return data_path


def run(data_path: str | Path | None = None) -> dict:
    project_root = Path(__file__).resolve().parent
    data_path = Path(data_path) if data_path else project_root / "data" / "marketing_campaign.csv"
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    ensure_raw_data(data_path)
    raw = load_dataset(data_path)
    prepared = prepare_modeling_data(raw)

    artifacts = run_psm_analysis(prepared)

    artifacts.modeled_data.to_csv(output_dir / "modeled_data.csv", index=False)
    artifacts.matched_data.to_csv(output_dir / "matched_data.csv", index=False)
    artifacts.balance_table.to_csv(output_dir / "balance_table.csv", index=False)
    artifacts.segment_effects.to_csv(output_dir / "segment_effects.csv", index=False)
    save_json(artifacts.summary, output_dir / "summary.json")

    report = create_storytelling_markdown(artifacts.summary, artifacts.segment_effects)
    (output_dir / "storytelling_report.md").write_text(report)

    save_conversion_bar(artifacts.summary, output_dir / "conversion_lift.png")
    save_propensity_distribution(artifacts.modeled_data, output_dir / "propensity_distribution.png")
    save_balance_love_plot(artifacts.balance_table, output_dir / "balance_love_plot.png")
    save_segment_effects(artifacts.segment_effects, output_dir / "segment_effects.png")

    return artifacts.summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run causal analysis pipeline for customer discount campaign.")
    parser.add_argument("--data-path", type=str, default=None, help="Optional path to a CSV dataset.")
    args = parser.parse_args()
    summary = run(args.data_path)
    print(pd.Series(summary).to_string())
