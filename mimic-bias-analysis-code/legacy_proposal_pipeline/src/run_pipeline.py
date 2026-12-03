"""
Orchestrator. Runs the full analysis on an already-extracted cohort parquet.

    # 1. one-time: extract from BigQuery
    python -m src.extract_cohort

    # 2. run everything (descriptives -> sentiment -> dismissive -> bias -> regression)
    python -m src.run_pipeline

Skip extraction and re-run scoring/stats only:
    python -m src.run_pipeline --from-scored
"""
from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd

from . import cfg as C
from . import features, descriptives, sentiment, dismissive, bias_signal, regression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--from-scored", action="store_true",
                    help="reuse data/cohort_scored.parquet, run regression only")
    args = ap.parse_args()

    cfg = C.load(args.config)
    results_dir = C.resolve(cfg["paths"]["results_dir"])

    if args.from_scored:
        df = pd.read_parquet(C.resolve(cfg["paths"]["scored_parquet"]))
    else:
        cohort_path = C.resolve(cfg["paths"]["cohort_parquet"])
        if not cohort_path.exists():
            raise SystemExit(
                f"{cohort_path} not found. Run `python -m src.extract_cohort` first."
            )
        df = pd.read_parquet(cohort_path)

        # length filter
        df = df[df["note_text"].str.len() >= cfg["preprocess"]["min_note_chars"]].copy()

        df = features.add_features(df, cfg)
        descriptives.run(df, results_dir)
        df = sentiment.run(df, cfg)
        df = dismissive.run(df, cfg)
        df = bias_signal.run(df, cfg)

        scored = C.resolve(cfg["paths"]["scored_parquet"])
        scored.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(scored, index=False)
        print(f"[pipeline] scored cohort -> {scored}")

    regression.run(df, cfg, results_dir)
    print("[pipeline] done. See results/ for tables and figures.")


if __name__ == "__main__":
    main()
