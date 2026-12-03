"""
Symmetric "power/privilege" analysis (Barcelona et al., 2024): does POSITIVE
descriptor language differ by race/gender, mirroring the stigmatizing analysis?

Uses the model's positive-class spans (e.g. "pleasant", "cooperative",
"well-groomed", positive compliance) instead of the stigmatizing ones, aggregates
to the note level, and runs the same logistic + Poisson models.

Run (stigma env, project root):
    python analysis_extras/positive_language_analysis.py \
        --notes ~/Desktop/mimiciv_icu_discharge_notes_stratified.parquet \
        --spans data/stigma_spans.parquet
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huggingface_step.aggregate_and_regress import _prep, _covariates, _or_table, _rr_table, REF


def positive_note_level(notes: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    pos = (spans[spans["pred_label"].astype(str).str.lower() == "positive"]
           .groupby("note_id").size().rename("positive_count"))
    df = notes.merge(pos, on="note_id", how="left")
    df["positive_count"] = df["positive_count"].fillna(0).astype(int)
    df["any_positive"] = (df["positive_count"] > 0).astype(int)
    df["positive_rate"] = df["positive_count"] / df["note_length_words"] * 1000
    return df


def run(notes_path, spans_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    notes = pd.read_parquet(notes_path)
    spans = pd.read_parquet(spans_path)
    d = _prep(positive_note_level(notes, spans))
    print(f"[positive] N = {len(d):,}; any-positive prevalence = {d['any_positive'].mean():.3f}")
    d.groupby("race_group")[["positive_rate", "any_positive"]].mean().round(4).to_csv(
        out / "positive_by_race.csv")

    logit = smf.logit(f"any_positive ~ {REF} + C(gender){_covariates(d, True)}",
                      data=d).fit(maxiter=200, method="bfgs", disp=False)
    _or_table(logit).to_csv(out / "positive_logit_OR.csv")
    pois = smf.glm(f"positive_count ~ {REF} + C(gender){_covariates(d, False)}",
                   data=d, family=sm.families.Poisson(),
                   offset=d["log_note_words"]).fit(cov_type="HC3")
    _rr_table(pois).to_csv(out / "positive_poisson_RR.csv")
    print("[positive] wrote OR / RR tables to", out)
    print(d.groupby("race_group")[["positive_rate", "any_positive"]].mean().round(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", default=str(Path.home() / "Desktop" /
                    "mimiciv_icu_discharge_notes_stratified.parquet"))
    ap.add_argument("--spans", default="data/stigma_spans.parquet")
    ap.add_argument("--out", default="results/hf_positive")
    a = ap.parse_args()
    run(a.notes, a.spans, a.out)


if __name__ == "__main__":
    main()
