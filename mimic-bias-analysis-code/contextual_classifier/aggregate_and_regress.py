"""
Aggregate Clinical-BERT span predictions to the note level and re-run the
demographic regressions on the MODEL-derived stigma label.

This is the contextual counterpart to the lexicon analysis in your notebook:
same cohort, same covariates, same model families (logit + Poisson), but the
outcome is now spans the classifier judged genuinely stigmatizing rather than
raw keyword hits.

Run (after run_stigma_classification.py):
    python huggingface_step/aggregate_and_regress.py \
        --notes data/mimiciv_..._stratified.parquet \
        --spans data/stigma_spans.parquet \
        --out   results/hf
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

REF = "C(race_group, Treatment(reference='White'))"


def _covariates(d: pd.DataFrame, include_note_length: bool) -> str:
    """Build the covariate part of the formula from whatever is available, so the
    same script works for MIMIC-IV (has charlson) and MIMIC-III (may not)."""
    terms = ["age_z", "severity_z"]
    if include_note_length:
        terms.append("note_length_words_z")
    if "charlson_z" in d.columns:
        terms.append("charlson_z")
    if "insurance" in d.columns and d["insurance"].nunique() > 1:
        terms.append("C(insurance)")
    return " + " + " + ".join(terms)


def note_level(notes: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    # count classifier-confirmed stigmatizing spans per note
    stig = (spans[spans["is_stigmatizing"] == 1]
            .groupby("note_id").size().rename("model_stigma_count"))
    cand = spans.groupby("note_id").size().rename("candidate_spans")
    df = notes.merge(stig, on="note_id", how="left").merge(cand, on="note_id", how="left")
    df["model_stigma_count"] = df["model_stigma_count"].fillna(0).astype(int)
    df["candidate_spans"] = df["candidate_spans"].fillna(0).astype(int)
    df["any_model_stigma"] = (df["model_stigma_count"] > 0).astype(int)
    df["model_stigma_rate"] = df["model_stigma_count"] / df["note_length_words"] * 1000
    return df


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    if "age" not in df and "age_approx" in df:
        df["age"] = df["age_approx"]
    if "severity" not in df:
        for alt in ["sofa", "oasis", "sapsii", "apsiii"]:   # IV uses sofa; III uses oasis/sapsii
            if alt in df.columns:
                df["severity"] = df[alt]
                break
    required = ["race_group", "gender", "age", "severity", "note_length_words"]
    optional = [c for c in ["charlson", "insurance"] if c in df.columns]
    d = df.dropna(subset=required + optional).copy()
    d = d[d["note_length_words"] > 0]
    zcols = ["age", "severity", "note_length_words"] + (["charlson"] if "charlson" in d.columns else [])
    for c in zcols:
        d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std()
    d["log_note_words"] = np.log(d["note_length_words"])
    return d


def _or_table(res) -> pd.DataFrame:
    return pd.DataFrame({
        "odds_ratio": np.exp(res.params),
        "ci_lower": np.exp(res.conf_int()[0]),
        "ci_upper": np.exp(res.conf_int()[1]),
        "p_value": res.pvalues,
    }).round(4)


def _rr_table(res) -> pd.DataFrame:
    t = _or_table(res)
    return t.rename(columns={"odds_ratio": "rate_ratio"})


def run(notes_path: str, spans_path: str, out_dir: str):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    notes = pd.read_parquet(notes_path) if notes_path.endswith(".parquet") else pd.read_csv(notes_path)
    spans = pd.read_parquet(spans_path) if spans_path.endswith(".parquet") else pd.read_csv(spans_path)

    df = note_level(notes, spans)
    d = _prep(df)
    print(f"[hf-reg] N notes in model = {len(d):,}; "
          f"any_model_stigma prevalence = {d['any_model_stigma'].mean():.3f}")

    # prevalence by group (compare to lexicon table in the notebook)
    by_race = d.groupby("race_group")[["model_stigma_rate", "any_model_stigma"]].mean().round(4)
    by_race.to_csv(out / "model_stigma_by_race.csv")
    d.groupby(["race_group", "gender"])[["model_stigma_rate", "any_model_stigma"]] \
        .mean().round(4).to_csv(out / "model_stigma_by_race_gender.csv")

    # logistic: any model-confirmed stigma (note length included as covariate)
    logit = smf.logit(f"any_model_stigma ~ {REF} + C(gender){_covariates(d, include_note_length=True)}",
                      data=d).fit(maxiter=200, method="bfgs", disp=False)
    _or_table(logit).to_csv(out / "model_logit_any_stigma_OR.csv")
    (out / "model_logit_summary.txt").write_text(logit.summary().as_text())

    # Poisson count with note-length offset (so note length is NOT also a covariate)
    pois = smf.glm(f"model_stigma_count ~ {REF} + C(gender){_covariates(d, include_note_length=False)}",
                   data=d, family=sm.families.Poisson(),
                   offset=d["log_note_words"]).fit(cov_type="HC3")
    _rr_table(pois).to_csv(out / "model_poisson_stigma_count_RR.csv")
    (out / "model_poisson_summary.txt").write_text(pois.summary().as_text())

    print("[hf-reg] wrote OR / RR tables and summaries to", out)
    print(by_race)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--spans", required=True)
    ap.add_argument("--out", default="results/hf")
    a = ap.parse_args()
    run(a.notes, a.spans, a.out)


if __name__ == "__main__":
    main()
