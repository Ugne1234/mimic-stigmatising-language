"""
Check whether the Poisson count model is over-dispersed (its key assumption),
and if so refit with a negative binomial model. Reports the dispersion statistic
and the Black-vs-White rate ratio under both models so you can see whether the
conclusion changes.

Run (in the `stigma` env, which has statsmodels + pyarrow):
    python analysis_extras/overdispersion_check.py \
        --notes ~/Desktop/mimiciv_icu_discharge_notes_stratified.parquet \
        --spans data/stigma_spans.parquet
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huggingface_step.aggregate_and_regress import note_level, _prep, _covariates, REF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", default=str(Path.home() / "Desktop" /
                    "mimiciv_icu_discharge_notes_stratified.parquet"))
    ap.add_argument("--spans", default="data/stigma_spans.parquet")
    a = ap.parse_args()

    notes = pd.read_parquet(a.notes)
    spans = pd.read_parquet(a.spans)
    d = _prep(note_level(notes, spans))
    cov = _covariates(d, include_note_length=False)
    formula = f"model_stigma_count ~ {REF} + C(gender){cov}"

    # 1. Poisson with offset
    pois = smf.glm(formula, data=d, family=sm.families.Poisson(),
                   offset=d["log_note_words"]).fit()
    dispersion = float(pois.pearson_chi2 / pois.df_resid)
    print(f"\nPearson dispersion statistic = {dispersion:.2f}")
    print("  (~1 = Poisson OK; substantially > 1 = over-dispersed -> "
          "negative binomial preferred)\n")

    # 2. Negative binomial (estimates its own dispersion, alpha)
    import patsy
    y, X = patsy.dmatrices(formula, data=d, return_type="dataframe")
    nb = sm.NegativeBinomial(y, X, offset=d["log_note_words"].values).fit(disp=False)

    def black_rr(res, params, conf):
        for name in params.index:
            if "Black" in name:
                lo, hi = conf.loc[name]
                return np.exp(params[name]), np.exp(lo), np.exp(hi)
        return None

    pr = black_rr(pois, pois.params, pois.conf_int())
    nr = black_rr(nb, nb.params, nb.conf_int())
    print(f"Black vs White rate ratio")
    print(f"  Poisson            : {pr[0]:.2f} ({pr[1]:.2f}-{pr[2]:.2f})")
    print(f"  Negative binomial  : {nr[0]:.2f} ({nr[1]:.2f}-{nr[2]:.2f})")
    print(f"\nNB alpha (dispersion) = {np.exp(nb.params.get('alpha', np.nan)):.3f} "
          "if shown as lnalpha, else read from summary\n")
    (Path("results") / "hf").mkdir(parents=True, exist_ok=True)
    Path("results/hf/negbinom_summary.txt").write_text(nb.summary().as_text())
    print("Full NB summary -> results/hf/negbinom_summary.txt")


if __name__ == "__main__":
    main()
