"""
Step 05 - Multivariable regression (answers RQ2-RQ4).

Estimates:  outcome ~ C(race) + C(gender) + age + severity + C(diagnosis_category)
Optionally adds a race x gender interaction (intersectional effects).

Runs for each outcome in `outcomes` (default: bias_score, sentiment_compound,
stigma_rate) and writes a tidy coefficient table + a forest plot per outcome.

Uses statsmodels OLS with HC3 robust SEs. For the binary stigma_any outcome a
logistic model is fit instead.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def _prep(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = df.copy()
    rr = cfg["regression"]
    # Drop unknown race for the primary model (sensitivity can re-include).
    d = d[d["race_group"] != "Unknown"]
    d = d[d["gender"].isin(["M", "F"])]
    # Set reference levels via ordered Categorical (first level = reference).
    races = [rr["race_reference"]] + sorted(
        [r for r in d["race_group"].unique() if r != rr["race_reference"]]
    )
    d["race_group"] = pd.Categorical(d["race_group"], categories=races)
    genders = [rr["gender_reference"]] + [
        g for g in ["M", "F"] if g != rr["gender_reference"]
    ]
    d["gender"] = pd.Categorical(d["gender"], categories=genders)
    # standardise continuous covariates
    for col in ["age", "severity"]:
        if col in d:
            d[col + "_z"] = (d[col] - d[col].mean()) / (d[col].std() + 1e-12)
    return d


def _formula(outcome: str, cfg: dict) -> str:
    rr = cfg["regression"]
    terms = ["C(race_group)", "C(gender)"]
    if "age" in rr["covariates"]:
        terms.append("age_z")
    if "severity" in rr["covariates"]:
        terms.append("severity_z")
    if "diagnosis_category" in rr["covariates"]:
        terms.append("C(diagnosis_category)")
    if rr.get("include_interaction"):
        terms.append("C(race_group):C(gender)")
    return f"{outcome} ~ " + " + ".join(terms)


def _tidy(res, outcome: str, kind: str) -> pd.DataFrame:
    params = res.params
    conf = res.conf_int()
    out = pd.DataFrame({
        "outcome": outcome,
        "term": params.index,
        "estimate": params.values,
        "ci_low": conf[0].values,
        "ci_high": conf[1].values,
        "p_value": res.pvalues.values,
    })
    if kind == "logit":
        out["odds_ratio"] = np.exp(out["estimate"])
    return out


def fit_one(d: pd.DataFrame, outcome: str, cfg: dict) -> tuple[object, pd.DataFrame, str]:
    formula = _formula(outcome, cfg)
    sub = d.dropna(subset=[outcome, "severity_z", "age_z"]) if "severity_z" in d else d.dropna(subset=[outcome])
    if outcome == "stigma_any":
        res = smf.logit(formula, data=sub).fit(disp=False)
        return res, _tidy(res, outcome, "logit"), formula
    res = smf.ols(formula, data=sub).fit(cov_type="HC3")
    return res, _tidy(res, outcome, "ols"), formula


def run(df: pd.DataFrame, cfg: dict, results_dir: str | Path,
        outcomes=("bias_score", "sentiment_compound", "stigma_rate")) -> pd.DataFrame:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = _prep(df, cfg)

    all_tidy = []
    for oc in outcomes:
        if oc not in d.columns:
            print(f"[regression] skip {oc} (not in data)")
            continue
        res, tidy, formula = fit_one(d, oc, cfg)
        all_tidy.append(tidy)
        (out / f"model_{oc}_summary.txt").write_text(
            f"Formula: {formula}\nN = {int(res.nobs)}\n\n{res.summary().as_text()}"
        )
        _forest(tidy, oc, out)
        print(f"[regression] {oc}: n={int(res.nobs)} -> model_{oc}_summary.txt")

    tidy_all = pd.concat(all_tidy, ignore_index=True) if all_tidy else pd.DataFrame()
    if not tidy_all.empty:
        tidy_all.to_csv(out / "regression_coefficients.csv", index=False)
        print(f"[regression] coefficients -> {out/'regression_coefficients.csv'}")
    return tidy_all


def _forest(tidy: pd.DataFrame, outcome: str, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    # show only race/gender terms (the contrasts of interest)
    keep = tidy[tidy["term"].str.contains("race_group|gender", regex=True)]
    keep = keep[~keep["term"].str.contains("Intercept")]
    if keep.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(keep) + 1.5))
    y = range(len(keep))
    ax.errorbar(keep["estimate"], y,
                xerr=[keep["estimate"] - keep["ci_low"], keep["ci_high"] - keep["estimate"]],
                fmt="o", color="#C44E52", capsize=3)
    ax.axvline(0, ls="--", c="grey")
    ax.set_yticks(list(y)); ax.set_yticklabels(keep["term"])
    ax.set_xlabel(f"Adjusted effect on {outcome} (95% CI)")
    ax.set_title(f"Race / gender effects: {outcome}")
    fig.tight_layout(); fig.savefig(out / f"forest_{outcome}.png", dpi=120); plt.close(fig)
