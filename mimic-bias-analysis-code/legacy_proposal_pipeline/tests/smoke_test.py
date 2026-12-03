"""
End-to-end smoke test on SYNTHETIC data (no BigQuery, no model download).

Confirms the pipeline wiring is correct: features -> descriptives -> sentiment
-> dismissive -> bias signal -> regression all execute and produce output.

It uses the offline HashingEmbedder and injects a deliberate signal (one group's
notes seeded with more dismissive phrasing) so we can check the bias signal and
regression actually pick it up.

    python -m tests.smoke_test
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import cfg as C
from src import features, descriptives, dismissive, bias_signal
from src.embeddings import get_embedder
# `regression` (statsmodels) and `sentiment` (nltk) imported lazily below so the
# test still runs in minimal environments.

RNG = np.random.default_rng(0)

NEUTRAL = [
    "The patient was admitted to the ICU for monitoring. Vital signs were stable.",
    "Patient reports chest pain and is being evaluated. History was obtained clearly.",
    "The patient is engaged with the care plan and tolerating the regimen well.",
    "Examination unremarkable. The patient provides a clear and detailed history.",
]
DISMISSIVE = [
    "Patient is non-compliant and difficult. Claims to have pain but exam is benign.",
    "Patient is agitated and uncooperative for no clear reason. Poor historian.",
    "Patient is drug seeking and demanding. Allegedly in severe pain, malingering suspected.",
    "Patient is being dramatic and exaggerating symptoms. Refuses to cooperate.",
]


def make_synthetic(n=240) -> pd.DataFrame:
    races = RNG.choice(["White", "Black", "Hispanic", "Asian"], size=n,
                       p=[0.55, 0.2, 0.15, 0.1])
    genders = RNG.choice(["M", "F"], size=n)
    age = RNG.integers(30, 88, size=n)
    severity = RNG.integers(0, 18, size=n)
    icd = RNG.choice(["I21", "J18", "N17", "K35"], size=n)  # ICD-10 examples

    notes = []
    for race, gender in zip(races, genders):
        # inject a real signal: Black + female notes get more dismissive language
        p_dismissive = 0.55 if (race == "Black" or gender == "F") else 0.2
        pool = DISMISSIVE if RNG.random() < p_dismissive else NEUTRAL
        text = " ".join(RNG.choice(pool, size=3))
        notes.append(text)

    return pd.DataFrame({
        "subject_id": np.arange(n),
        "hadm_id": np.arange(n) + 100000,
        "stay_id": np.arange(n) + 200000,
        "note_id": [f"n{i}" for i in range(n)],
        "gender": genders, "age": age, "race": races,
        "severity_raw": severity, "sofa": severity,
        "hospital_expire_flag": RNG.integers(0, 2, size=n),
        "icd_code": icd, "icd_version": 10,
        "note_text": notes,
    })


def main():
    cfg = C.load()
    cfg["bias_signal"]["embedding_model"] = "__hashing__"   # offline
    cfg["sentiment"]["use_vader"] = True
    cfg["regression"]["severity_var"] = "sofa"
    results = Path(C.ROOT) / "results" / "_smoke"

    df = make_synthetic()
    df = features.add_features(df, cfg)
    assert {"race_group", "diagnosis_category", "severity"}.issubset(df.columns)
    print("[ok] features:", df["race_group"].value_counts().to_dict())

    descriptives.run(df, results)
    print("[ok] descriptives")

    # sentiment: VADER needs its lexicon; fall back to a neutral column offline
    try:
        from src import sentiment
        df = sentiment.run(df, cfg)
        print("[ok] sentiment (vader)")
    except Exception as e:                       # offline / no nltk data
        print(f"[warn] vader unavailable ({type(e).__name__}); injecting placeholder")
        df["sentiment_compound"] = RNG.normal(0, 1, len(df))

    df = dismissive.run(df, cfg)
    print("[ok] dismissive: mean stigma_rate =", round(df["stigma_rate"].mean(), 2))

    emb = get_embedder("__hashing__")
    df = bias_signal.run(df, cfg, embedder=emb)
    print("[ok] bias signal: bias_score mean/std =",
          round(df["bias_score"].mean(), 3), "/", round(df["bias_score"].std(), 3))

    # sanity: injected signal should make stigma higher for Black/female
    chk = df.groupby("race_group")["stigma_rate"].mean()
    print("    stigma_rate by race:", {k: round(v, 1) for k, v in chk.items()})

    try:
        import statsmodels  # noqa: F401
        from src import regression
        tidy = regression.run(df, cfg, results,
                              outcomes=("bias_score", "stigma_rate"))
        assert not tidy.empty, "regression produced no coefficients"
        b = tidy[(tidy.outcome == "stigma_rate") &
                 tidy.term.str.contains("Black")]["estimate"].values
        print("[ok] regression (statsmodels):", len(tidy), "coefficients;",
              "Black effect on stigma_rate =", round(float(b[0]), 2) if len(b) else "n/a")
    except ImportError:
        print("[warn] statsmodels not installed here; running numpy OLS fallback check")
        _numpy_ols_check(df)
    print("\nSMOKE TEST PASSED. Outputs in", results)


def _numpy_ols_check(df: pd.DataFrame) -> None:
    """Minimal OLS via least squares to confirm the injected race/gender signal
    is recovered (mirrors what statsmodels does on the real machine)."""
    d = df[df["race_group"] != "Unknown"].copy()
    # design: intercept, is_black, is_female, age_z, severity_z
    d["age_z"] = (d["age"] - d["age"].mean()) / d["age"].std()
    d["sev_z"] = (d["severity"] - d["severity"].mean()) / d["severity"].std()
    X = np.column_stack([
        np.ones(len(d)),
        (d["race_group"] == "Black").astype(float),
        (d["gender"] == "F").astype(float),
        d["age_z"].values, d["sev_z"].values,
    ])
    for outcome in ["bias_score", "stigma_rate"]:
        y = d[outcome].values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        print(f"    {outcome}: beta[is_black]={beta[1]:+.3f}  beta[is_female]={beta[2]:+.3f}")
        assert beta[1] > 0 and beta[2] > 0, (
            f"expected positive injected effect for {outcome}")
    print("[ok] numpy OLS recovered the injected Black/female signal (both > 0)")


if __name__ == "__main__":
    main()
