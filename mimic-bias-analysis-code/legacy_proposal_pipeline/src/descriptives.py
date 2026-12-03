"""
Step 01 - Descriptive statistics on patients and documents.

Produces:
  results/table1_by_race.csv, results/table1_by_gender.csv  (cohort summaries)
  results/document_stats.csv                                 (note-level stats)
  results/fig_*.png                                          (distributions)
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from . import text_preprocess as tp


def document_stats(df: pd.DataFrame) -> pd.DataFrame:
    n_tokens = df["note_text"].apply(lambda t: len(tp.tokens_for_lexicon(t)))
    n_sents = df["note_text"].apply(lambda t: len(tp.split_sentences(t)))
    n_chars = df["note_text"].str.len()
    return pd.DataFrame(
        {
            "metric": ["n_documents", "n_patients", "tokens_mean", "tokens_median",
                       "sentences_mean", "sentences_median", "chars_mean"],
            "value": [
                len(df), df["subject_id"].nunique(),
                round(n_tokens.mean(), 1), n_tokens.median(),
                round(n_sents.mean(), 1), n_sents.median(),
                round(n_chars.mean(), 1),
            ],
        }
    )


def _summary_by(df: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group, dropna=False):
        rows.append({
            group: g,
            "n": len(sub),
            "pct": round(100 * len(sub) / len(df), 1),
            "age_mean": round(sub["age"].mean(), 1) if "age" in sub else np.nan,
            "female_pct": round(100 * (sub["gender"] == "F").mean(), 1) if "gender" in sub else np.nan,
            "severity_mean": round(sub["severity"].mean(), 2) if "severity" in sub else np.nan,
            "mortality_pct": round(100 * sub.get("hospital_expire_flag", pd.Series(dtype=float)).mean(), 1)
            if "hospital_expire_flag" in sub else np.nan,
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def run(df: pd.DataFrame, results_dir: str | Path) -> dict:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = document_stats(df)
    doc.to_csv(out / "document_stats.csv", index=False)

    t_race = _summary_by(df, "race_group")
    t_race.to_csv(out / "table1_by_race.csv", index=False)
    t_gender = _summary_by(df, "gender")
    t_gender.to_csv(out / "table1_by_gender.csv", index=False)

    _plots(df, out)
    print(f"[descriptives] wrote table1_by_race / by_gender / document_stats to {out}")
    return {"document_stats": doc, "by_race": t_race, "by_gender": t_gender}


def _plots(df: pd.DataFrame, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        return
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    df["race_group"].value_counts().plot.bar(ax=ax[0], color="#4C72B0")
    ax[0].set_title("Patients by race group"); ax[0].set_ylabel("n")
    if "age" in df:
        sns.histplot(df["age"].dropna(), bins=30, ax=ax[1], color="#55A868")
        ax[1].set_title("Age distribution")
    fig.tight_layout(); fig.savefig(out / "fig_cohort.png", dpi=120); plt.close(fig)
