"""
Build a labelling sheet to validate the Clinical BERT classifier on YOUR notes.

Draws a random sample of classified spans (stratified across the three tasks),
shuffles them, and writes a CSV with a blank `human_label` column for you to
fill in by hand. The model's own label is hidden in a separate file so your
labelling isn't biased by seeing it.

Run:
    python analysis_extras/sample_spans_for_validation.py --spans data/stigma_spans.parquet --n 150

Then:
  1. Open validation_to_label.csv (Excel / Numbers).
  2. For each row, read `context` and decide: is the use of the keyword
     stigmatizing? Put 1 (yes) or 0 (no) in `human_label`. Save.
  3. Run score_validation.py.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

STIG = {"adamant": {"difficult", "disbelief"}, "compliance": {"negative"}, "other": {"negative"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", default="data/stigma_spans.parquet")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    spans = pd.read_parquet(a.spans)
    # stratify across the three tasks so all are represented
    per = max(1, a.n // spans["keyword_category"].nunique())
    samp = (spans.groupby("keyword_category", group_keys=False)
                 .apply(lambda g: g.sample(min(len(g), per), random_state=a.seed)))
    samp = samp.sample(frac=1, random_state=a.seed).reset_index(drop=True)  # shuffle

    # model's stigmatizing flag (kept in a hidden key file)
    samp["model_is_stigmatizing"] = [
        int(lab in STIG.get(cat, set()))
        for cat, lab in zip(samp["keyword_category"], samp["pred_label"])
    ]

    to_label = samp[["note_id", "keyword_category", "keyword", "context"]].copy()
    to_label["human_label"] = ""       # <-- you fill 1 / 0
    to_label.to_csv("validation_to_label.csv", index=False)
    samp[["note_id", "keyword", "model_is_stigmatizing", "pred_label"]].to_csv(
        "validation_key.csv", index=False)

    print(f"Wrote {len(to_label)} rows to validation_to_label.csv")
    print("Fill the `human_label` column with 1 (stigmatizing) or 0 (not), then "
          "run score_validation.py")


if __name__ == "__main__":
    main()
