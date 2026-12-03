"""
Extract the MIMIC-III validation cohort from BigQuery and save to parquet.

Mirrors your MIMIC-IV notebook: runs the stratified SQL and saves a parquet with
note_id + note_text + demographics, ready for the same Hugging Face pipeline.

Setup (once, in the terminal):
    gcloud auth application-default login    # if not already authenticated

Run:
    python validation/extract_mimiciii.py

Then classify + regress exactly as you did for MIMIC-IV (see the runbook).
"""
from pathlib import Path
import pandas as pd
import pandas_gbq

# ---- edit these two lines if needed ----
PROJECT_ID = "YOUR_GCP_BILLING_PROJECT"                       # your GCP billing project
OUT = Path.home() / "Desktop" / "mimiciii_stratified.parquet"
PER_CELL = 1000
MIN_AGE = 18
# ----------------------------------------

SQL_PATH = Path(__file__).with_name("cohort_mimiciii_stratified.sql")


def main():
    sql = SQL_PATH.read_text()
    cfg = {
        "query": {
            "parameterMode": "NAMED",
            "queryParameters": [
                {"name": "per_cell", "parameterType": {"type": "INT64"},
                 "parameterValue": {"value": str(PER_CELL)}},
                {"name": "min_age", "parameterType": {"type": "INT64"},
                 "parameterValue": {"value": str(MIN_AGE)}},
            ],
        }
    }
    print(f"[mimic-iii] running stratified extraction (<= {PER_CELL}/cell) ...")
    df = pandas_gbq.read_gbq(sql, project_id=PROJECT_ID, configuration=cfg, dialect="standard")
    print(f"[mimic-iii] returned {len(df):,} notes")
    print(pd.crosstab(df["race_group"], df["gender"]))
    df.to_parquet(OUT, index=False)
    print(f"[mimic-iii] saved -> {OUT}")


if __name__ == "__main__":
    main()
