"""
Step 00 - Extract the cohort from BigQuery and save to parquet.

Auth (one-time, in your terminal):
    gcloud auth application-default login
    gcloud config set project YOUR_BILLING_PROJECT

Then:
    python -m src.extract_cohort

Reads `dataset` + `cohort` + `project` from config.yaml.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

from . import cfg as C


def run(config_path: str | None = None) -> pd.DataFrame:
    cfg = C.load(config_path)
    ds_key = cfg["dataset"]
    ds = cfg["datasets"][ds_key]
    sql_path = C.resolve(ds["sql_file"])
    sql = sql_path.read_text()

    billing = cfg["project"]["gcp_billing_project"]
    if billing in (None, "", "your-gcp-project-id"):
        sys.exit(
            "Set project.gcp_billing_project in config.yaml to your own GCP "
            "billing project before extracting."
        )

    try:
        from google.cloud import bigquery
    except ImportError:
        sys.exit("Install dependencies first: pip install -r requirements.txt")

    client = bigquery.Client(project=billing)
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("min_age", "INT64", cfg["cohort"]["min_age"]),
            bigquery.ScalarQueryParameter(
                "sample_n", "INT64", cfg["cohort"]["sample_n_notes"]
            ),
        ]
    )

    print(f"[extract] dataset={ds_key}  sample_n={cfg['cohort']['sample_n_notes']}")
    print(f"[extract] running {sql_path.name} ...")
    df = client.query(sql, job_config=job_config).to_dataframe(
        create_bqstorage_client=True
    )
    print(f"[extract] returned {len(df):,} rows, {df['subject_id'].nunique():,} patients")

    out = C.resolve(cfg["paths"]["cohort_parquet"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"[extract] saved -> {out}")
    return df


if __name__ == "__main__":
    run()
