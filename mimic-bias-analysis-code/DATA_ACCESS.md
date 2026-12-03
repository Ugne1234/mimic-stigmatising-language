# Data access

No data is distributed with this code. MIMIC-III, MIMIC-IV, and the
stigmatizing-language classifier and annotations are credentialed resources
governed by PhysioNet data-use agreements and may not be redistributed. The
resources must be obtained independently through the routes described below.

## 1. MIMIC-IV and MIMIC-III (clinical data)

1. Completion of the CITI "Data or Specimens Only Research" human-subjects
   training is required.
2. A credentialed PhysioNet account is required, together with approved access to:
   - MIMIC-IV — https://physionet.org/content/mimiciv/
   - MIMIC-IV-Note (free-text discharge summaries) — https://physionet.org/content/mimic-iv-note/
   - MIMIC-III (external validation) — https://physionet.org/content/mimiciii/
3. The credentialed account is linked to Google BigQuery through the PhysioNet
   "Request access using Google BigQuery" link, after which the
   `physionet-data.*` datasets become visible to the associated Google account.
   Queries are billed to the operator's own GCP project rather than to PhysioNet.

The `mimiciv_derived` severity tables (`first_day_sofa`, `sapsii`, `apsiii`,
`oasis`, and `charlson`) originate from the MIT-LCP `mimic-code` concepts. Where a
project does not host them, they may be generated from that repository, or the
corresponding joins removed from the SQL.

## 2. Stigmatizing-language classifier (contextual step)

The contextual analysis uses the two-stage classifier and expert annotations from:

> Harrigian, K., Zirikly, A., Chee, B., Ahmad, A., Links, A., Saha, S.,
> Beach, M. C., & Dredze, M. (2023). *Characterization of Stigmatizing Language
> in Medical Records* (v1.0.0). PhysioNet.
> https://doi.org/10.13026/53xq-jz70 (and the ACL 2023 paper of the same name).

This is a separate PhysioNet credentialed resource with its own data-use
agreement. Once that agreement is completed, the procedure in
`contextual_classifier/README.md` describes acquisition of the packaged models
(or fine-tuning on the released annotation spans).

## 3. Locally supplied inputs

The scripts and notebooks read a stratified cohort in Parquet format produced by
the SQL in `sql/`. A GCP billing project (`YOUR_GCP_BILLING_PROJECT`) and local
output paths are set where indicated. No other inputs are bundled.
