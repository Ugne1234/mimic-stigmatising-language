# Detecting Implicit Bias in ICU Clinical Documentation — Analysis Code

This repository contains the code used in the study *Detecting Implicit Bias in
ICU Clinical Documentation Using Lexicon and Contextual Language Models: A Race
and Gender Analysis in MIMIC-IV*, with external validation on MIMIC-III.

No data is included. MIMIC-III/IV and the stigmatizing-language models are
credentialed PhysioNet resources and may not be redistributed; the procedures for
obtaining them are described in [`DATA_ACCESS.md`](DATA_ACCESS.md). All file paths
and project identifiers have been replaced with placeholders
(`YOUR_GCP_BILLING_PROJECT` and relative paths), and all notebook outputs have
been cleared, because those outputs contained excerpts of de-identified clinical
notes that fall under the same restriction.

## Correspondence between the code and the reported analysis

The reported analysis comprises three measurement strands and a set of robustness
checks. The correspondence between the manuscript and the code is as follows.

| Manuscript section | Description | Code |
|---|---|---|
| §2.2 Cohort and stratified sampling | Counting of strata followed by extraction of the race-by-gender stratified sample of first-ICU discharge notes from BigQuery | `sql/01_count_mimiciv_strata.sql`, `sql/02_extract_mimiciv_stratified.sql` |
| §2.4 Broad and strict lexicon | Four-category stigmatizing-language lexicon, per-1,000-word rates, an any-stigma indicator, the strict-lexicon sensitivity analysis, and the keyword-in-context review | `notebooks/02_stratified_analysis_main.ipynb` (primary), `scripts/run_stratified_bias_analysis.py`, `lexicons/` |
| §2.5, §3.6 Contextual Clinical BERT | The two-stage Harrigian classifier (keyword anchors followed by a fine-tuned Clinical BERT), aggregated to note level and modelled | `contextual_classifier/` |
| §2.6 Regression (OLS, logistic, Poisson) | Adjusted models with a note-length offset and White/Female reference categories | the primary notebook and `contextual_classifier/aggregate_and_regress.py` |
| §3.8 Over-dispersion and heterogeneity | Poisson dispersion check with a negative-binomial refit, and the MIMIC-IV versus MIMIC-III heterogeneity test | `robustness/overdispersion_check.py`, `robustness/heterogeneity_test.py` |
| §3.8 Base versus Clinical BERT | Re-running the classifier with a Base BERT encoder | `contextual_classifier/run_stigma_classification.py` (Base-BERT model option) |
| §3.8 External validation (MIMIC-III) | Stratified MIMIC-III extraction followed by the contextual pipeline | `sql/cohort_mimiciii_stratified.sql`, `validation_mimiciii/extract_mimiciii.py` |
| §3.9 Manual validation | Sampling of flagged spans for human labelling and scoring of reader against model (recall, precision, and κ) | `robustness/sample_spans_for_validation.py`, `robustness/score_validation.py` |
| §3.10 Positive ("privilege") language | The same models applied to positive-descriptor spans | `robustness/positive_language_analysis.py` |

The notebook `notebooks/01_exploratory_broad_lexicon.ipynb` is an earlier
exploratory pass (broad-lexicon counts and initial models on a simple random
sample). It is superseded by the stratified notebook, which underlies the
reported tables.

The `legacy_proposal_pipeline/` directory is not part of the reported results. It
contains the embedding-based "bias signal" pipeline from the original proposal,
in which sentence embeddings were projected onto a dismissive–professional axis.
The study subsequently adopted the lexicon and Clinical BERT approach described
above, and the directory is retained only for provenance; its own README provides
further detail.

## Pipeline order

1. **Cohort extraction.** `sql/01_count_mimiciv_strata.sql` and then
   `sql/02_extract_mimiciv_stratified.sql` are executed in BigQuery, producing a
   stratified table of first-ICU discharge notes with linked demographics,
   SOFA and Charlson severity, insurance, and diagnosis.
2. **Lexicon measurement and regression.** The stratified notebook,
   `notebooks/02_stratified_analysis_main.ipynb`, constructs the four term
   categories, the broad and strict rates, the keyword-in-context review, and the
   OLS, logistic, and Poisson models.
3. **Contextual classification.** The procedure in
   `contextual_classifier/README.md` applies the Harrigian Clinical BERT
   classifier to the same cohort and re-estimates the regressions on the
   model-confirmed spans, including the Base-BERT sensitivity run.
4. **Robustness and validation.** The scripts in `robustness/` and
   `validation_mimiciii/` provide the over-dispersion, heterogeneity, manual
   validation, positive-language, and MIMIC-III replication analyses.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# BigQuery authentication (billed to the operator's own GCP project, not physionet-data)
gcloud auth application-default login
gcloud config set project YOUR_GCP_BILLING_PROJECT
```

Credentialed PhysioNet access to MIMIC-IV/III, linked to BigQuery, is a
prerequisite (see `DATA_ACCESS.md`). The exact BigQuery dataset names should be
confirmed in the console, as PhysioNet occasionally versions them (for example
`mimiciv_3_1_*`); the `physionet-data.*` prefixes in the SQL are updated
accordingly where necessary.

## Provenance and reproducibility

Generative AI was used for scaffolding, debugging, and language editing, in line
with the declared and permitted use recorded on the project coversheet. The
analyses, interpretation, and final decisions are the author's own. Anchor-phrase
choices, the stigmatizing-label definition, and the lexicon contents are
researcher decisions and are documented both in the code and in the manuscript.
