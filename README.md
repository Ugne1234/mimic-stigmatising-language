# Stigmatising language in ICU discharge notes (MIMIC-IV)

MSc research project, King's College London (2026). Does stigmatising language in ICU discharge summaries differ by patient race and gender, after adjusting for illness severity?

## Key findings
- 9,084 adult ICU discharge summaries from MIMIC-IV, stratified by race × gender, linked to severity (SOFA), comorbidity (Charlson) and demographics with SQL in BigQuery.
- Stigmatising language measured three ways: a broad lexicon, a strict lexicon and a context-aware Clinical BERT classifier.
- After adjustment, notes about Black patients contained more stigmatising language than notes about White patients under all three measures (Clinical BERT Poisson rate ratio 1.35, 95% CI 1.16–1.58).
- Positive descriptor language did not differ by race, so the gap is specific to negative framing.
- In MIMIC-III the direction replicated, but the Black–White difference was smaller and not significant (RR 1.13, 95% CI 0.97–1.32).
- Against 150 human-labelled spans the classifier was highly sensitive but over-inclusive (recall 1.00, precision 0.26), so estimates are read as differences in evaluative language rather than confirmed bias.

## Code
Everything is in [`mimic-bias-analysis-code/`](mimic-bias-analysis-code/). Its README maps each section of the dissertation to the code that produced it.

**No data are included.** MIMIC-III/IV are credentialed PhysioNet resources and cannot be redistributed. See [`DATA_ACCESS.md`](mimic-bias-analysis-code/DATA_ACCESS.md).

**Methods:** SQL (BigQuery), Python (pandas, statsmodels, Hugging Face Transformers), linear, logistic and Poisson regression with a note-length offset, negative binomial check, external validation.
