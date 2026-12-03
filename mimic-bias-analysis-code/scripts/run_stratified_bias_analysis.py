# %% [markdown]
# # MIMIC-IV biased-language analysis: stratified extraction + pilot analysis
#
# Run this in VS Code as a Jupyter-style Python file, or copy the cells into a notebook.
#
# Before running:
# 1. Put `01_count_mimiciv_strata.sql` and `02_extract_mimiciv_stratified.sql`
#    in the same folder as this file/notebook.
# 2. Replace PROJECT_ID with your actual Google Cloud project ID.
# 3. Keep raw MIMIC note text private/local.

# %%
# In a Jupyter notebook cell, run this once if needed:
# %pip install pandas-gbq pandas pyarrow db-dtypes statsmodels

# %%
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pandas_gbq
import statsmodels.api as sm
import statsmodels.formula.api as smf

# CHANGE THIS.
PROJECT_ID = "YOUR_GOOGLE_CLOUD_PROJECT_ID"

ROOT = Path.cwd()
COUNT_SQL_PATH = ROOT / "01_count_mimiciv_strata.sql"
STRAT_SQL_PATH = ROOT / "02_extract_mimiciv_stratified.sql"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## 1) Count full eligible cohort by race × gender
# This lets you see whether each stratum is large enough before pulling raw notes.

# %%
count_sql = COUNT_SQL_PATH.read_text()

strata_counts = pandas_gbq.read_gbq(
    count_sql,
    project_id=PROJECT_ID,
    dialect="standard"
)

strata_counts

# %%
strata_counts.to_csv(OUTPUT_DIR / "full_eligible_cohort_race_gender_counts.csv", index=False)

# %% [markdown]
# ## 2) Extract stratified sample
# The SQL samples up to 1000 notes per race_group × gender cell.

# %%
strat_sql = STRAT_SQL_PATH.read_text()

df = pandas_gbq.read_gbq(
    strat_sql,
    project_id=PROJECT_ID,
    dialect="standard"
)

df.shape

# %%
pd.crosstab(df["race_group"], df["gender"])

# %%
df.head()

# %%
# Save raw-note dataset locally.
# Do not upload this raw note-text file to public/non-approved tools.
df.to_parquet(OUTPUT_DIR / "mimiciv_icu_discharge_notes_stratified.parquet", index=False)

# Save a no-text version for safer sharing/outputs.
df.drop(columns=["note_text"]).to_csv(
    OUTPUT_DIR / "mimiciv_icu_discharge_notes_stratified_no_text.csv",
    index=False
)

# %% [markdown]
# ## 3) Basic cleaning

# %%
df.columns = df.columns.str.strip()

df["age"] = df["age_approx"]
df["severity"] = df["sofa"]

core_cols = [
    "race_group", "gender", "age", "severity", "charlson",
    "insurance", "note_length_words", "note_text"
]

df[core_cols].isna().mean().sort_values(ascending=False)

# %%
# Check one note locally. Do not paste raw note text into external tools.
print(df["note_text"].iloc[0][:2000])

# %% [markdown]
# ## 4) Descriptive tables

# %%
desc_by_race = df.groupby("race_group").agg(
    n=("race_group", "size"),
    mean_age=("age", "mean"),
    mean_note_length=("note_length_words", "mean"),
    mean_sofa=("severity", "mean"),
    mean_charlson=("charlson", "mean")
).round(3)

desc_by_gender = df.groupby("gender").agg(
    n=("gender", "size"),
    mean_age=("age", "mean"),
    mean_note_length=("note_length_words", "mean"),
    mean_sofa=("severity", "mean"),
    mean_charlson=("charlson", "mean")
).round(3)

desc_by_intersection = df.groupby(["race_group", "gender"]).agg(
    n=("race_group", "size"),
    mean_age=("age", "mean"),
    mean_note_length=("note_length_words", "mean"),
    mean_sofa=("severity", "mean"),
    mean_charlson=("charlson", "mean")
).round(3)

display(desc_by_race)
display(desc_by_gender)
display(desc_by_intersection)

# %%
desc_by_race.to_csv(OUTPUT_DIR / "descriptives_by_race.csv")
desc_by_gender.to_csv(OUTPUT_DIR / "descriptives_by_gender.csv")
desc_by_intersection.to_csv(OUTPUT_DIR / "descriptives_by_race_gender.csv")

# %% [markdown]
# ## 5) Dictionary-based biased/stigmatising language indicators
# This is a transparent baseline. Interpret as term indicators, not proof of clinician bias.

# %%
term_groups = {
    "nonadherence_terms": [
        "noncompliant", "non-compliant",
        "nonadherent", "non-adherent",
        "refused", "refuses", "refusing",
        "declined",
    ],
    "judgement_terms": [
        "poor historian",
        "unreliable",
        "difficult",
        "uncooperative",
        "demanding",
        "dramatic",
        "malingering",
        "exaggerating",
    ],
    "agitation_terms": [
        "agitated",
        "combative",
        "aggressive",
        "belligerent",
        "hostile",
    ],
    "substance_terms": [
        "drug seeking",
        "drug-seeking",
        "opioid seeking",
        "pain seeking",
        "addict",
        "intoxicated",
        # "abuse" is excluded because it often appears in clinically neutral phrases
        # like "alcohol abuse" or "substance abuse history".
    ],
}

def count_terms(text, terms):
    text = str(text).lower()
    total = 0
    for term in terms:
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        total += len(re.findall(pattern, text))
    return total

for group_name, terms in term_groups.items():
    df[group_name] = df["note_text"].apply(lambda x: count_terms(x, terms))
    df[group_name + "_per_1000_words"] = (
        df[group_name] / df["note_length_words"] * 1000
    )

term_count_cols = list(term_groups.keys())
term_rate_cols = [c + "_per_1000_words" for c in term_count_cols]

df["stigma_count"] = df[term_count_cols].sum(axis=1)
df["stigma_rate"] = df["stigma_count"] / df["note_length_words"] * 1000
df["any_stigma"] = (df["stigma_count"] > 0).astype(int)

df[["stigma_count", "stigma_rate", "any_stigma"]].describe()

# %%
# Check which term groups drive the score.
df[term_count_cols].sum().sort_values(ascending=False)

# %% [markdown]
# ## 6) Group comparisons

# %%
bias_cols = term_rate_cols + ["stigma_rate", "any_stigma"]

bias_by_race = df.groupby("race_group")[bias_cols].mean().round(4)
bias_by_gender = df.groupby("gender")[bias_cols].mean().round(4)
bias_by_intersection = df.groupby(["race_group", "gender"])[bias_cols].mean().round(4)

display(bias_by_race)
display(bias_by_gender)
display(bias_by_intersection)

# %%
bias_by_race.to_csv(OUTPUT_DIR / "bias_indicators_by_race.csv")
bias_by_gender.to_csv(OUTPUT_DIR / "bias_indicators_by_gender.csv")
bias_by_intersection.to_csv(OUTPUT_DIR / "bias_indicators_by_race_gender.csv")

# %% [markdown]
# ## 7) Treatment-plan mention indicators

# %%
treatment_terms = [
    "treatment", "plan", "management",
    "medication", "medications",
    "started on", "continued on", "discharged on",
    "prescribed", "therapy",
    "follow up", "follow-up",
    "recommend", "recommended",
]

df["treatment_mentions"] = df["note_text"].apply(lambda x: count_terms(x, treatment_terms))
df["treatment_mentions_per_1000_words"] = (
    df["treatment_mentions"] / df["note_length_words"] * 1000
)

treatment_by_race = df.groupby("race_group")["treatment_mentions_per_1000_words"].mean().round(4)
treatment_by_gender = df.groupby("gender")["treatment_mentions_per_1000_words"].mean().round(4)
treatment_by_intersection = df.groupby(["race_group", "gender"])["treatment_mentions_per_1000_words"].mean().round(4)

display(treatment_by_race)
display(treatment_by_gender)
display(treatment_by_intersection)

# %%
treatment_by_race.to_csv(OUTPUT_DIR / "treatment_mentions_by_race.csv")
treatment_by_gender.to_csv(OUTPUT_DIR / "treatment_mentions_by_gender.csv")
treatment_by_intersection.to_csv(OUTPUT_DIR / "treatment_mentions_by_race_gender.csv")

# %% [markdown]
# ## 8) Regression models
# Exploratory adjusted models. They test associations in documentation indicators, not causality.

# %%
analysis_df = df.dropna(
    subset=[
        "stigma_rate", "stigma_count", "any_stigma",
        "race_group", "gender", "age", "severity", "charlson",
        "insurance", "note_length_words", "treatment_mentions_per_1000_words"
    ]
).copy()

analysis_df = analysis_df[analysis_df["note_length_words"] > 0].copy()

for col in ["age", "severity", "charlson", "note_length_words"]:
    analysis_df[col + "_z"] = (
        analysis_df[col] - analysis_df[col].mean()
    ) / analysis_df[col].std()

analysis_df.shape

# %%
ols_stigma = smf.ols(
    formula="""
    stigma_rate ~ C(race_group, Treatment(reference='White'))
                  + C(gender)
                  + age_z
                  + severity_z
                  + charlson_z
                  + note_length_words_z
                  + C(insurance)
    """,
    data=analysis_df
).fit(cov_type="HC3")

print(ols_stigma.summary())

# %%
logit_any = smf.logit(
    formula="""
    any_stigma ~ C(race_group, Treatment(reference='White'))
                 + C(gender)
                 + age_z
                 + severity_z
                 + charlson_z
                 + note_length_words_z
                 + C(insurance)
    """,
    data=analysis_df
).fit()

logit_or = pd.DataFrame({
    "odds_ratio": np.exp(logit_any.params),
    "ci_lower": np.exp(logit_any.conf_int()[0]),
    "ci_upper": np.exp(logit_any.conf_int()[1]),
    "p_value": logit_any.pvalues
}).round(4)

logit_or

# %%
analysis_df["log_note_words"] = np.log(analysis_df["note_length_words"])

poisson_count = smf.glm(
    formula="""
    stigma_count ~ C(race_group, Treatment(reference='White'))
                   + C(gender)
                   + age_z
                   + severity_z
                   + charlson_z
                   + C(insurance)
    """,
    data=analysis_df,
    family=sm.families.Poisson(),
    offset=analysis_df["log_note_words"]
).fit(cov_type="HC3")

poisson_rr = pd.DataFrame({
    "rate_ratio": np.exp(poisson_count.params),
    "ci_lower": np.exp(poisson_count.conf_int()[0]),
    "ci_upper": np.exp(poisson_count.conf_int()[1]),
    "p_value": poisson_count.pvalues
}).round(4)

poisson_rr

# %%
ols_treatment = smf.ols(
    formula="""
    treatment_mentions_per_1000_words ~ C(race_group, Treatment(reference='White'))
                                        + C(gender)
                                        + age_z
                                        + severity_z
                                        + charlson_z
                                        + note_length_words_z
                                        + C(insurance)
    """,
    data=analysis_df
).fit(cov_type="HC3")

print(ols_treatment.summary())

# %%
logit_or.to_csv(OUTPUT_DIR / "model_logistic_any_stigma_odds_ratios.csv")
poisson_rr.to_csv(OUTPUT_DIR / "model_poisson_stigma_count_rate_ratios.csv")

with open(OUTPUT_DIR / "model_ols_stigma_summary.txt", "w") as f:
    f.write(ols_stigma.summary().as_text())

with open(OUTPUT_DIR / "model_ols_treatment_summary.txt", "w") as f:
    f.write(ols_treatment.summary().as_text())

# %% [markdown]
# ## 9) Race × gender interaction model
# Only interpret this if the race × gender cells are not tiny.

# %%
pd.crosstab(analysis_df["race_group"], analysis_df["gender"])

# %%
interaction_logit = smf.logit(
    formula="""
    any_stigma ~ C(race_group, Treatment(reference='White')) * C(gender)
                 + age_z
                 + severity_z
                 + charlson_z
                 + note_length_words_z
                 + C(insurance)
    """,
    data=analysis_df
).fit()

interaction_or = pd.DataFrame({
    "odds_ratio": np.exp(interaction_logit.params),
    "ci_lower": np.exp(interaction_logit.conf_int()[0]),
    "ci_upper": np.exp(interaction_logit.conf_int()[1]),
    "p_value": interaction_logit.pvalues
}).round(4)

interaction_or

# %%
interaction_or.to_csv(OUTPUT_DIR / "model_interaction_logistic_any_stigma_odds_ratios.csv")

# %% [markdown]
# ## 10) Save final cleaned analysis files

# %%
df.to_parquet(OUTPUT_DIR / "mimiciv_bias_analysis_with_indicators.parquet", index=False)

df_no_text = df.drop(columns=["note_text"])
df_no_text.to_csv(OUTPUT_DIR / "mimiciv_bias_analysis_with_indicators_no_text.csv", index=False)

print("Done. Outputs saved in:", OUTPUT_DIR)
