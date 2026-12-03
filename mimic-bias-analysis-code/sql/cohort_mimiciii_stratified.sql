-- ============================================================================
-- MIMIC-III validation cohort: race x gender stratified sample of first-ICU
-- adult discharge summaries, mirroring the MIMIC-IV analytic sample.
--
-- Returns up to @per_cell notes per race x gender cell, with the columns the
-- classification + regression scripts expect:
--   note_id, note_text, gender, age, race_group, insurance, oasis (severity),
--   note_length_words
--
-- Parameters (passed by extract_mimiciii.py):
--   @per_cell  INT64   max notes per race x gender cell (e.g. 1000)
--   @min_age   INT64   minimum age (e.g. 18)
--
-- NOTE: confirm dataset/table names in your BigQuery console. Adjust the
-- severity source if `mimiciii_derived.oasis` is named differently in your
-- project. Comorbidity (Charlson) is intentionally omitted here — the
-- regression script adjusts for whatever covariates are present.
-- ============================================================================

WITH first_icu AS (
    SELECT subject_id, hadm_id, icustay_id, intime,
           ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY intime ASC) AS icu_rank
    FROM `physionet-data.mimiciii_clinical.icustays`
),

note_pick AS (
    SELECT hadm_id, row_id AS note_id, text
    FROM `physionet-data.mimiciii_notes.noteevents`
    WHERE category = 'Discharge summary'
      AND text IS NOT NULL
      AND iserror IS NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY LENGTH(text) DESC) = 1
),

base AS (
    SELECT
        CAST(np.note_id AS STRING) AS note_id,
        np.text AS note_text,
        p.gender,
        LEAST(DATE_DIFF(DATE(adm.admittime), DATE(p.dob), YEAR), 90) AS age,
        adm.insurance,
        oas.oasis AS oasis,
        ARRAY_LENGTH(SPLIT(REGEXP_REPLACE(TRIM(np.text), r'\s+', ' '), ' ')) AS note_length_words,
        CASE
            WHEN UPPER(adm.ethnicity) LIKE '%BLACK%' OR UPPER(adm.ethnicity) LIKE '%AFRICAN%' THEN 'Black'
            WHEN UPPER(adm.ethnicity) LIKE '%HISPANIC%' OR UPPER(adm.ethnicity) LIKE '%LATINO%' THEN 'Hispanic/Latino'
            WHEN UPPER(adm.ethnicity) LIKE '%ASIAN%' THEN 'Asian'
            WHEN UPPER(adm.ethnicity) LIKE '%WHITE%' THEN 'White'
            WHEN UPPER(adm.ethnicity) LIKE '%UNKNOWN%'
              OR UPPER(adm.ethnicity) LIKE '%UNABLE%'
              OR UPPER(adm.ethnicity) LIKE '%DECLINED%' THEN 'Unknown'
            ELSE 'Other recorded'
        END AS race_group
    FROM first_icu fi
    JOIN `physionet-data.mimiciii_clinical.patients`   p   ON fi.subject_id = p.subject_id
    JOIN `physionet-data.mimiciii_clinical.admissions` adm ON fi.hadm_id   = adm.hadm_id
    JOIN note_pick np                                      ON fi.hadm_id   = np.hadm_id
    LEFT JOIN `physionet-data.mimiciii_derived.oasis`  oas ON fi.icustay_id = oas.icustay_id
    WHERE fi.icu_rank = 1
      AND LEAST(DATE_DIFF(DATE(adm.admittime), DATE(p.dob), YEAR), 90) >= @min_age
)

SELECT note_id, note_text, gender, age, race_group, insurance, oasis, note_length_words
FROM base
WHERE race_group != 'Unknown'
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY race_group, gender
    ORDER BY FARM_FINGERPRINT(note_id)
) <= @per_cell
