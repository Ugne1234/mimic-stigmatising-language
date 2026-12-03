-- ============================================================================
-- MIMIC-III cohort (validation run): first ICU stay per adult patient joined to
-- a discharge summary, with demographics, OASIS/SAPS-II severity and the
-- primary diagnosis. Returns a reproducible random sample of @sample_n notes.
--
-- Parameters:
--   @min_age   INT64
--   @sample_n  INT64
--
-- Notes on MIMIC-III differences vs IV:
--   * Age is derived from DOB and admittime; ages > 89 are shifted to ~300,
--     so we clip them to 90.
--   * race/ethnicity field is `ethnicity` (on ADMISSIONS).
--   * Notes live in NOTEEVENTS; discharge summaries are CATEGORY = 'Discharge summary'.
--   * Severity from the community derived concepts dataset
--     (`physionet-data.mimiciii_derived`); confirm the table names in your console.
-- ============================================================================

WITH first_icu AS (
    SELECT
        icu.subject_id,
        icu.hadm_id,
        icu.icustay_id,
        icu.intime,
        icu.outtime,
        icu.los AS icu_los_days,
        icu.first_careunit,
        ROW_NUMBER() OVER (
            PARTITION BY icu.subject_id
            ORDER BY icu.intime ASC
        ) AS icu_stay_rank
    FROM `physionet-data.mimiciii_clinical.icustays` icu
),

note_pick AS (
    SELECT
        ne.subject_id,
        ne.hadm_id,
        ne.row_id AS note_id,
        ne.text,
        ROW_NUMBER() OVER (
            PARTITION BY ne.hadm_id
            ORDER BY LENGTH(ne.text) DESC
        ) AS note_rank
    FROM `physionet-data.mimiciii_notes.noteevents` ne
    WHERE ne.category = 'Discharge summary'
      AND ne.text IS NOT NULL
      AND (ne.iserror IS NULL)
),

primary_dx AS (
    SELECT
        d.subject_id,
        d.hadm_id,
        d.icd9_code AS icd_code,
        dd.long_title AS diagnosis_title
    FROM `physionet-data.mimiciii_clinical.diagnoses_icd` d
    LEFT JOIN `physionet-data.mimiciii_clinical.d_icd_diagnoses` dd
        ON d.icd9_code = dd.icd9_code
    WHERE d.seq_num = 1
)

SELECT
    fi.subject_id,
    fi.hadm_id,
    fi.icustay_id AS stay_id,
    np.note_id,

    p.gender,
    LEAST(
        DATE_DIFF(DATE(adm.admittime), DATE(p.dob), YEAR),
        90
    ) AS age,
    adm.ethnicity AS race,
    adm.insurance,
    adm.language,
    adm.marital_status,
    adm.hospital_expire_flag,

    fi.first_careunit,
    fi.icu_los_days,

    9 AS icd_version,
    pdx.icd_code,
    pdx.diagnosis_title,

    -- Severity (uncomment / adjust to match your derived dataset tables)
    oas.oasis AS oasis,
    sap.sapsii AS sapsii,
    CAST(NULL AS INT64) AS sofa,
    CAST(NULL AS INT64) AS apsiii,
    CAST(NULL AS INT64) AS charlson,

    np.text AS note_text

FROM first_icu fi
JOIN `physionet-data.mimiciii_clinical.patients`   p   ON fi.subject_id = p.subject_id
JOIN `physionet-data.mimiciii_clinical.admissions` adm ON fi.hadm_id   = adm.hadm_id
JOIN note_pick np                                      ON fi.hadm_id   = np.hadm_id AND np.note_rank = 1
LEFT JOIN primary_dx pdx                               ON fi.hadm_id   = pdx.hadm_id
LEFT JOIN `physionet-data.mimiciii_derived.oasis`  oas ON fi.icustay_id = oas.icustay_id
LEFT JOIN `physionet-data.mimiciii_derived.sapsii` sap ON fi.icustay_id = sap.icustay_id

WHERE fi.icu_stay_rank = 1
  AND DATE_DIFF(DATE(adm.admittime), DATE(p.dob), YEAR) >= @min_age

ORDER BY FARM_FINGERPRINT(CAST(np.note_id AS STRING))
LIMIT @sample_n
