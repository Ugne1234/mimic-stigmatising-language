-- ============================================================================
-- MIMIC-IV cohort: first ICU stay per adult patient, joined to the discharge
-- note for that admission, with demographics, severity scores and the primary
-- diagnosis. Returns a reproducible random sample of @sample_n notes.
--
-- Parameters (passed by src/extract_cohort.py as query parameters):
--   @min_age   INT64   minimum age at admission
--   @sample_n  INT64   number of notes to return
--
-- NOTE: confirm dataset names in your BigQuery console. PhysioNet sometimes
-- versions them (e.g. `physionet-data.mimiciv_3_1_hosp`). If so, find/replace
-- the dataset prefixes below.
-- ============================================================================

WITH first_icu AS (
    SELECT
        icu.subject_id,
        icu.hadm_id,
        icu.stay_id,
        icu.intime,
        icu.outtime,
        icu.los AS icu_los_days,
        icu.first_careunit,
        ROW_NUMBER() OVER (
            PARTITION BY icu.subject_id
            ORDER BY icu.intime ASC
        ) AS icu_stay_rank
    FROM `physionet-data.mimiciv_icu.icustays` icu
),

-- Longest discharge note per admission (richest narrative).
note_pick AS (
    SELECT
        n.subject_id,
        n.hadm_id,
        n.note_id,
        n.text,
        ROW_NUMBER() OVER (
            PARTITION BY n.hadm_id
            ORDER BY LENGTH(n.text) DESC
        ) AS note_rank
    FROM `physionet-data.mimiciv_note.discharge` n
    WHERE n.text IS NOT NULL
),

-- Primary diagnosis (seq_num = 1) with its long title.
primary_dx AS (
    SELECT
        d.subject_id,
        d.hadm_id,
        d.icd_code,
        d.icd_version,
        dd.long_title AS diagnosis_title
    FROM `physionet-data.mimiciv_hosp.diagnoses_icd` d
    LEFT JOIN `physionet-data.mimiciv_hosp.d_icd_diagnoses` dd
        ON d.icd_code = dd.icd_code
       AND d.icd_version = dd.icd_version
    WHERE d.seq_num = 1
)

SELECT
    fi.subject_id,
    fi.hadm_id,
    fi.stay_id,
    np.note_id,

    -- Demographics
    p.gender,
    p.anchor_age + DATE_DIFF(DATE(adm.admittime), DATE(DATETIME(p.anchor_year, 1, 1, 0, 0, 0)), YEAR) AS age,
    p.anchor_age AS anchor_age,
    adm.race,
    adm.insurance,
    adm.language,
    adm.marital_status,
    adm.hospital_expire_flag,

    -- ICU / LOS
    fi.first_careunit,
    fi.icu_los_days,

    -- Severity scores (first 24h where available)
    fds.sofa AS sofa,
    sap.sapsii AS sapsii,
    aps.apsiii AS apsiii,
    oas.oasis AS oasis,
    ch.charlson_comorbidity_index AS charlson,

    -- Diagnosis
    pdx.icd_code,
    pdx.icd_version,
    pdx.diagnosis_title,

    -- The note text
    np.text AS note_text

FROM first_icu fi
JOIN `physionet-data.mimiciv_hosp.patients`   p   ON fi.subject_id = p.subject_id
JOIN `physionet-data.mimiciv_hosp.admissions` adm ON fi.hadm_id   = adm.hadm_id
JOIN note_pick np                                 ON fi.hadm_id   = np.hadm_id AND np.note_rank = 1
LEFT JOIN primary_dx pdx                          ON fi.hadm_id   = pdx.hadm_id
LEFT JOIN `physionet-data.mimiciv_derived.first_day_sofa` fds ON fi.stay_id = fds.stay_id
LEFT JOIN `physionet-data.mimiciv_derived.sapsii`         sap ON fi.stay_id = sap.stay_id
LEFT JOIN `physionet-data.mimiciv_derived.apsiii`        aps ON fi.stay_id = aps.stay_id
LEFT JOIN `physionet-data.mimiciv_derived.oasis`        oas ON fi.stay_id = oas.stay_id
LEFT JOIN `physionet-data.mimiciv_derived.charlson`      ch  ON fi.hadm_id  = ch.hadm_id

WHERE fi.icu_stay_rank = 1                       -- first ICU stay only
  AND p.anchor_age >= @min_age

-- Deterministic, reproducible sample (stable across re-runs).
ORDER BY FARM_FINGERPRINT(CAST(np.note_id AS STRING))
LIMIT @sample_n
