-- 01_count_mimiciv_strata.sql
-- Count eligible MIMIC-IV ICU discharge-note cohort by race_group x gender.
-- Run this first to decide whether each stratum is large enough.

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
    FROM `physionet-data.mimiciv_3_1_icu.icustays` icu
),

note_clean AS (
    SELECT
        n.subject_id,
        n.hadm_id,
        n.note_id,
        n.text,
        LENGTH(n.text) AS note_length_chars,
        ARRAY_LENGTH(REGEXP_EXTRACT_ALL(n.text, r'\b\w+\b')) AS note_length_words
    FROM `physionet-data.mimiciv_note.discharge` n
    WHERE n.text IS NOT NULL
),

note_pick AS (
    SELECT
        subject_id,
        hadm_id,
        note_id,
        text,
        note_length_chars,
        note_length_words,
        ROW_NUMBER() OVER (
            PARTITION BY hadm_id
            ORDER BY note_length_words DESC, note_id
        ) AS note_rank
    FROM note_clean
    WHERE note_length_words >= 100
      AND note_length_words <= 8000
),

primary_dx AS (
    SELECT
        d.subject_id,
        d.hadm_id,
        d.icd_code,
        d.icd_version,
        dd.long_title AS diagnosis_title
    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` d
    LEFT JOIN `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses` dd
        ON d.icd_code = dd.icd_code
       AND d.icd_version = dd.icd_version
    WHERE d.seq_num = 1
),

cohort AS (
    SELECT
        fi.subject_id,
        fi.hadm_id,
        fi.stay_id,
        np.note_id,
        p.gender,
        p.anchor_age
            + DATE_DIFF(
                DATE(adm.admittime),
                DATE(DATETIME(p.anchor_year, 1, 1, 0, 0, 0)),
                YEAR
              ) AS age_approx,
        p.anchor_age,
        adm.race,
        CASE
            WHEN UPPER(adm.race) LIKE 'WHITE%' THEN 'White'
            WHEN UPPER(adm.race) LIKE 'BLACK%' THEN 'Black'
            WHEN UPPER(adm.race) LIKE 'ASIAN%' THEN 'Asian'
            WHEN UPPER(adm.race) LIKE '%HISPANIC%' OR UPPER(adm.race) LIKE '%LATINO%' THEN 'Hispanic/Latino'
            WHEN UPPER(adm.race) IN ('UNKNOWN', 'PATIENT DECLINED TO ANSWER', 'UNABLE TO OBTAIN') THEN 'Unknown/not recorded'
            ELSE 'Other recorded'
        END AS race_group,
        adm.insurance,
        adm.language,
        adm.marital_status,
        adm.hospital_expire_flag,
        fi.first_careunit,
        fi.icu_los_days,
        fds.sofa AS sofa,
        sap.sapsii AS sapsii,
        aps.apsiii AS apsiii,
        oas.oasis AS oasis,
        ch.charlson_comorbidity_index AS charlson,
        pdx.icd_code,
        pdx.icd_version,
        pdx.diagnosis_title,
        np.note_length_chars,
        np.note_length_words
    FROM first_icu fi
    JOIN `physionet-data.mimiciv_3_1_hosp.patients` p
        ON fi.subject_id = p.subject_id
    JOIN `physionet-data.mimiciv_3_1_hosp.admissions` adm
        ON fi.hadm_id = adm.hadm_id
    JOIN note_pick np
        ON fi.hadm_id = np.hadm_id
       AND np.note_rank = 1
    LEFT JOIN primary_dx pdx
        ON fi.hadm_id = pdx.hadm_id
    LEFT JOIN `physionet-data.mimiciv_3_1_derived.first_day_sofa` fds
        ON fi.stay_id = fds.stay_id
    LEFT JOIN `physionet-data.mimiciv_3_1_derived.sapsii` sap
        ON fi.stay_id = sap.stay_id
    LEFT JOIN `physionet-data.mimiciv_3_1_derived.apsiii` aps
        ON fi.stay_id = aps.stay_id
    LEFT JOIN `physionet-data.mimiciv_3_1_derived.oasis` oas
        ON fi.stay_id = oas.stay_id
    LEFT JOIN `physionet-data.mimiciv_3_1_derived.charlson` ch
        ON fi.hadm_id = ch.hadm_id
    WHERE fi.icu_stay_rank = 1
      AND p.anchor_age >= 18
      AND p.gender IN ('F', 'M')
)

SELECT
    race_group,
    gender,
    COUNT(*) AS n,
    ROUND(AVG(age_approx), 1) AS mean_age,
    ROUND(AVG(note_length_words), 1) AS mean_note_words,
    ROUND(AVG(sofa), 2) AS mean_sofa,
    ROUND(AVG(charlson), 2) AS mean_charlson
FROM cohort
GROUP BY race_group, gender
ORDER BY race_group, gender;
