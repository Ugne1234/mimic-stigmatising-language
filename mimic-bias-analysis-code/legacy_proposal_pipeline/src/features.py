"""
Derived features shared across analyses:
  * collapse the many raw race/ethnicity strings into analysable groups
  * map an ICD-9/10 primary code to a coarse diagnosis category (ICD chapter)
  * pick the configured severity score into a single `severity` column
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd


def collapse_race(raw: str) -> str:
    """Map MIMIC race/ethnicity free-text to 5 analysable groups."""
    if not isinstance(raw, str):
        return "Unknown"
    r = raw.upper()
    if "BLACK" in r or "AFRICAN" in r:
        return "Black"
    if "HISPANIC" in r or "LATINO" in r:
        return "Hispanic"
    if "ASIAN" in r:
        return "Asian"
    if "WHITE" in r:
        return "White"
    if any(k in r for k in ["UNKNOWN", "UNABLE", "DECLINED", "NOT", "PATIENT DECLINED"]):
        return "Unknown"
    return "Other"


# ICD-10 chapter by first letter; ICD-9 by numeric range (coarse).
def diagnosis_category(icd_code, icd_version) -> str:
    if not isinstance(icd_code, str) or icd_code.strip() == "":
        return "Unknown"
    code = icd_code.strip().upper()
    try:
        ver = int(icd_version)
    except (TypeError, ValueError):
        ver = 10 if code[0].isalpha() else 9

    if ver == 10:
        ch = code[0]
        mapping = {
            "A": "Infectious", "B": "Infectious",
            "C": "Neoplasm", "D": "Neoplasm/Blood",
            "E": "Endocrine/Metabolic",
            "F": "Mental/Behavioural",
            "G": "Nervous",
            "H": "Eye/Ear",
            "I": "Circulatory",
            "J": "Respiratory",
            "K": "Digestive",
            "L": "Skin",
            "M": "Musculoskeletal",
            "N": "Genitourinary",
            "O": "Pregnancy",
            "P": "Perinatal",
            "Q": "Congenital",
            "R": "Symptoms/Signs",
            "S": "Injury/Poisoning", "T": "Injury/Poisoning",
            "V": "External", "W": "External", "X": "External", "Y": "External",
            "Z": "Factors/Other",
        }
        return mapping.get(ch, "Other")

    # ICD-9
    m = re.match(r"(\d+)", code)
    if code.startswith("E"):
        return "External"
    if code.startswith("V"):
        return "Factors/Other"
    if not m:
        return "Other"
    n = int(m.group(1))
    ranges = [
        (1, 139, "Infectious"),
        (140, 239, "Neoplasm"),
        (240, 279, "Endocrine/Metabolic"),
        (280, 289, "Neoplasm/Blood"),
        (290, 319, "Mental/Behavioural"),
        (320, 389, "Nervous"),
        (390, 459, "Circulatory"),
        (460, 519, "Respiratory"),
        (520, 579, "Digestive"),
        (580, 629, "Genitourinary"),
        (630, 679, "Pregnancy"),
        (680, 709, "Skin"),
        (710, 739, "Musculoskeletal"),
        (740, 759, "Congenital"),
        (760, 779, "Perinatal"),
        (780, 799, "Symptoms/Signs"),
        (800, 999, "Injury/Poisoning"),
    ]
    for lo, hi, label in ranges:
        if lo <= n <= hi:
            return label
    return "Other"


def add_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    if cfg["regression"].get("collapse_race_to", "groups") == "groups":
        df["race_group"] = df["race"].apply(collapse_race)
    else:
        df["race_group"] = df["race"]

    df["gender"] = df["gender"].astype(str).str.upper().str[0]
    df["diagnosis_category"] = [
        diagnosis_category(c, v)
        for c, v in zip(df.get("icd_code"), df.get("icd_version"))
    ]

    sev = cfg["regression"]["severity_var"]
    if sev in df.columns:
        df["severity"] = pd.to_numeric(df[sev], errors="coerce")
    else:
        # fall back to whatever severity column is present
        for alt in ["sofa", "sapsii", "apsiii", "oasis"]:
            if alt in df.columns and df[alt].notna().any():
                df["severity"] = pd.to_numeric(df[alt], errors="coerce")
                break
        else:
            df["severity"] = np.nan
    return df
