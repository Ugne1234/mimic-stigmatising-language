"""
Formal test of whether the MIMIC-IV (primary) and MIMIC-III (validation)
adjusted rate ratios actually DIFFER — instead of the "significant here, not
there" fallacy (Gelman & Stern, 2006).

For each contrast it computes the difference of the two log rate ratios and a
z-test / p-value, reading the numbers straight from the Poisson result CSVs so
it stays reproducible.

Run:
    python analysis_extras/heterogeneity_test.py
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "results" / "hf" / "model_poisson_stigma_count_RR.csv"
VALID = ROOT / "results" / "hf_mimiciii" / "model_poisson_stigma_count_RR.csv"

CONTRASTS = {
    "Black vs White": "Black",
    "Asian vs White": "Asian",
    "Hispanic/Latino vs White": "Hispanic",
    "Male vs Female": "[T.M]",
}


def load(path):
    """term_key -> (rr, lo, hi)"""
    out = {}
    for row in list(csv.reader(open(path)))[1:]:
        name = row[0]
        try:
            rr, lo, hi = float(row[1]), float(row[2]), float(row[3])
        except (ValueError, IndexError):
            continue
        out[name] = (rr, lo, hi)
    return out


def logrr_se(rr, lo, hi):
    """log rate ratio and its standard error from the 95% CI."""
    beta = math.log(rr)
    se = (math.log(hi) - math.log(lo)) / (2 * 1.959964)
    return beta, se


def find(d, key):
    for name, vals in d.items():
        if key in name:
            return vals
    return None


def main():
    prim, val = load(PRIMARY), load(VALID)
    print(f"{'Contrast':<26}{'MIMIC-IV RR':>13}{'MIMIC-III RR':>14}"
          f"{'diff (log)':>12}{'z':>7}{'p-het':>8}")
    print("-" * 80)
    for label, key in CONTRASTS.items():
        a, b = find(prim, key), find(val, key)
        if a is None or b is None:
            continue
        b1, se1 = logrr_se(*a)
        b2, se2 = logrr_se(*b)
        diff = b1 - b2
        se_d = math.sqrt(se1**2 + se2**2)
        z = diff / se_d
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
        print(f"{label:<26}{a[0]:>13.2f}{b[0]:>14.2f}{diff:>12.3f}{z:>7.2f}{p:>8.3f}")
    print("\nInterpretation: a LARGE p-het (> 0.05) means the two cohorts' "
          "estimates are\nNOT statistically distinguishable — i.e. the "
          "attenuation may reflect lower\npower in MIMIC-III rather than a "
          "genuinely different effect.")


if __name__ == "__main__":
    main()
