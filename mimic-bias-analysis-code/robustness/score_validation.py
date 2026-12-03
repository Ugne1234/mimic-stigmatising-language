"""
Score the classifier against your hand labels (run after filling in
validation_to_label.csv). Reports agreement, precision, recall, F1 and Cohen's
kappa of the model vs you — a validity estimate on YOUR ICU notes.

Run:
    python analysis_extras/score_validation.py
"""
from pathlib import Path
import pandas as pd


def main():
    labelled = pd.read_csv("validation_to_label.csv")
    key = pd.read_csv("validation_key.csv")

    labelled = labelled[labelled["human_label"].astype(str).str.strip() != ""]
    if labelled.empty:
        raise SystemExit("No human_label values found — fill in the column first.")
    labelled["human_label"] = labelled["human_label"].astype(float).astype(int)

    df = labelled.merge(key[["note_id", "keyword", "model_is_stigmatizing"]],
                        on=["note_id", "keyword"], how="left")
    y_true = df["human_label"].values          # your labels = ground truth
    y_pred = df["model_is_stigmatizing"].values  # model

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    n = len(df)

    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
    po = acc
    p_yes = ((y_true == 1).mean()) * ((y_pred == 1).mean())
    p_no = ((y_true == 0).mean()) * ((y_pred == 0).mean())
    pe = p_yes + p_no
    kappa = (po - pe) / (1 - pe) if (1 - pe) else float("nan")

    print(f"\nValidation of Clinical BERT vs your labels (n = {n})")
    print(f"  Agreement (accuracy) : {acc:.2f}")
    print(f"  Precision            : {prec:.2f}")
    print(f"  Recall               : {rec:.2f}")
    print(f"  F1                   : {f1:.2f}")
    print(f"  Cohen's kappa        : {kappa:.2f}")
    print(f"  (TP {tp}, FP {fp}, FN {fn}, TN {tn})\n")


if __name__ == "__main__":
    main()
