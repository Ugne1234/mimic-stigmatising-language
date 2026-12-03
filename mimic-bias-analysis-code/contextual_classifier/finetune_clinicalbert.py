"""
ALTERNATIVE Hugging Face path: fine-tune your own Clinical BERT on the released
Harrigian annotations, instead of (or alongside) using their packaged weights.

Useful if you want a fully HF-native, self-contained model you trained and can
describe end-to-end, or to run the alternate-encoder sensitivity analysis.

This is a SIMPLIFIED reimplementation: standard sequence classification over the
context window with the anchor keyword marked by [KW]...[/KW] tags. Harrigian et
al. instead mean-pool the encoder embeddings of the anchor tokens; expect their
packaged models to perform a little better. One model is trained per task.

Inputs:
    annotations.csv  (from PhysioNet: encounter_note_id, keyword_category,
                      start, end, label, ...)
    the MIMIC-IV discharge notes (to recover the context windows), OR a
    pre-built spans file with columns [keyword_category, context, label].

Run (per task):
    python huggingface_step/finetune_clinicalbert.py \
        --train_spans data/annotated_spans.parquet \
        --task other --epochs 4 --out models/clinicalbert_other
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ENCODER = "emilyalsentzer/Bio_ClinicalBERT"   # MIMIC-III pretrained clinical BERT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_spans", required=True,
                    help="parquet/csv with columns: keyword_category, context, label")
    ap.add_argument("--task", required=True, choices=["adamant", "compliance", "other"])
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--out", default="models/clinicalbert_task")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score, accuracy_score
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer, DataCollatorWithPadding)

    df = (pd.read_parquet(args.train_spans) if args.train_spans.endswith(".parquet")
          else pd.read_csv(args.train_spans))
    df = df[df["keyword_category"] == args.task].dropna(subset=["context", "label"]).copy()
    df["label"] = df["label"].str.lower()

    labels = sorted(df["label"].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    df["y"] = df["label"].map(lab2id)
    print(f"[ft] task={args.task}  n={len(df)}  classes={labels}")

    tr, va = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)
    tok = AutoTokenizer.from_pretrained(args.encoder)

    def encode(batch):
        return tok(batch["context"], truncation=True, max_length=args.max_len)

    ds_tr = Dataset.from_pandas(tr[["context", "y"]].rename(columns={"y": "labels"}))
    ds_va = Dataset.from_pandas(va[["context", "y"]].rename(columns={"y": "labels"}))
    ds_tr = ds_tr.map(encode, batched=True)
    ds_va = ds_va.map(encode, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.encoder, num_labels=len(labels),
        id2label={i: l for l, i in lab2id.items()}, label2id=lab2id,
    )

    # class-balanced loss (label distribution is skewed)
    counts = np.bincount(tr["y"], minlength=len(labels)).astype(float)
    weights = torch.tensor(counts.sum() / (len(labels) * np.clip(counts, 1, None)),
                           dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                out.logits, labels, weight=weights.to(out.logits.device))
            return (loss, out) if return_outputs else loss

    def metrics(p):
        preds = p.predictions.argmax(-1)
        return {"macro_f1": f1_score(p.label_ids, preds, average="macro"),
                "accuracy": accuracy_score(p.label_ids, preds)}

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32, weight_decay=1e-5,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        logging_steps=50, report_to="none",
    )
    trainer = WeightedTrainer(
        model=model, args=targs, train_dataset=ds_tr, eval_dataset=ds_va,
        tokenizer=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )
    trainer.train()
    print("[ft] eval:", trainer.evaluate())
    trainer.save_model(args.out); tok.save_pretrained(args.out)
    print(f"[ft] saved -> {args.out}")


if __name__ == "__main__":
    main()
