"""
Hugging Face / Clinical-BERT stigma classification step.

Replaces raw lexicon *counts* with a word-sense-disambiguated, model-validated
stigma label, using the two-stage system from:

    Harrigian et al. (2023), "Characterization of Stigmatizing Language in
    Medical Records", ACL 2023 / PhysioNet (the `stigma` toolkit).

Stage 1 - keyword search  : find candidate spans anchored by 89 keywords.
Stage 2 - Clinical BERT    : classify each span into the task's label set, so
                             clinically-neutral uses of a keyword (e.g.
                             "patient declined fries", "alcohol abuse history")
                             are NOT counted as stigmatizing.

The encoder is Bio_ClinicalBERT (pretrained on MIMIC-III) loaded through Hugging
Face `transformers` inside the toolkit; the fine-tuned task heads are the
credentialed weights you download from PhysioNet.

Prereqs (see README_huggingface.md):
    * PhysioNet credentialed access to the Harrigian models + MIMIC-IV
    * pip install -e .   inside the cloned `stigma` repo
    * models downloaded to data/resources/models/

Run:
    python huggingface_step/run_stigma_classification.py \
        --notes /path/to/mimiciv_icu_discharge_notes_stratified.parquet \
        --out   data/stigma_spans.parquet
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --- Compatibility shim ---------------------------------------------------
# The ehr-stigma toolkit was written for PyTorch < 2.6, where torch.load
# defaulted to weights_only=False. PyTorch >= 2.6 flipped that default to True,
# which cannot unpickle their checkpoints (they contain numpy scalars). The
# models come from PhysioNet (a trusted source), so we restore the old
# behaviour before the toolkit is imported.
try:
    import torch
    _orig_torch_load = torch.load
    def _compat_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _compat_torch_load
except Exception:
    pass
# -------------------------------------------------------------------------

# Map each task's raw classes to a binary "stigmatizing" flag.
# (See the PhysioNet model card: which classes denote stigmatizing language.)
STIGMATIZING_LABELS = {
    "adamant":    {"difficult", "disbelief"},   # vs "exclude" (out of context)
    "compliance": {"negative"},                  # vs neutral / positive
    "other":      {"negative"},                  # vs neutral / positive / exclude
}
CATEGORIES = ["adamant", "compliance", "other"]


def _load_notes(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    assert "note_id" in df.columns and "note_text" in df.columns, \
        "notes file must have note_id and note_text columns"
    df = df.reset_index(drop=True)
    return df


def _to_labels(raw):
    """Normalise StigmaBertModel.predict output to a list of lowercased label
    strings, one per span. predict() returns a DataFrame of per-class scores
    (one column per class), so we take the highest-scoring class per row."""
    if isinstance(raw, pd.DataFrame):
        return raw.idxmax(axis=1).astype(str).str.lower().tolist()
    if isinstance(raw, pd.Series):
        return raw.astype(str).str.lower().tolist()
    arr = np.asarray(raw)
    if arr.ndim == 2:
        return [str(int(i)) for i in arr.argmax(axis=1)]
    return [str(p).lower() for p in arr.tolist()]


def classify(notes: pd.DataFrame, model_name: str, device: str,
             batch_size: int, chunksize: int) -> pd.DataFrame:
    from stigma import StigmaSearch, StigmaBertModel

    search_tool = StigmaSearch(context_size=10)
    rows = []

    # process notes in chunks to bound memory on long discharge summaries
    for start in range(0, len(notes), chunksize):
        chunk = notes.iloc[start:start + chunksize]
        texts = chunk["note_text"].astype(str).tolist()
        local_to_note = dict(enumerate(chunk["note_id"].tolist()))

        search_results = search_tool.search(texts)

        for cat in CATEGORIES:
            ex_ids, ex_keywords, ex_text = search_tool.format_for_model(
                search_results=search_results, keyword_category=cat
            )
            if len(ex_text) == 0:
                continue
            model = StigmaBertModel(
                model=model_name, keyword_category=cat,
                batch_size=batch_size, device=device,
            )
            raw = model.predict(text=ex_text, keywords=ex_keywords)
            preds = _to_labels(raw)
            stig_set = STIGMATIZING_LABELS[cat]
            for lid, kw, txt, lab in zip(ex_ids, ex_keywords, ex_text, preds):
                rows.append({
                    "note_id": local_to_note.get(lid, lid),
                    "keyword_category": cat,
                    "keyword": kw,
                    "pred_label": lab,
                    "is_stigmatizing": int(lab in stig_set),
                    "context": txt,
                })
        print(f"[stigma] processed notes {start}-{start+len(chunk)} "
              f"({len(rows)} spans so far)")

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True, help="parquet/csv with note_id + note_text")
    ap.add_argument("--out", default="data/stigma_spans.parquet")
    ap.add_argument("--model", default="mimic-iv-discharge_clinical-bert",
                    help="or mimic-iv-discharge_base-bert")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunksize", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0,
                    help="only process the first N notes (0 = all); use for a quick test")
    args = ap.parse_args()

    notes = _load_notes(args.notes)
    if args.limit and args.limit > 0:
        notes = notes.head(args.limit)
        print(f"[stigma] TEST MODE: limiting to first {len(notes)} notes")
    print(f"[stigma] {len(notes):,} notes loaded; running {args.model} on {args.device}")
    spans = classify(notes, args.model, args.device, args.batch_size, args.chunksize)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spans.to_parquet(out, index=False)
    print(f"[stigma] {len(spans):,} candidate spans -> {out}")
    print(spans.groupby(["keyword_category", "pred_label"]).size())


if __name__ == "__main__":
    main()
