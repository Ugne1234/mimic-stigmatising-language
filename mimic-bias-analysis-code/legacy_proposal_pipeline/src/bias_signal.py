"""
Step 03b / 04 - Continuous bias signal from contextual embeddings.

Method (answers RQ1 "construct a measurable bias signal"):
  1. Embed two sets of anchor phrases: dismissive/stigmatizing vs professional/
     neutral (defined in config).
  2. Define a *bias axis* = (centroid_dismissive - centroid_professional),
     L2-normalised. This is a single direction in embedding space pointing from
     respectful toward dismissive framing.
  3. For each note, embed its sentences (or the whole note), project each onto
     the bias axis (dot product), and aggregate to a note-level score.
  4. Standardise to z-scores so regression coefficients are interpretable.

Also produces semantic similarity scores: cosine similarity of the note to the
dismissive and professional centroids.

Adds columns:
  bias_score_raw, bias_score (z), bias_score_max (most dismissive sentence),
  sim_dismissive, sim_professional, sim_gap
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import text_preprocess as tp

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x
from .embeddings import get_embedder


def build_axis(embedder, anchors_dismissive, anchors_professional):
    d = embedder.encode(anchors_dismissive)
    p = embedder.encode(anchors_professional)
    cen_d = d.mean(axis=0)
    cen_p = p.mean(axis=0)
    axis = cen_d - cen_p
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    # normalise centroids for cosine similarity
    cen_d = cen_d / (np.linalg.norm(cen_d) + 1e-12)
    cen_p = cen_p / (np.linalg.norm(cen_p) + 1e-12)
    return axis, cen_d, cen_p


def score_notes(df, cfg, embedder=None) -> pd.DataFrame:
    b = cfg["bias_signal"]
    if embedder is None:
        embedder = get_embedder(b["embedding_model"], b.get("batch_size", 32))

    axis, cen_d, cen_p = build_axis(
        embedder, b["anchor_dismissive"], b["anchor_professional"]
    )

    unit = b.get("unit", "sentence")
    agg = b.get("aggregate", "mean")

    raw_mean, raw_max, sim_d, sim_p = [], [], [], []
    for txt in tqdm(df["note_text"], desc="bias-signal"):
        clean = tp.clean_for_embedding(txt)
        if unit == "sentence":
            units = tp.split_sentences(clean) or [clean]
        else:
            units = [clean]
        emb = embedder.encode(units)                  # (k, dim), L2-normalised
        proj = emb @ axis                              # (k,) projection on bias axis
        if agg == "mean":
            raw_mean.append(float(proj.mean()))
        else:
            raw_mean.append(float(np.median(proj)))
        raw_max.append(float(proj.max()))
        note_centroid = emb.mean(axis=0)
        note_centroid = note_centroid / (np.linalg.norm(note_centroid) + 1e-12)
        sim_d.append(float(note_centroid @ cen_d))
        sim_p.append(float(note_centroid @ cen_p))

    df = df.copy()
    df["bias_score_raw"] = raw_mean
    df["bias_score_max"] = raw_max
    df["sim_dismissive"] = sim_d
    df["sim_professional"] = sim_p
    df["sim_gap"] = df["sim_dismissive"] - df["sim_professional"]
    mu, sd = np.mean(raw_mean), np.std(raw_mean) + 1e-12
    df["bias_score"] = (df["bias_score_raw"] - mu) / sd
    return df


def run(df, cfg, embedder=None) -> pd.DataFrame:
    return score_notes(df, cfg, embedder=embedder)
