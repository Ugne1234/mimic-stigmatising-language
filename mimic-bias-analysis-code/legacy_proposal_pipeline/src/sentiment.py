"""
Step 02 - Sentiment / tone scoring.

Default: VADER (fast, lexicon-based, no GPU). Optional: a transformer sentiment
classifier (set sentiment.use_transformer: true in config).

Adds columns:
  sentiment_compound  (VADER, -1..1)
  sentiment_pos/neg/neu
  sentiment_transformer (signed prob, -1..1) if enabled
"""
from __future__ import annotations
import pandas as pd

from . import text_preprocess as tp

try:
    from tqdm import tqdm
except ImportError:  # tqdm optional
    def tqdm(x, **kwargs):
        return x


def _vader():
    import nltk
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon")
        from nltk.sentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()


def score_vader(df: pd.DataFrame, text_col: str = "note_text") -> pd.DataFrame:
    sia = _vader()
    df = df.copy()
    comp, pos, neg, neu = [], [], [], []
    for txt in tqdm(df[text_col], desc="vader"):
        clean = tp.clean_for_embedding(txt)
        # Average sentiment across sentences = less length bias than whole-note.
        sents = tp.split_sentences(clean) or [clean]
        scores = [sia.polarity_scores(s) for s in sents]
        comp.append(sum(s["compound"] for s in scores) / len(scores))
        pos.append(sum(s["pos"] for s in scores) / len(scores))
        neg.append(sum(s["neg"] for s in scores) / len(scores))
        neu.append(sum(s["neu"] for s in scores) / len(scores))
    df["sentiment_compound"] = comp
    df["sentiment_pos"] = pos
    df["sentiment_neg"] = neg
    df["sentiment_neu"] = neu
    return df


def score_transformer(df: pd.DataFrame, model_name: str, text_col: str = "note_text") -> pd.DataFrame:
    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model=model_name, truncation=True, max_length=512)
    df = df.copy()
    vals = []
    for txt in tqdm(df[text_col], desc="transformer-sentiment"):
        clean = tp.clean_for_embedding(txt)[:4000]
        r = clf(clean)[0]
        lab = r["label"].lower()
        sign = 1 if "pos" in lab else (-1 if "neg" in lab else 0)
        vals.append(sign * r["score"])
    df["sentiment_transformer"] = vals
    return df


def run(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["sentiment"]
    if s.get("use_vader", True):
        df = score_vader(df)
    if s.get("use_transformer", False):
        df = score_transformer(df, s["transformer_model"])
    return df
