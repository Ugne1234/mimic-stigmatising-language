"""
Step 03a - Dismissive / stigmatizing language frequency.

Counts occurrences of stigmatizing terms and doubt markers (multi-word phrases
supported), normalised per N tokens, plus a binary "any stigma" flag.

Adds columns:
  n_tokens, stigma_count, stigma_rate, stigma_any,
  doubt_count, doubt_rate
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import List

import pandas as pd

from . import cfg as C

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x
from . import text_preprocess as tp


def load_lexicon(path: str | Path) -> List[str]:
    terms = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        terms.append(line.lower())
    # longer phrases first so multi-word matches win
    return sorted(set(terms), key=len, reverse=True)


def _compile(terms: List[str]) -> re.Pattern:
    # word-boundary match for each term/phrase
    escaped = [re.escape(t) for t in terms]
    return re.compile(r"\b(" + "|".join(escaped) + r")\b")


def count_terms(text: str, pattern: re.Pattern) -> int:
    return len(pattern.findall(text.lower()))


def run(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = cfg["dismissive"]
    stigma = _compile(load_lexicon(C.resolve(d["stigmatizing_lexicon"])))
    doubt = _compile(load_lexicon(C.resolve(d["doubt_markers_lexicon"])))
    rate_per = d.get("rate_per_tokens", 1000)

    df = df.copy()
    n_tokens, s_count, dn_count = [], [], []
    for txt in tqdm(df["note_text"], desc="dismissive"):
        clean = tp.clean_for_embedding(txt)
        toks = tp.tokens_for_lexicon(clean)
        n_tokens.append(len(toks))
        s_count.append(count_terms(clean, stigma))
        dn_count.append(count_terms(clean, doubt))

    df["n_tokens"] = n_tokens
    df["stigma_count"] = s_count
    df["doubt_count"] = dn_count
    df["stigma_rate"] = [c / t * rate_per if t else 0.0 for c, t in zip(s_count, n_tokens)]
    df["doubt_rate"] = [c / t * rate_per if t else 0.0 for c, t in zip(dn_count, n_tokens)]
    df["stigma_any"] = (df["stigma_count"] > 0).astype(int)
    return df
