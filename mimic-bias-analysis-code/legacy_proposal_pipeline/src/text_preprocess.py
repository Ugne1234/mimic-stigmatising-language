"""
Text preprocessing for MIMIC clinical notes.

Two cleaning levels:
  * clean_for_embedding  - light: keep clinical content + casing + punctuation,
    strip only de-identification artefacts and runaway whitespace. This is what
    transformer embeddings want.
  * tokens_for_lexicon   - lowercase word tokens for lexicon counting / sentiment.
"""
from __future__ import annotations
import re
from typing import List

# MIMIC de-identification placeholders:
#   MIMIC-III: [**Known lastname 1234**], [**2150-1-2**] etc.
#   MIMIC-IV : long runs of underscores  ___
_DEID_BRACKET = re.compile(r"\[\*\*.*?\*\*\]")
_DEID_UNDERSCORE = re.compile(r"_{2,}")
_MULTISPACE = re.compile(r"[ \t]+")
_MULTINEWLINE = re.compile(r"\n{3,}")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")

# Lightweight sentence splitter tuned for clinical text (avoids splitting on
# common abbreviations and numeric lists). For production you can swap in
# scispaCy's sentenciser.
_ABBREV = {
    "dr", "mr", "mrs", "ms", "pt", "hx", "dx", "tx", "rx", "no", "vs", "approx",
    "wt", "ht", "yo", "y.o", "q", "qd", "bid", "tid", "qid", "prn", "po", "iv",
    "mg", "ml", "kg", "etc", "e.g", "i.e", "a.m", "p.m", "u.s",
}
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def strip_deid(text: str) -> str:
    text = _DEID_BRACKET.sub(" ", text)
    text = _DEID_UNDERSCORE.sub(" ", text)
    return text


def clean_for_embedding(text: str, strip_deid_tokens: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    if strip_deid_tokens:
        text = strip_deid(text)
    text = _MULTISPACE.sub(" ", text)
    text = _MULTINEWLINE.sub("\n\n", text)
    return text.strip()


def split_sentences(text: str, min_chars: int = 15) -> List[str]:
    """Crude but robust clinical sentence splitter."""
    text = re.sub(r"\s*\n\s*", " ", text)  # join wrapped lines
    raw = _SENT_BOUNDARY.split(text)
    sents = []
    for s in raw:
        s = s.strip()
        if len(s) < min_chars:
            continue
        # guard against splitting after an abbreviation
        last = s.split()[-1].lower().rstrip(".") if s.split() else ""
        if last in _ABBREV:
            continue
        sents.append(s)
    return sents


def tokens_for_lexicon(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return _WORD.findall(text.lower())
