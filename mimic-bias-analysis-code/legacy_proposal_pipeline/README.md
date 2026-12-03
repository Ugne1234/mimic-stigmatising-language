# Legacy proposal pipeline (not part of the reported results)

This directory holds the original proposal-stage approach and is retained only
for provenance. It does not correspond to the analysis reported in the final
manuscript.

The approach implemented here constructed a continuous "bias signal" by embedding
each note's sentences with a biomedical sentence-transformer and projecting them
onto a dismissive-versus-professional anchor axis (`src/bias_signal.py`,
`src/embeddings.py`), alongside VADER sentiment (`src/sentiment.py`) and a lexicon
count (`src/dismissive.py`). The resulting score was regressed on demographic
variables (`src/regression.py`), orchestrated by `src/run_pipeline.py` and
configured through `config.yaml`. `tests/smoke_test.py` exercises the pipeline on
synthetic notes.

The study subsequently adopted the lexicon and Clinical BERT method, which is
what the manuscript reports and what the top-level `README.md` describes. The
embedding-based bias score does not appear in the final results. The material is
kept so that the development of the method remains transparent, and because the
lexicon and preprocessing utilities informed the later work.

`config.yaml` remains a useful reference for the BigQuery dataset names and the
cohort and preprocessing settings, although the reported analysis was driven from
the notebooks and the `contextual_classifier/` scripts rather than from this
pipeline.
