# Contextual classification step (Hugging Face / Clinical BERT)

This step moves from lexicon counts to a word-sense-disambiguated,
model-validated stigmatizing-language signal using the Harrigian et al. (2023)
`stigma` toolkit. It applies the same 89-keyword anchor set used in the lexicon
stage, but each match is then classified by a fine-tuned Clinical BERT so that
clinically neutral uses (for example "declined the procedure", "alcohol abuse
history", or "pleasant elderly woman") are not counted as stigmatizing. This
addresses the ambiguity that the strict-lexicon sensitivity analysis was intended
to mitigate: rather than removing ambiguous keywords, the model reads the
surrounding context.

## Rationale

A lexicon flags every occurrence of an anchor such as "difficult" or "refused".
Harrigian et al. frame this as a word-sense-disambiguation problem, since the same
anchor may be stigmatizing in one note and benign in another. Their two-stage
system (keyword search followed by Clinical BERT) is trained on 5,043 expert
annotations over 4,710 MIMIC-IV discharge notes across three tasks.

| Task | Keyword category | Classes |
|------|------------------|---------|
| Credibility & Obstinacy | `adamant` | Difficult, Disbelief, Exclude |
| Compliance | `compliance` | Negative, Neutral, Positive |
| Descriptors | `other` | Negative, Neutral, Positive, Exclude |

The Difficult and Disbelief classes (adamant) and the Negative class (compliance,
other) are treated as stigmatizing; all other classes are treated as
non-stigmatizing. This definition is set by `STIGMATIZING_LABELS` in
`run_stigma_classification.py` and can be adjusted if a different definition is
preferred.

## Option A — packaged credentialed models (used in the study)

1. Complete the PhysioNet credentialing and the data-use agreement for
   *Characterization of Stigmatizing Language in Medical Records* (v1.0.0,
   https://doi.org/10.13026/53xq-jz70). MIMIC-IV access is a prerequisite.
2. Clone the toolkit repository and install it:
   ```bash
   git clone <stigma-repo-url> && cd stigma
   conda create -n stigma python=3.10 -y && conda activate stigma
   pip install -e .                 # editable install preserves the default model paths
   ```
3. Download the models and annotations:
   ```bash
   ./scripts/acquire/get_models_and_labels.sh     # -> data/resources/models, .../annotations
   ```
4. Run the classifier over the stratified cohort:
   ```bash
   python run_stigma_classification.py \
       --notes /path/to/mimiciv_icu_discharge_notes_stratified.parquet \
       --out   data/stigma_spans.parquet \
       --model mimic-iv-discharge_clinical-bert --device cpu
   ```
   The `--device cuda` option is available where a GPU is present. The
   `--model mimic-iv-discharge_base-bert` option provides the Base-versus-Clinical
   BERT sensitivity analysis; the two encoders performed equivalently in the
   original paper.
5. Aggregate to note level and re-estimate the regressions on the model label:
   ```bash
   python aggregate_and_regress.py \
       --notes /path/to/mimiciv_icu_discharge_notes_stratified.parquet \
       --spans data/stigma_spans.parquet --out results/hf
   ```

Outputs are written to `results/hf/` (`model_stigma_by_race.csv`,
`model_logit_any_stigma_OR.csv`, `model_poisson_stigma_count_RR.csv`, and the
model summaries), providing the model-based counterpart to the lexicon tables for
side-by-side reporting.

## Option B — fine-tuning (fully Hugging Face-native)

Where the packaged weights cannot be loaded, `finetune_clinicalbert.py` fine-tunes
`emilyalsentzer/Bio_ClinicalBERT` on the released annotation spans, one model per
task. It is a simplified reimplementation (standard sequence classification on the
marked context window), with class-balanced loss and macro-F1 model selection to
approximate the original protocol.

```bash
python finetune_clinicalbert.py \
    --train_spans data/annotated_spans.parquet --task other \
    --epochs 4 --out models/clinicalbert_other
```

A spans file with `keyword_category`, `context`, and `label` columns is required;
it is built by joining `annotations.csv` (start/end offsets) back onto the
MIMIC-IV notes, or via the toolkit's `scripts/acquire/build_mimic.py`.

## Reporting

- The stigmatizing-label definition (the classes treated as stigmatizing) is
  stated in the manuscript.
- Classifier provenance (packaged Clinical BERT versus a local fine-tune) is
  recorded, together with per-task development macro-F1 where fine-tuning is used.
- The Base-BERT versus Clinical-BERT comparison serves as the model-bias
  sensitivity analysis.
- Lexicon prevalence and model prevalence are compared; the model prevalence is
  expected to be lower, as benign keyword uses are filtered, and the demographic
  effect sizes are the primary comparison.

## Citation

Harrigian, K., Zirikly, A., Chee, B., Ahmad, A., Links, A., Saha, S., Beach,
M. C., & Dredze, M. (2023). *Characterization of Stigmatizing Language in Medical
Records* (v1.0.0). PhysioNet. https://doi.org/10.13026/53xq-jz70, and the ACL 2023
paper of the same name.
