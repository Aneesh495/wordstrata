# Model Card: Wordstrata Temporal Lexical Sequence Models

## 1. Model Details

- **Architectures**:
  - `TemporalSequenceNet` (`python/wordstrata_lab/models_sequence.py`): Pure-NumPy multi-head residual MLP / pooled temporal encoder trained with AdamW, cosine LR schedule, and global gradient clipping.
  - `CausalGatedSequenceEncoder` (`python/wordstrata_lab/sequence_transformer.py`): Pure-NumPy causal 1D convolution (width 3) + GRU-style gated recurrent cell trained via exact backpropagation through time (BPTT).
- **Training Regime**: Random initialization across 3 independent seeds (`101, 202, 303`); zero pretrained weights or external API predictions.
- **Calibration**: Validation-fitted Platt temperature scaling for binary persistence probability, plus split conformal intervals (`compute_split_conformal_intervals`) for delta-log-ppm forecasts.

## 2. Intended Use and Out-of-Scope Applications

- **Intended Use**: Forecasting 10-year relative usage growth (`>= 1.20x` mean ppm) and `delta log(1 + ppm)` from strictly historical 20-year windows across pinned book and scholarly corpora, for studying adoption predictability and censoring sensitivity.
- **Out of Scope**: Predicting general spoken English usage, real-time post-2019 slang adoption on uningested corpora, or causal attribution of historical shocks from observational frequency series alone.

## 3. Evaluation Splits and Leakage Safeguards

- Strict temporal cutoff (`horizon_end_year <= 1975` train, `1976..1989` validation, `>= 1990` frozen temporal holdout).
- Strict lexeme-family isolation (`family_id % 10 >= 8` held out across all eras so inflectional/orthographic siblings never cross splits).
- Cross-corpus zero-shot transfer (`eng-us-2020` -> `eng-gb-2020`) and target-label-shuffle null controls verifying chance collapse (~0.50 AUROC).

## 4. Limitations and Biases

- Models trained on Google Books Ngrams inherit publisher/library scanning composition shifts, editorial selection bias, and >40 censoring at low exposure.
- Rare terms (`w_mean < 1.5 ppm`) exhibit higher forecast variance and wider conformal intervals due to sparse book sampling.
