# Walkthrough 03: Isolated Sequence Training, Calibration, and Holdout Evaluation

This walkthrough traces how `python/wordstrata_lab/models_sequence.py` trains original sequence models without future or inflection leakage.

1. **Causal Window Construction (`build_sequence_samples`)**:
   For each series, sliding windows `[w_end - 19 .. w_end]` emit strictly historical 5-channel tensors (`log1p(ppm)`, `log1p(burst)`, `observed_flag`, `censored_flag`, `log1p(exposure)`). Horizons `[w_end + 1 .. w_end + 10]` are used solely to compute the target binary growth indicator (`>= 1.20x`) and `delta_log_ppm`.
2. **Dual Temporal + Family Isolation (`split_samples_isolated`)**:
   - Samples with `family_id % 10 >= 8` route exclusively to `family_holdout`.
   - Remaining samples route by `horizon_end_year`: `<= 1975` (`train`), `1976..=1989` (`val`), `>= 1990` (`temporal_holdout`).
3. **Optimization & Validation Calibration (`TemporalSequenceNet`)**:
   `fit_scaler` computes mean/std on `X_train` only. `step_batch` computes analytic gradients through ReLU + residual layers, clips global gradient norms, and applies AdamW updates across 3 independent seeds (`101, 202, 303`). `fit_calibration` fits 2-parameter Platt temperature scaling strictly on `val` logits before scoring `temporal_holdout`, `family_holdout`, and cross-corpus `eng-us -> eng-gb`.
4. **Atomic Checkpoints (`save_checkpoint`)**:
   Parameters, Adam moments, scaler statistics, and training history write to `.npz.tmp` before atomic rename alongside JSON metadata.
