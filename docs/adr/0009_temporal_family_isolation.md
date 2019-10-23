# ADR-0009: Temporal and Lexeme-Family Split Isolation in Sequence Learning

- **Status**: Accepted
- **Context**: Random window splits leak future era trends and allow inflectional/orthographic siblings (`color`/`colour`, `study`/`studies`) to appear in both training and test sets, artificially inflating forecasting metrics.
- **Decision**: Enforce `split_samples_isolated` (`python/wordstrata_lab/models_sequence.py`) partitioning by BOTH `horizon_end_year` (`<=1975` train, `1976-1989` val, `>=1990` temporal holdout) AND connected-component `family_id % 10 >= 8` family holdout, fitting scalers only on train and Platt calibration only on val.
- **Consequences**: Reported AUROC, ECE, and Brier metrics reflect genuine out-of-time and out-of-family generalization rather than memorization.
