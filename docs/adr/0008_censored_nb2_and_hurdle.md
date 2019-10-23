# ADR-0008: Interval-Censored Negative Binomial Offsets and Hurdle Models

- **Status**: Accepted
- **Context**: Standard OLS or naive zero-filled Poisson regression biases early-era adoption slopes upward when exposure grows exponentially and low-count years are censored below 40 occurrences.
- **Decision**: Implement `fit_negbin_censored_offset` (`python/wordstrata_lab/models_counts.py`) combining exact NB2 count likelihood for observed years with `log P(Y_t <= 40)` tail likelihood for `CensoredBelowThreshold` years, while applying `fit_hurdle_poisson_offset` strictly to raw-enumerated reference corpora.
- **Consequences**: Rare-word trend estimates avoid zero-fill distortion and accurately reflect overdispersed book bursts via moving-block bootstrap confidence intervals.
