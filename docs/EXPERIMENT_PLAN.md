# Wordstrata Experiment Plan (Frozen Protocol v1.0)

## 1. Purpose and Profile Definitions

This protocol freezes the experimental hypotheses, workloads, evaluation splits, seeds, hardware constraints, resource budgets, and decision criteria prior to executing the full-profile campaign.

- **Diagnostic Profile (`PROFILE=demo`)**: Bounded local verification profile streaming 1 shard per Google Books corpus (`eng-gb-2020`, `eng-us-2020`, `eng-2020`, plus 1 `eng-gb` 2-gram shard), 959 OpenAlex scholarly abstracts, 60 US Inaugural addresses, 65 State of the Union addresses, and 500 Brown Corpus documents. Exercises every subsystem end to end; never substitutes for `PROFILE=full` acceptance.
- **Full Acceptance Profile (`PROFILE=full`)**: Streams all 4 shards of `eng-gb-2020`, all 14 shards of `eng-us-2020`, all 24 shards of `eng-2020`, all 4 shards of `eng-fiction-2020`, 12 shards of 2-grams (`eng-gb` + `eng`), and full 1900-2019 OpenAlex scholarly abstracts (~20,000+ works), targeting >50,000 pinned lexicon entries and >10,000,000 distinct source rows under the 5,000,000,000 byte local storage ceiling.

## 2. Hardware and Storage Ceiling

- **Target Host**: Apple Silicon ARM64 (8 cores, 16 GB RAM, macOS).
- **Hard Local Budget**: 5,000,000,000 bytes project total (including checkout, `.git`, `target/`, `.venv/`, `web/node_modules/`, `data/`, and `evidence/`).
- **Spill / Cache Caps**: `ExternalSorterConfig::max_in_memory_records = 400_000`, `max_spill_bytes = 2_500_000_000`, `WordstrataEngine` query cache `<= 128 MiB` (`2 MiB` under stress).

## 3. Preregistered Hypotheses and Multiple-Comparison Rules

- Primary hypotheses `H01`-`H10` are registered in `python/wordstrata_lab/hypotheses.py`.
- Multiplicity control: Benjamini-Hochberg False Discovery Rate (BH-FDR) at `alpha = 0.05` across tested hypothesis batches.
- Practical significance thresholds are fixed prior to evaluation (`|effect| >= practical_threshold`).
- Negative controls (`H10`: out-of-lexicon random strings `qzjxkw`, `xqzwkp`; plus shuffled-label sequence baselines) are retained and verified alongside positive findings.
- Event associations (1918 pandemic, 1914-1918 / 1939-1945 wars, 1929 crash) are treated strictly as descriptive associations unless paired with an explicit quasi-experimental design.

## 4. Count and Change-Point Models

- Primary count model: Negative Binomial (`NB2`) with `log(totalcounts / 1e6)` exposure offset and exact `log P(Y_t <= 40)` interval-censored likelihood for `CensoredBelowThreshold` years (`python/wordstrata_lab/models_counts.py`).
- Comparison baselines: penalized Poisson IRLS, naive zero-filled Poisson IRLS (to quantify censoring bias), Hurdle Poisson on raw-enumerated reference corpora, and multi-window log-slopes (`5, 10, 20, 40` years).
- Change-point detection: binary segmentation under BIC penalty (`delta_bic >= 10.0`) with parametric Poisson bootstrap IQR for break-year uncertainty.

## 5. Sequence Learning Protocol

- **Seeds**: Three independent random seeds (`101, 202, 303`) for primary models (`TemporalSequenceNet` and `CausalGatedSequenceEncoder`).
- **Temporal Isolation**: Training windows require `horizon_end_year <= 1975`; validation `1976..=1989`; frozen temporal holdout `>= 1990`.
- **Lexeme-Family Isolation**: Connected components of inflections and US/GB variants (`family_id % 10 >= 8`) are completely excluded from training and validation and reserved for `family_holdout`.
- **Cross-Corpus Transfer**: Models trained strictly on `eng-us-2020` are evaluated zero-shot on `eng-gb-2020`.
- **Ablation Matrix**: 22 comparative configurations spanning architectures (`conv1d_mlp`, `mlp`, `logistic`), hidden dimensions (`16, 32, 64`), feature ablations (`no_volume`, `no_censoring`, `no_exposure`, `raw_ppm_only`), regularization/LR sweeps, and 2-seed label-shuffle null controls.
- **Calibration**: Two-parameter Platt scaling fitted strictly on validation logits (`val`), evaluated via Brier score and 10-bin Expected Calibration Error (ECE) on frozen holdouts.

## 6. Protocol Versioning Rule

Any change to hypotheses, split cutoffs, censoring bounds, or exclusion rules requires incrementing the protocol version and preserving earlier campaign evidence without overwriting prior run directories.
