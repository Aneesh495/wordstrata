# Wordstrata Functional and Technical Specification

## 1. Mission and Scope

Wordstrata is an original historical lexical data engine, statistical frequency analysis suite, and interactive exploration atlas for annual English word usage and corpus change. It addresses a central measurement requirement: every headword in a pinned, licensed English lexicon (minimum 50,000 eligible entries) must produce a well-typed query result for every declared year across the corpus span, distinguishing:
1. `Observed`: direct match_count and volume_count from an ingested partition.
2. `CensoredBelowThreshold`: year exists in `totalcounts` denominator and the partition covering the term was ingested, but the term did not survive the Google Books Ngram >40 corpus-wide inclusion floor (derived upper bound <= 40 corpus-wide occurrences across all observed years, distinct from true zero).
3. `Unavailable`: the year has zero denominator mass in the corpus, or the ngram order / partition covering the query was not ingested, or the term is out-of-lexicon without corpus coverage.
4. `MeasurableZero`: reserved strictly for fully enumerated raw-text reference corpora (such as Inaugural, State of the Union, Brown, or OpenAlex slices) where every token in the declared document set was counted by Wordstrata's own tokenizer without a >40 censoring floor.

## 2. Architecture Overview

1. **Rust Engine (`crates/`)**:
   - `ws-core`: Canonical types, error hierarchy, Unicode NFC/NFKC and orthographic normalizer with reversible raw-to-canonical IDs, POS tag model, lexical category classifier, and explicit query-status algebra.
   - `ws-lexicon`: WordNet 3.1 + SCOWL 2020.12.07 parser, harmonizer, variant/inflection linker, radix/front-coded Term Trie, and versioned binary lexicon store (`lexicon.wslx`).
   - `ws-ingest`: Streaming HTTP/2 + local file gzip reader with SHA-256 chunk hashing, checkpointed shard manifests, external k-way merge under a strict 5.0 GB total disk ceiling, `totalcounts` denominator parser, and an original English tokenizer for raw reference corpora.
   - `ws-index`: Versioned, CRC32/SHA-256 checksummed partitioned year-series store (`corpus.wsi` + `.wsp` shard files), delta-varint columnar encoding, aggregate/category indices, budget-aware LRU cache, and vectorized multi-series query engine targeting warm p95 < 200 ms.
   - `ws-cli` and `ws-server`: Unified CLI (`wordstrata`) and HTTP API server (`/api/v1/*`) serving exact query, variant comparison, denominator inspection, provenance export, and static atlas assets.

2. **Python Statistical, Learning, and Verification Lab (`python/wordstrata_lab/`)**:
   - Exposure-offset count modeling (Poisson, Negative Binomial, Quasi-Poisson, Hurdle/Censored-aware likelihoods).
   - Change-point detection (penalized segmented likelihood / binary segmentation with BIC) and block/parametric bootstrap uncertainty.
   - Original sequence classification and forecasting trained from random initialization across 3 independent seeds with strict temporal and lexeme-family holdout isolation.
   - Preregistered hypothesis evaluation with Benjamini-Hochberg FDR control, negative results preservation, and automated generation of the thesis and 12 focused studies.
   - Independent semantic verifier (`verifier.py`) decoupled from result summarization, performing bounded binary replay and semantic negative controls.

3. **TypeScript Exploration Atlas (`web/`)**:
   - Interactive annual time-series explorer with spike-preserving min-max decimation, explicit gap rendering (never bridging unknown/unavailable years), censored-floor bands, raw vs normalized toggles, regional comparisons (`eng` vs `eng-us` vs `eng-gb`), small multiples, change-point overlays, Zipf rank plots, missingness heatmaps, spelling transition networks, and full CSV/JSON provenance export.

## 3. Hard Operational Invariants

- **No denominator substitution**: Normalized rates per million tokens (`ppm`) must divide by `totalcounts` `match_count` for that exact corpus and year, never by the sum of surviving ingested rows.
- **No POS double-counting**: Untagged surface rows and `_NOUN`/`_VERB`/... tagged rows represent overlapping observations of the same underlying books and are never summed together.
- **No zero-filling**: Censored or unavailable years are never converted to `0` in statistical models, charts, or exports.
- **No future leakage**: Forecast models and feature scalers may only read years <= `train_cutoff_year` and lexeme families outside the held-out group split.
- **Storage ceiling**: Total project footprint (checkout, Git objects, dependencies, caches, datasets, indexes, evidence, releases) must remain strictly under 5,000,000,000 bytes.
