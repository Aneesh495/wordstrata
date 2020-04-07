# Wordstrata

An original historical lexical data engine, statistical frequency analysis suite, and interactive visualization atlas for annual English word usage and corpus change across 1500-2021.

## Empirical Scale and Architecture Overview

Wordstrata ingests pinned, licensed English lexicons (Princeton WordNet 3.1 + SCOWL 2020.12.07: `260,030` canonical entries, `211,723` lexeme families, `1,328` US/GB spelling pairs; SHA-256 `38172384bc7e`), streams Google Books Ngram Version 3 (`20200217`) partitions alongside independent public-domain and open-access historical reference corpora, and enforces strict four-state observability across every declared entry-year cell:

- `Observed`: direct match and volume counts from an ingested partition (`> 40` matches in Google Books, or exact tokenized count in reference corpora).
- `CensoredBelowThreshold`: declared corpus year exists in `totalcounts`, partition ingested, but corpus-wide count fell at or below the Google Books `40`-match threshold (modeled via bounded interval likelihood, never zero-filled).
- `Unavailable`: year absent from corpus denominator, uningested n-gram order/partition, or out-of-lexicon query.
- `MeasurableZero`: fully enumerated raw-text reference corpus count of zero tokens.

### Indexed Corpora (`PROFILE=full`)

| Corpus ID | Version | Scope | Span | Distinct Series | Indexed Observations | Partitions |
| --- | --- | --- | --- | ---: | ---: | --- |
| `eng-2020` | `20200217` | General English Books | 1500-2019 | 877,604 | 160,961,776 | 1-gram full + partial 2-gram |
| `eng-us-2020` | `20200217` | American English Books | 1500-2019 | 811,796 | 125,790,166 | 1-gram full |
| `eng-gb-2020` | `20200217` | British English Books | 1500-2019 | 715,606 | 132,233,677 | 1-gram full + partial 2-gram |
| `eng-fiction-2020` | `20200217` | English Fiction | 1562-2019 | 569,665 | 78,160,573 | 1-gram full |
| `openalex-en` | `reference-v1` | Dated Scholarly Abstracts | 1900-2019 | 166,728 | 839,364 | 23,999 docs / 4,324,648 tokens |
| `brown-1961` | `reference-v1` | Brown Standard Corpus | 1961-1961 | 52,606 | 52,606 | 500 docs / 1,022,925 tokens |
| `us-state-union` | `reference-v1` | State of the Union | 1945-2006 | 16,212 | 95,546 | 65 docs / 351,414 tokens |
| `us-inaugural` | `reference-v1` | US Inaugural Addresses | 1789-2021 | 10,299 | 47,924 | 60 docs / 140,951 tokens |

### Verified Performance & Resource Budget

- **Warm multiseries query latency** (across all 8 corpora, `36` series): `p50 = 0.115 ms`, `p95 = 0.194 ms`, `p99 = 0.264 ms` (`< 200 ms` target satisfied).
- **Cold query latency** (`36` multiseries): `3.40 ms`.
- **Bounded LRU Stress Benchmark**: `500` concurrent eviction queries under `2.0 MB` resident cache ceiling completed in `14.98 ms` (`100%` success).
- **Total Project Storage**: `2.87 GB` (`< 5.0 GB` hard ceiling including `target/release`, full binary shards, models, and frontend assets).

## Repository Layout

- `crates/`: Native Rust workspace (`ws-core`, `ws-lexicon`, `ws-ingest`, `ws-index`, `ws-cli`) providing Unicode/archaic/OCR normalization, delta-varint columnar `.wsp` storage, external k-way zstd-compacted spill merge, streaming exports, partition integrity audit (`verify-index`), non-parametric statistics (`cohort-stats`), and an `axum` REST + static atlas server.
- `python/wordstrata_lab/`: Censored Negative Binomial (NB2/EM), Hurdle Poisson on raw corpora, BIC + Bai-Perron + Bayesian DP change-points, State-Space Kalman-RTS filters, Structural VAR/IRF/FEVD, Kaplan-Meier Mixture-Cure durability, TWFE Difference-in-Differences Event Studies, MDE/BFDP calibration, 3-seed isolated sequence learners (`auroc = 0.918`), 25+ configuration ablations, Benjamini-Hochberg FDR testing, and the decoupled semantic verifier (`verifier.py`).
- `web/`: React + TypeScript exploration atlas with gap-aware SVG time series, spike-preserving LTTB decimation, censored uncertainty intervals, POS segregation & entropy panels, DiD event studies, spillover networks, Kaplan-Meier persistence curves, Hampel anomaly attribution, and CSV/JSON/LaTeX/JSON-LD provenance exports.
- `docs/`: Detailed architecture (`ARCHITECTURE.md`), thesis (`THESIS.md`), study reports (`studies/STUDY_01.md`..`STUDY_15.md`), data cards (`DATA_CARDS.md`), verified findings (`FINDINGS.md`), claim registry (`CLAIM_EVIDENCE.md`), and limitations (`LIMITATIONS.md`).
- `diagrams/`: Graphviz `.dot` architecture specifications and checked `.svg` diagrams.

## Quick Start & Reproducible Commands

```bash
# 1. Verify toolchain & build release binary + TypeScript frontend
make doctor && make build

# 2. Run all unit & oracle tests (Rust + Python pytest + Vitest + prose lint)
make test

# 3. Verify shard integrity & run statistical probes on data/index
./target/release/wordstrata verify-index --index-dir data/index
./target/release/wordstrata cohort-stats --index-dir data/index --terms "computer,algorithm" --start-year 1920 --end-year 2019

# 4. Run full empirical study pipeline and semantic verification
make study PROFILE=full
make acceptance RUN_ID=full-check-01 PROFILE=full
make verify EVIDENCE=evidence/runs/full-check-01

# 5. Launch interactive Wordstrata Lexical Atlas at http://127.0.0.1:8787/
make atlas
```
