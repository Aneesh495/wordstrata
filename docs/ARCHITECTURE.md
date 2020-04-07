# Wordstrata Architecture

## 1. System Overview

Wordstrata separates acquisition, harmonization, compact binary indexing, statistical modeling, interactive visualization, and decoupled semantic verification into deterministic layers connected by explicit binary and JSON contracts. Visual architecture specs live under `diagrams/*.dot` (rendered to `diagrams/*.svg`).

```
[WordNet 3.1 + SCOWL] ---> [ws-lexicon] ---> lexicon.wslx (Trie + Reversible Maps + Homograph Audit)
                                                   |
[Google Books 20200217] -> [ws-ingest] ----------> [ws-index] (corpus.wsi + 64x *.wsp + Bloom)
[OpenAlex / US / Brown] -> [ws-ingest tokenizer] --+       |
                                                           v
                     [ws-cli / axum HTTP] <--------> [TypeScript Exploration Atlas]
                            |
                            v
                     [wordstrata_lab] (NB2/EM, SSM, VAR/IRF, Mixture-Cure, TWFE DiD, 3-Seed Learner)
                            |
                            v
                     [Independent Verifier] (Replays binary + raw hashes + 6 Negative Controls)
```

## 2. Responsibility Boundaries

- **`crates/ws-core`**: Domain primitives (`AnnualObservation`, 4-state `ObservationStatus`), Unicode/archaic/OCR normalization, reversible surface IDs, POS/overlap guards, expression DSL parser, non-parametric tests (Mann-Whitney U, Kolmogorov-Smirnov, Fisher Exact, Spearman, Kruskal-Wallis), register diversity (`Yule K`, `Simpson D`, `Hellinger`), ranked overlap (`RBO`), and bounded telemetry.
- **`crates/ws-lexicon`**: Parses WordNet 3.1 and SCOWL 2020.12.07 (`260,030` entries), computes derivational clusters, Soundex/Metaphone phonetic buckets, radix prefix lookup (`FlatPrefixDirectory`), and capitonym/initialism homograph collision audits.
- **`crates/ws-ingest`**: Bounded-memory HTTP/2 streaming decompression, external zstd-compacted k-way merge with incremental `compact_runs`, n-gram stream invariant validator (`NgramStreamValidator`), `totalcounts` denominator parsing, and deterministic reference-corpus tokenizer + recount verification.
- **`crates/ws-index`**: Reads and writes checksummed versioned binary shards (`.wsi`/`.wsp`) with delta-varint year encoding, partition sort & Bloom audits, gap-aware Holt smoothing, piecewise BIC break detection, POS distribution drift, diffusion wave classification, streaming multi-term CSV/TSV/JSONL exporters, and an LRU-cached query engine (`warm p95 = 0.194 ms`).
- **`crates/ws-cli`**: Provides CLI subcommands (`ingest-lexicon`, `stream-corpus`, `ingest-reference`, `query`, `export`, `batch-export`, `cohort-stats`, `verify-index`, `wildcard`, `audit-corpus`, `compare-corpora`, `phonetics`, `stylometry`, `export-latex`, `stratified-sample`, `recount`, `migrate`, `benchmark`, `stress`, `serve`) and the `axum` API (`/api/v1/{health,corpora,denominators,lexicon/*,query,compose,batch,categories,zipf,wildcard,inflections,era-summary,audit,compare,phonetics,pos-drift,lexical-wave,register-stats,series-analytics,studies}`).
- **`python/wordstrata_lab`**: Censored NB2/EM models, Hurdle Poisson, Kalman-RTS state-space smoothing, structural VAR/IRF/FEVD, Mixture-Cure survival, TWFE DiD Event Studies, Synthetic Control, Extreme Value GPD, MDE/BFDP power calibration, 3-seed isolated Conv1D/MLP sequence models (`25` ablation configurations), Benjamini-Hochberg FDR testing, automated report/data-card generation, and the decoupled semantic verifier (`verifier.py`).
- **`web/`**: React + TypeScript interactive atlas featuring LTTB decimation, gap-aware multi-corpus SVGs, censoring intervals, missingness heatmaps, POS segregation & entropy trajectories, spillover networks, Kaplan-Meier persistence curves, DiD event studies, Hampel anomaly attribution, and CSV/JSON/LaTeX/JSON-LD exports.
