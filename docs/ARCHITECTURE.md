# Wordstrata Architecture

## 1. System Overview

Wordstrata separates acquisition, harmonization, compact indexing, statistical modeling, interactive exploration, and independent semantic verification into distinct components with typed contracts.

```
[WordNet 3.1 + SCOWL] ---> [ws-lexicon] ---> lexicon.wslx (Trie + Reversible Maps)
                                                   |
[Google Books 20200217] -> [ws-ingest] ----------> [ws-index] (corpus.wsi + *.wsp)
[OpenAlex / US / Brown] -> [ws-ingest tokenizer] --+       |
                                                           v
                     [ws-cli / ws-server] <--------> [TypeScript Atlas]
                            |
                            v
                     [wordstrata_lab] (Models, 3-Seed Learner, 12 Studies, Thesis)
                            |
                            v
                     [Independent Verifier] (Replays binary + raw hashes + Negative Controls)
```

## 2. Responsibility Boundaries

- **`crates/ws-core`**: Pure domain model, Unicode/orthographic normalization, reversible mapping IDs, POS/lexical categories, query views, error types, and unit conversions. Zero network or filesystem side effects.
- **`crates/ws-lexicon`**: Parses WordNet 3.1 and SCOWL 2020.12.07, constructs deterministic canonical IDs, US/GB spelling pairs, inflection families, and a compressed front-coded radix Term Trie.
- **`crates/ws-ingest`**: Executes bounded-memory HTTP/2 streaming decompression with SHA-256 chunk hashing, checkpointed restart state, deterministic external k-way merge with bounded disk spill, `totalcounts` denominator parsing, and raw-text tokenization for reference corpora.
- **`crates/ws-index`**: Reads and writes checksummed versioned binary shards (`.wsi`/`.wsp`) with delta-varint year-series encoding, category aggregates, schema migration, and an LRU-cached vectorized query engine.
- **`crates/ws-cli`**: Provides CLI commands (`ingest-lexicon`, `stream-corpus`, `ingest-reference`, `query`, `recount`, `benchmark`, `stress`, `migrate`, `serve`, `export`) and an `axum` HTTP JSON/static server.
- **`python/wordstrata_lab`**: Implements denominator/OCR bias audits, penalized exposure-offset count models, change-point detectors, a pure-NumPy/SciPy 3-seed temporal sequence learner with strict temporal/group isolation, hypothesis tests with FDR controls, automated study/thesis generation, and the decoupled semantic verifier.
- **`web/`**: TypeScript + React + custom SVG/Canvas visualization atlas supporting gap-aware time series, min-max spike-preserving decimation, censored bands, regional comparisons, Zipf plots, missingness heatmaps, spelling transition networks, and full provenance exports.
