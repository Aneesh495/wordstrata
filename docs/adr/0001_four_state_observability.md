# ADR-0001: Four-State Observability Algebra Instead of Zero-Filling

- **Status**: Accepted
- **Context**: Google Books Ngram Version 3 exports omit all ngrams whose corpus-wide occurrence count is 40 or fewer. Treating absent rows as zero confuses unobserved rare words, uningested shards, out-of-range years, and genuinely measured zero occurrences.
- **Decision**: Define `ObservationStatus` in `crates/ws-core/src/types.rs` with four disjoint variants: `Observed`, `CensoredBelowThreshold`, `Unavailable`, and `MeasurableZero`. Restrict `MeasurableZero` strictly to raw-enumerated reference corpora tokenized by Wordstrata.
- **Consequences**: Every query cell returns an explicit status without silent zero-filling. Statistical models must handle censored observations explicitly (`fit_negbin_censored_offset`) and charts must break lines across gaps (`decimateGapAware`).
