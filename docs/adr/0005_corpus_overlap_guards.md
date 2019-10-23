# ADR-0005: Corpus Overlap Guardrails Across Google Books Subsets

- **Status**: Accepted
- **Context**: `eng-us-2020`, `eng-gb-2020`, and `eng-fiction-2020` are non-disjoint subsets of `eng-2020`. Treating them as independent replicates or summing their counts produces invalid statistical tests and duplicate totals.
- **Decision**: Encode corpus overlap topology in `CorpusId::overlaps_with` (`crates/ws-core/src/types.rs`), enforce `ensure_disjoint_corpora` for additive/independence claims, and emit explicit non-independence warnings in multi-corpus responses and UI panels.
- **Consequences**: Cross-corpus validation pairs Google Books against genuinely independent sources (`openalex-en`, `us-inaugural`, `us-state-union`, `brown-1961`) rather than treating `eng` and `eng-us` as independent.
