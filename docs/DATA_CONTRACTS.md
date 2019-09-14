# Data, Binary Format, and Numerical Contracts

This document specifies the deterministic types, unit invariants, binary file headers, query status algebra, and error rules shared across the Rust engine, Python analysis lab, and TypeScript atlas.

## 1. Units and Identifiers

- **Years**: `i16` (`Year`, valid calendar years `1400..=2100`, with primary Google Books Ngram v3 span `1500..=2019`).
- **Match Count**: `u64` non-negative integer token occurrences in a corpus-year.
- **Volume Count**: `u64` distinct book/document occurrences in a corpus-year. Invariant: when both are observed in book/document corpora, `volume_count <= match_count` (or explicitly flagged as an upstream anomaly if violated).
- **Denominator (`total_counts`)**:
  - `total_match_count: u64`: total token mass in the corpus for year `t`, including n-grams omitted below the >40 export floor.
  - `total_page_count: u64`: total page count in year `t` (present in `totalcounts-1`).
  - `total_volume_count: u64`: total scanned books/volumes in year `t`.
- **Normalized Rate (`ppm`)**: `f64` defined strictly as `(match_count as f64 / total_match_count as f64) * 1_000_000.0` when `total_match_count > 0`.
- **Pre-normalization vs Post-normalization Identifiers**:
  - `RawSurfaceId(u64)`: FNV-1a 64-bit / SHA-256 truncated stable ID of exact raw string bytes prior to Unicode/case/hyphen/apostrophe normalization.
  - `CanonicalLexemeId(u32)`: dense 0-based index assigned deterministically in lexicographical order of `(canonical_form, pos_class)` during lexicon freeze.

## 2. Query Observation Status Algebra

Every `(LexiconEntry, CorpusId, QueryView, Year)` lookup resolves to exactly one variant:

1. `Observed { match_count: u64, volume_count: u64, ppm: f64, doc_rate_ppm: Option<f64> }`
2. `CensoredBelowThreshold { upper_bound_corpus_total: u64 }` (for Google Books Ngram `20200217`, `upper_bound_corpus_total = 40`; applies strictly when `year` has `total_match_count > 0` AND the shard/n-gram order covering the term was fully ingested).
3. `Unavailable { reason: UnavailabilityReason }` where `UnavailabilityReason` is one of:
   - `YearZeroDenominator`
   - `YearOutsideCorpusSpan`
   - `PartitionNotIngested`
   - `NgramOrderExceedsIngested`
   - `OutOfLexiconUnindexed`
   - `UnsupportedViewForCorpus`
4. `MeasurableZero { total_tokens: u64, total_docs: u64 }` (valid ONLY for fully enumerated raw-text reference corpora where `0` was verified by exhaustive tokenization).

## 3. Query Views (Strict Segregation)

- `StrictSurface`: exact case-sensitive raw surface token(s) without POS suffix.
- `CaseFoldedSurface`: exact surface folded to lowercase (never sums tagged and untagged rows).
- `PosTagged(PosTag)`: exact token with explicit Google universal POS suffix (`_NOUN`, `_VERB`, `_ADJ`, `_ADV`, `_PROPN`, etc.).
- `InflectionFamily`: union across enumerated inflectional surface forms of a canonical lemma, restricted to untagged surface rows (or restricted to a single matching POS tag) so double-counting never occurs.
- `HistoricalOrthography`: explicit equivalence group linking archaic/variant spellings (e.g., medial-s OCR `beft` vs `best`, or US/GB pairs `color`/`colour`) reported with per-member series alongside the composite.
- `ExactPhrase`: multiword expression matched in n-gram order `k >= 2` with explicit order availability.

## 4. Binary Artifact Checksums and Versioning

Every persisted binary artifact (`.wslx` lexicon, `.wsi` corpus header, `.wsp` year-series shard) begins with:
- 8-byte magic (`b"WSLX0001"`, `b"WSIX0001"`, `b"WSSP0001"`)
- `u32` format version + `u32` schema flags
- 32-byte SHA-256 payload digest
- 4-byte CRC32 header checksum
- Immutable `build_id` and `lexicon_hash` linking series shards back to the exact lexicon snapshot.
