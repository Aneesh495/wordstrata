# Walkthrough 01: Bounded Streaming Ingestion and External K-Way Merge

This walkthrough traces a Google Books Ngram Version 3 shard from HTTP/2 stream bytes into checksummed `.wsp` partition shards.

1. **CLI Entry (`crates/ws-cli/src/commands/corpus.rs`)**:
   `stream_one_corpus` fetches `totalcounts-1` via `fetch_url_bytes_verified`, parses annual token/volume denominators with `parse_total_counts_text` (`crates/ws-core/src/units.rs`), and schedules pending `.gz` shard URLs in batches of up to 3 parallel workers.
2. **Inline Hashing & Decompression (`crates/ws-ingest/src/stream.rs`)**:
   `stream_gzip_shard` wraps the HTTP response body in `HashingReader` (computing both full-stream SHA-256 and 4 MiB `ChunkHashRecord` digests) and feeds it directly to `MultiGzDecoder` without buffering raw compressed or decompressed files on disk.
3. **V3 Row Parsing & Lexicon Alignment (`crates/ws-ingest/src/ngram_v3.rs`)**:
   `parse_v3_line` splits `ngram TAB year,match,volume ...`, invokes `normalize_ngram` (`crates/ws-core/src/normalize.rs`), segregates POS tags via `encode_pos_code`, and looks up canonical IDs in `LexiconSnapshot::trie` (`crates/ws-lexicon/src/trie.rs`).
4. **Bounded Spill & K-Way Merge (`crates/ws-ingest/src/merge.rs`)**:
   Matched `(lexeme_id, pos_code, case_exact, year, match_count, volume_count)` 32-byte `SpillRecord`s buffer in `RunMerger` up to `max_in_memory_records` (400,000), flushing sorted `.bin` runs subject to `max_spill_bytes`.
5. **Delta-Varint Partition Writing (`crates/ws-index/src/builder.rs`, `codec.rs`)**:
   `build_corpus_index_from_merger` drains `RunMerger::merge_into` via a min-heap k-way merge, splits records into 64 hash buckets (`lexeme_id % 64`), delta-varint encodes each series (`encode_year_series`), computes per-entry CRC32 and per-partition SHA-256, and persists `part_*.wsp` + `corpus.wsi`.
