# ADR-0003: Delta-Varint Columnar Partition Shards (.wsp) over SQLite

- **Status**: Accepted
- **Context**: Storing tens of millions of annual `(lexeme_id, pos, case, year, match, volume)` tuples in row-oriented SQLite tables introduces heavy B-tree overhead, slower cold range scans, and larger disk footprints.
- **Decision**: Partition sorted series deterministically into 64 `.wsp` binary files (`lexeme_id % 64`) in `crates/ws-index/src/codec.rs`, encoding each series with centered-year zigzag varints, year deltas, and LEB128 counts protected by per-entry CRC32 and per-partition SHA-256 envelopes.
- **Consequences**: Disk usage shrinks ~8-10x compared to uncompressed records, binary-search lookup reads only the partition directory plus one compressed slice, and warm LRU p95 latency stays well below 200 ms. Schema changes require explicit migration (`migrate_partition_v1_to_v2`).
