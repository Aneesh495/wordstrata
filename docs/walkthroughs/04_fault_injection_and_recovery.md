# Walkthrough 04: Fault Injection, Crash Recovery, and Checksum Rejection

This walkthrough traces failure and recovery paths tested in `crates/ws-cli/tests/cli_recovery.rs` and `crates/ws-index/tests/index_oracle.rs`.

1. **Mid-Stream Fault Injection (`crates/ws-cli/src/commands/corpus.rs`)**:
   Running `wordstrata stream-corpus --profile demo --corpora eng-gb-2020 --fault-inject-stop-after-shard 1` streams shard 0, flushes sorted spill runs via `RunMerger::flush_and_preserve_runs`, persists `data/cache/spill/eng-gb-2020/checkpoint.json` with `completed_shards` and `run_paths`, and intentionally exits with an injected error before shard 1.
2. **Deterministic Checkpoint Resume (`--resume`)**:
   Re-running with `--resume` loads `checkpoint.json`, skips shard 0, streams only shard 1, calls `RunMerger::attach_existing_runs`, and completes the k-way merge into `corpus.wsi` and `part_*.wsp`. Integration tests prove bit-exact equality against an uninterrupted single-pass build.
3. **Corrupt Binary Detection (`crates/ws-core/src/checksum.rs`, `crates/ws-index/src/codec.rs`)**:
   Flipping any byte in a `.wslx` header, `.wsp` entry payload, or `.wsi` compressed body causes `BinaryEnvelopeHeader::decode_and_verify`, `crc32_bytes`, or `sha256_bytes` to fail immediately with `WordstrataError::ChecksumMismatch`, preventing silent corrupt reads.
