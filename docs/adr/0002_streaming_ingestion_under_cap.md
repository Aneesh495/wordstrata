# ADR-0002: Streaming HTTP Decompression with Zero Raw Shard Retention

- **Status**: Accepted
- **Context**: Full compressed 1-gram shards for `eng` (13.4 GB), `eng-us` (8.2 GB), and `eng-gb` (3.96 GB) exceed the hard 5.0 GB local project storage cap before even counting decompressed text or build artifacts.
- **Decision**: Stream gzip shards over HTTP/2 directly through `HashingReader` -> `MultiGzDecoder` -> `parse_v3_line` in `crates/ws-ingest/src/stream.rs`, hashing 4 MiB compressed chunks inline and spilling only matched 32-byte `SpillRecord` tuples into bounded external runs.
- **Consequences**: Full-corpus ingestion fits comfortably within ~2.6-3.0 GB total project disk usage while maintaining cryptographic SHA-256 provenance of every streamed byte. Re-running from raw upstream requires network access or cached manifests.
