# Failure and Recovery Runbook

## 1. Interrupted Streaming Ingestion

- **Symptom**: Network reset, HTTP 5xx, or manual SIGINT during `wordstrata stream-corpus`.
- **Mechanism**: Every completed shard updates `data/cache/spill/<corpus>/checkpoint.json` atomically after flushing sorted `.bin` run files via `RunMerger::flush_and_preserve_runs()`.
- **Recovery Command**:
  ```bash
  ./target/release/wordstrata stream-corpus --profile full --resume
  ```
- **Verification**: Compare shard counts and observation totals against uninterrupted runs (verified deterministically in `crates/ws-cli/tests/cli_recovery.rs`).

## 2. Corrupted Binary Index or Lexicon Artifact

- **Symptom**: `ChecksumMismatch` or `FormatVersionMismatch` when opening `lexicon.wslx`, `corpus.wsi`, or `part_*.wsp`.
- **Diagnosis**: Inspect which file failed header CRC32, per-entry CRC32, or payload SHA-256 verification.
- **Recovery**:
  - For `.wsp` v1 -> v2 upgrades, run `wordstrata migrate --src <v1.wsp> --dst <v2.wsp>`.
  - For corrupted shards, re-run `wordstrata stream-corpus --corpora <corpus> --profile <profile>` (since source shards are verified by chunk SHA-256 on stream).

## 3. Storage Budget Exceeded (`StorageBudgetExceeded`)

- **Symptom**: Spill runs exceed `max_spill_bytes` or `make doctor` reports total project footprint approaching 5,000,000,000 bytes.
- **Recovery**:
  1. Remove stale debug incremental artifacts (`rm -rf target/debug`) while retaining `target/release/wordstrata`.
  2. Clean orphaned `.raw_spill_tmp` or old unpinned `evidence/runs/` directories after verifying archived runs.
  3. Stream corpora one target at a time (`--corpora eng-gb-2020`, then `eng-us-2020`, then `eng-2020`) so spill directories are purged after each corpus commits to `.wsp`.

## 4. Failed Independent Semantic Verification (`make verify`)

- **Symptom**: `python -m wordstrata_lab.verifier` exits with code 1.
- **Action**: Inspect the printed `VERIFICATION FAILED: ...` reason (hash mismatch, denominator/ppm mismatch, zero-filled censored cell, double-counted POS, future leakage, or failed replay). Do not edit `MANIFEST.json` to silence a semantic error; regenerate the offending artifact cleanly from verified source code.
