# Benchmark and Stress Methodology

## 1. Query Latency Benchmark (`wordstrata benchmark`)

- **Warm vs Cold Separation**:
  - Cold pass clears/bypasses cache by constructing a fresh `WordstrataEngine` instance (`64 MiB` cache budget) and executing a 36-request multiseries batch spanning common words (`freedom`, `science`), US/GB pairs (`color`, `colour`), multiword phrases (`nursery school`), OCR probes (`beft`), and out-of-lexicon negative controls (`qzjxkw`) across 3 corpora (`1800-2019`).
  - Warm pass executes 50 repeated multiseries batch queries (`6` concurrent series per request) after cache warm-up, recording `p50`, `p95`, and `p99` latency in milliseconds.
- **Acceptance Target**: Warm `p95 < 200 ms` on the declared multiseries workload (`Gate G12`).

## 2. Memory-Bounded Stress Workload (`wordstrata stress`)

- **Configuration**: Constrained `2 MiB` LRU cache budget (`BoundedSeriesCache`) with 500 concurrent queries (`250` distinct lexemes x `2` corpora) executed via `rayon` thread pool.
- **Invariants Verified**:
  - Zero errors or panics under active LRU eviction.
  - Cumulative `disk_bytes_read` and elapsed wall-clock latency logged in `stress.json`.
  - Binary search + CRC32 entry validation succeeds on every partition hit.

## 3. Scalar vs Optimized Differential Check

- `crates/ws-index/src/scalar_ref.rs` implements an uncached, full-partition-reading scalar reference path (`scalar_reference_query_series`).
- `assert_scalar_engine_equivalence` verifies exact status equality, exact `match_count` / `volume_count` integer equality, and `< 1e-12` `ppm` floating-point agreement between scalar and optimized paths.
