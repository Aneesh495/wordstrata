# ADR-0012: Decoupled Semantic Verifier with Automated Negative Controls

- **Status**: Accepted
- **Context**: Result summarizers that verify only SHA-256 hashes or trust saved pass booleans fail to detect scientific errors such as denominator replacement, zero-filling, double-counted POS tags, future leakage, or forged figures.
- **Decision**: Implement `python/wordstrata_lab/verifier.py` independently from `studies.py`, recomputing rates from raw CSV exports, replaying probe queries against the compiled Rust binary, and executing 6 semantic negative controls as subprocesses with recomputed manifests.
- **Consequences**: Any structural or semantic tampering triggers nonzero exit and explicit diagnostics during `make verify` and CI.
