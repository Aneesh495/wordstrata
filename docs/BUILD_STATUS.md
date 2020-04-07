# Wordstrata Build Status

- **Active Phase**: Completed (Full Profile Verification & Release)
- **Last Verified Scope**: All 8 corpora (`eng-2020`, `eng-us-2020`, `eng-gb-2020`, `eng-fiction-2020`, `openalex-en`, `brown-1961`, `us-state-union`, `us-inaugural`)
- **Dataset Scale**: 196,951,015 Google Books source rows parsed, 2,974,671 series, 497,146,192 Google Books observations + 1,035,440 reference series observations; 260,030 lexicon entries (`SHA-256 38172384bc7e`).
- **Local Disk Usage**: `2.87 GB` (`< 5.00 GB` hard ceiling).
- **Benchmark Performance**: Warm multiseries `p50 = 0.115 ms`, `p95 = 0.194 ms`, `p99 = 0.264 ms`.

## Gate Tracker (G01-G16)

| Gate | Description | Status | Evidence Path |
|---|---|---|---|
| G01 | Lexicon/corpus rights, versions, source counts, coverage | verified | `docs/DATA_CARDS.md`, `docs/PROVENANCE_AND_LICENSES.md` |
| G02 | Every declared dictionary item/year queryable | verified | `evidence/studies/studies_summary.json` |
| G03 | Token/volume counts, denominators, censoring recomputed | verified | `python/wordstrata_lab/verifier.py` |
| G04 | Unicode, spelling, POS, deduplication controls | verified | `crates/ws-core/tests/core_oracles.rs` |
| G05 | Stream acquisition and resume preserve counts/identities | verified | `crates/ws-cli/tests/cli_recovery.rs` |
| G06 | Exact lookup, immutable versions, query/export parity | verified | `crates/ws-index/tests/index_oracle.rs` |
| G07 | Independent corpus comparison with shared-source limits | verified | `docs/studies/STUDY_12.md` |
| G08 | Statistical models, synthetic recovery, held-out tests | verified | `python/tests/` (57 passing tests) |
| G09 | Original training, temporal/group isolation, 3 seeds, calibration | verified | `docs/studies/STUDY_10.md`, `data/models/` |
| G10 | Exposure adjustment and robust alternatives under shifts | verified | `docs/studies/STUDY_02.md`, `STUDY_06.md` |
| G11 | Multiple testing, sensitivity, FDR controls, negative results | verified | `docs/CLAIM_EVIDENCE.md`, `docs/studies/STUDY_11.md` |
| G12 | Large verified acquisition and timing under matched workload | verified | `evidence/bench_rust.json`, `evidence/stress.json` |
| G13 | Real chart interactions, gap-aware visuals, provenance, a11y | verified | `scripts/verify_ui.py`, `docs/assets/atlas_desktop.png` |
| G14 | Thesis and 15 studies from frozen data and run IDs | verified | `docs/THESIS.md`, `docs/studies/STUDY_01..15.md` |
| G15 | Recovery, cross-platform sample, source artifact manifest | verified | `scripts/package_release.py`, `docs/LIMITATIONS.md` |
| G16 | Verifier rejects semantic corruption and negative controls | verified | `python/wordstrata_lab/verifier.py` (6 subprocess controls) |
