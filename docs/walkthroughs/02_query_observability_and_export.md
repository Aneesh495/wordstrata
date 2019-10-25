# Walkthrough 02: Integrated Spelling-Pair Query, Export, and Change-Point Reproduction

This walkthrough implements and documents the required integrated end-to-end verification path comparing a spelling pair across corpora, inspecting censored/unavailable years, and reproducing a change-point result from an exported series and denominator file.

1. **Multi-Corpus Query (`crates/ws-index/src/engine.rs`)**:
   `WordstrataEngine::query_multi_corpus` resolves `"colour"` across `eng-us-2020` and `eng-gb-2020` using `QueryView::CaseFoldedSurface` over `1800..=2021`.
   - `load_points` checks `BoundedSeriesCache`; on miss, `lookup_series_in_partition` binary-searches the sorted directory of `part_*.wsp` and verifies entry CRC32.
   - `resolve_annual_series` (`crates/ws-core/src/observability.rs`) classifies pre-span or post-2019 years (`2020`, `2021`) as `Unavailable(YearOutsideCorpusSpan)` and absent years inside active spans as `CensoredBelowThreshold(40)` when `partition_complete == true` (or `PartitionNotIngested` on partial slices).
2. **CLI Export with Denominator Provenance (`crates/ws-cli/src/commands/query_ops.rs`)**:
   ```bash
   ./target/release/wordstrata export \
     --index-dir data/index \
     --term colour \
     --corpora eng-us-2020,eng-gb-2020 \
     --view case_folded \
     --start-year 1800 \
     --end-year 2021 \
     --format csv \
     --out evidence/walkthrough_colour.csv
   ```
   Every observed row includes `match_count`, `volume_count`, `ppm`, `denom_match_count`, and `denom_volume_count`.
3. **Reproducing Rate & Change-Point Independently (`python/wordstrata_lab/models_counts.py`)**:
   Loading `evidence/walkthrough_colour.csv`, `reconstruct_denominators_from_observed` and `verifier.py` recompute `(match_count / denom_match_count) * 1e6`, and `detect_poisson_changepoints` runs penalized BIC segmentation over the exported series and `log(denom_match_count / 1e6)` offsets.
