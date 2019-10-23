# ADR-0007: Totalcounts Exposure Denominators over Surviving-Row Sums

- **Status**: Accepted
- **Context**: Because Google Books Ngram exports drop tokens appearing <=40 times across the corpus, summing surviving rows understates true denominator mass, especially in sparse early centuries or long-tail eras.
- **Decision**: Parse `totalcounts-1` per corpus via `parse_total_counts_text` (`crates/ws-core/src/units.rs`) and enforce `compute_ppm` against `totalcounts` match counts, rejecting any denominator substitution in `python/wordstrata_lab/verifier.py`.
- **Consequences**: Normalized `ppm` values match official corpus token mass, and missingness is separated from denominator shifts.
