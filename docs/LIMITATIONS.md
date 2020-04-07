# Epistemic Limitations and Non-Claims

1. **Printed-Book Selection Bias**: Google Books v3 reflects digitized library collections, not uniform spoken English or social-media usage. Academic monographs, technical manuals, and reprinted classics shift denominator composition across eras.
2. **Volume-Deduplication Opacity**: Multi-edition reprints propagate word forms forward in time independently of newly authored prose, motivating explicit volume-count and Kitagawa audits.
3. **Hard 40-Match Censoring Floor**: Ngram v3 truncates series years whose corpus-wide match count is at or below 40. Every censored year is typed `CensoredBelowThreshold` and modeled via bounded interval likelihood `P(Y_t <= 40)`, never zero-filled.
4. **Non-Independence Across Subcorpora**: `eng-2020` overlaps heavily with `eng-us-2020`, `eng-gb-2020`, and `eng-fiction-2020`; queries combining overlapping scopes emit mandatory warnings.
5. **No Spoken-Frequency Extrapolation**: All findings pertain strictly to observed scanned book editions, official political speeches, Brown corpus prose, and OpenAlex scholarly abstracts.
