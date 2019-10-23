# ADR-0004: Strict Segregation of Untagged and POS-Tagged Ngram Rows

- **Status**: Accepted
- **Context**: Google Books Ngram v3 exports emit both untagged forms (`tackle`) and universal POS-tagged forms (`tackle_NOUN`, `tackle_VERB`) for the same underlying book occurrences. Summing them double-counts tokens.
- **Decision**: Segregate `QueryView::CaseFoldedSurface`, `QueryView::StrictSurface`, `QueryView::PosTagged(PosTag)`, and `QueryView::InflectionFamily` at storage key level `(lexeme_id, pos_code, case_exact)` and enforce compile/runtime guards (`ensure_no_pos_double_count` and `DslExpr::validate_semantics`) rejecting mixed sums.
- **Consequences**: Users can inspect either surface totals or specific POS senses without inflation. Combined morphological queries (`InflectionFamily`) sum strictly over `pos_code = 0` surface rows.
