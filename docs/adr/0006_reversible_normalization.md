# ADR-0006: Reversible Pre- and Post-Normalization Surface Identities

- **Status**: Accepted
- **Context**: Destructive normalization (lowercasing, NFD->NFC, curly apostrophe mapping, medial long-s `ſ` folding, hyphen-space alignment) erases orthographic distinctions needed for OCR audits and strict surface queries.
- **Decision**: Compute `RawSurfaceId` (FNV-1a 64-bit over unnormalized UTF-8 bytes) alongside `CanonicalLexemeId` and maintain `ReversibleSurfaceMap` plus dual storage keys (`case_exact = 0` vs `1`) in `crates/ws-core/src/normalize.rs`.
- **Consequences**: Strict surface queries (`Case` preserved) remain distinct from case-folded aggregates, and every canonical entry traces back to all raw surface strings observed.
