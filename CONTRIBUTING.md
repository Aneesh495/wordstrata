# Contributing to Wordstrata

## 1. Development Workflow

1. Run `make doctor` to verify Rust (`1.88+`), Python (`3.11+`), Node (`22+`), Graphviz (`dot`), and local storage headroom (`< 5.0 GB` project budget).
2. Run `make bootstrap` to initialize `.venv` and `web/node_modules`.
3. Keep changes focused, typed, and verified with tests in the corresponding subsystem (`cargo test --workspace`, `pytest python/tests`, `cd web && npm test`).

## 2. Mandatory Invariants

- Preserve all four observation states (`Observed`, `CensoredBelowThreshold`, `Unavailable`, `MeasurableZero`); never zero-fill censored or unavailable years.
- Never sum POS-tagged counts with untagged surface rows or treat overlapping Google Books corpora (`eng` vs `eng-us`/`eng-gb`) as independent.
- Run `python3 scripts/prose_lint.py` before committing to verify documentation formatting rules.
- Re-render modified `.dot` diagrams via `python3 scripts/render_diagrams.py` and keep `docs/BUILD_STATUS.md` accurate.
