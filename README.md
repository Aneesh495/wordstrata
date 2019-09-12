# Wordstrata

An original historical lexical data engine, statistical frequency analysis suite, and interactive visualization atlas for annual English word usage and corpus change.

## Overview

Wordstrata ingests pinned, licensed English lexicons (Princeton WordNet 3.1 and SCOWL 2020.12.07), streams Google Books Ngram Version 3 (`20200217`) partitions (`eng`, `eng-us`, `eng-gb`, `eng-fiction`) alongside independent public-domain and open-access historical reference corpora (US Presidential Inaugural and State of the Union addresses, Brown Corpus, and dated OpenAlex scholarly abstracts), and exposes every declared headword-year cell with explicit observability semantics:

- `Observed`: direct match and volume counts from an ingested partition.
- `CensoredBelowThreshold`: declared corpus year exists in `totalcounts`, partition ingested, but the term fell below the Google Books >40 corpus-wide export floor.
- `Unavailable`: year absent from corpus denominator, uningested n-gram order or partition, or out-of-lexicon coverage gap.
- `MeasurableZero`: fully enumerated raw-text reference corpus count of zero tokens.

## Repository Layout

- `crates/`: Rust streaming engine (`ws-core`, `ws-lexicon`, `ws-ingest`, `ws-index`, `ws-cli`).
- `python/wordstrata_lab/`: Exposure-offset count models, change-point detectors, 3-seed temporal sequence learners, study runners, and the independent semantic verifier.
- `web/`: TypeScript interactive lexical atlas.
- `docs/`: Architecture, specification, provenance, ADRs, walkthroughs, studies, and thesis.
- `diagrams/`: Editable Graphviz `.dot` specifications and checked `.svg` renders.

## Quick Start

Status: repository initialized (Phase 1). Run `make doctor` to inspect toolchain and local storage readiness once Phase 2 crates are populated.
