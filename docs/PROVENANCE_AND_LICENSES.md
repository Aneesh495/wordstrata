# Data, Lexicon, and Dependency Provenance

This document pins the exact external datasets, versions, upstream locations, licenses, redistribution boundaries, and corpus inclusion rules used by Wordstrata.

## 1. Primary Lexicons

### 1.1 Princeton WordNet 3.1
- **Upstream archive**: `https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz`
- **Version / Edition**: WordNet 3.1 (2011)
- **License**: Princeton WordNet 3.1 License (free use, copy, modification, and distribution without fee, provided copyright notice and disclaimer are retained).
- **Redistribution policy**: Raw `dict/` files are downloaded and verified by SHA-256 at build time rather than vendored verbatim into Git; derived lexical index metadata preserves the WordNet copyright notice and attribution.
- **Role in Wordstrata**: Authoritative headword population (`index.noun`, `index.verb`, `index.adj`, `index.adv`), irregular inflection maps (`noun.exc`, `verb.exc`, `adj.exc`, `adv.exc`), multiword expressions, and sense-count structure (`index.sense`).

### 1.2 SCOWL (Spell Checker Oriented Word Lists) 2020.12.07
- **Upstream archive**: `https://downloads.sourceforge.net/wordlist/scowl-2020.12.07.tar.gz`
- **Version / Edition**: 2020.12.07
- **License**: Permissive MIT/BSD-style collective copyright (Kevin Atkinson 2000-2019), incorporating Moby Words II (Public Domain) and UK English Wordlist With Frequency Classification (Public Domain), plus Ispell-derived affix material.
- **Role in Wordstrata**: Frequency-tier classification (tiers 10 through 95), American/British/Canadian/Australian spelling variant pairs (`r/varcon`), inflection families (`r/infl`), abbreviations, proper names, and technical/jargon lexicon tags.

## 2. Historical Ngram Corpora

### 2.1 Google Books Ngram Dataset Version 3 (20200217)
- **Upstream index**: `https://storage.googleapis.com/books/ngrams/books/datasetsv3.html`
- **Pinned version**: `20200217` (released February 2020)
- **License**: Creative Commons Attribution 3.0 Unported License (CC BY 3.0).
- **Pinned corpora**:
  - `eng` (`googlebooks-eng-20200217`): English books published in any country (24 1-gram shards, 13.425 GB compressed; 589 2-gram shards; `totalcounts-1`).
  - `eng-us` (`googlebooks-eng-us-20200217`): Books predominantly in English published in the United States (14 1-gram shards, 8.224 GB compressed; `totalcounts-1`).
  - `eng-gb` (`googlebooks-eng-gb-20200217`): Books predominantly in English published in Great Britain (4 1-gram shards, 3.963 GB compressed; 118 2-gram shards; `totalcounts-1`).
  - `eng-fiction` (`googlebooks-eng-fiction-20200217`): English fiction subset (used in sensitivity and genre-composition comparisons).
- **Non-independence warning**: `eng-us`, `eng-gb`, and `eng-fiction` are overlapping subsets of `eng`. Statistical tests and comparative analyses never treat `eng` and `eng-us`/`eng-gb` as independent draws.
- **Row inclusion and censoring rule**: Only ngrams occurring more than 40 times across the entire corpus are exported in shard rows. `totalcounts-1` records all 1-gram tokens (`match_count`, `page_count`, `volume_count`) including tokens omitted from exported shard rows. Absent rows for a declared year are classified as `CensoredOrUnobserved` (bounded above by 40 corpus-wide occurrences when the corpus year exists in `totalcounts-1`, or `Unavailable` when the year is absent or the partition/order was not ingested), never silently replaced by `0`.
- **Tokenization and POS convention**: Version 3 splits contractions (`they 're`), possessive `'s`, normalizes `n't` to `not`, and attaches universal POS suffixes (`_NOUN`, `_VERB`, `_ADJ`, `_ADV`, `_PROPN`, `_PRON`, `_DET`, `_ADP`, `_NUM`, `_CONJ`, `_PRT`) as separate rows alongside untagged forms. Untagged and POS-tagged counts are strictly segregated and never summed together.

## 3. Independent Reference Corpora (Raw Text with Original Tokenization)

### 3.1 US Presidential Inaugural Addresses (1789-2021) & State of the Union (1945-2006)
- **Upstream packages**: `nltk_data` `inaugural.zip` and `state_union.zip` (compiled from C-SPAN public-domain US government texts).
- **License**: Public Domain (US federal government works).
- **Role in Wordstrata**: Longitudinal raw-text corpus for independent Rust tokenization, per-document vs per-token rate comparison, and deterministic recount verification.

### 3.2 Brown University Standard Corpus of Present-Day Edited American English (1961)
- **Upstream package**: `nltk_data` `brown.zip` (W. N. Francis and H. Kucera, 1964/1979).
- **License**: Distributed with permission of copyright holder; redistribution permitted (`README`).
- **Role in Wordstrata**: Genre-stratified 1961 reference (~1.01M tokens across 15 prose genres A-R) for calibrating book-corpus genre composition bias and POS tag alignment.

### 3.3 OpenAlex Dated English Scholarly Abstracts (1900-2019)
- **Upstream API**: `https://api.openalex.org/works` (CC0 1.0 Public Domain Dedication).
- **Role in Wordstrata**: Multi-million-token dated independent reference corpus (120-year span, ~400+ documents per year where available) free of Google Books OCR scanning, supporting held-out cross-corpus transfer, document vs token rate separation, and domain-bias audits.

## 4. Software Dependencies and License Policy

All Rust crates, Python packages, and TypeScript packages are restricted to permissive OSI-approved licenses (MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, MPL-2.0). No copyleft (GPL/AGPL) dependencies are linked into the core engine or web bundle.
