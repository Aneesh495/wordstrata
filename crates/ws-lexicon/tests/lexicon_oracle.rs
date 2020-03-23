use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::Cursor;
use tar::{Builder, Header};
use ws_core::{CanonicalLexemeId, LexicalCategory, WordstrataError};
use ws_lexicon::{
    build_harmonized_lexicon, lex_filenum_name, parse_scowl_tar_gz, parse_wordnet_domains_tar_gz,
    parse_wordnet_tar_gz, FrontCodedLexiconTable, InflectionReverseIndex, LexiconSnapshot,
    TermTrie,
};

fn build_tar_gz(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut tar = Builder::new(&mut gz);
        for (path, data) in files {
            let mut hdr = Header::new_gnu();
            hdr.set_size(data.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            tar.append_data(&mut hdr, *path, *data).unwrap();
        }
        tar.finish().unwrap();
    }
    gz.finish().unwrap()
}

#[test]
fn harmonize_wordnet_scowl_and_wslx_roundtrip() {
    let wn_index_noun = b"  1 WordNet header\ncolour n 1 1 @ 1 0 04956594  \ncolor n 1 1 @ 1 0 04956594  \nnursery_school n 1 1 @ 1 0 08400000  \nchild n 2 1 @ 2 0 09917593  \n";
    let wn_index_verb = b"study v 2 1 @ 2 0 00644583  \n";
    let wn_noun_exc = b"children child\n";
    let wn_tgz = build_tar_gz(&[
        ("dict/index.noun", wn_index_noun),
        ("dict/index.verb", wn_index_verb),
        ("dict/noun.exc", wn_noun_exc),
    ]);

    let scowl_tgz = build_tar_gz(&[
        ("scowl-2020.12.07/final/american-words.10", b"color\nfavor\n"),
        ("scowl-2020.12.07/final/british-words.10", b"colour\nfavour\n"),
        ("scowl-2020.12.07/final/english-abbreviations.20", b"dr.\n"),
        ("scowl-2020.12.07/final/english-proper-names.20", b"London\n"),
    ]);

    let (wn_entries, wn_sum) = parse_wordnet_tar_gz(Cursor::new(wn_tgz)).unwrap();
    assert_eq!(wn_sum.unique_lemmas, 5);
    assert_eq!(wn_sum.multiword_lemmas, 1);

    let (sc_records, pairs, sc_sum) = parse_scowl_tar_gz(Cursor::new(scowl_tgz), 70).unwrap();
    assert!(sc_sum.variant_pairs_matched >= 2);
    assert!(pairs.iter().any(|p| p.us_form == "color" && p.gb_form == "colour"));

    let snap = build_harmonized_lexicon(&wn_entries, wn_sum, &sc_records, pairs, sc_sum);
    assert!(snap.lookup_exact("Nursery School").is_some());
    assert_eq!(
        snap.lookup_exact("London").unwrap().category,
        LexicalCategory::ProperName
    );
    assert_eq!(
        snap.lookup_exact("dr.").unwrap().category,
        LexicalCategory::Abbreviation
    );

    // Verify `color` and `colour` share the exact same lexeme family ID
    let c_us = snap.lookup_exact("color").unwrap();
    let c_gb = snap.lookup_exact("colour").unwrap();
    assert_eq!(c_us.family_id, c_gb.family_id);
    assert!(c_us.variant_counterparts.contains(&"colour".to_string()));

    // Verify .wslx binary roundtrip and corruption detection
    let tmp = std::env::temp_dir().join("wordstrata_test_lexicon.wslx");
    snap.save_wslx(&tmp).unwrap();
    let loaded = LexiconSnapshot::load_wslx(&tmp).unwrap();
    assert_eq!(loaded.manifest.lexicon_sha256, snap.manifest.lexicon_sha256);
    assert_eq!(loaded.entries.len(), snap.entries.len());

    // Corrupt a payload byte and verify rejection
    let mut raw = std::fs::read(&tmp).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x5A;
    std::fs::write(&tmp, &raw).unwrap();
    assert!(matches!(
        LexiconSnapshot::load_wslx(&tmp),
        Err(WordstrataError::ChecksumMismatch { .. })
    ));
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn term_trie_bounded_prefix_and_fuzzy_lookup() {
    let mut trie = TermTrie::new();
    for (i, w) in ["color", "colour", "colors", "colossal", "kindergarten"]
        .iter()
        .enumerate()
    {
        trie.insert(w, CanonicalLexemeId(i as u32));
    }

    let (pref, stats) = trie.prefix_search("col", 3, 100);
    assert_eq!(pref.len(), 3);
    assert!(!stats.truncated || pref.len() == 3);

    let (fuzzy, fstats) = trie.fuzzy_search("colr", 1, 5, 500);
    assert!(fuzzy.iter().any(|c| c.term == "color" && c.edit_distance == 1));
    assert!(fstats.nodes_visited > 0);
}

#[test]
fn wordnet_domains_and_front_coded_table_oracle() {
    let data_noun = b"  1 WordNet header\n04956594 07 n 02 color 0 colour 0 001 @ 04955863 n 0000 | visual property\n";
    let tgz = build_tar_gz(&[("dict/data.noun", data_noun)]);
    let dom = parse_wordnet_domains_tar_gz(Cursor::new(tgz)).unwrap();
    assert_eq!(dom.synsets_parsed, 1);
    assert_eq!(lex_filenum_name(7), "noun.attribute");
    assert!(dom.lemma_profiles["colour"]
        .domains
        .contains("noun.attribute"));

    let terms = vec![
        ("alpha".to_string(), CanonicalLexemeId(0)),
        ("alphabet".to_string(), CanonicalLexemeId(1)),
        ("alphabetical".to_string(), CanonicalLexemeId(2)),
        ("color".to_string(), CanonicalLexemeId(3)),
        ("colour".to_string(), CanonicalLexemeId(4)),
        ("colorful".to_string(), CanonicalLexemeId(5)),
    ];
    let tbl = FrontCodedLexiconTable::build(&terms, 4);
    assert!(tbl.compression_ratio() > 1.2);
    tbl.verify_exhaustive(&terms).unwrap();
    assert_eq!(tbl.lookup("missing"), None);

    let mut inv = InflectionReverseIndex::default();
    inv.insert("children", CanonicalLexemeId(10));
    assert_eq!(inv.lookup_roots("Children"), &[CanonicalLexemeId(10)]);

    let deriv_items = vec![
        ("modern".to_string(), CanonicalLexemeId(100)),
        ("modernization".to_string(), CanonicalLexemeId(101)),
        ("modernness".to_string(), CanonicalLexemeId(102)),
        ("cybermodern".to_string(), CanonicalLexemeId(103)),
        ("modernize".to_string(), CanonicalLexemeId(104)),
    ];
    let clusters = ws_lexicon::build_derivational_clusters(&deriv_items, 2);
    assert!(clusters.iter().any(|c| c.root == "modern" || c.root == "modernize"));

    let dir = ws_lexicon::FlatPrefixDirectory::build(&terms, 8);
    assert_eq!(dir.get_exact("colour"), Some(CanonicalLexemeId(4)));
    assert_eq!(dir.prefix_matches("alpha", 10).len(), 3);
    let encoded = dir.to_bytes();
    let decoded = ws_lexicon::FlatPrefixDirectory::from_bytes(&encoded).unwrap();
    assert_eq!(decoded.get_exact("alphabetical"), Some(CanonicalLexemeId(2)));
    let mut bad = encoded;
    bad[14] ^= 0xFF;
    assert!(matches!(
        ws_lexicon::FlatPrefixDirectory::from_bytes(&bad),
        Err(WordstrataError::ChecksumMismatch { .. })
    ));

    let wn_tgz2 = build_tar_gz(&[(
        "dict/index.noun",
        b"freedom n 1 1 @ 1 0 04956594  \nscience n 1 1 @ 1 0 05999797  \n",
    )]);
    let sc_tgz2 = build_tar_gz(&[("scowl-2020.12.07/final/english-words.10", b"freedom\nscience\n")]);
    let (wn2, ws2) = parse_wordnet_tar_gz(Cursor::new(wn_tgz2)).unwrap();
    let (sc2, p2, ss2) = parse_scowl_tar_gz(Cursor::new(sc_tgz2), 70).unwrap();
    let snap2 = build_harmonized_lexicon(&wn2, ws2, &sc2, p2, ss2);
    let idx = ws_lexicon::SemanticDomainIndex::build(&snap2, &dom.lemma_profiles);
    let raw_di = idx.to_bytes().unwrap();
    let decoded_di = ws_lexicon::SemanticDomainIndex::from_bytes(&raw_di).unwrap();
    assert_eq!(decoded_di.total_lexemes_indexed, snap2.entries.len());

    assert_eq!(ws_lexicon::soundex_code("Robert"), ws_lexicon::soundex_code("Rupert"));
    assert_eq!(
        ws_lexicon::simplified_metaphone("phonetic"),
        ws_lexicon::simplified_metaphone("fonetik")
    );
    let p_idx = ws_lexicon::PhoneticBucketIndex::build(&[
        ("color".into(), CanonicalLexemeId(1)),
        ("colour".into(), CanonicalLexemeId(2)),
        ("science".into(), CanonicalLexemeId(3)),
    ]);
    assert!(p_idx.phonetic_neighbors("color", 5).iter().any(|(w, _)| w == "colour"));
    let strata = ws_lexicon::count_strata(&snap2);
    assert!(!strata.is_empty());
    let draw = ws_lexicon::draw_stratified_lexicon_sample(&snap2, 2, 123);
    assert!(!draw.is_empty());

    let mut aug = snap2.clone();
    if let Some(first) = aug.entries.first_mut() {
        first.canonical = "may".to_string();
    }
    let audit = ws_lexicon::audit_lexicon_ambiguity(&aug, 10);
    assert!(audit.high_case_collision_terms >= 1);
}
