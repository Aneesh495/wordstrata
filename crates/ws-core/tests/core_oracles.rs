use ws_core::{
    censoring_upper_bound_ppm, classify_lexical_category, compute_doc_rate_ppm, compute_ppm,
    ensure_disjoint_corpora, ensure_no_pos_double_count, expand_historical_variants,
    generate_regular_inflections, heuristic_orthographic_counterpart, is_standard_abbreviation,
    medial_s_confusion_forms, modernize_archaic_orthography, normalize_ngram, parse_dsl_expr,
    parse_ngram_pos, parse_total_counts_text, resolve_annual_series, sha256_bytes, ArchaicRule,
    BinaryEnvelopeHeader, CorpusId, DenominatorRow, LexicalCategory, ObservationStatus, PosTag,
    QueryView, ReversibleSurfaceMap, ScriptProfile, SpellingRule, UnavailabilityReason,
    WordstrataError, Year, CENSORING_FLOOR_V3,
};

#[test]
fn unicode_and_adversarial_normalization_oracle() {
    // Curly apostrophe + zero-width space + NFD accent + trailing POS tag
    let raw = "cafe\u{0301}\u{200B}\u{2019}s_NOUN";
    let rep = normalize_ngram(raw);
    assert_eq!(rep.pos_tag, Some(PosTag::Noun));
    assert_eq!(rep.canonical_folded, "café's");
    assert_eq!(rep.script, ScriptProfile::ExtendedLatin);
    assert_ne!(rep.raw_id, rep.canonical_id);

    // Medial long-s OCR preservation in raw vs canonical
    let long_s = normalize_ngram("be\u{017F}t");
    assert_eq!(long_s.raw_text, "be\u{017F}t");
    assert_eq!(long_s.canonical_folded, "best");

    // Hyphenated vs spaced multiword form
    let hyph = normalize_ngram("Well\u{2010}Meaning");
    assert_eq!(hyph.canonical_folded, "well-meaning");
    assert_eq!(hyph.canonical_hyphen_space, "well meaning");

    // Standalone structural tags vs attached POS tags vs underscored words
    assert_eq!(parse_ngram_pos("_START_"), ("_START_".into(), Some(PosTag::Start)));
    assert_eq!(parse_ngram_pos("foo_bar_VERB"), ("foo_bar".into(), Some(PosTag::Verb)));
    assert_eq!(parse_ngram_pos("plain_token"), ("plain_token".into(), None));
}

#[test]
fn reversible_surface_map_preserves_all_raw_variants() {
    let mut map = ReversibleSurfaceMap::default();
    let id1 = map.record("Colour", "colour");
    let id2 = map.record("COLOUR", "colour");
    let id3 = map.record("colour", "colour");
    assert_ne!(id1, id2);
    assert_ne!(id2, id3);
    assert_eq!(map.raw_for_id(id1), Some("Colour"));
    assert_eq!(map.raw_for_id(id2), Some("COLOUR"));
    assert_eq!(map.variants_for_canonical("colour").len(), 3);
}

#[test]
fn pos_double_count_and_corpus_overlap_guards() {
    let bad_views = [QueryView::StrictSurface, QueryView::PosTagged(PosTag::Noun)];
    assert!(matches!(
        ensure_no_pos_double_count(&bad_views),
        Err(WordstrataError::DoubleCountPosAttempt)
    ));

    let ok_views = [QueryView::PosTagged(PosTag::Noun), QueryView::PosTagged(PosTag::Verb)];
    assert!(ensure_no_pos_double_count(&ok_views).is_ok());

    assert!(matches!(
        ensure_disjoint_corpora(&[CorpusId::Eng2020, CorpusId::EngUs2020]),
        Err(WordstrataError::OverlappingCorpora(_, _))
    ));
    assert!(ensure_disjoint_corpora(&[CorpusId::EngUs2020, CorpusId::EngGb2020]).is_ok());
    assert!(ensure_disjoint_corpora(&[CorpusId::Eng2020, CorpusId::OpenAlexEn]).is_ok());
}

#[test]
fn units_and_denominator_oracle() {
    let d = DenominatorRow {
        year: Year::new(1978).unwrap(),
        match_count: 10_000_000_000,
        page_count: 50_000_000,
        volume_count: 200_000,
    };
    let ppm = compute_ppm(335, &d).unwrap();
    assert!((ppm - 0.0335).abs() < 1e-12);
    let doc_ppm = compute_doc_rate_ppm(91, &d).unwrap();
    assert!((doc_ppm - 455.0).abs() < 1e-12);
    let ub = censoring_upper_bound_ppm(CENSORING_FLOOR_V3, &d).unwrap();
    assert!((ub - 0.004).abs() < 1e-12);

    let zero_d = DenominatorRow {
        year: Year::new(1471).unwrap(),
        match_count: 0,
        page_count: 0,
        volume_count: 0,
    };
    assert!(matches!(
        compute_ppm(1, &zero_d),
        Err(WordstrataError::DenominatorMissing { .. })
    ));
}

#[test]
fn lexical_category_distinctions() {
    assert_eq!(classify_lexical_category("NASA", true), LexicalCategory::Initialism);
    assert_eq!(classify_lexical_category("Dr.", true), LexicalCategory::Abbreviation);
    assert_eq!(classify_lexical_category("1984", true), LexicalCategory::Numeric);
    assert_eq!(classify_lexical_category("London", true), LexicalCategory::ProperName);
    assert_eq!(classify_lexical_category("well-being", true), LexicalCategory::Compound);
    assert_eq!(classify_lexical_category("nursery school", true), LexicalCategory::MultiwordExpression);
    assert_eq!(classify_lexical_category("qzjxkw", false), LexicalCategory::OutOfLexicon);
}

#[test]
fn envelope_checksum_detects_corruption() {
    let payload = b"wordstrata-test-payload";
    let hdr = BinaryEnvelopeHeader {
        magic: *b"WSLX0001",
        version: 1,
        flags: 0,
        payload_sha256: sha256_bytes(payload),
    };
    let mut encoded = hdr.encode();
    assert!(BinaryEnvelopeHeader::decode_and_verify(&encoded, b"WSLX0001", 1, "test").is_ok());

    encoded[10] ^= 0xFF;
    assert!(matches!(
        BinaryEnvelopeHeader::decode_and_verify(&encoded, b"WSLX0001", 1, "test"),
        Err(WordstrataError::ChecksumMismatch { .. })
    ));
}

#[test]
fn total_counts_parser_matches_v3_format() {
    let sample = " \t1470,984,10,1\t2019,22826152232,121332926,258273\t\n";
    let parsed = parse_total_counts_text(sample).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[&1470].match_count, 984);
    assert_eq!(parsed[&2019].volume_count, 258273);
    assert!(parse_total_counts_text("2019,10,2").is_err());
}

#[test]
fn morphology_and_observability_status_oracle() {
    let inflections = generate_regular_inflections("study", Some("verb"));
    assert!(inflections.contains(&"studies".to_string()));
    assert!(inflections.contains(&"studied".to_string()));
    assert!(inflections.contains(&"studying".to_string()));

    let pair = heuristic_orthographic_counterpart("colour").unwrap();
    assert_eq!(pair, ("color".to_string(), SpellingRule::OurToOr));

    let medial = medial_s_confusion_forms("best");
    assert!(medial.contains_key("beft"));

    let mut denoms = std::collections::BTreeMap::new();
    denoms.insert(
        1800,
        DenominatorRow {
            year: Year::new(1800).unwrap(),
            match_count: 1_000_000,
            page_count: 10_000,
            volume_count: 50,
        },
    );
    denoms.insert(
        1801,
        DenominatorRow {
            year: Year::new(1801).unwrap(),
            match_count: 2_000_000,
            page_count: 20_000,
            volume_count: 100,
        },
    );
    let mut obs = std::collections::BTreeMap::new();
    obs.insert(1801, (100, 12));

    let (series, summary) = resolve_annual_series(
        CorpusId::Eng2020,
        QueryView::StrictSurface,
        1799,
        1801,
        &denoms,
        true,
        true,
        &obs,
    );
    assert_eq!(series.len(), 3);
    assert!(matches!(
        series[0].status,
        ObservationStatus::Unavailable {
            reason: UnavailabilityReason::YearOutsideCorpusSpan
        }
    ));
    assert!(matches!(
        series[1].status,
        ObservationStatus::CensoredBelowThreshold {
            upper_bound_corpus_total: 40,
            ..
        }
    ));
    assert!(matches!(series[2].status, ObservationStatus::Observed { .. }));
    assert_eq!(summary.observed_years, 1);
    assert_eq!(summary.censored_years, 1);
    assert_eq!(summary.unavailable_years, 1);

    // Raw-enumerated corpus returns MeasurableZero rather than CensoredBelowThreshold.
    let (raw_series, raw_summary) = resolve_annual_series(
        CorpusId::UsInaugural,
        QueryView::StrictSurface,
        1800,
        1801,
        &denoms,
        true,
        true,
        &obs,
    );
    assert!(matches!(
        raw_series[0].status,
        ObservationStatus::MeasurableZero { .. }
    ));
    assert_eq!(raw_summary.measurable_zero_years, 1);
}

#[test]
fn dsl_parser_and_archaic_token_rules_oracle() {
    let expr = parse_dsl_expr("(applesauce / (apple sauce + applesauce))").unwrap();
    let mut terms = Vec::new();
    expr.collect_terms(&mut terms);
    assert_eq!(terms.len(), 3);
    assert!(expr.validate_semantics(CorpusId::Eng2020).is_ok());

    // Hyphenated bracketed phrase and corpus override
    let expr_h = parse_dsl_expr("([well-meaning]:eng-gb-2020 * 1000)").unwrap();
    assert!(expr_h.validate_semantics(CorpusId::Eng2020).is_ok());

    // Reject mixing tagged + untagged forms of the same surface in addition
    let bad_pos = parse_dsl_expr("(tackle + tackle_NOUN)").unwrap();
    assert!(matches!(
        bad_pos.validate_semantics(CorpusId::Eng2020),
        Err(WordstrataError::DoubleCountPosAttempt)
    ));

    // Reject summing overlapping corpora
    let bad_corp = parse_dsl_expr("(color:eng-2020 + color:eng-us-2020)").unwrap();
    assert!(matches!(
        bad_corp.validate_semantics(CorpusId::Eng2020),
        Err(WordstrataError::OverlappingCorpora(_, _))
    ));

    // Archaic orthography rules
    let arch = modernize_archaic_orthography("iustice");
    assert_eq!(arch.modernized, "justice");
    assert!(arch.applied_rules.contains(&ArchaicRule::IJCanonicalization));
    let eth = modernize_archaic_orthography("maketh");
    assert_eq!(eth.modernized, "makes");
    assert!(is_standard_abbreviation("e.g."));
    assert!(expand_historical_variants("upon").contains("vpon"));
}

#[test]
fn ocr_confusables_provenance_and_stats_oracles() {
    let cands = ws_core::generate_ocr_candidates("beft", 1);
    assert!(cands.iter().any(|c| c.intended_form == "best"));
    assert!(ws_core::score_ocr_risk("best", 1810) > ws_core::score_ocr_risk("best", 1980));
    assert!(ws_core::normalized_damerau_similarity("colour", "color") > 0.75);

    let obs = ws_core::AlgebraicValue::from_status(
        &ObservationStatus::Observed {
            match_count: 100,
            volume_count: 10,
            ppm: 12.0,
            doc_rate_ppm: None,
        },
        true,
    );
    let cens = ws_core::AlgebraicValue::from_status(
        &ObservationStatus::CensoredBelowThreshold {
            upper_bound_corpus_total: 40,
            upper_bound_ppm: Some(0.5),
        },
        true,
    );
    let sum_cell = ws_core::combine_add(&obs, &cens);
    assert!(matches!(
        sum_cell,
        ws_core::AlgebraicValue::IntervalCensored { .. }
    ));
    let ratio_blocked = ws_core::combine_ratio(&obs, &cens);
    assert!(matches!(
        ratio_blocked,
        ws_core::AlgebraicValue::Unavailable { .. }
    ));
    let cert = ws_core::build_provenance_certificate(
        "color / colour",
        &[CorpusId::Eng2020, CorpusId::EngUs2020],
        "sha_test",
        &[obs, cens, ratio_blocked],
    );
    assert!(cert.has_overlapping_corpora);
    assert_eq!(cert.observed_year_count, 1);

    let mut mom = ws_core::OnlineMoments::new();
    for v in [2.0, 4.0, 6.0, 8.0, 10.0] {
        mom.push(v);
    }
    assert!((mom.mean().unwrap() - 6.0).abs() < 1e-9);
    assert!((ws_core::empirical_quantile(&[10.0, 2.0, 6.0], 0.5).unwrap() - 6.0).abs() < 1e-9);
    let ben = ws_core::audit_benford_first_digits(&[12, 18, 25, 31, 49, 102, 155, 290, 810]);
    assert_eq!(ben.total_counts_checked, 9);

    assert_eq!(
        ws_core::resolve_irregular_or_classical_lemma("phenomena")
            .unwrap()
            .lemma,
        "phenomenon"
    );
    assert_eq!(
        ws_core::resolve_irregular_or_classical_lemma("written")
            .unwrap()
            .lemma,
        "write"
    );
    assert!(ws_core::expand_compound_forms("well-being").contains("well being"));
    let grouped = ws_core::cluster_lexeme_families(&[
        "went".into(),
        "gone".into(),
        "go".into(),
        "children".into(),
    ]);
    assert_eq!(grouped["go"].len(), 3);

    let wi = ws_core::wilson_ppm_interval(1950, 250, 1_000_000).unwrap();
    assert!(wi.ci95_low_ppm < wi.ppm && wi.ppm < wi.ci95_high_ppm);
    let g2 = ws_core::compute_dunning_g2(CorpusId::EngGb2020, 400, 1_000_000, CorpusId::EngUs2020, 50, 1_000_000).unwrap();
    assert!(g2.dunning_g2 > 100.0);
    assert!(g2.log_odds_ratio > 1.5);
    let sub = ws_core::maximal_disjoint_corpus_subset(&[
        CorpusId::EngGb2020,
        CorpusId::Eng2020,
        CorpusId::EngUs2020,
        CorpusId::OpenAlexEn,
    ]);
    assert_eq!(sub, vec![CorpusId::EngGb2020, CorpusId::EngUs2020, CorpusId::OpenAlexEn]);

    let vals = vec![10i64, 15, 14, 102, 108, 108, 95, 250];
    let (enc, st) = ws_core::encode_signed_delta_stream(&vals);
    assert!(st.compression_ratio > 2.0);
    assert_eq!(ws_core::decode_signed_delta_stream(&enc).unwrap(), vals);
    assert!(!ws_core::match_events_near_year(1815, 20).is_empty());
    assert!(ws_core::all_print_events().len() >= 8);
    assert_eq!(ws_core::decade_of(1994), 1990);
    assert_eq!(ws_core::century_of(2000), 20);
    let span = ws_core::YearInterval::clamp_valid(1400, 1900).unwrap();
    assert_eq!(span.start_year, ws_core::MIN_VALID_YEAR);
}

#[test]
fn statistical_tests_and_telemetry_oracles() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let mw = ws_core::mann_whitney_u(&a, &b).unwrap();
    assert_eq!(mw.u_stat, 0.0);
    assert!(mw.p_value < 0.01);
    assert!(mw.rank_biserial_r < -0.9);

    let ks = ws_core::kolmogorov_smirnov_two_sample(&a, &b).unwrap();
    assert!((ks.d_statistic - 1.0).abs() < 1e-9);
    assert!(ks.p_value < 0.01);

    let fisher = ws_core::fisher_exact_2x2(18, 2, 3, 17);
    assert!(fisher.p_value < 1e-4);
    assert!(fisher.odds_ratio > 20.0);

    let sp = ws_core::spearman_rank_correlation(&a, &b).unwrap();
    assert!((sp.rho - 1.0).abs() < 1e-9);

    let kw = ws_core::kruskal_wallis_h(&[&a, &b]).unwrap();
    assert!(kw.h_stat > 7.5);
    assert!(kw.p_value < 0.01);

    let mut hist = ws_core::LatencyHistogram::new();
    for v in [120, 400, 800, 1200, 5000, 22_000] {
        hist.record_us(v);
    }
    let snap = hist.snapshot();
    assert_eq!(snap.count, 6);
    assert!(snap.p95_us >= 5000);

    let mut guard = ws_core::MemoryBudgetGuard::new(2048, 4096);
    assert!(guard.try_reserve(2500));
    assert!(guard.should_evict());
    assert!(!guard.try_reserve(2000));
    guard.record_eviction(500);
    assert_eq!(guard.status().evictions_triggered, 1);

    let list_a = vec!["the".into(), "and".into(), "computer".into(), "freedom".into()];
    let list_b = vec!["the".into(), "computer".into(), "and".into(), "algorithm".into()];
    let rbo = ws_core::compute_ranked_overlap(&list_a, &list_b, 0.85);
    assert!(rbo.rbo_score > 0.7 && rbo.rbo_score < 1.0);
    assert_eq!(rbo.shared_count, 3);

    let p_set: std::collections::BTreeSet<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
    let c_set: std::collections::BTreeSet<String> = ["b", "c", "d", "e"].iter().map(|s| s.to_string()).collect();
    let turn = ws_core::compute_vocabulary_turnover("1950-1960", &p_set, &c_set);
    assert_eq!(turn.births, 2);
    assert_eq!(turn.deaths, 1);
    assert_eq!(turn.retained, 2);

    let mut freqs = std::collections::BTreeMap::new();
    freqs.insert("the".into(), 50u64);
    freqs.insert("freedom".into(), 20u64);
    freqs.insert("unique".into(), 1u64);
    freqs.insert("rare".into(), 1u64);
    let rich = ws_core::compute_register_richness(&freqs);
    assert_eq!(rich.unique_types_v, 4);
    assert_eq!(rich.hapax_legomena_v1, 2);
    assert!(rich.shannon_entropy_bits > 1.0);
    assert!(ws_core::hellinger_distance(&[0.5, 0.5], &[0.5, 0.5]) < 1e-9);
    assert!(ws_core::hellinger_distance(&[1.0, 0.0], &[0.0, 1.0]) > 0.99);
}

#[test]
fn bracket_literals_keep_internal_colons_separate_from_corpus_suffixes() {
    for term in ["time:piece", "seven:eng-2020", "a:b:c", "a+b / c"] {
        for suffix in ["", ":eng-gb-2020"] {
            let input = format!("[{term}]{suffix}");
            let parsed = parse_dsl_expr(&input).unwrap();
            let mut terms = Vec::new();
            parsed.collect_terms(&mut terms);
            assert_eq!(terms.len(), 1);
            assert_eq!(terms[0].raw_term, term);
            assert!(terms[0].bracket_literal);
            assert_eq!(terms[0].corpus_override, if suffix.is_empty() { None } else { Some(CorpusId::EngGb2020) });
            assert_eq!(parsed.to_string(), input);
        }
    }
}
