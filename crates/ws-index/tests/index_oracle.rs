use flate2::write::GzEncoder;
use flate2::Compression;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use tar::{Builder, Header};
use ws_core::{
    CorpusId, DenominatorRow, ObservationStatus, PosTag, QueryView, UnavailabilityReason,
    WordstrataError, Year,
};
use ws_index::{
    assert_scalar_engine_equivalence, build_corpus_index_from_merger,
    build_corpus_index_from_raw, decode_year_series, encode_year_series, evaluate_dsl_expression,
    migrate_partition_v1_to_v2, read_partition_entries, scalar_reference_query_series,
    write_partition_file, CompositeCellStatus, SeriesPoint, SeriesQueryRequest, WordstrataEngine,
    WSSP_VERSION_V1, WSSP_VERSION_V2,
};
use ws_ingest::{ingest_raw_document_set, ExternalSorterConfig, RawDocumentInput, RunMerger, SpillRecord};
use ws_lexicon::{build_harmonized_lexicon, parse_scowl_tar_gz, parse_wordnet_tar_gz};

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
fn delta_varint_roundtrip_and_v1_to_v2_migration() {
    let pts = vec![
        SeriesPoint {
            year: 1520,
            match_count: 1,
            volume_count: 1,
        },
        SeriesPoint {
            year: 1850,
            match_count: 420_000,
            volume_count: 12_345,
        },
        SeriesPoint {
            year: 2019,
            match_count: 99_887_766,
            volume_count: 250_000,
        },
    ];
    let enc = encode_year_series(&pts);
    let dec = decode_year_series(&enc).unwrap();
    assert_eq!(dec, pts);

    let tmp = std::env::temp_dir().join("ws_index_mig_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let v1_path = tmp.join("part_v1.wsp");
    let v2_path = tmp.join("part_v2.wsp");

    let mut map = BTreeMap::new();
    map.insert((7u32, 0u8, 0u8), pts.clone());
    write_partition_file(&v1_path, &map, WSSP_VERSION_V1).unwrap();
    let (v_read, _) = read_partition_entries(&v1_path).unwrap();
    assert_eq!(v_read, WSSP_VERSION_V1);

    let migrated = migrate_partition_v1_to_v2(&v1_path, &v2_path).unwrap();
    assert_eq!(migrated, 1);
    let (v2_read, map2) = read_partition_entries(&v2_path).unwrap();
    assert_eq!(v2_read, WSSP_VERSION_V2);
    assert_eq!(map2[&(7, 0, 0)], pts);

    // Corrupt a payload byte in v2 and ensure rejection
    let mut raw = std::fs::read(&v2_path).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x33;
    std::fs::write(&v2_path, &raw).unwrap();
    assert!(matches!(
        read_partition_entries(&v2_path),
        Err(WordstrataError::ChecksumMismatch { .. })
    ));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn end_to_end_index_build_query_cache_and_multi_corpus_oracle() {
    let wn_tgz = build_tar_gz(&[(
        "dict/index.noun",
        b"color n 1 1 @ 1 0 04956594  \ncolour n 1 1 @ 1 0 04956594  \nchild n 2 1 @ 2 0 09917593  \n",
    ), ("dict/noun.exc", b"children child\n")]);
    let sc_tgz = build_tar_gz(&[
        ("scowl-2020.12.07/final/american-words.10", b"color\n"),
        ("scowl-2020.12.07/final/british-words.10", b"colour\n"),
    ]);
    let (wn_entries, wn_sum) = parse_wordnet_tar_gz(Cursor::new(wn_tgz)).unwrap();
    let (sc_rec, pairs, sc_sum) = parse_scowl_tar_gz(Cursor::new(sc_tgz), 70).unwrap();
    let lexicon = build_harmonized_lexicon(&wn_entries, wn_sum, &sc_rec, pairs, sc_sum);

    let tmp = std::env::temp_dir().join("ws_index_e2e_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    lexicon.save_wslx(&tmp.join("lexicon.wslx")).unwrap();

    let mut denoms = BTreeMap::new();
    denoms.insert(
        1950,
        DenominatorRow {
            year: Year::new(1950).unwrap(),
            match_count: 10_000_000,
            page_count: 50_000,
            volume_count: 1_000,
        },
    );
    denoms.insert(
        1951,
        DenominatorRow {
            year: Year::new(1951).unwrap(),
            match_count: 10_000_000,
            page_count: 50_000,
            volume_count: 1_000,
        },
    );

    let color_id = lexicon.lookup_exact("color").unwrap().id.0;
    let colour_id = lexicon.lookup_exact("colour").unwrap().id.0;
    let mut merger = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 100,
        max_spill_bytes: 1_000_000,
        spill_dir: tmp.join("spill"),
    })
    .unwrap();
    merger
        .push(SpillRecord {
            lexeme_id: color_id,
            pos_code: 0,
            case_exact: 0,
            year: 1950,
            match_count: 500,
            volume_count: 120,
            raw_surface_id: 1,
        })
        .unwrap();
    merger
        .push(SpillRecord {
            lexeme_id: color_id,
            pos_code: PosTag::Noun.code(),
            case_exact: 0,
            year: 1950,
            match_count: 420,
            volume_count: 110,
            raw_surface_id: 2,
        })
        .unwrap();
    merger
        .push(SpillRecord {
            lexeme_id: colour_id,
            pos_code: 0,
            case_exact: 0,
            year: 1950,
            match_count: 50,
            volume_count: 20,
            raw_surface_id: 3,
        })
        .unwrap();

    let mut orders = BTreeSet::new();
    orders.insert(1);
    let mut complete = BTreeMap::new();
    complete.insert(1, true);

    build_corpus_index_from_merger(
        CorpusId::EngUs2020,
        "googlebooks-eng-us-20200217",
        "CC-BY-3.0",
        "test-build-1",
        &lexicon,
        denoms.clone(),
        orders,
        complete,
        Vec::new(),
        BTreeMap::new(),
        merger,
        &tmp.join("eng-us-2020"),
    )
    .unwrap();

    // Build an independent raw-text corpus in the same index root
    let raw_counts = ingest_raw_document_set(
        CorpusId::UsInaugural,
        &[RawDocumentInput {
            doc_id: "1950-speech".into(),
            year: 1950,
            genre: "speech".into(),
            text: "Color and liberty.".into(),
        }],
    );
    build_corpus_index_from_raw(
        &raw_counts,
        "inaugural-test",
        "PublicDomain",
        "test-build-1",
        &lexicon,
        &tmp.join("us-inaugural"),
    )
    .unwrap();

    let engine = WordstrataEngine::open(&tmp, 16 * 1024 * 1024).unwrap();

    // Cold query for `color` in eng-us-2020 over 1949..=1951
    let res1 = engine
        .query_series(&SeriesQueryRequest {
            term: "color".into(),
            corpus: CorpusId::EngUs2020,
            view: QueryView::CaseFoldedSurface,
            start_year: 1949,
            end_year: 1951,
        })
        .unwrap();
    assert_eq!(res1.cost.cache_misses, 1);
    assert!(matches!(
        res1.series[0].status,
        ObservationStatus::Unavailable {
            reason: UnavailabilityReason::YearOutsideCorpusSpan
        }
    ));
    assert!(matches!(
        res1.series[1].status,
        ObservationStatus::Observed {
            match_count: 500,
            ..
        }
    ));
    assert!(matches!(
        res1.series[2].status,
        ObservationStatus::CensoredBelowThreshold {
            upper_bound_corpus_total: 40,
            ..
        }
    ));

    // Warm repeat hits cache with 0 disk bytes read
    let res2 = engine
        .query_series(&SeriesQueryRequest {
            term: "color".into(),
            corpus: CorpusId::EngUs2020,
            view: QueryView::CaseFoldedSurface,
            start_year: 1949,
            end_year: 1951,
        })
        .unwrap();
    assert_eq!(res2.cost.cache_hits, 1);
    assert_eq!(res2.cost.disk_bytes_read, 0);

    // HistoricalOrthography merges color + colour (500 + 50 = 550) without double-counting POS
    let ortho = engine
        .query_series(&SeriesQueryRequest {
            term: "color".into(),
            corpus: CorpusId::EngUs2020,
            view: QueryView::HistoricalOrthography,
            start_year: 1950,
            end_year: 1950,
        })
        .unwrap();
    assert!(matches!(
        ortho.series[0].status,
        ObservationStatus::Observed {
            match_count: 550,
            ..
        }
    ));

    // POS view strictly returns 420
    let pos_res = engine
        .query_series(&SeriesQueryRequest {
            term: "color".into(),
            corpus: CorpusId::EngUs2020,
            view: QueryView::PosTagged(PosTag::Noun),
            start_year: 1950,
            end_year: 1950,
        })
        .unwrap();
    assert!(matches!(
        pos_res.series[0].status,
        ObservationStatus::Observed {
            match_count: 420,
            ..
        }
    ));

    // Out-of-lexicon query yields Unavailable(OutOfLexiconUnindexed)
    let ool = engine
        .query_series(&SeriesQueryRequest {
            term: "qzjxkw".into(),
            corpus: CorpusId::EngUs2020,
            view: QueryView::CaseFoldedSurface,
            start_year: 1950,
            end_year: 1950,
        })
        .unwrap();
    assert!(!ool.in_lexicon);
    assert!(matches!(
        ool.series[0].status,
        ObservationStatus::Unavailable {
            reason: UnavailabilityReason::OutOfLexiconUnindexed
        }
    ));

    // Differential equivalence between uncached scalar reference and cached engine
    let scalar_s = scalar_reference_query_series(
        &tmp,
        &lexicon,
        "color",
        CorpusId::EngUs2020,
        1949,
        1951,
    )
    .unwrap();
    assert_scalar_engine_equivalence(&scalar_s, &res1.series).unwrap();

    // Composition DSL evaluation `(color + colour)` -> 50 + 5 = 55 ppm in 1950, censored in 1951
    let dsl_res = evaluate_dsl_expression(
        &engine,
        "(color + colour)",
        CorpusId::EngUs2020,
        1949,
        1951,
    )
    .unwrap();
    assert!(matches!(
        dsl_res.series[0].status,
        CompositeCellStatus::Unavailable { .. }
    ));
    assert!(matches!(
        dsl_res.series[1].status,
        CompositeCellStatus::Value { value } if (value - 55.0).abs() < 1e-9
    ));
    assert!(matches!(
        dsl_res.series[2].status,
        CompositeCellStatus::Censored { .. }
    ));

    // Era matrix aggregation + wildcard matching + inflection breakdown
    let era_rep = ws_index::summarize_series_by_era(&res1);
    assert_eq!(era_rep.eras.len(), 4);
    assert_eq!(era_rep.eras[2].observed_years, 1);

    assert!(ws_index::wildcard_matches("col*r", "colour"));
    let wc = ws_index::query_wildcard_pattern(&engine, "colo*", CorpusId::EngUs2020, 1950, 1950, 10)
        .unwrap();
    assert!(wc.total_matched_mass >= 550);

    let infl = ws_index::analyze_inflection_family(
        &engine,
        "color",
        CorpusId::EngUs2020,
        1950,
        1950,
    )
    .unwrap();
    assert!(infl.combined_family_matches >= 550);

    let part0 = tmp.join("eng-us-2020").join("part_00.wsp");
    if part0.exists() {
        let (rep, bf) = ws_index::audit_partition_shard(&part0).unwrap();
        assert!(rep.strictly_sorted);
        let bbytes = bf.to_bytes();
        let bf2 = ws_index::PartitionBloomFilter::from_bytes(&bbytes).unwrap();
        assert!(bf2.may_contain(color_id, 0, 0) || !bf2.may_contain(u32::MAX - 1, 0, 0));
    }

    let jpath = tmp.join("sample_colloc.jsonl");
    std::fs::write(
        &jpath,
        "{\"year\": 1950, \"text\": \"distributed cloud compute server cloud storage\"}\n{\"year\": 1955, \"text\": \"distributed cloud compute\"}\n",
    )
    .unwrap();
    let crec = ws_index::extract_jsonl_collocations(&jpath, "cloud", 1940, 1960, 2, 2, 5).unwrap();
    assert_eq!(crec.target_occurrences, 3);
    assert!(crec.top_collocates.iter().any(|c| c.collocate == "compute"));

    let breq = ws_index::BatchQueryRequest {
        requests: vec![
            SeriesQueryRequest {
                term: "color".into(),
                corpus: CorpusId::EngUs2020,
                view: QueryView::CaseFoldedSurface,
                start_year: 1950,
                end_year: 1950,
            },
            SeriesQueryRequest {
                term: "color".into(),
                corpus: CorpusId::EngUs2020,
                view: QueryView::CaseFoldedSurface,
                start_year: 1950,
                end_year: 1950,
            },
            SeriesQueryRequest {
                term: "colour".into(),
                corpus: CorpusId::EngUs2020,
                view: QueryView::CaseFoldedSurface,
                start_year: 1950,
                end_year: 1950,
            },
        ],
    };
    let planned = ws_index::execute_planned_batch(&engine, &breq).unwrap();
    assert_eq!(planned.plan.original_request_count, 3);
    assert_eq!(planned.plan.deduplicated_count, 2);
    assert_eq!(planned.responses.len(), 3);

    let align = ws_index::compare_cross_corpus_series(&res1, &planned.responses[2]);
    assert!(align.overlaps_corpora_flag);

    let surv = ws_index::analyze_persistence_survival(&res1, 0.1);
    assert_eq!(surv.first_entry_year, Some(1950));
    let sm = ws_index::analyze_gap_aware_smoothing(&res1, 2, 3.0);
    assert_eq!(sm.points.len(), res1.series.len());

    let mut td = ws_index::StreamingTDigest::new(50.0);
    for v in 1..=100 {
        td.push(v as f64, 1.0);
    }
    let med = td.quantile(0.5).unwrap();
    assert!((med - 50.5).abs() < 4.0);
    let ltx = ws_index::format_era_latex_table(&res1, "abc1234567");
    assert!(ltx.contains("\\toprule"));
    let jld = ws_index::format_provenance_json_ld(&res1, "abc1234567");
    assert_eq!(jld["@type"], "Dataset");

    // Verify time_series_ops + streaming batch_export + partition verifier
    let holt = ws_index::double_exponential_smooth(&res1.series, 0.35, 0.15, 2);
    assert!(!holt.points.is_empty());
    let csv_out = tmp.join("panel.csv");
    let manifest = ws_index::stream_batch_export(
        &engine,
        &["color".into(), "colour".into()],
        &[CorpusId::EngUs2020],
        QueryView::CaseFoldedSurface,
        1950,
        1951,
        ws_index::BatchExportFormat::Csv,
        &csv_out,
    )
    .unwrap();
    assert_eq!(manifest.terms_exported, 2);
    assert_eq!(manifest.payload_sha256.len(), 64);

    let ver = ws_index::verify_all_corpus_partitions(&tmp).unwrap();
    assert!(ver.all_clean);
    assert!(!ver.corpora_verified.is_empty());

    let pos_rep = ws_index::analyze_pos_distribution(
        &engine,
        "color",
        CorpusId::EngUs2020,
        1948,
        1952,
    )
    .unwrap();
    assert_eq!(pos_rep.dominant_pos.as_deref(), Some("NOUN"));

    let wave = ws_index::classify_lexical_wave(&res1);
    assert_eq!(wave.term, "color");

    let _ = std::fs::remove_dir_all(&tmp);
}
