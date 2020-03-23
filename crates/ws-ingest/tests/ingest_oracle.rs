use flate2::write::GzEncoder;
use flate2::Compression;
use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use tar::{Builder, Header};
use ws_core::{CorpusId, WordstrataError};
use ws_ingest::{
    ingest_raw_document_set, parse_v1_line, parse_v2_line, parse_v3_line,
    recount_deterministic_sample, stream_gzip_shard, tokenize_english_text, CorpusQualityAudit,
    ExternalSorterConfig, RawDocumentInput, RunMerger, SpillRecord, StreamSourceConfig,
    V3ParseMetrics, VintageParseMetrics,
};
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
fn v3_line_parser_handles_valid_malformed_and_anomalies() {
    let mut m = V3ParseMetrics::default();
    let row = parse_v3_line("Color_NOUN\t1950,120,40\t1951,150,45\n", &mut m).unwrap();
    assert_eq!(row.norm.canonical_folded, "color");
    assert_eq!(row.points.len(), 2);
    assert_eq!(m.pos_tagged_rows, 1);

    // Malformed triple must fail cleanly and increment malformed_lines
    assert!(parse_v3_line("bad\t1950,12\n", &mut m).is_err());
    assert_eq!(m.malformed_lines, 1);

    // Volume > match anomaly flagged explicitly
    let anom = parse_v3_line("glitch\t1900,5,9\n", &mut m).unwrap();
    assert!(anom.points[0].anomaly_vol_gt_match);
    assert_eq!(m.volume_gt_match_anomalies, 1);
}

#[test]
fn streaming_gzip_and_kway_spill_merge_equivalence() {
    let wn_tgz = build_tar_gz(&[(
        "dict/index.noun",
        b"color n 1 1 @ 1 0 04956594  \ncolour n 1 1 @ 1 0 04956594  \n",
    )]);
    let sc_tgz = build_tar_gz(&[
        ("scowl-2020.12.07/final/american-words.10", b"color\n"),
        ("scowl-2020.12.07/final/british-words.10", b"colour\n"),
    ]);
    let (wn_entries, wn_sum) = parse_wordnet_tar_gz(Cursor::new(wn_tgz)).unwrap();
    let (sc_rec, pairs, sc_sum) = parse_scowl_tar_gz(Cursor::new(sc_tgz), 70).unwrap();
    let lex = build_harmonized_lexicon(&wn_entries, wn_sum, &sc_rec, pairs, sc_sum);

    // Create a local .gz file simulating two shards / case variants
    let tmp_dir = std::env::temp_dir().join("ws_ingest_test_spill");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let gz_path = tmp_dir.join("shard_0.gz");
    {
        let mut gz = GzEncoder::new(std::fs::File::create(&gz_path).unwrap(), Compression::default());
        gz.write_all(b"Color\t1920,10,5\t1921,20,8\ncolor\t1920,30,15\ncolor_NOUN\t1920,25,12\nunknownword\t1920,99,40\n")
            .unwrap();
        gz.finish().unwrap();
    }

    // Force multi-run disk spill with tiny in-memory limit = 2
    let mut merger = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 2,
        max_spill_bytes: 1_000_000,
        spill_dir: tmp_dir.join("runs"),
    })
    .unwrap();

    let stats = stream_gzip_shard(
        gz_path.to_str().unwrap(),
        &lex,
        &BTreeMap::new(),
        &mut merger,
        &StreamSourceConfig {
            chunk_hash_size_bytes: 4096,
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(stats.matched_lexicon_rows, 3);
    assert_eq!(stats.skipped_unmatched_rows, 1);
    assert!(!stats.chunk_hashes.is_empty());
    assert!(merger.run_count() >= 1);

    let mut merged = Vec::new();
    merger
        .merge_into(|entry| {
            merged.push(entry);
            Ok(())
        })
        .unwrap();

    // Verify case-folded untagged sum for 1920 is 10 + 30 = 40, while strict lowercase is 30,
    // and color_NOUN stays segregated in pos_code=1 with match_count=25!
    let color_id = lex.lookup_exact("color").unwrap().id.0;
    let folded_1920 = merged
        .iter()
        .find(|e| e.lexeme_id == color_id && e.pos_code == 0 && e.case_exact == 0 && e.year == 1920)
        .unwrap();
    assert_eq!(folded_1920.match_count, 40);
    assert_eq!(folded_1920.volume_count, 20);

    let strict_1920 = merged
        .iter()
        .find(|e| e.lexeme_id == color_id && e.pos_code == 0 && e.case_exact == 1 && e.year == 1920)
        .unwrap();
    assert_eq!(strict_1920.match_count, 30);

    let noun_1920 = merged
        .iter()
        .find(|e| e.lexeme_id == color_id && e.pos_code == 1 && e.year == 1920)
        .unwrap();
    assert_eq!(noun_1920.match_count, 25);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn spill_cap_exceeded_returns_typed_error() {
    let tmp_dir = std::env::temp_dir().join("ws_ingest_cap_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let mut merger = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 2,
        max_spill_bytes: 32, // too tiny for 2 records (64 bytes)
        spill_dir: tmp_dir.clone(),
    })
    .unwrap();
    merger
        .push(SpillRecord {
            lexeme_id: 1,
            pos_code: 0,
            case_exact: 0,
            year: 1900,
            match_count: 1,
            volume_count: 1,
            raw_surface_id: 1,
        })
        .unwrap();
    let res = merger.push(SpillRecord {
        lexeme_id: 2,
        pos_code: 0,
        case_exact: 0,
        year: 1900,
        match_count: 1,
        volume_count: 1,
        raw_surface_id: 2,
    });
    assert!(matches!(res, Err(WordstrataError::StorageBudgetExceeded { .. })));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn raw_tokenizer_and_deterministic_recount_oracle() {
    let mut c = 0;
    let mut p = 0;
    let toks = tokenize_english_text("We don't ignore the nation's well-being!", &mut c, &mut p);
    assert_eq!(toks, vec!["we", "do", "not", "ignore", "the", "nation", "'s", "well-being"]);
    assert_eq!(c, 1);
    assert_eq!(p, 1);

    let docs = vec![
        RawDocumentInput {
            doc_id: "d1".into(),
            year: 1961,
            genre: "editorial".into(),
            text: "Freedom and liberty endure.".into(),
        },
        RawDocumentInput {
            doc_id: "d2".into(),
            year: 1961,
            genre: "press".into(),
            text: "Freedom requires civic courage.".into(),
        },
    ];
    let counts = ingest_raw_document_set(CorpusId::Brown1961, &docs);
    assert_eq!(counts.denominators[&1961].volume_count, 2);
    assert_eq!(counts.unigram_counts["freedom"][&1961], (2, 2));
    assert_eq!(counts.unigram_counts["liberty"][&1961], (1, 1));

    let recount = recount_deterministic_sample(CorpusId::Brown1961, &docs, 1);
    assert!(recount.exact_match);
    assert_eq!(recount.expected_tokens, counts.stats.total_tokens);

    // Vintage v1 & v2 parsers + quality audit
    let mut vm = VintageParseMetrics::default();
    let v2 = parse_v2_line("circumvallate\t1978\t335\t91\n", &mut vm).unwrap();
    assert_eq!(v2.match_count, 335);
    assert_eq!(v2.volume_count, 91);
    let v1 = parse_v1_line("analysis\t1991\t10\t5\t2\n", &mut vm).unwrap();
    assert_eq!(v1.page_count, Some(5));

    let mut m3 = V3ParseMetrics::default();
    let r3 = parse_v3_line("test\t1950,2000,2\n", &mut m3).unwrap();
    let mut qa = CorpusQualityAudit::default();
    qa.observe_row(&r3);
    assert_eq!(qa.extreme_concentration_rows, 1);

    let mut mg = ws_ingest::MisraGriesSketch::new(8);
    mg.observe("zzyzx", 500);
    mg.observe("neologism", 350);
    for idx in 0..20 {
        mg.observe(&format!("noise_{idx}"), 5);
    }
    let top = mg.top_k(2);
    assert_eq!(top[0].surface, "zzyzx");
    assert!(top[0].upper_bound_count >= top[0].lower_bound_count);

    let mut man = ws_ingest::RangeResumeManifest::plan("https://example.org/shard.gz", 2500, 1024, Some("etag-1".into()));
    assert_eq!(man.segments.len(), 3);
    assert_eq!(man.range_header(1).as_deref(), Some("bytes=1024-2047"));
    man.record_segment_bytes(0, &vec![7u8; 1024], Some("etag-1")).unwrap();
    assert_eq!(man.pending_indices(), vec![1, 2]);
    assert!(man.record_segment_bytes(1, &vec![7u8; 1024], Some("etag-wrong")).is_err());

    let mut acc = ws_ingest::ShardIntegrityAccumulator::new();
    acc.observe_row(&r3);
    let irep = acc.finish();
    assert_eq!(irep.rows_inspected, 1);
    assert_eq!(irep.high_concentration_rows, 1);

    let mut old_den = std::collections::BTreeMap::new();
    old_den.insert(1900i16, 1_000_000u64);
    old_den.insert(1950i16, 2_000_000u64);
    let mut new_pts = std::collections::BTreeMap::new();
    new_pts.insert(1900i16, (25u64, 5u64));
    new_pts.insert(1950i16, (200u64, 50u64));
    let vrep = ws_ingest::compare_corpus_vintages(
        "test",
        &[
            parse_v2_line("test\t1900\t50\t10", &mut vm).unwrap(),
            parse_v2_line("test\t1950\t100\t25", &mut vm).unwrap(),
        ],
        &old_den,
        &new_pts,
        &old_den,
        40,
    );
    assert_eq!(vrep.censoring_gained_in_new, 1);
    assert_eq!(vrep.overlapping_years, 1);

    let sty_tmp = std::env::temp_dir().join("ws_stylometry_test.jsonl");
    std::fs::write(
        &sty_tmp,
        "{\"year\": 1922, \"text\": \"Civic renewal demands steady civic discipline.\"}\n{\"year\": 1928, \"text\": \"Economic reform follows civic trust.\"}\n",
    )
    .unwrap();
    let decs = ws_ingest::profile_jsonl_stylometry_by_decade(&sty_tmp).unwrap();
    assert_eq!(decs.len(), 1);
    assert_eq!(decs[0].decade, 1920);
    assert!(decs[0].yules_k > 0.0);
    let _ = std::fs::remove_file(&sty_tmp);

    let rcfg = ws_ingest::RetryScheduleConfig::default();
    assert!(rcfg.backoff_delay_ms(1, 7) >= 400);
    let mut tb = ws_ingest::TokenBucketPacer::new(2.0, 1.0);
    assert!(tb.try_acquire(1.0));
    assert!(tb.try_acquire(1.0));
    assert!(!tb.try_acquire(1.0));

    let mut v3m = ws_ingest::V3ParseMetrics::default();
    let clean_row = parse_v3_line("freedom\t1950,200,50\t1960,250,60", &mut v3m).unwrap();
    let mut val = ws_ingest::NgramStreamValidator::default();
    assert!(val.validate_row(&clean_row));
    let mut bad = clean_row.clone();
    bad.points.push(ws_ingest::V3YearPoint {
        year: 1850,
        match_count: 100,
        volume_count: 0,
        anomaly_vol_gt_match: false,
    });
    assert!(!val.validate_row(&bad));
    let vsum = val.finish();
    assert_eq!(vsum.rows_validated, 2);
    assert_eq!(vsum.rows_flagged, 1);
    assert_eq!(vsum.violations.non_monotonic_years, 1);
    assert_eq!(vsum.violations.zero_volume_with_matches, 1);
}
