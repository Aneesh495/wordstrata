use flate2::write::GzEncoder;
use flate2::Compression;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Write};
use tar::{Builder, Header};
use ws_core::{parse_total_counts_text, CorpusId};
use ws_index::{build_corpus_index_from_merger, SeriesQueryRequest, WordstrataEngine};
use ws_ingest::{stream_gzip_shard, ExternalSorterConfig, RunMerger, StreamSourceConfig};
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
fn crash_resume_checkpoint_matches_uninterrupted_index_exactly() {
    let wn_tgz = build_tar_gz(&[(
        "dict/index.noun",
        b"freedom n 1 1 @ 1 0 04956594  \nscience n 1 1 @ 1 0 05999797  \n",
    )]);
    let sc_tgz = build_tar_gz(&[("scowl-2020.12.07/final/english-words.10", b"freedom\nscience\n")]);
    let (wn_entries, wn_sum) = parse_wordnet_tar_gz(Cursor::new(wn_tgz)).unwrap();
    let (sc_rec, pairs, sc_sum) = parse_scowl_tar_gz(Cursor::new(sc_tgz), 70).unwrap();
    let lex = build_harmonized_lexicon(&wn_entries, wn_sum, &sc_rec, pairs, sc_sum);

    let tmp = std::env::temp_dir().join("ws_cli_recovery_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    lex.save_wslx(&tmp.join("lexicon.wslx")).unwrap();

    let shard0 = tmp.join("s0.gz");
    let shard1 = tmp.join("s1.gz");
    {
        let mut g0 = GzEncoder::new(std::fs::File::create(&shard0).unwrap(), Compression::default());
        g0.write_all(b"freedom\t1900,100,20\t1910,200,30\n").unwrap();
        g0.finish().unwrap();
        let mut g1 = GzEncoder::new(std::fs::File::create(&shard1).unwrap(), Compression::default());
        g1.write_all(b"freedom\t1910,50,10\nscience\t1900,80,15\n").unwrap();
        g1.finish().unwrap();
    }

    let denoms = parse_total_counts_text("1900,1000000,1000,100\t1910,2000000,2000,200\n").unwrap();
    let cfg = StreamSourceConfig::default();

    // Run A: uninterrupted single merger
    let mut m_full = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 2,
        max_spill_bytes: 1_000_000,
        spill_dir: tmp.join("spill_a"),
    })
    .unwrap();
    stream_gzip_shard(shard0.to_str().unwrap(), &lex, &BTreeMap::new(), &mut m_full, &cfg).unwrap();
    stream_gzip_shard(shard1.to_str().unwrap(), &lex, &BTreeMap::new(), &mut m_full, &cfg).unwrap();

    let mut orders = BTreeSet::new();
    orders.insert(1);
    let mut comp = BTreeMap::new();
    comp.insert(1, true);

    let dir_a = tmp.join("idx_a");
    std::fs::copy(tmp.join("lexicon.wslx"), dir_a.join("lexicon.wslx")).ok();
    std::fs::create_dir_all(&dir_a).unwrap();
    lex.save_wslx(&dir_a.join("lexicon.wslx")).unwrap();
    let meta_a = build_corpus_index_from_merger(
        CorpusId::EngGb2020,
        "v3-test",
        "CC-BY-3.0",
        "run-a",
        &lex,
        denoms.clone(),
        orders.clone(),
        comp.clone(),
        Vec::new(),
        BTreeMap::new(),
        m_full,
        &dir_a.join("eng-gb-2020"),
    )
    .unwrap();

    // Run B: interrupt after shard 0, preserve runs, then resume with shard 1
    let mut m_part1 = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 2,
        max_spill_bytes: 1_000_000,
        spill_dir: tmp.join("spill_b"),
    })
    .unwrap();
    stream_gzip_shard(shard0.to_str().unwrap(), &lex, &BTreeMap::new(), &mut m_part1, &cfg).unwrap();
    let saved_runs = m_part1.flush_and_preserve_runs().unwrap();

    let mut m_resume = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 2,
        max_spill_bytes: 1_000_000,
        spill_dir: tmp.join("spill_b_resume"),
    })
    .unwrap();
    m_resume.attach_existing_runs(saved_runs).unwrap();
    stream_gzip_shard(shard1.to_str().unwrap(), &lex, &BTreeMap::new(), &mut m_resume, &cfg).unwrap();

    let dir_b = tmp.join("idx_b");
    std::fs::create_dir_all(&dir_b).unwrap();
    lex.save_wslx(&dir_b.join("lexicon.wslx")).unwrap();
    let meta_b = build_corpus_index_from_merger(
        CorpusId::EngGb2020,
        "v3-test",
        "CC-BY-3.0",
        "run-b",
        &lex,
        denoms,
        orders,
        comp,
        Vec::new(),
        BTreeMap::new(),
        m_resume,
        &dir_b.join("eng-gb-2020"),
    )
    .unwrap();

    assert_eq!(meta_a.total_observations, meta_b.total_observations);
    assert_eq!(meta_a.total_distinct_series, meta_b.total_distinct_series);

    let eng_a = WordstrataEngine::open(&dir_a, 8 * 1024 * 1024).unwrap();
    let eng_b = WordstrataEngine::open(&dir_b, 8 * 1024 * 1024).unwrap();
    let qa = eng_a
        .query_series(&SeriesQueryRequest {
            term: "freedom".into(),
            corpus: CorpusId::EngGb2020,
            view: ws_core::QueryView::CaseFoldedSurface,
            start_year: 1900,
            end_year: 1910,
        })
        .unwrap();
    let qb = eng_b
        .query_series(&SeriesQueryRequest {
            term: "freedom".into(),
            corpus: CorpusId::EngGb2020,
            view: ws_core::QueryView::CaseFoldedSurface,
            start_year: 1900,
            end_year: 1910,
        })
        .unwrap();
    assert_eq!(qa.series, qb.series);

    let _ = std::fs::remove_dir_all(&tmp);
}
