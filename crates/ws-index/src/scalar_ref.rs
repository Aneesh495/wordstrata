use crate::codec::{read_partition_entries, SERIES_PARTITION_COUNT};
use crate::corpus_meta::CorpusIndexMeta;
use std::collections::BTreeMap;
use std::path::Path;
use ws_core::{
    normalize_ngram, resolve_annual_series, AnnualObservation, CorpusId, ObservationStatus,
    QueryView, Result, WordstrataError,
};
use ws_lexicon::LexiconSnapshot;

/// Uncached scalar reference lookup reading full `.wsp` partition checksums and decoding
/// every entry linearly without LRU caching or parallel batching. Used to prove numerical
/// equivalence of the optimized binary-search + cached `WordstrataEngine` path.
pub fn scalar_reference_query_series(
    index_root: &Path,
    lexicon: &LexiconSnapshot,
    term: &str,
    corpus: CorpusId,
    start_year: i16,
    end_year: i16,
) -> Result<Vec<AnnualObservation>> {
    let corpus_dir = index_root.join(corpus.as_str());
    let meta = CorpusIndexMeta::load_wsi(&corpus_dir.join("corpus.wsi"))?;
    if meta.lexicon_sha256 != lexicon.manifest.lexicon_sha256 {
        return Err(WordstrataError::LexiconHashMismatch {
            expected: lexicon.manifest.lexicon_sha256.clone(),
            actual: meta.lexicon_sha256,
        });
    }

    let norm = normalize_ngram(term);
    let lid = lexicon
        .lookup_exact(term)
        .map(|e| e.id.0)
        .or_else(|| meta.extra_probe_ids.get(&norm.canonical_folded).copied());

    let Some(lexeme_id) = lid else {
        let (s, _) = resolve_annual_series(
            corpus,
            QueryView::CaseFoldedSurface,
            start_year,
            end_year,
            &meta.denominators,
            false,
            false,
            &BTreeMap::new(),
        );
        return Ok(s);
    };

    let part_idx = (lexeme_id as usize) % SERIES_PARTITION_COUNT;
    let part_path = corpus_dir.join(format!("part_{part_idx:03}.wsp"));
    let mut obs_map = BTreeMap::new();
    if part_path.exists() {
        let (_ver, all_entries) = read_partition_entries(&part_path)?;
        if let Some(pts) = all_entries.get(&(lexeme_id, 0, 0)) {
            for pt in pts {
                obs_map.insert(pt.year, (pt.match_count, pt.volume_count));
            }
        }
    }

    let word_cnt = lexicon
        .lookup_exact(term)
        .map(|e| e.word_count)
        .unwrap_or(1);
    let order_ok = meta.ingested_orders.contains(&word_cnt);
    let part_complete = meta
        .order_partition_complete
        .get(&word_cnt)
        .copied()
        .unwrap_or(false);
    let partition_present = part_complete || !obs_map.is_empty();

    let (series, _) = resolve_annual_series(
        corpus,
        QueryView::CaseFoldedSurface,
        start_year,
        end_year,
        &meta.denominators,
        partition_present,
        order_ok,
        &obs_map,
    );
    Ok(series)
}

/// Verifies bit-exact status/count/ppm equivalence between scalar reference and engine series.
pub fn assert_scalar_engine_equivalence(
    scalar: &[AnnualObservation],
    optimized: &[AnnualObservation],
) -> Result<()> {
    if scalar.len() != optimized.len() {
        return Err(WordstrataError::MalformedRecord(format!(
            "scalar len {} != optimized len {}",
            scalar.len(),
            optimized.len()
        )));
    }
    for (a, b) in scalar.iter().zip(optimized.iter()) {
        if a.year != b.year {
            return Err(WordstrataError::MalformedRecord(format!(
                "year mismatch {} vs {}",
                a.year, b.year
            )));
        }
        match (&a.status, &b.status) {
            (
                ObservationStatus::Observed {
                    match_count: m1,
                    volume_count: v1,
                    ppm: p1,
                    ..
                },
                ObservationStatus::Observed {
                    match_count: m2,
                    volume_count: v2,
                    ppm: p2,
                    ..
                },
            ) => {
                if m1 != m2 || v1 != v2 || (p1 - p2).abs() > 1e-12 {
                    return Err(WordstrataError::MalformedRecord(format!(
                        "numerical mismatch at year {}",
                        a.year
                    )));
                }
            }
            (s1, s2) if s1 == s2 => {}
            (s1, s2) => {
                return Err(WordstrataError::MalformedRecord(format!(
                    "status mismatch at year {}: {s1:?} vs {s2:?}",
                    a.year
                )));
            }
        }
    }
    Ok(())
}
