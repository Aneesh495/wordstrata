use crate::error::{Result, WordstrataError};
use crate::types::{CorpusId, DenominatorRow, QueryView, Year};
use std::collections::BTreeMap;

/// Parses Google Books Ngram `totalcounts-1` text format (`\tyear,match,page,volume\t...`).
pub fn parse_total_counts_text(raw: &str) -> Result<BTreeMap<i16, DenominatorRow>> {
    let mut map = BTreeMap::new();
    for field in raw.split(|c: char| c == '\t' || c == '\n' || c == '\r') {
        let trimmed = field.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split(',');
        let y_str = parts
            .next()
            .ok_or_else(|| WordstrataError::MalformedRecord(trimmed.to_string()))?;
        let m_str = parts
            .next()
            .ok_or_else(|| WordstrataError::MalformedRecord(trimmed.to_string()))?;
        let p_str = parts
            .next()
            .ok_or_else(|| WordstrataError::MalformedRecord(trimmed.to_string()))?;
        let v_str = parts
            .next()
            .ok_or_else(|| WordstrataError::MalformedRecord(trimmed.to_string()))?;
        if parts.next().is_some() {
            return Err(WordstrataError::MalformedRecord(format!(
                "extra comma fields in totalcounts: {trimmed}"
            )));
        }
        let year_num: i32 = y_str.parse().map_err(|_| {
            WordstrataError::MalformedRecord(format!("invalid totalcounts year: {y_str}"))
        })?;
        let year = Year::new(year_num)?;
        let match_count: u64 = m_str.parse().map_err(|_| {
            WordstrataError::MalformedRecord(format!("invalid totalcounts match_count: {m_str}"))
        })?;
        let page_count: u64 = p_str.parse().map_err(|_| {
            WordstrataError::MalformedRecord(format!("invalid totalcounts page_count: {p_str}"))
        })?;
        let volume_count: u64 = v_str.parse().map_err(|_| {
            WordstrataError::MalformedRecord(format!("invalid totalcounts volume_count: {v_str}"))
        })?;
        map.insert(
            year.as_i16(),
            DenominatorRow {
                year,
                match_count,
                page_count,
                volume_count,
            },
        );
    }
    Ok(map)
}

/// Normalized frequency in occurrences per million tokens (`ppm`).
pub fn compute_ppm(match_count: u64, denom: &DenominatorRow) -> Result<f64> {
    if denom.match_count == 0 {
        return Err(WordstrataError::DenominatorMissing {
            corpus: "unknown".to_string(),
            year: denom.year.as_i16(),
        });
    }
    Ok((match_count as f64 / denom.match_count as f64) * 1_000_000.0)
}

/// Normalized volume/document rate per million volumes in that corpus-year.
pub fn compute_doc_rate_ppm(volume_count: u64, denom: &DenominatorRow) -> Option<f64> {
    if denom.volume_count == 0 {
        return None;
    }
    Some((volume_count as f64 / denom.volume_count as f64) * 1_000_000.0)
}

/// Upper bound in `ppm` implied by Google Books Ngram's >40 corpus-wide threshold.
/// Uses the year's total token denominator as a conservative single-year upper bound.
pub fn censoring_upper_bound_ppm(floor: u64, denom: &DenominatorRow) -> Option<f64> {
    if denom.match_count == 0 {
        return None;
    }
    Some((floor as f64 / denom.match_count as f64) * 1_000_000.0)
}

/// Ratio of token matches to distinct volumes (captures burstiness / author concentration).
pub fn volume_match_ratio(match_count: u64, volume_count: u64) -> Option<f64> {
    if volume_count == 0 {
        return None;
    }
    Some(match_count as f64 / volume_count as f64)
}

/// Guards against combining tagged POS rows with untagged surface rows in any sum.
pub fn ensure_no_pos_double_count(views: &[QueryView]) -> Result<()> {
    let has_pos = views.iter().any(|v| matches!(v, QueryView::PosTagged(_)));
    let has_untagged = views.iter().any(|v| {
        matches!(
            v,
            QueryView::StrictSurface | QueryView::CaseFoldedSurface | QueryView::InflectionFamily
        )
    });
    if has_pos && has_untagged {
        return Err(WordstrataError::DoubleCountPosAttempt);
    }
    Ok(())
}

/// Guards against treating overlapping Google Books subcorpora as independent or additive.
pub fn ensure_disjoint_corpora(corpora: &[CorpusId]) -> Result<()> {
    for (i, a) in corpora.iter().enumerate() {
        for b in corpora.iter().skip(i + 1) {
            if a.overlaps_with(*b) {
                return Err(WordstrataError::OverlappingCorpora(
                    a.as_str().to_string(),
                    b.as_str().to_string(),
                ));
            }
        }
    }
    Ok(())
}
