use serde::{Deserialize, Serialize};
use ws_core::{normalize_ngram, NormalizationReport, PosTag, Result, WordstrataError, Year};

/// Single `(year, match_count, volume_count)` triple inside a v3 (`20200217`) ngram row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct V3YearPoint {
    pub year: i16,
    pub match_count: u64,
    pub volume_count: u64,
    pub anomaly_vol_gt_match: bool,
}

/// Parsed Google Books Ngram v3 row containing normalized surface metadata and annual counts.
#[derive(Debug, Clone)]
pub struct ParsedV3Row {
    pub norm: NormalizationReport,
    pub points: Vec<V3YearPoint>,
    pub total_match_across_years: u64,
}

/// Cumulative counters captured while streaming v3 shards.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V3ParseMetrics {
    pub lines_read: u64,
    pub rows_parsed: u64,
    pub year_points_parsed: u64,
    pub malformed_lines: u64,
    pub skipped_out_of_range_years: u64,
    pub volume_gt_match_anomalies: u64,
    pub pos_tagged_rows: u64,
    pub untagged_rows: u64,
    pub min_year_seen: Option<i16>,
    pub max_year_seen: Option<i16>,
}

/// Parses one line of Google Books Ngram Version 3 (`20200217`):
/// `ngram TAB year,match_count,volume_count TAB year,match_count,volume_count ...`
pub fn parse_v3_line(line: &str, metrics: &mut V3ParseMetrics) -> Result<ParsedV3Row> {
    metrics.lines_read += 1;
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let mut tabs = trimmed.split('\t');
    let Some(raw_ngram) = tabs.next() else {
        metrics.malformed_lines += 1;
        return Err(WordstrataError::MalformedRecord("empty v3 line".to_string()));
    };
    if raw_ngram.trim().is_empty() {
        metrics.malformed_lines += 1;
        return Err(WordstrataError::MalformedRecord(
            "missing ngram surface field".to_string(),
        ));
    }

    let norm = normalize_ngram(raw_ngram);
    if norm.pos_tag.is_some() {
        metrics.pos_tagged_rows += 1;
    } else {
        metrics.untagged_rows += 1;
    }

    let mut points = Vec::new();
    let mut total_match_across_years = 0u64;

    for field in tabs {
        if field.is_empty() {
            continue;
        }
        let mut cols = field.split(',');
        let (Some(y_s), Some(m_s), Some(v_s), None) =
            (cols.next(), cols.next(), cols.next(), cols.next())
        else {
            metrics.malformed_lines += 1;
            return Err(WordstrataError::MalformedRecord(format!(
                "invalid v3 triple '{field}' for ngram '{raw_ngram}'"
            )));
        };

        let Ok(y_raw) = y_s.parse::<i32>() else {
            metrics.malformed_lines += 1;
            return Err(WordstrataError::MalformedRecord(format!(
                "invalid year '{y_s}'"
            )));
        };
        let Ok(year) = Year::new(y_raw) else {
            metrics.skipped_out_of_range_years += 1;
            continue;
        };
        let Ok(match_count) = m_s.parse::<u64>() else {
            metrics.malformed_lines += 1;
            return Err(WordstrataError::MalformedRecord(format!(
                "invalid match_count '{m_s}'"
            )));
        };
        let Ok(volume_count) = v_s.parse::<u64>() else {
            metrics.malformed_lines += 1;
            return Err(WordstrataError::MalformedRecord(format!(
                "invalid volume_count '{v_s}'"
            )));
        };

        let anomaly = volume_count > match_count;
        if anomaly {
            metrics.volume_gt_match_anomalies += 1;
        }

        let yi = year.as_i16();
        metrics.min_year_seen = Some(metrics.min_year_seen.map_or(yi, |m| m.min(yi)));
        metrics.max_year_seen = Some(metrics.max_year_seen.map_or(yi, |m| m.max(yi)));
        total_match_across_years = total_match_across_years.saturating_add(match_count);
        points.push(V3YearPoint {
            year: yi,
            match_count,
            volume_count,
            anomaly_vol_gt_match: anomaly,
        });
        metrics.year_points_parsed += 1;
    }

    if points.is_empty() {
        metrics.malformed_lines += 1;
        return Err(WordstrataError::MalformedRecord(format!(
            "row '{raw_ngram}' contained zero valid year points"
        )));
    }

    metrics.rows_parsed += 1;
    Ok(ParsedV3Row {
        norm,
        points,
        total_match_across_years,
    })
}

/// Encodes an optional POS tag to its compact byte code (`0` = untagged).
pub fn encode_pos_code(tag: Option<PosTag>) -> u8 {
    tag.map_or(0, |t| t.code())
}
