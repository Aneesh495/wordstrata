use serde::{Deserialize, Serialize};
use ws_core::{normalize_ngram, NormalizationReport, Result, WordstrataError, Year};

/// Single row parsed from Google Books Ngram Version 2 (`20120701`) or Version 1 (`20090715`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VintageNgramRow {
    pub norm: NormalizationReport,
    pub year: i16,
    pub match_count: u64,
    pub page_count: Option<u64>,
    pub volume_count: u64,
    pub version_tag: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VintageParseMetrics {
    pub lines_read: u64,
    pub rows_parsed: u64,
    pub malformed_lines: u64,
    pub out_of_range_years: u64,
}

/// Parses one line of Google Books Ngram Version 2 (`20120701`):
/// `ngram TAB year TAB match_count TAB volume_count`
pub fn parse_v2_line(line: &str, metrics: &mut VintageParseMetrics) -> Result<VintageNgramRow> {
    metrics.lines_read += 1;
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let parts: Vec<&str> = trimmed.split('\t').collect();
    if parts.len() != 4 {
        metrics.malformed_lines += 1;
        return Err(WordstrataError::MalformedRecord(format!(
            "expected 4 tab-separated fields in v2 line, got {}",
            parts.len()
        )));
    }
    let y_raw: i32 = parts[1].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v2 year '{}'", parts[1]))
    })?;
    let Ok(year) = Year::new(y_raw) else {
        metrics.out_of_range_years += 1;
        return Err(WordstrataError::InvalidYear(y_raw, 1400, 2100));
    };
    let match_count: u64 = parts[2].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v2 match_count '{}'", parts[2]))
    })?;
    let volume_count: u64 = parts[3].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v2 volume_count '{}'", parts[3]))
    })?;
    metrics.rows_parsed += 1;
    Ok(VintageNgramRow {
        norm: normalize_ngram(parts[0]),
        year: year.as_i16(),
        match_count,
        page_count: None,
        volume_count,
        version_tag: "20120701".to_string(),
    })
}

/// Parses one line of Google Books Ngram Version 1 (`20090715`):
/// `ngram TAB year TAB match_count TAB page_count TAB volume_count`
pub fn parse_v1_line(line: &str, metrics: &mut VintageParseMetrics) -> Result<VintageNgramRow> {
    metrics.lines_read += 1;
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let parts: Vec<&str> = trimmed.split('\t').collect();
    if parts.len() != 5 {
        metrics.malformed_lines += 1;
        return Err(WordstrataError::MalformedRecord(format!(
            "expected 5 tab-separated fields in v1 line, got {}",
            parts.len()
        )));
    }
    let y_raw: i32 = parts[1].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v1 year '{}'", parts[1]))
    })?;
    let Ok(year) = Year::new(y_raw) else {
        metrics.out_of_range_years += 1;
        return Err(WordstrataError::InvalidYear(y_raw, 1400, 2100));
    };
    let match_count: u64 = parts[2].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v1 match_count '{}'", parts[2]))
    })?;
    let page_count: u64 = parts[3].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v1 page_count '{}'", parts[3]))
    })?;
    let volume_count: u64 = parts[4].parse().map_err(|_| {
        metrics.malformed_lines += 1;
        WordstrataError::MalformedRecord(format!("invalid v1 volume_count '{}'", parts[4]))
    })?;
    metrics.rows_parsed += 1;
    Ok(VintageNgramRow {
        norm: normalize_ngram(parts[0]),
        year: year.as_i16(),
        match_count,
        page_count: Some(page_count),
        volume_count,
        version_tag: "20090715".to_string(),
    })
}
