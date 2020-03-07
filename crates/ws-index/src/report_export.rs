//! Multi-format tabular and academic publication exporters (LaTeX booktabs & JSON-LD).

use crate::engine::SeriesQueryResponse;
use crate::era_matrix::summarize_series_by_era;
use ws_core::ObservationStatus;

/// Formats broad era summaries into a LaTeX `booktabs` tabular table, strictly keeping
/// Censored (<=40) and Unavailable years distinct from Observed summary rows.
pub fn format_era_latex_table(resp: &SeriesQueryResponse, lexicon_sha: &str) -> String {
    let report = summarize_series_by_era(resp);
    let mut lines = vec![
        String::from("\\begin{table}[htbp]"),
        String::from("\\centering"),
        format!(
            "\\caption{{Historical era summary for \\texttt{{{}}} in \\texttt{{{}}} (Lexicon \\texttt{{{}}})}}",
            resp.canonical_term.replace('_', "\\_"),
            resp.corpus.as_str(),
            &lexicon_sha[..lexicon_sha.len().min(10)]
        ),
        String::from("\\begin{tabular}{lrrrrrr}"),
        String::from("\\toprule"),
        String::from("Era & Obs Yrs & Cens ($\\le 40$) & Unavail & Mean PPM & Median PPM & Peak PPM (Year) \\\\"),
        String::from("\\midrule"),
    ];
    for era in &report.eras {
        let mean_s = era
            .mean_observed_ppm
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| String::from("--"));
        let med_s = era
            .median_observed_ppm
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| String::from("--"));
        let peak_s = match (era.peak_ppm, era.peak_year) {
            (Some(p), Some(y)) => format!("{p:.3} ({y})"),
            _ => String::from("--"),
        };
        lines.push(format!(
            "{} & {} & {} & {} & {} & {} & {} \\\\",
            era.label,
            era.observed_years,
            era.censored_years,
            era.unavailable_years,
            mean_s,
            med_s,
            peak_s
        ));
    }
    lines.push(String::from("\\bottomrule"));
    lines.push(String::from("\\end{tabular}"));
    lines.push(String::from("\\end{table}"));
    lines.join("\n")
}

/// Emits self-describing JSON-LD dataset provenance bundle embedding DCAT/Schema.org metadata.
pub fn format_provenance_json_ld(resp: &SeriesQueryResponse, lexicon_sha: &str) -> serde_json::Value {
    let obs_rows: Vec<serde_json::Value> = resp
        .series
        .iter()
        .map(|row| {
            let (status_tag, val, bound) = match &row.status {
                ObservationStatus::Observed { ppm, .. } => ("Observed", Some(*ppm), None),
                ObservationStatus::MeasurableZero { .. } => ("MeasurableZero", Some(0.0), None),
                ObservationStatus::CensoredBelowThreshold {
                    upper_bound_ppm, ..
                } => ("CensoredBelowThreshold", None, *upper_bound_ppm),
                ObservationStatus::Unavailable { reason } => (
                    match reason {
                        ws_core::UnavailabilityReason::YearOutsideCorpusSpan => "UnavailableSpan",
                        _ => "UnavailablePartition",
                    },
                    None,
                    None,
                ),
            };
            serde_json::json!({
                "year": row.year,
                "observabilityState": status_tag,
                "ppm": val,
                "censorUpperBoundPpm": bound,
            })
        })
        .collect();

    serde_json::json!({
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": format!("Wordstrata Diachronic Trajectory: {}", resp.canonical_term),
        "version": resp.corpus_version,
        "lexiconSha256": lexicon_sha,
        "corpusIdentifier": resp.corpus,
        "partitionComplete": resp.partition_complete,
        "censoringFloorRule": "Every CensoredBelowThreshold point reflects <=40 raw matches and is never coerced to zero.",
        "summary": resp.summary,
        "observations": obs_rows,
    })
}
