//! Annotated historical corpus/print timeline catalog for break attribution.

use serde::{Deserialize, Serialize};

/// Historical publishing, orthographic, or digitization transition event used to contextualize
/// detected statistical regime changes and structural breaks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoricalPrintEvent {
    pub year: i16,
    pub end_year: Option<i16>,
    pub category: &'static str,
    pub title: &'static str,
    pub lexical_impact_note: &'static str,
}

const PRINT_TIMELINE_EVENTS: &[HistoricalPrintEvent] = &[
    HistoricalPrintEvent {
        year: 1795,
        end_year: Some(1830),
        category: "typography_ocr",
        title: "Long-s (medial f/s) typography transition",
        lexical_impact_note: "Rapid typographical abandonment of medial long-s causes artificial surge in normal 's' and collapse in 'f' OCR misreads across 1800-1835 scans.",
    },
    HistoricalPrintEvent {
        year: 1806,
        end_year: None,
        category: "orthography",
        title: "Noah Webster Compendious Dictionary (US spelling reform)",
        lexical_impact_note: "Codifies American -or, -er, -ize preferences separating eng-us from eng-gb norms.",
    },
    HistoricalPrintEvent {
        year: 1828,
        end_year: None,
        category: "orthography",
        title: "An American Dictionary of the English Language",
        lexical_impact_note: "Standardizes US institutional orthography across American textbook and legal publishing.",
    },
    HistoricalPrintEvent {
        year: 1857,
        end_year: Some(1884),
        category: "lexicography",
        title: "Oxford English Dictionary (First Fascicles launched 1884)",
        lexical_impact_note: "Codifies British scholarly lexical inventory and hyphenation conventions.",
    },
    HistoricalPrintEvent {
        year: 1914,
        end_year: Some(1918),
        category: "historical_shock",
        title: "World War I mobilization print shift",
        lexical_impact_note: "Sharp decline in humanities monograph volume and spike in geopolitical/military vocabulary.",
    },
    HistoricalPrintEvent {
        year: 1929,
        end_year: Some(1939),
        category: "macro_corpus",
        title: "Great Depression publishing contraction",
        lexical_impact_note: "Shifts US/GB denominator growth and shifts topical mix toward economics and state policy.",
    },
    HistoricalPrintEvent {
        year: 1939,
        end_year: Some(1945),
        category: "historical_shock",
        title: "World War II publishing disruption",
        lexical_impact_note: "Paper rationing alters European output ratio relative to North American imprints.",
    },
    HistoricalPrintEvent {
        year: 1957,
        end_year: Some(1969),
        category: "science_expansion",
        title: "Post-Sputnik STEM academic monograph boom",
        lexical_impact_note: "Rapid genre-composition expansion of technical, computing, and scientific nomenclature.",
    },
    HistoricalPrintEvent {
        year: 1989,
        end_year: Some(2000),
        category: "technology",
        title: "Personal computing & early Web diffusion",
        lexical_impact_note: "Accompanies inflection points across software, network, and cyber-prefixed neologisms.",
    },
    HistoricalPrintEvent {
        year: 2004,
        end_year: Some(2009),
        category: "corpus_artifact",
        title: "Google Books mass library scanning ramp",
        lexical_impact_note: "High post-2000 academic monograph volume share shifts Google Books v3 aggregate rates.",
    },
];

/// Returns all registered print-history timeline events sorted chronologically.
pub fn all_print_events() -> &'static [HistoricalPrintEvent] {
    PRINT_TIMELINE_EVENTS
}

/// Finds historical timeline events overlapping or within `tolerance_years` of `target_year`.
pub fn match_events_near_year(
    target_year: i16,
    tolerance_years: i16,
) -> Vec<&'static HistoricalPrintEvent> {
    let tol = tolerance_years.max(0);
    PRINT_TIMELINE_EVENTS
        .iter()
        .filter(|ev| {
            let end_y = ev.end_year.unwrap_or(ev.year);
            target_year >= ev.year.saturating_sub(tol) && target_year <= end_y.saturating_add(tol)
        })
        .collect()
}
