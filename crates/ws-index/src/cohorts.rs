//! Native Kaplan-Meier survival and censoring-hazard analyzer over lexical trajectories.

use crate::engine::SeriesQueryResponse;
use serde::{Deserialize, Serialize};
use ws_core::ObservationStatus;

/// Kaplan-Meier lexical observability persistence point at calendar duration `duration_years`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurvivalStep {
    pub year: i16,
    pub duration_years: usize,
    pub survival_prob: f64,
    pub cumulative_hazard: f64,
    pub event_occurred: bool,
    pub right_censored: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortSurvivalSummary {
    pub term: String,
    pub threshold_ppm: f64,
    pub first_entry_year: Option<i16>,
    pub longest_active_spell_years: usize,
    pub active_spells_count: usize,
    pub total_observed_years: usize,
    pub censored_transition_years: usize,
    pub final_survival_prob: f64,
    pub steps: Vec<SurvivalStep>,
}

/// Evaluates how persistently a lexical trajectory sustains prevalence `>= threshold_ppm`,
/// treating `CensoredBelowThreshold` and `Unavailable` gaps as explicit censoring events.
pub fn analyze_persistence_survival(
    resp: &SeriesQueryResponse,
    threshold_ppm: f64,
) -> CohortSurvivalSummary {
    let mut first_entry: Option<i16> = None;
    let mut in_spell = false;
    let mut cur_spell_len = 0usize;
    let mut longest_spell = 0usize;
    let mut spell_count = 0usize;
    let mut obs_years = 0usize;
    let mut cens_transitions = 0usize;

    let mut steps = Vec::new();
    let mut surv = 1.0f64;
    let mut cum_haz = 0.0f64;
    let total_rows = resp.series.len().max(1);

    for (idx, row) in resp.series.iter().enumerate() {
        let mut active = false;
        let mut drop_below = false;
        let mut censored_gap = false;

        match &row.status {
            ObservationStatus::Observed { ppm, .. } => {
                obs_years += 1;
                if *ppm >= threshold_ppm {
                    active = true;
                } else {
                    drop_below = true;
                }
            }
            ObservationStatus::MeasurableZero { .. } => {
                drop_below = true;
            }
            ObservationStatus::CensoredBelowThreshold { .. } => {
                censored_gap = true;
                if in_spell {
                    cens_transitions += 1;
                }
            }
            ObservationStatus::Unavailable { .. } => {
                censored_gap = true;
            }
        }

        if active {
            if first_entry.is_none() {
                first_entry = Some(row.year);
            }
            if !in_spell {
                in_spell = true;
                spell_count += 1;
                cur_spell_len = 1;
            } else {
                cur_spell_len += 1;
            }
            longest_spell = longest_spell.max(cur_spell_len);
        } else if in_spell {
            in_spell = false;
            cur_spell_len = 0;
        }

        if first_entry.is_some() {
            let at_risk = (total_rows - idx).max(1) as f64;
            let ev = drop_below;
            if ev {
                let d_haz = 1.0 / at_risk;
                surv *= 1.0 - d_haz;
                cum_haz += d_haz;
            }
            steps.push(SurvivalStep {
                year: row.year,
                duration_years: steps.len() + 1,
                survival_prob: surv,
                cumulative_hazard: cum_haz,
                event_occurred: ev,
                right_censored: censored_gap,
            });
        }
    }

    CohortSurvivalSummary {
        term: resp.canonical_term.clone(),
        threshold_ppm,
        first_entry_year: first_entry,
        longest_active_spell_years: longest_spell,
        active_spells_count: spell_count,
        total_observed_years: obs_years,
        censored_transition_years: cens_transitions,
        final_survival_prob: surv,
        steps,
    }
}
