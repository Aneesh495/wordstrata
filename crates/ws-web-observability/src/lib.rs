//! Bounded local-only browser presentation of the native observability algebra.
//! All counts in the interactive experiment are explicit synthetic fixtures.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Mutex;
use ws_core::{
    resolve_annual_series, types::{CorpusId, DenominatorRow, QueryView, Year},
    units::ensure_disjoint_corpora,
};

static OUTPUT: Mutex<String> = Mutex::new(String::new());

pub fn experiment(raw: bool, ingested: bool, order: bool, count: u32, denominator: u32) -> Value {
    if denominator > 1_000_000_000 || count > denominator {
        return json!({"error": "Count must not exceed a bounded denominator (0–1 billion)."});
    }
    let corpus = if raw { CorpusId::SyntheticOracle } else { CorpusId::Eng2020 };
    let mut denominators = BTreeMap::new();
    for (year, tokens) in [(2000, 1_000_000), (2001, 2_000_000), (2003, 0),
                           (2004, u64::from(denominator)), (2005, 4_000_000)] {
        denominators.insert(year, DenominatorRow {
            year: Year(year), match_count: tokens, page_count: 0, volume_count: 0,
        });
    }
    let mut observed = BTreeMap::new();
    observed.insert(2000, (80, 0));
    observed.insert(2004, (u64::from(count), 0));
    let (series, coverage) = resolve_annual_series(
        corpus, QueryView::StrictSurface, 2000, 2005, &denominators, ingested, order, &observed,
    );
    json!({"series": series, "coverage": coverage, "synthetic": true,
           "inputs": {"raw":raw, "ingested":ingested, "order":order,
                      "count":count, "denominator":denominator}})
}

fn compare(a: u32, b: u32) -> Value {
    let corpora = [CorpusId::Eng2020, CorpusId::EngUs2020, CorpusId::EngGb2020,
        CorpusId::EngFiction2020, CorpusId::UsInaugural, CorpusId::UsStateUnion,
        CorpusId::Brown1961, CorpusId::OpenAlexEn];
    let (Some(x), Some(y)) = (corpora.get(a as usize), corpora.get(b as usize)) else {
        return json!({"error":"Unknown corpus"});
    };
    let accepted = ensure_disjoint_corpora(&[*x,*y]).is_ok();
    json!({"a":x,"b":y,"disjoint":accepted,
           "message":if accepted {"No overlap declared by the native corpus model; that is not proof of statistical independence."}
                     else {"Native corpus guard rejects overlap; do not sum or treat these sources as independent."}})
}

fn write(value: Value) {
    *OUTPUT.lock().expect("single synchronous browser call") = value.to_string();
}

#[no_mangle]
pub extern "C" fn evaluate_series(raw: u32, ingested: u32, order: u32, count: u32, denominator: u32) {
    write(experiment(raw != 0, ingested != 0, order != 0, count, denominator));
}

#[no_mangle]
pub extern "C" fn evaluate_overlap(a: u32, b: u32) { write(compare(a,b)); }

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 { OUTPUT.lock().expect("output").as_ptr() }

#[no_mangle]
pub extern "C" fn result_len() -> usize { OUTPUT.lock().expect("output").len() }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_missing_censored_and_zero_are_distinct() {
        let a = experiment(false,true,true,60,1_000_000);
        assert_eq!(a["coverage"]["observed_years"],2);
        assert_eq!(a["coverage"]["censored_years"],2);
        assert_eq!(a["coverage"]["unavailable_years"],2);
        assert_eq!(a["series"][1]["status"]["upper_bound_ppm"],20.0);
        let b = experiment(true,true,true,0,1_000_000);
        assert_eq!(b["coverage"]["observed_years"],1);
        assert_eq!(b["coverage"]["measurable_zero_years"],3);
        assert_eq!(b["coverage"]["unavailable_years"],2);
        assert_eq!(experiment(false,false,true,60,1_000_000)["coverage"]["unavailable_years"],6);
        assert_eq!(experiment(false,true,false,60,1_000_000)["coverage"]["unavailable_years"],6);
        assert!(experiment(false,true,true,100,99)["error"].is_string());
    }

    #[test]
    fn native_corpus_overlap_is_not_silent_addition() {
        assert_eq!(compare(0,1)["disjoint"],false);
        assert_eq!(compare(0,0)["disjoint"],false);
        assert_eq!(compare(0,6)["disjoint"],true);
        assert!(compare(9,0)["error"].is_string());
    }
}
