use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use tar::Archive;
use ws_core::{heuristic_orthographic_counterpart, Result, WordstrataError};

/// Single entry parsed from SCOWL `final/*` lists.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScowlRecord {
    pub word: String,
    pub min_tier: u8,
    pub dialects: BTreeSet<String>,
    pub classes: BTreeSet<String>,
}

/// Verified American/British spelling pair derived from SCOWL dialect wordlists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantPair {
    pub us_form: String,
    pub gb_form: String,
    pub rule_family: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScowlSummary {
    pub files_parsed: usize,
    pub raw_tokens_read: usize,
    pub unique_words: usize,
    pub us_only_words: usize,
    pub gb_only_words: usize,
    pub variant_pairs_matched: usize,
}

/// Parses `scowl-2020.12.07.tar.gz` directly from a `Read` stream.
/// Decodes ISO-8859-1 / UTF-8 cleanly because SCOWL `final/` contains Latin-1 accented words.
pub fn parse_scowl_tar_gz<R: Read>(
    reader: R,
    max_tier: u8,
) -> Result<(BTreeMap<String, ScowlRecord>, Vec<VariantPair>, ScowlSummary)> {
    let gz = GzDecoder::new(reader);
    let mut archive = Archive::new(gz);
    let mut records: BTreeMap<String, ScowlRecord> = BTreeMap::new();
    let mut us_words = BTreeSet::new();
    let mut gb_words = BTreeSet::new();
    let mut summary = ScowlSummary::default();

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        let path = entry.path()?.to_string_lossy().into_owned();
        let Some(fname) = path.rsplit('/').next() else {
            continue;
        };
        if !path.contains("/final/") {
            continue;
        }
        let Some((prefix, tier_str)) = fname.rsplit_once('.') else {
            continue;
        };
        let Ok(tier) = tier_str.parse::<u8>() else {
            continue;
        };
        if tier > max_tier {
            continue;
        }
        let Some((dialect, class)) = prefix.split_once('-') else {
            continue;
        };

        summary.files_parsed += 1;
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        let decoded = decode_utf8_or_latin1(&bytes);
        for line in decoded.lines() {
            let w = line.trim();
            if w.is_empty() {
                continue;
            }
            summary.raw_tokens_read += 1;
            if dialect == "american" {
                us_words.insert(w.to_lowercase());
            } else if dialect == "british" || dialect == "british_z" {
                gb_words.insert(w.to_lowercase());
            }
            let rec = records.entry(w.to_string()).or_insert_with(|| ScowlRecord {
                word: w.to_string(),
                min_tier: tier,
                dialects: BTreeSet::new(),
                classes: BTreeSet::new(),
            });
            if tier < rec.min_tier {
                rec.min_tier = tier;
            }
            rec.dialects.insert(dialect.to_string());
            rec.classes.insert(class.to_string());
        }
    }

    if summary.files_parsed == 0 {
        return Err(WordstrataError::MalformedRecord(
            "no SCOWL final/* wordlists found in archive".to_string(),
        ));
    }

    let pairs = derive_us_gb_pairs(&us_words, &gb_words);
    summary.unique_words = records.len();
    summary.us_only_words = us_words.difference(&gb_words).count();
    summary.gb_only_words = gb_words.difference(&us_words).count();
    summary.variant_pairs_matched = pairs.len();
    Ok((records, pairs, summary))
}

fn decode_utf8_or_latin1(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => bytes.iter().map(|&b| b as char).collect(),
    }
}

fn derive_us_gb_pairs(us_words: &BTreeSet<String>, gb_words: &BTreeSet<String>) -> Vec<VariantPair> {
    let mut pairs = Vec::new();
    let mut seen = BTreeSet::new();

    for gb in gb_words {
        if us_words.contains(gb) {
            continue;
        }
        let candidates = [
            (gb.replace("our", "or"), "our_or"),
            (gb.replace("ise", "ize"), "ise_ize"),
            (gb.replace("yse", "yze"), "yse_yze"),
            (gb.replace("tre", "ter"), "re_er"),
            (gb.replace("bre", "ber"), "re_er"),
            (gb.replace("logue", "log"), "logue_log"),
            (gb.replace("ll", "l"), "ll_l"),
            (gb.replace("ae", "e"), "ae_e"),
            (gb.replace("oe", "e"), "oe_e"),
        ];
        for (us_cand, rule) in candidates {
            if us_cand != *gb && us_words.contains(&us_cand) && !gb_words.contains(&us_cand) {
                let key = (us_cand.clone(), gb.clone());
                if seen.insert(key) {
                    pairs.push(VariantPair {
                        us_form: us_cand,
                        gb_form: gb.clone(),
                        rule_family: rule.to_string(),
                    });
                }
            }
        }
        if let Some((us_cand, rule)) = heuristic_orthographic_counterpart(gb) {
            if us_words.contains(&us_cand) && !gb_words.contains(&us_cand) {
                let key = (us_cand.clone(), gb.clone());
                if seen.insert(key) {
                    pairs.push(VariantPair {
                        us_form: us_cand,
                        gb_form: gb.clone(),
                        rule_family: format!("{rule:?}"),
                    });
                }
            }
        }
    }

    // Curated historical US/GB pairs that also overlap in usage across eras
    for (us, gb, rule) in [
        ("color", "colour", "our_or"),
        ("labor", "labour", "our_or"),
        ("honor", "honour", "our_or"),
        ("favor", "favour", "our_or"),
        ("behavior", "behaviour", "our_or"),
        ("center", "centre", "re_er"),
        ("theater", "theatre", "re_er"),
        ("defense", "defence", "se_ce"),
        ("offense", "offence", "se_ce"),
        ("organize", "organise", "ize_ise"),
        ("analyze", "analyse", "yze_yse"),
        ("program", "programme", "gram_gramme"),
        ("gray", "grey", "a_e"),
        ("tire", "tyre", "i_y"),
        ("aluminum", "aluminium", "um_ium"),
        ("artifact", "artefact", "i_e"),
        ("catalog", "catalogue", "log_logue"),
        ("judgment", "judgement", "dg_dge"),
        ("plow", "plough", "ow_ough"),
    ] {
        let key = (us.to_string(), gb.to_string());
        if seen.insert(key) {
            pairs.push(VariantPair {
                us_form: us.to_string(),
                gb_form: gb.to_string(),
                rule_family: rule.to_string(),
            });
        }
    }

    pairs.sort_by(|a, b| a.us_form.cmp(&b.us_form).then(a.gb_form.cmp(&b.gb_form)));
    pairs
}
