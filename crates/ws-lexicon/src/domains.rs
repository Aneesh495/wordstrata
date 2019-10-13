use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use tar::Archive;
use ws_core::Result;

/// Official WordNet 3.1 lexicographer semantic domain labels (`lex_filenum` 00..=44).
pub fn lex_filenum_name(code: u8) -> &'static str {
    match code {
        0 => "adj.all",
        1 => "adj.pert",
        2 => "adv.all",
        3 => "noun.Tops",
        4 => "noun.act",
        5 => "noun.animal",
        6 => "noun.artifact",
        7 => "noun.attribute",
        8 => "noun.body",
        9 => "noun.cognition",
        10 => "noun.communication",
        11 => "noun.event",
        12 => "noun.feeling",
        13 => "noun.food",
        14 => "noun.group",
        15 => "noun.location",
        16 => "noun.motive",
        17 => "noun.object",
        18 => "noun.person",
        19 => "noun.phenomenon",
        20 => "noun.plant",
        21 => "noun.possession",
        22 => "noun.process",
        23 => "noun.quantity",
        24 => "noun.relation",
        25 => "noun.shape",
        26 => "noun.state",
        27 => "noun.substance",
        28 => "noun.time",
        29 => "verb.body",
        30 => "verb.change",
        31 => "verb.cognition",
        32 => "verb.communication",
        33 => "verb.competition",
        34 => "verb.consumption",
        35 => "verb.contact",
        36 => "verb.creation",
        37 => "verb.emotion",
        38 => "verb.motion",
        39 => "verb.perception",
        40 => "verb.possession",
        41 => "verb.social",
        42 => "verb.stative",
        43 => "verb.weather",
        44 => "adj.ppl",
        _ => "unknown",
    }
}

/// Semantic domain membership and synset relation summary extracted from WordNet `data.*`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LemmaDomainProfile {
    pub domains: BTreeSet<String>,
    pub hypernym_links: u32,
    pub hyponym_links: u32,
    pub synset_count: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DomainCorpusSummary {
    pub synsets_parsed: usize,
    pub domain_counts: BTreeMap<String, usize>,
    pub lemma_profiles: BTreeMap<String, LemmaDomainProfile>,
}

/// Streams WordNet 3.1 `dict/data.{noun,verb,adj,adv}` from `.tar.gz` to extract
/// semantic domains (`noun.cognition`, `noun.artifact`, `verb.social`, etc.) and relation counts.
pub fn parse_wordnet_domains_tar_gz<R: Read>(reader: R) -> Result<DomainCorpusSummary> {
    let gz = GzDecoder::new(reader);
    let mut archive = Archive::new(gz);
    let mut summary = DomainCorpusSummary::default();

    for entry_res in archive.entries()? {
        let entry = entry_res?;
        let path = entry.path()?.to_string_lossy().into_owned();
        if path.ends_with("data.noun")
            || path.ends_with("data.verb")
            || path.ends_with("data.adj")
            || path.ends_with("data.adv")
        {
            parse_data_stream(BufReader::new(entry), &mut summary)?;
        }
    }

    Ok(summary)
}

fn parse_data_stream<R: BufRead>(reader: R, summary: &mut DomainCorpusSummary) -> Result<()> {
    for line_res in reader.lines() {
        let line = line_res?;
        if line.is_empty() || line.starts_with("  ") {
            continue;
        }
        let body = line.split('|').next().unwrap_or("").trim();
        let mut fields = body.split_whitespace();
        let Some(_offset) = fields.next() else {
            continue;
        };
        let Some(lex_fnum_s) = fields.next() else {
            continue;
        };
        let Ok(lex_fnum) = lex_fnum_s.parse::<u8>() else {
            continue;
        };
        let Some(_ss_type) = fields.next() else {
            continue;
        };
        let Some(w_cnt_hex) = fields.next() else {
            continue;
        };
        let Ok(w_cnt) = usize::from_str_radix(w_cnt_hex, 16) else {
            continue;
        };

        let mut words = Vec::with_capacity(w_cnt);
        for _ in 0..w_cnt {
            if let Some(w) = fields.next() {
                words.push(w.replace('_', " ").to_lowercase());
            }
            let _lex_id = fields.next();
        }

        let mut hypernyms = 0u32;
        let mut hyponyms = 0u32;
        if let Some(p_cnt_s) = fields.next() {
            if let Ok(p_cnt) = p_cnt_s.parse::<usize>() {
                for _ in 0..p_cnt {
                    if let Some(ptr_sym) = fields.next() {
                        if ptr_sym == "@" || ptr_sym == "@i" {
                            hypernyms += 1;
                        } else if ptr_sym == "~" || ptr_sym == "~i" {
                            hyponyms += 1;
                        }
                    }
                    let _ = fields.next();
                    let _ = fields.next();
                    let _ = fields.next();
                }
            }
        }

        let dom_name = lex_filenum_name(lex_fnum).to_string();
        summary.synsets_parsed += 1;
        *summary.domain_counts.entry(dom_name.clone()).or_insert(0) += 1;

        for w in words {
            let prof = summary.lemma_profiles.entry(w).or_default();
            prof.domains.insert(dom_name.clone());
            prof.hypernym_links = prof.hypernym_links.saturating_add(hypernyms);
            prof.hyponym_links = prof.hyponym_links.saturating_add(hyponyms);
            prof.synset_count = prof.synset_count.saturating_add(1);
        }
    }
    Ok(())
}
