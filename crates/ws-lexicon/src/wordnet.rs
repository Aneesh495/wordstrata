use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use tar::Archive;
use ws_core::{Result, WordstrataError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordNetPos {
    Noun,
    Verb,
    Adj,
    Adv,
}

impl WordNetPos {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Noun => "noun",
            Self::Verb => "verb",
            Self::Adj => "adj",
            Self::Adv => "adv",
        }
    }
}

/// Aggregated lemma entry parsed from WordNet 3.1 index and exception files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordNetEntry {
    pub raw_lemma: String,
    pub display_form: String,
    pub is_multiword: bool,
    pub word_count: u8,
    pub poses: Vec<WordNetPos>,
    pub total_senses: u32,
    pub inflected_forms: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WordNetSummary {
    pub total_raw_index_lines: usize,
    pub unique_lemmas: usize,
    pub multiword_lemmas: usize,
    pub irregular_exc_pairs: usize,
    pub noun_lemmas: usize,
    pub verb_lemmas: usize,
    pub adj_lemmas: usize,
    pub adv_lemmas: usize,
}

#[derive(Default)]
struct LemmaAccum {
    poses: BTreeSet<WordNetPos>,
    total_senses: u32,
    inflections: BTreeSet<String>,
}

/// Parses WordNet 3.1 `wn3.1.dict.tar.gz` directly from any `Read` stream.
pub fn parse_wordnet_tar_gz<R: Read>(reader: R) -> Result<(Vec<WordNetEntry>, WordNetSummary)> {
    let gz = GzDecoder::new(reader);
    let mut archive = Archive::new(gz);
    let mut summary = WordNetSummary::default();
    let mut by_lemma: BTreeMap<String, LemmaAccum> = BTreeMap::new();
    let mut exc_map: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for entry_res in archive.entries()? {
        let entry = entry_res?;
        let path = entry.path()?.to_string_lossy().into_owned();
        let pos = if path.ends_with("dict/index.noun") || path.ends_with("index.noun") {
            Some(WordNetPos::Noun)
        } else if path.ends_with("dict/index.verb") || path.ends_with("index.verb") {
            Some(WordNetPos::Verb)
        } else if path.ends_with("dict/index.adj") || path.ends_with("index.adj") {
            Some(WordNetPos::Adj)
        } else if path.ends_with("dict/index.adv") || path.ends_with("index.adv") {
            Some(WordNetPos::Adv)
        } else {
            None
        };

        if let Some(p) = pos {
            parse_index_file(BufReader::new(entry), p, &mut by_lemma, &mut summary)?;
            continue;
        }

        if path.ends_with("noun.exc")
            || path.ends_with("verb.exc")
            || path.ends_with("adj.exc")
            || path.ends_with("adv.exc")
        {
            parse_exc_file(BufReader::new(entry), &mut exc_map, &mut summary)?;
        }
    }

    if by_lemma.is_empty() {
        return Err(WordstrataError::MalformedRecord(
            "no WordNet index.* entries found in archive".to_string(),
        ));
    }

    for (lemma, acc) in &mut by_lemma {
        if let Some(inflections) = exc_map.get(lemma) {
            for inf in inflections {
                acc.inflections.insert(inf.replace('_', " "));
            }
        }
    }

    let mut out = Vec::with_capacity(by_lemma.len());
    for (raw_lemma, acc) in by_lemma {
        let display_form = raw_lemma.replace('_', " ");
        let word_count = display_form.split_whitespace().count().min(255) as u8;
        let is_multiword = word_count > 1;
        if is_multiword {
            summary.multiword_lemmas += 1;
        }
        if acc.poses.contains(&WordNetPos::Noun) {
            summary.noun_lemmas += 1;
        }
        if acc.poses.contains(&WordNetPos::Verb) {
            summary.verb_lemmas += 1;
        }
        if acc.poses.contains(&WordNetPos::Adj) {
            summary.adj_lemmas += 1;
        }
        if acc.poses.contains(&WordNetPos::Adv) {
            summary.adv_lemmas += 1;
        }
        out.push(WordNetEntry {
            raw_lemma,
            display_form,
            is_multiword,
            word_count,
            poses: acc.poses.into_iter().collect(),
            total_senses: acc.total_senses,
            inflected_forms: acc.inflections.into_iter().collect(),
        });
    }
    summary.unique_lemmas = out.len();
    Ok((out, summary))
}

fn parse_index_file<R: BufRead>(
    reader: R,
    pos: WordNetPos,
    by_lemma: &mut BTreeMap<String, LemmaAccum>,
    summary: &mut WordNetSummary,
) -> Result<()> {
    for line_res in reader.lines() {
        let line = line_res?;
        if line.is_empty() || line.starts_with("  ") {
            continue;
        }
        let mut fields = line.split_whitespace();
        let Some(lemma) = fields.next() else {
            continue;
        };
        let Some(_pos_char) = fields.next() else {
            continue;
        };
        let Some(synset_cnt_str) = fields.next() else {
            continue;
        };
        let synset_cnt: u32 = synset_cnt_str.parse().unwrap_or(1);
        summary.total_raw_index_lines += 1;
        let acc = by_lemma.entry(lemma.to_string()).or_default();
        acc.poses.insert(pos);
        acc.total_senses = acc.total_senses.saturating_add(synset_cnt);
    }
    Ok(())
}

fn parse_exc_file<R: BufRead>(
    reader: R,
    exc_map: &mut BTreeMap<String, Vec<String>>,
    summary: &mut WordNetSummary,
) -> Result<()> {
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(inflected) = parts.next() else {
            continue;
        };
        for base in parts {
            exc_map
                .entry(base.to_string())
                .or_default()
                .push(inflected.to_string());
            summary.irregular_exc_pairs += 1;
        }
    }
    Ok(())
}
