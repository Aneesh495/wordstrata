//! English Soundex & Metaphone phonetic bucketing for orthographic variant retrieval.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::CanonicalLexemeId;

/// Deterministic phonetic signatures computed per normalized English headword.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhoneticSignature {
    pub soundex: String,
    pub simplified_metaphone: String,
}

/// Phonetic inverted index mapping phonetic codes back to lexeme IDs and forms.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhoneticBucketIndex {
    soundex_buckets: BTreeMap<String, Vec<(String, CanonicalLexemeId)>>,
    metaphone_buckets: BTreeMap<String, Vec<(String, CanonicalLexemeId)>>,
}

/// Computes classical 4-character American Soundex code for an ASCII alphabetic token.
pub fn soundex_code(word: &str) -> String {
    let clean: Vec<char> = word
        .trim()
        .to_ascii_uppercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if clean.is_empty() {
        return String::from("0000");
    }
    let digit = |c: char| -> Option<char> {
        match c {
            'B' | 'F' | 'P' | 'V' => Some('1'),
            'C' | 'G' | 'J' | 'K' | 'Q' | 'S' | 'X' | 'Z' => Some('2'),
            'D' | 'T' => Some('3'),
            'L' => Some('4'),
            'M' | 'N' => Some('5'),
            'R' => Some('6'),
            _ => None,
        }
    };

    let mut out = String::with_capacity(4);
    out.push(clean[0]);
    let mut prev_code = digit(clean[0]);

    for &ch in &clean[1..] {
        if out.len() >= 4 {
            break;
        }
        let code = digit(ch);
        if let Some(d) = code {
            if Some(d) != prev_code {
                out.push(d);
            }
            prev_code = Some(d);
        } else if ch != 'H' && ch != 'W' {
            prev_code = None;
        }
    }
    while out.len() < 4 {
        out.push('0');
    }
    out
}

/// Computes simplified phonetic Metaphone skeleton collapsing spelling noise
/// (`ph` -> `F`, `kn/gn/pn` -> `N`, `wr` -> `R`, `c+e/i/y` -> `S`, `qu` -> `KW`).
pub fn simplified_metaphone(word: &str) -> String {
    let mut chars: Vec<char> = word
        .trim()
        .to_ascii_uppercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if chars.is_empty() {
        return String::new();
    }

    // Deduplicate adjacent identical consonants except 'C'
    let mut dedup = Vec::with_capacity(chars.len());
    for (idx, &ch) in chars.iter().enumerate() {
        if idx > 0 && ch == chars[idx - 1] && ch != 'C' {
            continue;
        }
        dedup.push(ch);
    }
    chars = dedup;

    // Initial silent clusters
    let start = if chars.len() >= 2 {
        match (chars[0], chars[1]) {
            ('K', 'N') | ('G', 'N') | ('P', 'N') | ('A', 'E') | ('W', 'R') => 1,
            ('W', 'H') => 1,
            _ => 0,
        }
    } else {
        0
    };

    let mut out = String::new();
    let mut i = start;
    while i < chars.len() && out.len() < 8 {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();
        let is_vowel = matches!(c, 'A' | 'E' | 'I' | 'O' | 'U');

        if is_vowel {
            if i == start {
                out.push(c);
            }
            i += 1;
            continue;
        }

        match c {
            'B' => {
                if !(i + 1 == chars.len() && i > 0 && chars[i - 1] == 'M') {
                    out.push('B');
                }
                i += 1;
            }
            'C' => {
                if next == Some('H') {
                    out.push('X');
                    i += 2;
                } else if matches!(next, Some('E' | 'I' | 'Y')) {
                    out.push('S');
                    i += 1;
                } else {
                    out.push('K');
                    i += 1;
                }
            }
            'D' => {
                if next == Some('G') && matches!(next2, Some('E' | 'I' | 'Y')) {
                    out.push('J');
                    i += 2;
                } else {
                    out.push('T');
                    i += 1;
                }
            }
            'F' => {
                out.push('F');
                i += 1;
            }
            'G' => {
                if next == Some('H') {
                    i += 2;
                } else if matches!(next, Some('E' | 'I' | 'Y')) {
                    out.push('J');
                    i += 1;
                } else {
                    out.push('K');
                    i += 1;
                }
            }
            'H' => {
                if matches!(next, Some('A' | 'E' | 'I' | 'O' | 'U')) {
                    out.push('H');
                }
                i += 1;
            }
            'J' | 'K' | 'L' | 'M' | 'N' | 'R' => {
                out.push(c);
                i += 1;
            }
            'P' => {
                if next == Some('H') {
                    out.push('F');
                    i += 2;
                } else {
                    out.push('P');
                    i += 1;
                }
            }
            'Q' => {
                out.push('K');
                i += 1;
            }
            'S' => {
                if next == Some('H') {
                    out.push('X');
                    i += 2;
                } else {
                    out.push('S');
                    i += 1;
                }
            }
            'T' => {
                if next == Some('H') {
                    out.push('0');
                    i += 2;
                } else {
                    out.push('T');
                    i += 1;
                }
            }
            'V' => {
                out.push('F');
                i += 1;
            }
            'W' | 'Y' => {
                if matches!(next, Some('A' | 'E' | 'I' | 'O' | 'U')) {
                    out.push(c);
                }
                i += 1;
            }
            'X' => {
                out.push_str("KS");
                i += 1;
            }
            'Z' => {
                out.push('S');
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

impl PhoneticBucketIndex {
    pub fn build(lexemes: &[(String, CanonicalLexemeId)]) -> Self {
        let mut idx = Self::default();
        for (word, id) in lexemes {
            if word.contains(' ') {
                continue;
            }
            let sdx = soundex_code(word);
            let mph = simplified_metaphone(word);
            idx.soundex_buckets
                .entry(sdx)
                .or_default()
                .push((word.clone(), *id));
            if !mph.is_empty() {
                idx.metaphone_buckets
                    .entry(mph)
                    .or_default()
                    .push((word.clone(), *id));
            }
        }
        idx
    }

    /// Retrieves spelling candidates matching either Soundex or Metaphone codes.
    pub fn phonetic_neighbors(&self, query: &str, limit: usize) -> Vec<(String, CanonicalLexemeId)> {
        let mph = simplified_metaphone(query);
        let sdx = soundex_code(query);
        let mut seen = BTreeMap::new();
        if let Some(list) = self.metaphone_buckets.get(&mph) {
            for (w, id) in list {
                seen.entry(w.clone()).or_insert(*id);
            }
        }
        if let Some(list) = self.soundex_buckets.get(&sdx) {
            for (w, id) in list {
                seen.entry(w.clone()).or_insert(*id);
            }
        }
        seen.into_iter().take(limit).collect()
    }
}
