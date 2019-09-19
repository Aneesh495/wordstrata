use std::collections::{BTreeMap, BTreeSet};

/// Well-known British/American orthographic equivalence rule families used alongside SCOWL varcon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpellingRule {
    OurToOr,
    IseToIze,
    ReToEr,
    AeToE,
    OeToE,
    LlToL,
    MedialS,
}

/// Generates candidate regular English inflections for a lowercase base lemma and POS family.
/// Combined with WordNet `*.exc` and SCOWL `r/infl` tables in `ws-lexicon`.
pub fn generate_regular_inflections(lemma: &str, pos_hint: Option<&str>) -> Vec<String> {
    let w = lemma.trim().to_lowercase();
    if w.is_empty() || w.contains(' ') {
        return vec![w];
    }
    let mut forms = BTreeSet::new();
    forms.insert(w.clone());

    let allow_noun = matches!(pos_hint, None | Some("n") | Some("noun"));
    let allow_verb = matches!(pos_hint, None | Some("v") | Some("verb"));
    let allow_adj = matches!(pos_hint, None | Some("a") | Some("s") | Some("adj"));

    if allow_noun {
        if w.ends_with('s')
            || w.ends_with('x')
            || w.ends_with('z')
            || w.ends_with("ch")
            || w.ends_with("sh")
        {
            forms.insert(format!("{w}es"));
        } else if w.ends_with('y') && w.len() > 2 && !is_vowel(w.as_bytes()[w.len() - 2]) {
            forms.insert(format!("{}ies", &w[..w.len() - 1]));
        } else {
            forms.insert(format!("{w}s"));
        }
    }

    if allow_verb {
        if w.ends_with('e') {
            forms.insert(format!("{w}s"));
            forms.insert(format!("{w}d"));
            if !w.ends_with("ee") && !w.ends_with("ye") && !w.ends_with("oe") && w.len() > 2 {
                forms.insert(format!("{}ing", &w[..w.len() - 1]));
            } else {
                forms.insert(format!("{w}ing"));
            }
        } else if w.ends_with('y') && w.len() > 2 && !is_vowel(w.as_bytes()[w.len() - 2]) {
            let stem = &w[..w.len() - 1];
            forms.insert(format!("{stem}ies"));
            forms.insert(format!("{stem}ied"));
            forms.insert(format!("{w}ing"));
        } else {
            if w.ends_with('s')
                || w.ends_with('x')
                || w.ends_with('z')
                || w.ends_with("ch")
                || w.ends_with("sh")
            {
                forms.insert(format!("{w}es"));
            } else {
                forms.insert(format!("{w}s"));
            }
            forms.insert(format!("{w}ed"));
            forms.insert(format!("{w}ing"));
        }
    }

    if allow_adj && w.len() >= 3 && !w.ends_with("ly") {
        if w.ends_with('e') {
            forms.insert(format!("{w}r"));
            forms.insert(format!("{w}st"));
        } else if w.ends_with('y') && !is_vowel(w.as_bytes()[w.len() - 2]) {
            let stem = &w[..w.len() - 1];
            forms.insert(format!("{stem}ier"));
            forms.insert(format!("{stem}iest"));
        } else {
            forms.insert(format!("{w}er"));
            forms.insert(format!("{w}est"));
        }
    }

    forms.into_iter().collect()
}

fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Computes canonical US/GB orthographic counterpart candidates and identifies applicable rule.
pub fn heuristic_orthographic_counterpart(word: &str) -> Option<(String, SpellingRule)> {
    let w = word.trim().to_lowercase();
    if w.contains('\u{017f}') {
        return Some((w.replace('\u{017f}', "s"), SpellingRule::MedialS));
    }
    if let Some(stem) = w.strip_suffix("our") {
        if stem.len() >= 2 {
            return Some((format!("{stem}or"), SpellingRule::OurToOr));
        }
    }
    if let Some(stem) = w.strip_suffix("or") {
        if matches!(
            w.as_str(),
            "color" | "flavor" | "honor" | "humor" | "labor" | "neighbor" | "rumor" | "vapor" | "vigor" | "behavior" | "favor" | "harbor" | "parlor" | "splendor"
        ) {
            return Some((format!("{stem}our"), SpellingRule::OurToOr));
        }
    }
    if let Some(stem) = w.strip_suffix("ise") {
        if stem.len() >= 4 {
            return Some((format!("{stem}ize"), SpellingRule::IseToIze));
        }
    }
    if let Some(stem) = w.strip_suffix("ize") {
        if stem.len() >= 4 {
            return Some((format!("{stem}ise"), SpellingRule::IseToIze));
        }
    }
    if let Some(stem) = w.strip_suffix("tre") {
        if stem.len() >= 2 && matches!(w.as_str(), "centre" | "theatre" | "metre" | "litre" | "lustre" | "spectre" | "fibre" | "calibre" | "sombre" | "sabre") {
            let prefix = &w[..w.len() - 2];
            return Some((format!("{prefix}er"), SpellingRule::ReToEr));
        }
    }
    None
}

/// Builds a deterministic map of medial-s OCR confusion candidates (`s` <-> `f`) for short 1-grams
/// used to audit pre-1850 OCR artifacts such as `best` vs `beft`.
pub fn medial_s_confusion_forms(word: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let chars: Vec<char> = word.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if idx > 0 && idx + 1 < chars.len() && ch == 's' {
            let mut f_chars = chars.clone();
            f_chars[idx] = 'f';
            let candidate: String = f_chars.into_iter().collect();
            out.insert(candidate, format!("s->f@{idx}"));
        }
    }
    out
}
