//! Morphological derivational suffix/prefix clustering and productivity scorer.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use ws_core::CanonicalLexemeId;

/// Derivational affix rule linking derived surface lemmas to candidate English bases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivationalRule {
    pub affix: &'static str,
    pub is_prefix: bool,
    pub alt_restore: &'static str,
    pub semantic_class: &'static str,
}

/// Clustered morphological family rooted on an English base stem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DerivationalCluster {
    pub root: String,
    pub members: Vec<(String, CanonicalLexemeId, String)>,
    pub affix_classes: BTreeSet<String>,
    pub family_breadth: usize,
}

const DERIVATIONAL_RULES: &[DerivationalRule] = &[
    DerivationalRule {
        affix: "ization",
        is_prefix: false,
        alt_restore: "ize",
        semantic_class: "process_nominal",
    },
    DerivationalRule {
        affix: "isation",
        is_prefix: false,
        alt_restore: "ise",
        semantic_class: "process_nominal",
    },
    DerivationalRule {
        affix: "ation",
        is_prefix: false,
        alt_restore: "ate",
        semantic_class: "process_nominal",
    },
    DerivationalRule {
        affix: "ness",
        is_prefix: false,
        alt_restore: "",
        semantic_class: "quality_abstract",
    },
    DerivationalRule {
        affix: "ment",
        is_prefix: false,
        alt_restore: "",
        semantic_class: "result_state",
    },
    DerivationalRule {
        affix: "ity",
        is_prefix: false,
        alt_restore: "e",
        semantic_class: "quality_abstract",
    },
    DerivationalRule {
        affix: "less",
        is_prefix: false,
        alt_restore: "",
        semantic_class: "privative_adj",
    },
    DerivationalRule {
        affix: "able",
        is_prefix: false,
        alt_restore: "",
        semantic_class: "potential_adj",
    },
    DerivationalRule {
        affix: "wise",
        is_prefix: false,
        alt_restore: "",
        semantic_class: "manner_adv",
    },
    DerivationalRule {
        affix: "un",
        is_prefix: true,
        alt_restore: "",
        semantic_class: "negative_prefix",
    },
    DerivationalRule {
        affix: "re",
        is_prefix: true,
        alt_restore: "",
        semantic_class: "iterative_prefix",
    },
    DerivationalRule {
        affix: "cyber",
        is_prefix: true,
        alt_restore: "",
        semantic_class: "tech_neologism",
    },
    DerivationalRule {
        affix: "bio",
        is_prefix: true,
        alt_restore: "",
        semantic_class: "science_prefix",
    },
    DerivationalRule {
        affix: "micro",
        is_prefix: true,
        alt_restore: "",
        semantic_class: "scale_prefix",
    },
];

/// Identifies the most likely base root and affix label for a normalized English word.
pub fn analyze_derivation(
    word: &str,
    known_roots: &BTreeSet<String>,
) -> Option<(String, &'static str, &'static str)> {
    let w = word.trim();
    if w.len() < 5 || w.contains(' ') {
        return None;
    }
    for rule in DERIVATIONAL_RULES {
        if rule.is_prefix {
            if let Some(stem) = w.strip_prefix(rule.affix) {
                if stem.len() >= 3 && (known_roots.is_empty() || known_roots.contains(stem)) {
                    return Some((stem.to_string(), rule.affix, rule.semantic_class));
                }
            }
        } else if let Some(stem_raw) = w.strip_suffix(rule.affix) {
            if stem_raw.len() < 3 {
                continue;
            }
            if known_roots.is_empty() || known_roots.contains(stem_raw) {
                return Some((stem_raw.to_string(), rule.affix, rule.semantic_class));
            }
            if !rule.alt_restore.is_empty() {
                let candidate = format!("{stem_raw}{}", rule.alt_restore);
                if known_roots.contains(&candidate) {
                    return Some((candidate, rule.affix, rule.semantic_class));
                }
            }
            let with_e = format!("{stem_raw}e");
            if known_roots.contains(&with_e) {
                return Some((with_e, rule.affix, rule.semantic_class));
            }
        }
    }
    None
}

/// Clusters lexicon entries into derivational families sharing an attested stem root.
pub fn build_derivational_clusters(
    lexemes: &[(String, CanonicalLexemeId)],
    min_cluster_size: usize,
) -> Vec<DerivationalCluster> {
    let known: BTreeSet<String> = lexemes
        .iter()
        .filter(|(w, _)| !w.contains(' '))
        .map(|(w, _)| w.clone())
        .collect();

    let mut groups: BTreeMap<String, DerivationalCluster> = BTreeMap::new();
    for (word, id) in lexemes {
        if let Some((root, affix, _cls)) = analyze_derivation(word, &known) {
            let entry = groups.entry(root.clone()).or_insert_with(|| DerivationalCluster {
                root: root.clone(),
                members: Vec::new(),
                affix_classes: BTreeSet::new(),
                family_breadth: 0,
            });
            entry.affix_classes.insert(affix.to_string());
            entry.members.push((word.clone(), *id, affix.to_string()));
        }
    }

    let mut out: Vec<DerivationalCluster> = groups
        .into_values()
        .filter_map(|mut c| {
            c.members.sort_by(|a, b| a.0.cmp(&b.0));
            c.family_breadth = c.members.len();
            (c.family_breadth >= min_cluster_size).then_some(c)
        })
        .collect();
    out.sort_by(|a, b| b.family_breadth.cmp(&a.family_breadth).then_with(|| a.root.cmp(&b.root)));
    out
}
