use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::CanonicalLexemeId;

/// Bounded candidate lookup result returned by `TermTrie`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrieCandidate {
    pub term: String,
    pub lexeme_id: CanonicalLexemeId,
    pub edit_distance: u8,
}

/// Diagnostic cost telemetry proving bounded traversal work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrieQueryStats {
    pub nodes_visited: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct TrieNode {
    children: BTreeMap<char, u32>,
    terminal: Option<CanonicalLexemeId>,
}

/// Compact array-backed character Trie for exact, prefix, and bounded fuzzy retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TermTrie {
    nodes: Vec<TrieNode>,
}

impl Default for TermTrie {
    fn default() -> Self {
        Self::new()
    }
}

impl TermTrie {
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn insert(&mut self, term: &str, lexeme_id: CanonicalLexemeId) {
        let mut curr = 0usize;
        for ch in term.chars() {
            let next_idx = if let Some(&idx) = self.nodes[curr].children.get(&ch) {
                idx as usize
            } else {
                let idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[curr].children.insert(ch, idx as u32);
                idx
            };
            curr = next_idx;
        }
        if self.nodes[curr].terminal.is_none() {
            self.nodes[curr].terminal = Some(lexeme_id);
        }
    }

    pub fn get_exact(&self, term: &str) -> Option<CanonicalLexemeId> {
        let mut curr = 0usize;
        for ch in term.chars() {
            curr = *self.nodes[curr].children.get(&ch)? as usize;
        }
        self.nodes[curr].terminal
    }

    /// Collects up to `limit` lexicographically sorted terms matching `prefix`, bounded by
    /// `max_nodes` visited so degenerate wildcard/prefix queries cannot blow latency budgets.
    pub fn prefix_search(
        &self,
        prefix: &str,
        limit: usize,
        max_nodes: usize,
    ) -> (Vec<TrieCandidate>, TrieQueryStats) {
        let mut curr = 0usize;
        let mut visited = 0usize;
        for ch in prefix.chars() {
            visited += 1;
            let Some(&next) = self.nodes[curr].children.get(&ch) else {
                return (
                    Vec::new(),
                    TrieQueryStats {
                        nodes_visited: visited,
                        truncated: false,
                    },
                );
            };
            curr = next as usize;
        }

        let mut results = Vec::new();
        let mut stack: Vec<(usize, String)> = vec![(curr, prefix.to_string())];
        let mut truncated = false;

        while let Some((node_idx, text)) = stack.pop() {
            if visited >= max_nodes || results.len() >= limit {
                truncated = true;
                break;
            }
            visited += 1;
            let node = &self.nodes[node_idx];
            if let Some(id) = node.terminal {
                results.push(TrieCandidate {
                    term: text.clone(),
                    lexeme_id: id,
                    edit_distance: 0,
                });
                if results.len() >= limit {
                    break;
                }
            }
            // Push in reverse order so BTreeMap smallest char pops first.
            for (&ch, &child_idx) in node.children.iter().rev() {
                let mut child_text = text.clone();
                child_text.push(ch);
                stack.push((child_idx as usize, child_text));
            }
        }

        (
            results,
            TrieQueryStats {
                nodes_visited: visited,
                truncated,
            },
        )
    }

    /// Bounded Levenshtein-distance search over the trie using classic dynamic programming rows.
    pub fn fuzzy_search(
        &self,
        query: &str,
        max_distance: u8,
        limit: usize,
        max_nodes: usize,
    ) -> (Vec<TrieCandidate>, TrieQueryStats) {
        let qchars: Vec<char> = query.chars().collect();
        let init_row: Vec<usize> = (0..=qchars.len()).collect();
        let mut results = Vec::new();
        let mut visited = 0usize;
        let mut truncated = false;

        let mut ctx = FuzzyWalkCtx {
            qchars: &qchars,
            max_distance: max_distance as usize,
            limit,
            max_nodes,
            visited: &mut visited,
            truncated: &mut truncated,
            results: &mut results,
        };

        let mut word = String::new();
        for (&ch, &child_idx) in &self.nodes[0].children {
            word.push(ch);
            self.walk_fuzzy(child_idx as usize, ch, &init_row, &mut word, &mut ctx);
            word.pop();
            if *ctx.truncated {
                break;
            }
        }

        results.sort_by(|a, b| {
            a.edit_distance
                .cmp(&b.edit_distance)
                .then(a.term.cmp(&b.term))
        });
        results.truncate(limit);
        (
            results,
            TrieQueryStats {
                nodes_visited: visited,
                truncated,
            },
        )
    }

    fn walk_fuzzy(
        &self,
        node_idx: usize,
        ch: char,
        prev_row: &[usize],
        word: &mut String,
        ctx: &mut FuzzyWalkCtx<'_>,
    ) {
        if *ctx.visited >= ctx.max_nodes || ctx.results.len() >= ctx.limit * 4 {
            *ctx.truncated = true;
            return;
        }
        *ctx.visited += 1;

        let cols = ctx.qchars.len() + 1;
        let mut cur_row = Vec::with_capacity(cols);
        cur_row.push(prev_row[0] + 1);
        let mut min_in_row = cur_row[0];

        for c in 1..cols {
            let insert_cost = cur_row[c - 1] + 1;
            let delete_cost = prev_row[c] + 1;
            let replace_cost = if ctx.qchars[c - 1] == ch {
                prev_row[c - 1]
            } else {
                prev_row[c - 1] + 1
            };
            let v = insert_cost.min(delete_cost).min(replace_cost);
            if v < min_in_row {
                min_in_row = v;
            }
            cur_row.push(v);
        }

        let node = &self.nodes[node_idx];
        let dist = cur_row[cols - 1];
        if dist <= ctx.max_distance {
            if let Some(id) = node.terminal {
                ctx.results.push(TrieCandidate {
                    term: word.clone(),
                    lexeme_id: id,
                    edit_distance: dist as u8,
                });
            }
        }

        if min_in_row <= ctx.max_distance {
            for (&next_ch, &child_idx) in &node.children {
                word.push(next_ch);
                self.walk_fuzzy(child_idx as usize, next_ch, &cur_row, word, ctx);
                word.pop();
                if *ctx.truncated {
                    break;
                }
            }
        }
    }
}

struct FuzzyWalkCtx<'a> {
    qchars: &'a [char],
    max_distance: usize,
    limit: usize,
    max_nodes: usize,
    visited: &'a mut usize,
    truncated: &'a mut bool,
    results: &'a mut Vec<TrieCandidate>,
}
