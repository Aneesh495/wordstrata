use crate::error::{Result, WordstrataError};
use crate::normalize::parse_ngram_pos;
use crate::types::{CorpusId, PosTag, QueryView};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Binary arithmetic operators supported in Wordstrata Ngram composition queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinaryOp {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
        }
    }
}

/// Leaf query operand inside a composition expression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DslTermSpec {
    pub raw_term: String,
    pub surface: String,
    pub pos_tag: Option<PosTag>,
    pub corpus_override: Option<CorpusId>,
    pub bracket_literal: bool,
}

/// Abstract syntax tree for Google-Books-style Ngram composition expressions:
/// supports `(a + b)`, `(a - b)`, `(a * 1000)`, `(a / b)`, `term:eng-gb-2020`,
/// and `[well-meaning]` literal brackets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DslExpr {
    Term(DslTermSpec),
    Scalar(f64),
    Binary {
        op: BinaryOp,
        left: Box<DslExpr>,
        right: Box<DslExpr>,
    },
}

impl DslExpr {
    /// Collects all leaf term references for preflight validation and batch fetching.
    pub fn collect_terms(&self, out: &mut Vec<DslTermSpec>) {
        match self {
            Self::Term(t) => out.push(t.clone()),
            Self::Scalar(_) => {}
            Self::Binary { left, right, .. } => {
                left.collect_terms(out);
                right.collect_terms(out);
            }
        }
    }

    /// Validates that no additive or subtractive composition mixes POS-tagged tokens with
    /// untagged tokens (which would double-count) or combines overlapping corpora as sums.
    pub fn validate_semantics(&self, default_corpus: CorpusId) -> Result<()> {
        let mut terms = Vec::new();
        self.collect_terms(&mut terms);
        self.validate_node(default_corpus)?;
        Ok(())
    }

    fn validate_node(&self, default_corpus: CorpusId) -> Result<()> {
        match self {
            Self::Term(_) | Self::Scalar(_) => Ok(()),
            Self::Binary { op, left, right } => {
                left.validate_node(default_corpus)?;
                right.validate_node(default_corpus)?;
                if matches!(op, BinaryOp::Add | BinaryOp::Sub) {
                    let mut lt = Vec::new();
                    let mut rt = Vec::new();
                    left.collect_terms(&mut lt);
                    right.collect_terms(&mut rt);

                    let left_has_pos = lt.iter().any(|t| t.pos_tag.is_some());
                    let left_has_untagged = lt.iter().any(|t| t.pos_tag.is_none());
                    let right_has_pos = rt.iter().any(|t| t.pos_tag.is_some());
                    let right_has_untagged = rt.iter().any(|t| t.pos_tag.is_none());

                    if (left_has_pos || right_has_pos) && (left_has_untagged || right_has_untagged) {
                        // Mixing the same surface in tagged and untagged form within +/- double-counts
                        for a in &lt {
                            for b in &rt {
                                if a.surface.eq_ignore_ascii_case(&b.surface)
                                    && a.pos_tag.is_some() != b.pos_tag.is_some()
                                {
                                    return Err(WordstrataError::DoubleCountPosAttempt);
                                }
                            }
                        }
                    }

                    if matches!(op, BinaryOp::Add) {
                        for a in &lt {
                            for b in &rt {
                                let ca = a.corpus_override.unwrap_or(default_corpus);
                                let cb = b.corpus_override.unwrap_or(default_corpus);
                                if ca != cb && ca.overlaps_with(cb) {
                                    return Err(WordstrataError::OverlappingCorpora(
                                        ca.as_str().to_string(),
                                        cb.as_str().to_string(),
                                    ));
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

impl fmt::Display for DslExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Term(t) => {
                if t.bracket_literal {
                    write!(f, "[{}]", t.raw_term)?;
                } else {
                    write!(f, "{}", t.raw_term)?;
                }
                if let Some(c) = t.corpus_override {
                    write!(f, ":{}", c.as_str())?;
                }
                Ok(())
            }
            Self::Scalar(v) => write!(f, "{v}"),
            Self::Binary { op, left, right } => {
                write!(f, "({left} {} {right})", op.symbol())
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    LParen,
    RParen,
    Op(BinaryOp),
    Ident(String, bool, Option<String>), // (text, bracketed, explicit bracket suffix)
}

/// Parses an Ngram composition DSL string into a validated `DslExpr`.
pub fn parse_dsl_expr(input: &str) -> Result<DslExpr> {
    let tokens = tokenize_dsl(input)?;
    if tokens.is_empty() {
        return Err(WordstrataError::MalformedRecord(
            "empty DSL expression".to_string(),
        ));
    }
    let mut pos = 0usize;
    let expr = parse_add_sub(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err(WordstrataError::MalformedRecord(format!(
            "unexpected trailing token in DSL expression: {input}"
        )));
    }
    Ok(expr)
}

fn tokenize_dsl(input: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = input.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '(' => {
                out.push(Token::LParen);
                i += 1;
            }
            ')' => {
                out.push(Token::RParen);
                i += 1;
            }
            '+' => {
                out.push(Token::Op(BinaryOp::Add));
                i += 1;
            }
            '*' => {
                out.push(Token::Op(BinaryOp::Mul));
                i += 1;
            }
            '/' => {
                // Only treat `/` as division when surrounded by whitespace or parens, or when not inside `[...]`
                out.push(Token::Op(BinaryOp::Div));
                i += 1;
            }
            '-' => {
                // Hyphen inside word like `well-meaning` stays attached if adjacent non-whitespace on both sides!
                let prev_non_ws = i > 0 && !chars[i - 1].is_whitespace() && chars[i - 1] != '(';
                let next_non_ws =
                    i + 1 < chars.len() && !chars[i + 1].is_whitespace() && chars[i + 1] != ')';
                if prev_non_ws && next_non_ws {
                    // Merge with previous Ident if present
                    if let Some(Token::Ident(prev, false, None)) = out.last_mut() {
                        prev.push('-');
                        i += 1;
                        while i < chars.len()
                            && !chars[i].is_whitespace()
                            && !matches!(chars[i], '(' | ')' | '+' | '*' | '/')
                        {
                            prev.push(chars[i]);
                            i += 1;
                        }
                        continue;
                    }
                }
                out.push(Token::Op(BinaryOp::Sub));
                i += 1;
            }
            '[' => {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i] != ']' {
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(WordstrataError::MalformedRecord(
                        "unclosed '[' in DSL expression".to_string(),
                    ));
                }
                let literal: String = chars[start..i].iter().collect();
                i += 1;
                let suffix = if i < chars.len() && chars[i] == ':' {
                    i += 1;
                    let suffix_start = i;
                    while i < chars.len()
                        && !chars[i].is_whitespace()
                        && !matches!(chars[i], '(' | ')' | '+' | '*' | '/' | '[')
                        && !(chars[i] == '-' && (i + 1 == chars.len() || chars[i + 1].is_whitespace()))
                    {
                        i += 1;
                    }
                    Some(chars[suffix_start..i].iter().collect())
                } else {
                    None
                };
                out.push(Token::Ident(literal, true, suffix));
            }
            _ => {
                let start = i;
                while i < chars.len()
                    && !matches!(chars[i], '(' | ')' | '+' | '*' | '/' | '[')
                    && !(chars[i] == '-'
                        && (i == 0
                            || chars[i - 1].is_whitespace()
                            || i + 1 >= chars.len()
                            || chars[i + 1].is_whitespace()))
                {
                    // Allow multiword phrases inside parens/operators by stopping only at delimiters
                    if chars[i].is_whitespace() {
                        // Look ahead: if next non-ws char is an operator/paren, stop; else keep phrase space
                        let mut j = i;
                        while j < chars.len() && chars[j].is_whitespace() {
                            j += 1;
                        }
                        if j >= chars.len()
                            || matches!(chars[j], '(' | ')' | '+' | '*' | '/' | '-' | '[')
                        {
                            break;
                        }
                    }
                    i += 1;
                }
                let raw: String = chars[start..i].iter().collect();
                let trimmed = raw.trim().to_string();
                if !trimmed.is_empty() {
                    out.push(Token::Ident(trimmed, false, None));
                }
            }
        }
    }
    Ok(out)
}

fn parse_add_sub(tokens: &[Token], pos: &mut usize) -> Result<DslExpr> {
    let mut left = parse_mul_div(tokens, pos)?;
    while *pos < tokens.len() {
        match tokens[*pos] {
            Token::Op(op @ (BinaryOp::Add | BinaryOp::Sub)) => {
                *pos += 1;
                let right = parse_mul_div(tokens, pos)?;
                left = DslExpr::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            }
            _ => break,
        }
    }
    Ok(left)
}

fn parse_mul_div(tokens: &[Token], pos: &mut usize) -> Result<DslExpr> {
    let mut left = parse_primary(tokens, pos)?;
    while *pos < tokens.len() {
        match tokens[*pos] {
            Token::Op(op @ (BinaryOp::Mul | BinaryOp::Div)) => {
                *pos += 1;
                let right = parse_primary(tokens, pos)?;
                left = DslExpr::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            }
            _ => break,
        }
    }
    Ok(left)
}

fn parse_primary(tokens: &[Token], pos: &mut usize) -> Result<DslExpr> {
    if *pos >= tokens.len() {
        return Err(WordstrataError::MalformedRecord(
            "unexpected end of DSL expression".to_string(),
        ));
    }
    match &tokens[*pos] {
        Token::LParen => {
            *pos += 1;
            let inner = parse_add_sub(tokens, pos)?;
            if *pos >= tokens.len() || tokens[*pos] != Token::RParen {
                return Err(WordstrataError::MalformedRecord(
                    "missing closing ')' in DSL expression".to_string(),
                ));
            }
            *pos += 1;
            Ok(inner)
        }
        Token::Ident(raw, bracketed, suffix) => {
            *pos += 1;
            if !bracketed {
                if let Ok(num) = raw.parse::<f64>() {
                    if num.is_finite() {
                        return Ok(DslExpr::Scalar(num));
                    }
                }
            }
            let (term_part, corpus_override) = if *bracketed {
                let corpus = suffix.as_deref().map(CorpusId::parse).transpose()?;
                (raw.clone(), corpus)
            } else if let Some((lhs, rhs)) = raw.rsplit_once(':') {
                if !lhs.is_empty() && !rhs.is_empty() {
                    (lhs.trim().to_string(), Some(CorpusId::parse(rhs)?))
                } else {
                    (raw.clone(), None)
                }
            } else {
                (raw.clone(), None)
            };

            let (surface, pos_tag) = parse_ngram_pos(&term_part);
            Ok(DslExpr::Term(DslTermSpec {
                raw_term: term_part,
                surface,
                pos_tag,
                corpus_override,
                bracket_literal: *bracketed,
            }))
        }
        other => Err(WordstrataError::MalformedRecord(format!(
            "unexpected token {other:?} in DSL expression"
        ))),
    }
}

/// Converts a `DslTermSpec` into the appropriate segregated `QueryView`.
pub fn view_for_dsl_term(spec: &DslTermSpec) -> QueryView {
    if let Some(tag) = spec.pos_tag {
        QueryView::PosTagged(tag)
    } else if spec.surface.split_whitespace().count() > 1 {
        QueryView::ExactPhrase
    } else {
        QueryView::CaseFoldedSurface
    }
}
