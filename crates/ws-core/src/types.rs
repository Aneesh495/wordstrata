use crate::error::{Result, WordstrataError};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Minimum supported calendar year for historical lexical indexing.
pub const MIN_VALID_YEAR: i16 = 1400;
/// Maximum supported calendar year for historical lexical indexing.
pub const MAX_VALID_YEAR: i16 = 2100;
/// Google Books Ngram v3 (20200217) corpus-wide inclusion floor (>40 occurrences).
pub const CENSORING_FLOOR_V3: u64 = 40;

/// Validated calendar year.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Year(pub i16);

impl Year {
    pub fn new(raw: i32) -> Result<Self> {
        if raw < MIN_VALID_YEAR as i32 || raw > MAX_VALID_YEAR as i32 {
            return Err(WordstrataError::InvalidYear(
                raw,
                MIN_VALID_YEAR,
                MAX_VALID_YEAR,
            ));
        }
        Ok(Self(raw as i16))
    }

    pub fn as_i16(self) -> i16 {
        self.0
    }
}

impl fmt::Display for Year {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Stable 64-bit identifier of the unnormalized raw surface string bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RawSurfaceId(pub u64);

/// Dense deterministic identifier assigned to canonical entries during lexicon freeze.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanonicalLexemeId(pub u32);

/// Pinned corpus identifier across Google Books Ngram releases and independent references.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CorpusId {
    #[serde(rename = "eng-2020")]
    Eng2020,
    #[serde(rename = "eng-us-2020")]
    EngUs2020,
    #[serde(rename = "eng-gb-2020")]
    EngGb2020,
    #[serde(rename = "eng-fiction-2020")]
    EngFiction2020,
    #[serde(rename = "eng-1m-2009")]
    Eng1M2009,
    #[serde(rename = "us-inaugural")]
    UsInaugural,
    #[serde(rename = "us-state-union")]
    UsStateUnion,
    #[serde(rename = "brown-1961")]
    Brown1961,
    #[serde(rename = "openalex-en")]
    OpenAlexEn,
    #[serde(rename = "synthetic-oracle")]
    SyntheticOracle,
}

impl CorpusId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eng2020 => "eng-2020",
            Self::EngUs2020 => "eng-us-2020",
            Self::EngGb2020 => "eng-gb-2020",
            Self::EngFiction2020 => "eng-fiction-2020",
            Self::Eng1M2009 => "eng-1m-2009",
            Self::UsInaugural => "us-inaugural",
            Self::UsStateUnion => "us-state-union",
            Self::Brown1961 => "brown-1961",
            Self::OpenAlexEn => "openalex-en",
            Self::SyntheticOracle => "synthetic-oracle",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "eng" | "eng-2020" | "googlebooks-eng-20200217" => Ok(Self::Eng2020),
            "eng-us" | "eng-us-2020" | "googlebooks-eng-us-20200217" => Ok(Self::EngUs2020),
            "eng-gb" | "eng-gb-2020" | "googlebooks-eng-gb-20200217" => Ok(Self::EngGb2020),
            "eng-fiction" | "eng-fiction-2020" | "googlebooks-eng-fiction-20200217" => {
                Ok(Self::EngFiction2020)
            }
            "eng-1m" | "eng-1m-2009" | "googlebooks-eng-1m-20090715" => Ok(Self::Eng1M2009),
            "us-inaugural" | "inaugural" => Ok(Self::UsInaugural),
            "us-state-union" | "state-union" | "state_union" => Ok(Self::UsStateUnion),
            "brown" | "brown-1961" => Ok(Self::Brown1961),
            "openalex" | "openalex-en" => Ok(Self::OpenAlexEn),
            "synthetic" | "synthetic-oracle" => Ok(Self::SyntheticOracle),
            _ => Err(WordstrataError::UnknownCorpus(s.to_string())),
        }
    }

    /// True if `self` and `other` share underlying source book populations and cannot be
    /// summed or treated as statistically independent observations.
    pub fn overlaps_with(self, other: Self) -> bool {
        if self == other {
            return true;
        }
        let is_gbooks_2020 = |c: Self| {
            matches!(
                c,
                Self::Eng2020 | Self::EngUs2020 | Self::EngGb2020 | Self::EngFiction2020
            )
        };
        // `eng-2020` is a superset of `eng-us`, `eng-gb`, and `eng-fiction`.
        if (self == Self::Eng2020 && is_gbooks_2020(other))
            || (other == Self::Eng2020 && is_gbooks_2020(self))
        {
            return true;
        }
        // `eng-fiction` contains both US and GB fiction books; `eng-1m` shares earlier Google scans.
        if (self == Self::EngFiction2020
            && matches!(other, Self::EngUs2020 | Self::EngGb2020 | Self::Eng1M2009))
            || (other == Self::EngFiction2020
                && matches!(self, Self::EngUs2020 | Self::EngGb2020 | Self::Eng1M2009))
        {
            return true;
        }
        if (self == Self::Eng1M2009 && is_gbooks_2020(other))
            || (other == Self::Eng1M2009 && is_gbooks_2020(self))
        {
            return true;
        }
        false
    }

    /// Returns whether this corpus uses an aggregate >40 censoring floor or full raw counts.
    pub fn censoring_floor(self) -> Option<u64> {
        match self {
            Self::Eng2020 | Self::EngUs2020 | Self::EngGb2020 | Self::EngFiction2020 => {
                Some(CENSORING_FLOOR_V3)
            }
            Self::Eng1M2009 => Some(CENSORING_FLOOR_V3),
            Self::UsInaugural
            | Self::UsStateUnion
            | Self::Brown1961
            | Self::OpenAlexEn
            | Self::SyntheticOracle => None,
        }
    }

    pub fn is_raw_enumerated(self) -> bool {
        self.censoring_floor().is_none()
    }
}

impl fmt::Display for CorpusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Descriptive provenance metadata for a pinned corpus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusDescriptor {
    pub id: CorpusId,
    pub persistent_version: String,
    pub license: String,
    pub country_scope: String,
    pub genre_scope: String,
    pub declared_min_year: i16,
    pub declared_max_year: i16,
    pub censoring_floor: Option<u64>,
    pub raw_enumerated: bool,
}

/// Google Books universal part-of-speech suffix tags plus structural boundary tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum PosTag {
    Noun,
    Propn,
    Verb,
    Adj,
    Adv,
    Pron,
    Det,
    Adp,
    Num,
    Conj,
    Prt,
    Start,
    End,
    Root,
    Other,
}

impl PosTag {
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Noun => "_NOUN",
            Self::Propn => "_PROPN",
            Self::Verb => "_VERB",
            Self::Adj => "_ADJ",
            Self::Adv => "_ADV",
            Self::Pron => "_PRON",
            Self::Det => "_DET",
            Self::Adp => "_ADP",
            Self::Num => "_NUM",
            Self::Conj => "_CONJ",
            Self::Prt => "_PRT",
            Self::Start => "_START_",
            Self::End => "_END_",
            Self::Root => "_ROOT_",
            Self::Other => "_X",
        }
    }

    pub fn from_suffix(s: &str) -> Option<Self> {
        match s {
            "_NOUN" | "_NOUN_" => Some(Self::Noun),
            "_PROPN" | "_PROPN_" => Some(Self::Propn),
            "_VERB" | "_VERB_" => Some(Self::Verb),
            "_ADJ" | "_ADJ_" => Some(Self::Adj),
            "_ADV" | "_ADV_" => Some(Self::Adv),
            "_PRON" | "_PRON_" => Some(Self::Pron),
            "_DET" | "_DET_" => Some(Self::Det),
            "_ADP" | "_ADP_" => Some(Self::Adp),
            "_NUM" | "_NUM_" => Some(Self::Num),
            "_CONJ" | "_CONJ_" => Some(Self::Conj),
            "_PRT" | "_PRT_" => Some(Self::Prt),
            "_START_" => Some(Self::Start),
            "_END_" => Some(Self::End),
            "_ROOT_" => Some(Self::Root),
            "_X" | "_." | "_PUNCT" => Some(Self::Other),
            _ => None,
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::Noun => 1,
            Self::Propn => 2,
            Self::Verb => 3,
            Self::Adj => 4,
            Self::Adv => 5,
            Self::Pron => 6,
            Self::Det => 7,
            Self::Adp => 8,
            Self::Num => 9,
            Self::Conj => 10,
            Self::Prt => 11,
            Self::Start => 12,
            Self::End => 13,
            Self::Root => 14,
            Self::Other => 15,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => None,
            1 => Some(Self::Noun),
            2 => Some(Self::Propn),
            3 => Some(Self::Verb),
            4 => Some(Self::Adj),
            5 => Some(Self::Adv),
            6 => Some(Self::Pron),
            7 => Some(Self::Det),
            8 => Some(Self::Adp),
            9 => Some(Self::Num),
            10 => Some(Self::Conj),
            11 => Some(Self::Prt),
            12 => Some(Self::Start),
            13 => Some(Self::End),
            14 => Some(Self::Root),
            15 => Some(Self::Other),
            _ => None,
        }
    }
}

/// Editorial / structural lexical class distinguishing ambiguous dictionary items.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LexicalCategory {
    CommonWord,
    ProperName,
    Initialism,
    Numeric,
    Abbreviation,
    SpellingVariant,
    ArchaicForm,
    Compound,
    Technical,
    MultiwordExpression,
    UnobservableSense,
    OutOfLexicon,
}

impl LexicalCategory {
    pub fn as_code(self) -> u8 {
        match self {
            Self::CommonWord => 0,
            Self::ProperName => 1,
            Self::Initialism => 2,
            Self::Numeric => 3,
            Self::Abbreviation => 4,
            Self::SpellingVariant => 5,
            Self::ArchaicForm => 6,
            Self::Compound => 7,
            Self::Technical => 8,
            Self::MultiwordExpression => 9,
            Self::UnobservableSense => 10,
            Self::OutOfLexicon => 11,
        }
    }

    pub fn from_code(code: u8) -> Self {
        match code {
            0 => Self::CommonWord,
            1 => Self::ProperName,
            2 => Self::Initialism,
            3 => Self::Numeric,
            4 => Self::Abbreviation,
            5 => Self::SpellingVariant,
            6 => Self::ArchaicForm,
            7 => Self::Compound,
            8 => Self::Technical,
            9 => Self::MultiwordExpression,
            10 => Self::UnobservableSense,
            _ => Self::OutOfLexicon,
        }
    }
}

/// Explicitly segregated query views preventing duplicate counting across representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryView {
    StrictSurface,
    CaseFoldedSurface,
    PosTagged(PosTag),
    InflectionFamily,
    HistoricalOrthography,
    ExactPhrase,
}

impl fmt::Display for QueryView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StrictSurface => f.write_str("strict_surface"),
            Self::CaseFoldedSurface => f.write_str("case_folded_surface"),
            Self::PosTagged(tag) => write!(f, "pos_tagged{}", tag.suffix()),
            Self::InflectionFamily => f.write_str("inflection_family"),
            Self::HistoricalOrthography => f.write_str("historical_orthography"),
            Self::ExactPhrase => f.write_str("exact_phrase"),
        }
    }
}

/// Why an entry-year cell could not be observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailabilityReason {
    YearZeroDenominator,
    YearOutsideCorpusSpan,
    PartitionNotIngested,
    NgramOrderExceedsIngested,
    OutOfLexiconUnindexed,
    UnsupportedViewForCorpus,
}

/// Exact observation semantics for one entry-corpus-view-year cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ObservationStatus {
    Observed {
        match_count: u64,
        volume_count: u64,
        ppm: f64,
        doc_rate_ppm: Option<f64>,
    },
    CensoredBelowThreshold {
        upper_bound_corpus_total: u64,
        upper_bound_ppm: Option<f64>,
    },
    Unavailable {
        reason: UnavailabilityReason,
    },
    MeasurableZero {
        total_tokens: u64,
        total_docs: u64,
    },
}

/// Annual corpus denominator record parsed from `totalcounts-1` or counted from raw text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenominatorRow {
    pub year: Year,
    pub match_count: u64,
    pub page_count: u64,
    pub volume_count: u64,
}

/// Single resolved annual record returned by query APIs and exports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnualObservation {
    pub year: i16,
    pub corpus: CorpusId,
    pub view: QueryView,
    pub status: ObservationStatus,
}
