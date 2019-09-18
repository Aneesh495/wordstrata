use thiserror::Error;

/// Domain-wide result alias for `ws-core` and downstream crates.
pub type Result<T> = std::result::Result<T, WordstrataError>;

/// Typed error hierarchy enforcing data semantics, invariants, and IO boundaries.
#[derive(Debug, Error)]
pub enum WordstrataError {
    #[error("year {0} outside supported range [{1}, {2}]")]
    InvalidYear(i32, i16, i16),

    #[error("unknown corpus identifier: {0}")]
    UnknownCorpus(String),

    #[error("unrecognized POS tag suffix: {0}")]
    InvalidPosTag(String),

    #[error("malformed ngram or token payload: {0}")]
    MalformedRecord(String),

    #[error("prohibited aggregation: cannot sum tagged POS rows with untagged surface rows")]
    DoubleCountPosAttempt,

    #[error("prohibited independence or summation across overlapping corpora: {0} and {1}")]
    OverlappingCorpora(String, String),

    #[error("denominator missing or zero for corpus {corpus} year {year}")]
    DenominatorMissing { corpus: String, year: i16 },

    #[error("binary checksum mismatch in {context}: expected {expected}, actual {actual}")]
    ChecksumMismatch {
        context: String,
        expected: String,
        actual: String,
    },

    #[error("binary format version mismatch in {context}: expected {expected}, got {actual}")]
    FormatVersionMismatch {
        context: String,
        expected: u32,
        actual: u32,
    },

    #[error("storage budget cap exceeded: {used_bytes} bytes >= cap {cap_bytes} bytes")]
    StorageBudgetExceeded { used_bytes: u64, cap_bytes: u64 },

    #[error("lexicon hash mismatch: expected {expected}, got {actual}")]
    LexiconHashMismatch { expected: String, actual: String },

    #[error("query view {view} is unsupported for corpus {corpus}")]
    UnsupportedView { view: String, corpus: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
