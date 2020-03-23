//! WordNet 3.1 and SCOWL 2020.12.07 lexicon parsers, harmonizer, compressed Term Trie,
//! and checksummed binary `.wslx` snapshot storage.

pub mod derivations;
pub mod domain_index;
pub mod domains;
pub mod flat_trie;
pub mod frequency_bands;
pub mod homograph_audit;
pub mod phonetics;
pub mod radix_index;
pub mod scowl;
pub mod store;
pub mod trie;
pub mod wordnet;

pub use derivations::{
    analyze_derivation, build_derivational_clusters, DerivationalCluster, DerivationalRule,
};
pub use domain_index::{DomainOverlapReport, SemanticDomainIndex, DOMAIN_INDEX_MAGIC};
pub use domains::{
    lex_filenum_name, parse_wordnet_domains_tar_gz, DomainCorpusSummary, LemmaDomainProfile,
};
pub use flat_trie::{FlatPrefixDirectory, FLAT_TRIE_MAGIC};
pub use frequency_bands::{
    classify_frequency_stratum, count_strata, draw_stratified_lexicon_sample, FrequencyStratum,
    StratifiedSampleItem,
};
pub use homograph_audit::{
    audit_lexicon_ambiguity, score_homograph_risk, HomographRiskLevel, HomographRiskProfile,
    LexiconAmbiguityAudit,
};
pub use phonetics::{
    simplified_metaphone, soundex_code, PhoneticBucketIndex, PhoneticSignature,
};
pub use radix_index::{FrontCodedLexiconTable, InflectionReverseIndex};

pub use scowl::{parse_scowl_tar_gz, ScowlRecord, ScowlSummary, VariantPair};
pub use store::{
    build_harmonized_lexicon, LexiconEntry, LexiconManifest, LexiconSnapshot, WSLX_MAGIC,
    WSLX_VERSION,
};
pub use trie::{TermTrie, TrieCandidate, TrieQueryStats};
pub use wordnet::{parse_wordnet_tar_gz, WordNetEntry, WordNetPos, WordNetSummary};
