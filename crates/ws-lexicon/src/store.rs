use crate::scowl::{ScowlRecord, ScowlSummary, VariantPair};
use crate::trie::TermTrie;
use crate::wordnet::{WordNetEntry, WordNetPos, WordNetSummary};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use ws_core::{
    classify_lexical_category, generate_regular_inflections, normalize_ngram, sha256_bytes,
    sha256_hex, BinaryEnvelopeHeader, CanonicalLexemeId, LexicalCategory, RawSurfaceId, Result,
    ReversibleSurfaceMap, WordstrataError, ENVELOPE_HEADER_LEN,
};

pub const WSLX_MAGIC: [u8; 8] = *b"WSLX0001";
pub const WSLX_VERSION: u32 = 1;

/// Harmonized entry in the pinned Wordstrata English lexicon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconEntry {
    pub id: CanonicalLexemeId,
    pub canonical: String,
    pub display_form: String,
    pub raw_id: RawSurfaceId,
    pub family_id: u32,
    pub category: LexicalCategory,
    pub word_count: u8,
    pub wordnet_poses: Vec<WordNetPos>,
    pub sense_count: u32,
    pub scowl_tier: Option<u8>,
    pub dialects: Vec<String>,
    pub inflections: Vec<String>,
    pub variant_counterparts: Vec<String>,
}

/// Provenance and summary counts for a frozen `.wslx` lexicon snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconManifest {
    pub format_version: u32,
    pub lexicon_sha256: String,
    pub entry_count: usize,
    pub single_word_count: usize,
    pub multiword_count: usize,
    pub family_count: usize,
    pub variant_pair_count: usize,
    pub wordnet_summary: WordNetSummary,
    pub scowl_summary: ScowlSummary,
    pub category_counts: BTreeMap<String, usize>,
}

/// Complete frozen lexicon snapshot with trie, reverse maps, and variant pairs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconSnapshot {
    pub manifest: LexiconManifest,
    pub entries: Vec<LexiconEntry>,
    pub trie: TermTrie,
    pub surface_map: ReversibleSurfaceMap,
    pub variant_pairs: Vec<VariantPair>,
}

impl LexiconSnapshot {
    pub fn lookup_exact(&self, query: &str) -> Option<&LexiconEntry> {
        let norm = normalize_ngram(query);
        if let Some(id) = self.trie.get_exact(&norm.canonical_folded) {
            return self.entries.get(id.0 as usize);
        }
        if norm.canonical_hyphen_space != norm.canonical_folded {
            if let Some(id) = self.trie.get_exact(&norm.canonical_hyphen_space) {
                return self.entries.get(id.0 as usize);
            }
        }
        None
    }

    pub fn save_wslx(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json_bytes = serde_json::to_vec(self)
            .map_err(|e| WordstrataError::MalformedRecord(format!("serialize lexicon: {e}")))?;
        let compressed = zstd::stream::encode_all(json_bytes.as_slice(), 6)
            .map_err(|e| WordstrataError::MalformedRecord(format!("zstd compress lexicon: {e}")))?;
        let hdr = BinaryEnvelopeHeader {
            magic: WSLX_MAGIC,
            version: WSLX_VERSION,
            flags: 1, // zstd-compressed JSON payload
            payload_sha256: sha256_bytes(&compressed),
        };
        let tmp = path.with_extension("wslx.tmp");
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&hdr.encode())?;
            f.write_all(&compressed)?;
            f.sync_all()?;
        }
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn load_wslx(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        let hdr = BinaryEnvelopeHeader::decode_and_verify(
            &bytes,
            &WSLX_MAGIC,
            WSLX_VERSION,
            "lexicon.wslx",
        )?;
        let payload = &bytes[ENVELOPE_HEADER_LEN..];
        let actual_sha = sha256_bytes(payload);
        if actual_sha != hdr.payload_sha256 {
            return Err(WordstrataError::ChecksumMismatch {
                context: "lexicon.wslx payload sha256".to_string(),
                expected: sha256_hex(&hdr.payload_sha256),
                actual: sha256_hex(&actual_sha),
            });
        }
        let decompressed = zstd::stream::decode_all(payload).map_err(|e| {
            WordstrataError::MalformedRecord(format!("zstd decompress lexicon: {e}"))
        })?;
        serde_json::from_slice(&decompressed)
            .map_err(|e| WordstrataError::MalformedRecord(format!("decode lexicon json: {e}")))
    }
}

struct DraftEntry {
    display_form: String,
    raw_forms: BTreeSet<String>,
    word_count: u8,
    wordnet_poses: BTreeSet<WordNetPos>,
    sense_count: u32,
    scowl_tier: Option<u8>,
    dialects: BTreeSet<String>,
    scowl_classes: BTreeSet<String>,
    inflections: BTreeSet<String>,
    variants: BTreeSet<String>,
}

/// Harmonizes WordNet 3.1 entries, SCOWL records, and US/GB variant pairs into a deterministic
/// `LexiconSnapshot` with reversible surface mappings, family IDs, and Term Trie.
pub fn build_harmonized_lexicon(
    wn_entries: &[WordNetEntry],
    wn_summary: WordNetSummary,
    scowl_records: &BTreeMap<String, ScowlRecord>,
    variant_pairs: Vec<VariantPair>,
    scowl_summary: ScowlSummary,
) -> LexiconSnapshot {
    let mut surface_map = ReversibleSurfaceMap::default();
    let mut drafts: BTreeMap<String, DraftEntry> = BTreeMap::new();

    for wn in wn_entries {
        let norm = normalize_ngram(&wn.display_form);
        let key = norm.canonical_folded.clone();
        if key.is_empty() {
            continue;
        }
        surface_map.record(&wn.raw_lemma, &key);
        surface_map.record(&wn.display_form, &key);

        let d = drafts.entry(key).or_insert_with(|| DraftEntry {
            display_form: wn.display_form.clone(),
            raw_forms: BTreeSet::new(),
            word_count: wn.word_count,
            wordnet_poses: BTreeSet::new(),
            sense_count: 0,
            scowl_tier: None,
            dialects: BTreeSet::new(),
            scowl_classes: BTreeSet::new(),
            inflections: BTreeSet::new(),
            variants: BTreeSet::new(),
        });
        d.raw_forms.insert(wn.raw_lemma.clone());
        for &p in &wn.poses {
            d.wordnet_poses.insert(p);
        }
        d.sense_count = d.sense_count.saturating_add(wn.total_senses);
        for inf in &wn.inflected_forms {
            d.inflections.insert(inf.to_lowercase());
        }
        if wn.word_count == 1 {
            for p in &wn.poses {
                for reg in generate_regular_inflections(&wn.display_form, Some(p.as_str())) {
                    d.inflections.insert(reg);
                }
            }
        }
    }

    for (raw_word, rec) in scowl_records {
        let norm = normalize_ngram(raw_word);
        let key = norm.canonical_folded.clone();
        if key.is_empty() {
            continue;
        }
        surface_map.record(raw_word, &key);

        let d = drafts.entry(key).or_insert_with(|| DraftEntry {
            display_form: raw_word.clone(),
            raw_forms: BTreeSet::new(),
            word_count: norm.token_count.max(1).min(255) as u8,
            wordnet_poses: BTreeSet::new(),
            sense_count: 0,
            scowl_tier: None,
            dialects: BTreeSet::new(),
            scowl_classes: BTreeSet::new(),
            inflections: BTreeSet::new(),
            variants: BTreeSet::new(),
        });
        d.raw_forms.insert(raw_word.clone());
        d.scowl_tier = Some(d.scowl_tier.map_or(rec.min_tier, |t| t.min(rec.min_tier)));
        for dia in &rec.dialects {
            d.dialects.insert(dia.clone());
        }
        for cl in &rec.classes {
            d.scowl_classes.insert(cl.clone());
        }
    }

    // Link US/GB spelling variants cleanly in both directions.
    for vp in &variant_pairs {
        if let Some(d_us) = drafts.get_mut(&vp.us_form) {
            d_us.variants.insert(vp.gb_form.clone());
        }
        if let Some(d_gb) = drafts.get_mut(&vp.gb_form) {
            d_gb.variants.insert(vp.us_form.clone());
        }
    }

    // Assign deterministic lexeme IDs and union-find-free connected component family IDs.
    let keys: Vec<String> = drafts.keys().cloned().collect();
    let mut key_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (i, k) in keys.iter().enumerate() {
        key_to_idx.insert(k.clone(), i);
    }

    let mut parent: Vec<usize> = (0..keys.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    }

    for (idx, k) in keys.iter().enumerate() {
        let d = &drafts[k];
        for inf in &d.inflections {
            if let Some(&j) = key_to_idx.get(inf) {
                union(&mut parent, idx, j);
            }
        }
        for var in &d.variants {
            if let Some(&j) = key_to_idx.get(var) {
                union(&mut parent, idx, j);
            }
        }
    }

    let mut root_to_family: BTreeMap<usize, u32> = BTreeMap::new();
    let mut next_family_id = 0u32;

    let mut entries = Vec::with_capacity(keys.len());
    let mut trie = TermTrie::new();
    let mut category_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut single_word_count = 0usize;
    let mut multiword_count = 0usize;

    for (idx, key) in keys.iter().enumerate() {
        let d = &drafts[key];
        let root = find(&mut parent, idx);
        let family_id = *root_to_family.entry(root).or_insert_with(|| {
            let id = next_family_id;
            next_family_id += 1;
            id
        });
        let category = categorize_draft(key, d);
        *category_counts
            .entry(format!("{category:?}"))
            .or_insert(0) += 1;

        if d.word_count > 1 {
            multiword_count += 1;
        } else {
            single_word_count += 1;
        }

        let lexeme_id = CanonicalLexemeId(idx as u32);
        let norm = normalize_ngram(&d.display_form);
        trie.insert(key, lexeme_id);

        entries.push(LexiconEntry {
            id: lexeme_id,
            canonical: key.clone(),
            display_form: d.display_form.clone(),
            raw_id: norm.raw_id,
            family_id,
            category,
            word_count: d.word_count,
            wordnet_poses: d.wordnet_poses.iter().copied().collect(),
            sense_count: d.sense_count,
            scowl_tier: d.scowl_tier,
            dialects: d.dialects.iter().cloned().collect(),
            inflections: d.inflections.iter().cloned().collect(),
            variant_counterparts: d.variants.iter().cloned().collect(),
        });
    }

    let mut digest_input = Vec::with_capacity(entries.len() * 16);
    for e in &entries {
        digest_input.extend_from_slice(e.canonical.as_bytes());
        digest_input.push(b'\n');
    }
    let lexicon_sha256 = sha256_hex(&digest_input);

    let manifest = LexiconManifest {
        format_version: WSLX_VERSION,
        lexicon_sha256,
        entry_count: entries.len(),
        single_word_count,
        multiword_count,
        family_count: root_to_family.len(),
        variant_pair_count: variant_pairs.len(),
        wordnet_summary: wn_summary,
        scowl_summary,
        category_counts,
    };

    LexiconSnapshot {
        manifest,
        entries,
        trie,
        surface_map,
        variant_pairs,
    }
}

fn categorize_draft(canonical: &str, d: &DraftEntry) -> LexicalCategory {
    if d.word_count > 1 {
        return LexicalCategory::MultiwordExpression;
    }
    if d.scowl_classes.contains("abbreviations") {
        return LexicalCategory::Abbreviation;
    }
    if d.scowl_classes.contains("proper-names") {
        return LexicalCategory::ProperName;
    }
    if !d.variants.is_empty()
        && (d.dialects.contains("british") || d.dialects.contains("british_z"))
        && !d.dialects.contains("american")
    {
        return LexicalCategory::SpellingVariant;
    }
    if d.scowl_tier.map_or(false, |t| t >= 80) && d.sense_count == 0 {
        return LexicalCategory::Technical;
    }
    let disp_cat = classify_lexical_category(&d.display_form, true);
    if disp_cat != LexicalCategory::CommonWord {
        disp_cat
    } else {
        classify_lexical_category(canonical, true)
    }
}
