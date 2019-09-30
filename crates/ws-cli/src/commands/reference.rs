use anyhow::{ensure, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::Path;
use ws_core::{sha256_hex, CorpusId};
use ws_index::build_corpus_index_from_raw;
use ws_ingest::{
    fetch_url_bytes_verified, ingest_raw_document_set, recount_deterministic_sample,
    RawDocumentInput, RecountVerification,
};
use ws_lexicon::LexiconSnapshot;
use zip::ZipArchive;

const INAUGURAL_URL: &str =
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/inaugural.zip";
const STATE_UNION_URL: &str =
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/state_union.zip";
const BROWN_URL: &str =
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip";

#[derive(Debug, Deserialize)]
struct OpenAlexResponse {
    results: Vec<OpenAlexWork>,
}

#[derive(Debug, Deserialize)]
struct OpenAlexWork {
    id: String,
    publication_year: Option<i16>,
    title: Option<String>,
    abstract_inverted_index: Option<BTreeMap<String, Vec<usize>>>,
}

#[derive(Debug, Serialize)]
struct ReferenceCorpusSummary {
    corpus: String,
    license: String,
    documents: usize,
    total_tokens: u64,
    unique_types: usize,
    recount_exact_match: bool,
    recount_sample_docs: usize,
    recount_tokens: u64,
    jsonl_sha256: String,
}

pub fn run(profile: &str, lexicon_path: &Path, index_dir: &Path, out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let lexicon = LexiconSnapshot::load_wslx(lexicon_path)?;
    let build_id = format!("ref-{}-{}", profile, Utc::now().format("%Y%m%dT%H%M%SZ"));

    let mut summaries = Vec::new();

    let inaugural_docs = load_nltk_dated_zip(
        &out_dir.join("cache_inaugural.zip"),
        INAUGURAL_URL,
        "inaugural",
        "political_speech",
    )?;
    summaries.push(process_reference_set(
        CorpusId::UsInaugural,
        "nltk-inaugural-1789-2021",
        "PublicDomain-USGov",
        &build_id,
        &inaugural_docs,
        &lexicon,
        index_dir,
        out_dir,
    )?);

    let sou_docs = load_nltk_dated_zip(
        &out_dir.join("cache_state_union.zip"),
        STATE_UNION_URL,
        "state_union",
        "political_speech",
    )?;
    summaries.push(process_reference_set(
        CorpusId::UsStateUnion,
        "nltk-state-union-1945-2006",
        "PublicDomain-USGov",
        &build_id,
        &sou_docs,
        &lexicon,
        index_dir,
        out_dir,
    )?);

    let brown_docs = load_brown_zip(&out_dir.join("cache_brown.zip"), BROWN_URL)?;
    summaries.push(process_reference_set(
        CorpusId::Brown1961,
        "brown-corpus-1961",
        "Brown-Permission-Redistributable",
        &build_id,
        &brown_docs,
        &lexicon,
        index_dir,
        out_dir,
    )?);

    let oa_jsonl = out_dir.join("openalex-en.jsonl");
    let oa_docs = load_or_fetch_openalex(profile, &oa_jsonl)?;
    summaries.push(process_reference_set(
        CorpusId::OpenAlexEn,
        "openalex-en-abstracts-1900-2019",
        "CC0-1.0",
        &build_id,
        &oa_docs,
        &lexicon,
        index_dir,
        out_dir,
    )?);

    fs::write(
        out_dir.join("reference_manifest.json"),
        serde_json::to_vec_pretty(&summaries)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&summaries)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn process_reference_set(
    corpus_id: CorpusId,
    version: &str,
    license: &str,
    build_id: &str,
    docs: &[RawDocumentInput],
    lexicon: &LexiconSnapshot,
    index_dir: &Path,
    out_dir: &Path,
) -> Result<ReferenceCorpusSummary> {
    let jsonl_path = out_dir.join(format!("{}.jsonl", corpus_id.as_str()));
    write_docs_jsonl(&jsonl_path, docs)?;
    let raw_bytes = fs::read(&jsonl_path)?;
    let jsonl_sha256 = sha256_hex(&raw_bytes);

    let counts = ingest_raw_document_set(corpus_id, docs);
    let recount = recount_deterministic_sample(corpus_id, docs, 3);
    ensure!(
        recount.exact_match,
        "independent recount failed for {}: expected {}, got {}",
        corpus_id,
        recount.expected_tokens,
        recount.recounted_tokens
    );

    build_corpus_index_from_raw(
        &counts,
        version,
        license,
        build_id,
        lexicon,
        &index_dir.join(corpus_id.as_str()),
    )?;

    Ok(ReferenceCorpusSummary {
        corpus: corpus_id.as_str().to_string(),
        license: license.to_string(),
        documents: counts.stats.documents_processed,
        total_tokens: counts.stats.total_tokens,
        unique_types: counts.stats.unique_surface_types,
        recount_exact_match: recount.exact_match,
        recount_sample_docs: recount.sample_doc_count,
        recount_tokens: recount.recounted_tokens,
        jsonl_sha256,
    })
}

fn load_or_fetch_cached(cache_path: &Path, url: &str) -> Result<Vec<u8>> {
    if cache_path.exists() {
        return Ok(fs::read(cache_path)?);
    }
    let (bytes, _) = fetch_url_bytes_verified(url, 120, 3)?;
    fs::write(cache_path, &bytes)?;
    Ok(bytes)
}

fn load_nltk_dated_zip(
    cache_path: &Path,
    url: &str,
    prefix: &str,
    genre: &str,
) -> Result<Vec<RawDocumentInput>> {
    let bytes = load_or_fetch_cached(cache_path, url)?;
    let mut zip = ZipArchive::new(Cursor::new(bytes))?;
    let mut docs = Vec::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        if !name.ends_with(".txt") || !name.contains(prefix) {
            continue;
        }
        let fname = name.rsplit('/').next().unwrap_or(&name);
        let Some((year_str, _)) = fname.split_once('-') else {
            continue;
        };
        let Ok(year) = year_str.parse::<i16>() else {
            continue;
        };
        let mut raw = Vec::new();
        entry.read_to_end(&mut raw)?;
        let text = String::from_utf8_lossy(&raw).into_owned();
        docs.push(RawDocumentInput {
            doc_id: fname.to_string(),
            year,
            genre: genre.to_string(),
            text,
        });
    }
    docs.sort_by(|a, b| a.year.cmp(&b.year).then(a.doc_id.cmp(&b.doc_id)));
    Ok(docs)
}

fn load_brown_zip(cache_path: &Path, url: &str) -> Result<Vec<RawDocumentInput>> {
    let bytes = load_or_fetch_cached(cache_path, url)?;
    let mut zip = ZipArchive::new(Cursor::new(bytes))?;
    let mut docs = Vec::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        let fname = name.rsplit('/').next().unwrap_or(&name);
        if !(fname.starts_with('c') && fname.len() == 4) {
            continue;
        }
        let genre = brown_genre_code(fname.as_bytes()[1] as char).to_string();
        let mut raw = Vec::new();
        entry.read_to_end(&mut raw)?;
        let text_tagged = String::from_utf8_lossy(&raw);
        let mut plain_tokens = Vec::new();
        for tok in text_tagged.split_whitespace() {
            if let Some((word, _tag)) = tok.rsplit_once('/') {
                if !word.is_empty() {
                    plain_tokens.push(word);
                }
            }
        }
        docs.push(RawDocumentInput {
            doc_id: fname.to_string(),
            year: 1961,
            genre,
            text: plain_tokens.join(" "),
        });
    }
    docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
    Ok(docs)
}

fn brown_genre_code(ch: char) -> &'static str {
    match ch {
        'a' => "press_reportage",
        'b' => "press_editorial",
        'c' => "press_reviews",
        'd' => "religion",
        'e' => "skills_hobbies",
        'f' => "popular_lore",
        'g' => "belles_lettres",
        'h' => "government",
        'j' => "learned",
        'k' | 'l' | 'm' | 'n' | 'p' | 'r' => "fiction",
        _ => "misc",
    }
}

fn load_or_fetch_openalex(profile: &str, jsonl_path: &Path) -> Result<Vec<RawDocumentInput>> {
    if jsonl_path.exists() {
        let existing = read_docs_jsonl(jsonl_path)?;
        let min_expected = if profile == "full" { 10_000 } else { 400 };
        if existing.len() >= min_expected {
            return Ok(existing);
        }
    }

    let years: Vec<i16> = if profile == "full" {
        (1900..=2019).collect()
    } else {
        (1900..=2019).step_by(5).collect()
    };
    let per_page = if profile == "full" { 200 } else { 40 };

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .user_agent("Wordstrata/0.1 (mailto:research@wordstrata.local)")
        .build()?;

    let mut docs = Vec::new();
    for yr in years {
        let url = format!(
            "https://api.openalex.org/works?filter=language:en,has_abstract:true,publication_year:{yr}&per-page={per_page}&select=id,publication_year,title,abstract_inverted_index"
        );
        let mut resp_ok: Option<OpenAlexResponse> = None;
        for attempt in 0..3 {
            if let Ok(r) = client.get(&url).send() {
                if r.status().is_success() {
                    if let Ok(bytes) = r.bytes() {
                        if let Ok(parsed) = serde_json::from_slice::<OpenAlexResponse>(&bytes) {
                            resp_ok = Some(parsed);
                            break;
                        }
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(250 * (1 << attempt)));
        }
        let Some(parsed) = resp_ok else {
            continue;
        };
        for w in parsed.results {
            let Some(inv) = w.abstract_inverted_index else {
                continue;
            };
            let abs_text = reconstruct_inverted_index(&inv);
            if abs_text.is_empty() {
                continue;
            }
            let full_text = match w.title {
                Some(t) if !t.is_empty() => format!("{t}. {abs_text}"),
                _ => abs_text,
            };
            docs.push(RawDocumentInput {
                doc_id: w.id,
                year: w.publication_year.unwrap_or(yr),
                genre: "scholarly_abstract".to_string(),
                text: full_text,
            });
        }
    }
    write_docs_jsonl(jsonl_path, &docs)?;
    Ok(docs)
}

fn reconstruct_inverted_index(inv: &BTreeMap<String, Vec<usize>>) -> String {
    let mut max_pos = 0usize;
    for positions in inv.values() {
        for &p in positions {
            if p > max_pos {
                max_pos = p;
            }
        }
    }
    if max_pos > 10_000 {
        return String::new();
    }
    let mut slots = vec![String::new(); max_pos + 1];
    for (word, positions) in inv {
        for &p in positions {
            if p < slots.len() {
                slots[p] = word.clone();
            }
        }
    }
    slots
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_docs_jsonl(path: &Path, docs: &[RawDocumentInput]) -> Result<()> {
    let mut w = File::create(path)?;
    for d in docs {
        serde_json::to_writer(&mut w, d)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    Ok(())
}

fn read_docs_jsonl(path: &Path) -> Result<Vec<RawDocumentInput>> {
    let r = BufReader::new(File::open(path)?);
    let mut docs = Vec::new();
    for line in r.lines() {
        let l = line?;
        if !l.trim().is_empty() {
            docs.push(serde_json::from_str(&l)?);
        }
    }
    Ok(docs)
}

pub fn run_recount(reference_dir: &Path, stride: usize, out: Option<&Path>) -> Result<()> {
    let mut reports: Vec<RecountVerification> = Vec::new();
    for (cid, fname) in [
        (CorpusId::UsInaugural, "us-inaugural.jsonl"),
        (CorpusId::UsStateUnion, "us-state-union.jsonl"),
        (CorpusId::Brown1961, "brown-1961.jsonl"),
        (CorpusId::OpenAlexEn, "openalex-en.jsonl"),
    ] {
        let p = reference_dir.join(fname);
        if p.exists() {
            let docs = read_docs_jsonl(&p)?;
            let rep = recount_deterministic_sample(cid, &docs, stride);
            ensure!(rep.exact_match, "recount mismatch in {fname}");
            reports.push(rep);
        }
    }
    let json = serde_json::to_string_pretty(&reports)?;
    if let Some(o) = out {
        fs::write(o, &json)?;
    }
    println!("{json}");
    Ok(())
}
