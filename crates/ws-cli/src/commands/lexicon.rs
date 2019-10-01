use anyhow::{ensure, Result};
use serde::Serialize;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use ws_core::sha256_hex;
use ws_ingest::fetch_url_bytes_verified;
use ws_lexicon::{
    build_harmonized_lexicon, parse_scowl_tar_gz, parse_wordnet_tar_gz, LexiconManifest,
};

const WORDNET_URL: &str = "https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz";
const SCOWL_URL: &str =
    "https://downloads.sourceforge.net/project/wordlist/SCOWL/2020.12.07/scowl-2020.12.07.tar.gz";

#[derive(Serialize)]
struct LexiconBuildRecord {
    wordnet_url: String,
    wordnet_sha256: String,
    wordnet_bytes: usize,
    scowl_url: String,
    scowl_sha256: String,
    scowl_bytes: usize,
    scowl_max_tier: u8,
    manifest: LexiconManifest,
}

pub fn run(
    out_wslx: impl AsRef<Path>,
    out_manifest: impl AsRef<Path>,
    cache_dir: impl AsRef<Path>,
    scowl_max_tier: u8,
) -> Result<()> {
    let out_wslx = out_wslx.as_ref();
    let out_manifest = out_manifest.as_ref();
    let cache_dir = cache_dir.as_ref();
    fs::create_dir_all(cache_dir)?;

    let wn_cache = cache_dir.join("wn3.1.dict.tar.gz");
    let (wn_bytes, wn_sha) = load_or_fetch(&wn_cache, WORDNET_URL)?;
    tracing::info!(bytes = wn_bytes.len(), sha256 = %wn_sha, "loaded WordNet 3.1 archive");

    let sc_cache = cache_dir.join("scowl-2020.12.07.tar.gz");
    let (sc_bytes, sc_sha) = load_or_fetch(&sc_cache, SCOWL_URL)?;
    tracing::info!(bytes = sc_bytes.len(), sha256 = %sc_sha, "loaded SCOWL 2020.12.07 archive");

    let (wn_entries, wn_sum) = parse_wordnet_tar_gz(Cursor::new(&wn_bytes))?;
    let (sc_records, variant_pairs, sc_sum) =
        parse_scowl_tar_gz(Cursor::new(&sc_bytes), scowl_max_tier)?;

    let snap = build_harmonized_lexicon(&wn_entries, wn_sum, &sc_records, variant_pairs, sc_sum);
    ensure!(
        snap.manifest.entry_count >= 50_000,
        "harmonized lexicon entry_count {} < 50000 floor",
        snap.manifest.entry_count
    );

    snap.save_wslx(out_wslx)?;
    if let Some(parent) = out_manifest.parent() {
        fs::create_dir_all(parent)?;
    }
    let rec = LexiconBuildRecord {
        wordnet_url: WORDNET_URL.to_string(),
        wordnet_sha256: wn_sha,
        wordnet_bytes: wn_bytes.len(),
        scowl_url: SCOWL_URL.to_string(),
        scowl_sha256: sc_sha,
        scowl_bytes: sc_bytes.len(),
        scowl_max_tier,
        manifest: snap.manifest.clone(),
    };
    fs::write(out_manifest, serde_json::to_vec_pretty(&rec)?)?;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "lexicon_path": out_wslx,
            "entry_count": snap.manifest.entry_count,
            "single_word_count": snap.manifest.single_word_count,
            "multiword_count": snap.manifest.multiword_count,
            "family_count": snap.manifest.family_count,
            "variant_pair_count": snap.manifest.variant_pair_count,
            "lexicon_sha256": snap.manifest.lexicon_sha256,
        }))?
    );
    Ok(())
}

fn load_or_fetch(cache_path: &Path, url: &str) -> Result<(Vec<u8>, String)> {
    if cache_path.exists() {
        let bytes = fs::read(cache_path)?;
        if bytes.starts_with(&[0x1f, 0x8b]) {
            let sha = sha256_hex(&bytes);
            return Ok((bytes, sha));
        }
        let _ = fs::remove_file(cache_path);
    }
    let (bytes, sha) = fetch_url_bytes_verified(url, 120, 3)?;
    ensure!(
        bytes.starts_with(&[0x1f, 0x8b]),
        "downloaded archive from {url} is not valid gzip (missing 0x1f8b magic)"
    );
    let tmp = cache_path.with_extension("part");
    fs::write(&tmp, &bytes)?;
    fs::rename(tmp, cache_path)?;
    Ok((bytes, sha))
}
