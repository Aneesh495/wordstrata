use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

mod commands;
mod server;

#[derive(Parser)]
#[command(name = "wordstrata", version, about = "Wordstrata historical lexical engine and HTTP server")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Fetch and harmonize WordNet 3.1 + SCOWL 2020.12.07 into a checksummed .wslx lexicon
    IngestLexicon {
        #[arg(long, default_value = "data/index/lexicon.wslx")]
        out: PathBuf,
        #[arg(long, default_value = "data/index/lexicon_manifest.json")]
        manifest: PathBuf,
        #[arg(long, default_value = "data/cache")]
        cache_dir: PathBuf,
        #[arg(long, default_value_t = 70)]
        scowl_max_tier: u8,
    },
    /// Stream pinned Google Books Ngram v3 (20200217) partitions into versioned .wsi/.wsp shards
    StreamCorpus {
        #[arg(long, default_value = "demo")]
        profile: String,
        #[arg(long, default_value = "data/index/lexicon.wslx")]
        lexicon: PathBuf,
        #[arg(long, default_value = "data/index")]
        out_dir: PathBuf,
        #[arg(long, default_value = "data/cache/spill")]
        spill_dir: PathBuf,
        #[arg(long, default_value = "all")]
        corpora: String,
        #[arg(long)]
        resume: bool,
        #[arg(long, default_value_t = 0)]
        fault_inject_stop_after_shard: usize,
    },
    /// Acquire and tokenize independent licensed raw-text reference corpora
    IngestReference {
        #[arg(long, default_value = "demo")]
        profile: String,
        #[arg(long, default_value = "data/index/lexicon.wslx")]
        lexicon: PathBuf,
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long, default_value = "data/reference")]
        out_dir: PathBuf,
    },
    /// Query one or more corpora for a term or multiword expression
    Query {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        term: String,
        #[arg(long, default_value = "eng-us-2020,eng-gb-2020")]
        corpora: String,
        #[arg(long, default_value = "case_folded")]
        view: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export exact annual rows and provenance in CSV or JSON
    Export {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        term: String,
        #[arg(long, default_value = "eng-us-2020,eng-gb-2020")]
        corpora: String,
        #[arg(long, default_value = "case_folded")]
        view: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
        #[arg(long, default_value = "csv")]
        format: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Independently recount a deterministic sample of raw reference documents
    Recount {
        #[arg(long, default_value = "data/reference")]
        reference_dir: PathBuf,
        #[arg(long, default_value_t = 3)]
        stride: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Migrate a v1 .wsp partition shard to v2 with per-entry CRC32 checksums
    Migrate {
        #[arg(long)]
        src: PathBuf,
        #[arg(long)]
        dst: PathBuf,
    },
    /// Benchmark warm and cold query latency against target p95 < 200 ms
    Benchmark {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long, default_value = "evidence/bench_rust.json")]
        out: PathBuf,
    },
    /// Stress-test concurrent cache-evicting multi-series queries under memory bounds
    Stress {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long, default_value = "evidence/stress.json")]
        out: PathBuf,
    },
    /// Evaluate an Ngram composition DSL expression across years
    EvalDsl {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        expr: String,
        #[arg(long, default_value = "eng-gb-2020")]
        corpus: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
    },
    /// Query bounded wildcard patterns across lexicon and corpus frequencies
    Wildcard {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        pattern: String,
        #[arg(long, default_value = "eng-us-2020")]
        corpus: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Run Benford first-digit integrity audit and era profile probe on an indexed corpus
    AuditCorpus {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long, default_value = "eng-gb-2020")]
        corpus: String,
        #[arg(long, default_value = "freedom")]
        probe_term: String,
    },
    /// Compare two corpora with Lin CCC, JSD, Dunning G^2, and censoring contingency tables
    CompareCorpora {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        term: String,
        #[arg(long, default_value = "eng-us-2020")]
        corpus_a: String,
        #[arg(long, default_value = "eng-gb-2020")]
        corpus_b: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
    },
    /// Probe Soundex and Metaphone phonetic neighbors across the loaded lexicon
    Phonetics {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        term: String,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Compute decade-level stylometric richness metrics on a reference JSONL corpus
    Stylometry {
        #[arg(long)]
        jsonl: PathBuf,
    },
    /// Export an era summary in publication-ready LaTeX booktabs or JSON-LD format
    ExportLatex {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        term: String,
        #[arg(long, default_value = "eng-gb-2020")]
        corpus: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
        #[arg(long)]
        json_ld: bool,
    },
    /// Draw a deterministic stratified evaluation sample across lexicon frequency bands
    StratifiedSample {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long, default_value_t = 5)]
        per_stratum: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Compute native Rust hypothesis tests, BIC breaks, Holt smoothing, and rolling correlations
    CohortStats {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        terms: String,
        #[arg(long, default_value = "eng-us-2020")]
        corpus_a: String,
        #[arg(long, default_value = "eng-gb-2020")]
        corpus_b: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
    },
    /// Verify every corpus metadata header and shard sort/checksum invariant below an index root
    VerifyIndex {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Stream multi-term / multi-corpus series export with SHA-256 checksum manifest
    BatchExport {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long)]
        terms: String,
        #[arg(long, default_value = "eng-us-2020,eng-gb-2020")]
        corpora: String,
        #[arg(long, default_value = "case_folded")]
        view: String,
        #[arg(long, default_value_t = 1800)]
        start_year: i16,
        #[arg(long, default_value_t = 2019)]
        end_year: i16,
        #[arg(long, default_value = "csv")]
        format: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Serve HTTP JSON API and static TypeScript exploration atlas
    Serve {
        #[arg(long, default_value = "data/index")]
        index_dir: PathBuf,
        #[arg(long, default_value = "data/reference")]
        reference_dir: PathBuf,
        #[arg(long, default_value = "web/dist")]
        web_dir: PathBuf,
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
}

impl Commands {
    /// The inclusive year range a subcommand reads, for commands that take one.
    fn year_range(&self) -> Option<(i16, i16)> {
        match self {
            Commands::Query { start_year, end_year, .. }
            | Commands::Export { start_year, end_year, .. }
            | Commands::EvalDsl { start_year, end_year, .. }
            | Commands::Wildcard { start_year, end_year, .. }
            | Commands::CompareCorpora { start_year, end_year, .. }
            | Commands::ExportLatex { start_year, end_year, .. }
            | Commands::CohortStats { start_year, end_year, .. }
            | Commands::BatchExport { start_year, end_year, .. } => Some((*start_year, *end_year)),
            _ => None,
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    if let Some((start_year, end_year)) = cli.command.year_range() {
        if start_year > end_year {
            anyhow::bail!(
                "--start-year {start_year} is after --end-year {end_year}; the year range must not run backwards"
            );
        }
    }
    match cli.command {
        Commands::IngestLexicon {
            out,
            manifest,
            cache_dir,
            scowl_max_tier,
        } => commands::lexicon::run(out, manifest, cache_dir, scowl_max_tier),
        Commands::StreamCorpus {
            profile,
            lexicon,
            out_dir,
            spill_dir,
            corpora,
            resume,
            fault_inject_stop_after_shard,
        } => commands::corpus::run(
            &profile,
            &lexicon,
            &out_dir,
            &spill_dir,
            &corpora,
            resume,
            fault_inject_stop_after_shard,
        ),
        Commands::IngestReference {
            profile,
            lexicon,
            index_dir,
            out_dir,
        } => commands::reference::run(&profile, &lexicon, &index_dir, &out_dir),
        Commands::Query {
            index_dir,
            term,
            corpora,
            view,
            start_year,
            end_year,
            out,
        } => commands::query_ops::run_query(
            &index_dir,
            &term,
            &corpora,
            &view,
            start_year,
            end_year,
            out.as_deref(),
        ),
        Commands::Export {
            index_dir,
            term,
            corpora,
            view,
            start_year,
            end_year,
            format,
            out,
        } => commands::query_ops::run_export(
            &index_dir,
            &term,
            &corpora,
            &view,
            start_year,
            end_year,
            &format,
            &out,
        ),
        Commands::Recount {
            reference_dir,
            stride,
            out,
        } => commands::reference::run_recount(&reference_dir, stride, out.as_deref()),
        Commands::Migrate { src, dst } => commands::query_ops::run_migrate(&src, &dst),
        Commands::Benchmark { index_dir, out } => commands::query_ops::run_benchmark(&index_dir, &out),
        Commands::Stress { index_dir, out } => commands::query_ops::run_stress(&index_dir, &out),
        Commands::EvalDsl {
            index_dir,
            expr,
            corpus,
            start_year,
            end_year,
        } => commands::query_ops::run_eval_dsl(&index_dir, &expr, &corpus, start_year, end_year),
        Commands::Wildcard {
            index_dir,
            pattern,
            corpus,
            start_year,
            end_year,
            limit,
        } => commands::query_ops::run_wildcard(&index_dir, &pattern, &corpus, start_year, end_year, limit),
        Commands::AuditCorpus {
            index_dir,
            corpus,
            probe_term,
        } => commands::query_ops::run_audit_corpus(&index_dir, &corpus, &probe_term),
        Commands::CompareCorpora {
            index_dir,
            term,
            corpus_a,
            corpus_b,
            start_year,
            end_year,
        } => commands::diagnostics::run_compare_corpora(
            &index_dir, &term, &corpus_a, &corpus_b, start_year, end_year,
        ),
        Commands::Phonetics {
            index_dir,
            term,
            limit,
        } => commands::diagnostics::run_phonetics_probe(&index_dir, &term, limit),
        Commands::Stylometry { jsonl } => commands::diagnostics::run_stylometry_profile(&jsonl),
        Commands::ExportLatex {
            index_dir,
            term,
            corpus,
            start_year,
            end_year,
            json_ld,
        } => commands::diagnostics::run_export_latex(
            &index_dir,
            &term,
            &corpus,
            start_year,
            end_year,
            json_ld,
        ),
        Commands::StratifiedSample {
            index_dir,
            per_stratum,
            seed,
        } => commands::diagnostics::run_stratified_sample(&index_dir, per_stratum, seed),
        Commands::CohortStats {
            index_dir,
            terms,
            corpus_a,
            corpus_b,
            start_year,
            end_year,
        } => commands::study_runner::run_cohort_stats(
            &index_dir, &terms, &corpus_a, &corpus_b, start_year, end_year,
        ),
        Commands::VerifyIndex { index_dir, out } => {
            commands::study_runner::run_verify_index(&index_dir, out.as_deref())
        }
        Commands::BatchExport {
            index_dir,
            terms,
            corpora,
            view,
            start_year,
            end_year,
            format,
            out,
        } => commands::study_runner::run_batch_export(
            &index_dir, &terms, &corpora, &view, start_year, end_year, &format, &out,
        ),
        Commands::Serve {
            index_dir,
            reference_dir,
            web_dir,
            port,
        } => server::serve(index_dir, reference_dir, web_dir, port).await,
    }
}
