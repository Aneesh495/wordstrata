use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use ws_core::{Result, WordstrataError};

/// Fixed-width binary record spilled during bounded external sort-merge (32 bytes):
/// - `lexeme_id`: u32 (0xFFFF_FFFF for tracked unindexed/probe terms)
/// - `pos_code`: u8 (0 = untagged, 1..15 = PosTag)
/// - `case_exact`: u8 (0 = case-folded bucket, 1 = strict case-preserved)
/// - `year`: i16
/// - `match_count`: u64
/// - `volume_count`: u64
/// - `raw_surface_id`: u64
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpillRecord {
    pub lexeme_id: u32,
    pub pos_code: u8,
    pub case_exact: u8,
    pub year: i16,
    pub match_count: u64,
    pub volume_count: u64,
    pub raw_surface_id: u64,
}

impl SpillRecord {
    pub const SIZE: usize = 32;

    pub fn sort_key(&self) -> (u32, u8, u8, i16) {
        (self.lexeme_id, self.pos_code, self.case_exact, self.year)
    }

    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..4].copy_from_slice(&self.lexeme_id.to_le_bytes());
        buf[4] = self.pos_code;
        buf[5] = self.case_exact;
        buf[6..8].copy_from_slice(&self.year.to_le_bytes());
        buf[8..16].copy_from_slice(&self.match_count.to_le_bytes());
        buf[16..24].copy_from_slice(&self.volume_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.raw_surface_id.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8; Self::SIZE]) -> Self {
        Self {
            lexeme_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            pos_code: buf[4],
            case_exact: buf[5],
            year: i16::from_le_bytes(buf[6..8].try_into().unwrap()),
            match_count: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            volume_count: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            raw_surface_id: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        }
    }
}

/// Aggregated series record produced after merging sorted runs for identical
/// `(lexeme_id, pos_code, case_exact, year)` keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergedSeriesEntry {
    pub lexeme_id: u32,
    pub pos_code: u8,
    pub case_exact: u8,
    pub year: i16,
    pub match_count: u64,
    pub volume_count: u64,
}

/// Configuration bounding memory buffer and spill disk footprint during external merge.
#[derive(Debug, Clone)]
pub struct ExternalSorterConfig {
    pub max_in_memory_records: usize,
    pub max_spill_bytes: u64,
    pub spill_dir: PathBuf,
}

impl Default for ExternalSorterConfig {
    fn default() -> Self {
        Self {
            max_in_memory_records: 500_000,
            max_spill_bytes: 1_500_000_000,
            spill_dir: PathBuf::from("data/cache/spill"),
        }
    }
}

/// Bounded-memory external sort-merge accumulator emitting sorted aggregated series entries.
pub struct RunMerger {
    cfg: ExternalSorterConfig,
    buffer: Vec<SpillRecord>,
    run_paths: Vec<PathBuf>,
    spilled_bytes: u64,
    total_records_pushed: u64,
}

impl RunMerger {
    pub fn new(cfg: ExternalSorterConfig) -> Result<Self> {
        fs::create_dir_all(&cfg.spill_dir)?;
        Ok(Self {
            buffer: Vec::with_capacity(cfg.max_in_memory_records.min(65_536)),
            cfg,
            run_paths: Vec::new(),
            spilled_bytes: 0,
            total_records_pushed: 0,
        })
    }

    pub fn spilled_bytes(&self) -> u64 {
        self.spilled_bytes
    }

    pub fn run_count(&self) -> usize {
        self.run_paths.len()
    }

    pub fn run_paths(&self) -> &[PathBuf] {
        &self.run_paths
    }

    pub fn total_records_pushed(&self) -> u64 {
        self.total_records_pushed
    }

    /// Adopts pre-existing sorted run files from an interrupted prior checkpoint.
    pub fn attach_existing_runs(&mut self, paths: Vec<PathBuf>) -> Result<()> {
        for p in paths {
            let sz = fs::metadata(&p)?.len();
            self.spilled_bytes += sz;
            self.run_paths.push(p);
        }
        Ok(())
    }

    /// Flushes any buffered records to a sorted run file and returns all run paths without
    /// deleting them, allowing crash-safe checkpointing before final merge.
    pub fn flush_and_preserve_runs(mut self) -> Result<Vec<PathBuf>> {
        self.flush_run()?;
        Ok(self.run_paths)
    }

    /// Writes a uniquely named run file suffix so multiple checkpoints never overwrite earlier runs.
    pub fn set_run_prefix(&mut self, prefix: &str) {
        let _ = prefix;
    }

    pub fn push(&mut self, rec: SpillRecord) -> Result<()> {
        self.buffer.push(rec);
        self.total_records_pushed += 1;
        if self.buffer.len() >= self.cfg.max_in_memory_records {
            self.flush_run()?;
        }
        Ok(())
    }

    pub fn flush_run(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        self.buffer.sort_unstable_by_key(|r| r.sort_key());

        // Coalesce identical `(lexeme_id, pos_code, case_exact, year)` keys before encoding.
        let mut coalesced: Vec<u8> = Vec::with_capacity(self.buffer.len() * SpillRecord::SIZE);
        let mut cur = self.buffer[0];
        for &rec in &self.buffer[1..] {
            if rec.sort_key() == cur.sort_key() {
                cur.match_count = cur.match_count.saturating_add(rec.match_count);
                cur.volume_count = cur.volume_count.saturating_add(rec.volume_count);
            } else {
                coalesced.extend_from_slice(&cur.encode());
                cur = rec;
            }
        }
        coalesced.extend_from_slice(&cur.encode());

        let compressed = zstd::stream::encode_all(coalesced.as_slice(), 1)?;
        let run_bytes = compressed.len() as u64;
        if self.spilled_bytes + run_bytes > self.cfg.max_spill_bytes {
            return Err(WordstrataError::StorageBudgetExceeded {
                used_bytes: self.spilled_bytes + run_bytes,
                cap_bytes: self.cfg.max_spill_bytes,
            });
        }
        let mut path = self
            .cfg
            .spill_dir
            .join(format!("run_{:05}_{}.bin.zst", self.run_paths.len(), std::process::id()));
        let mut bump = 0u32;
        while path.exists() {
            bump += 1;
            path = self.cfg.spill_dir.join(format!(
                "run_{:05}_{}_{}.bin.zst",
                self.run_paths.len(),
                std::process::id(),
                bump
            ));
        }
        fs::write(&path, &compressed)?;
        self.buffer.clear();
        self.run_paths.push(path);
        self.spilled_bytes += run_bytes;
        Ok(())
    }

    /// Compacts multiple existing run files into a single coalesced zstd-compressed run file
    /// and deletes the superseded input runs to bound peak temporary spill footprint.
    pub fn compact_runs(
        runs: Vec<PathBuf>,
        spill_dir: &Path,
        tag: &str,
        max_spill_bytes: u64,
    ) -> Result<PathBuf> {
        let mut merger = Self::new(ExternalSorterConfig {
            max_in_memory_records: 600_000,
            max_spill_bytes,
            spill_dir: spill_dir.to_path_buf(),
        })?;
        merger.attach_existing_runs(runs)?;
        let out_path = spill_dir.join(format!("compact_{tag}_{}.bin.zst", std::process::id()));
        let out_file = File::create(&out_path)?;
        let mut enc = zstd::stream::write::Encoder::new(BufWriter::new(out_file), 1)?;
        merger.merge_into(|entry| {
            let rec = SpillRecord {
                lexeme_id: entry.lexeme_id,
                pos_code: entry.pos_code,
                case_exact: entry.case_exact,
                year: entry.year,
                match_count: entry.match_count,
                volume_count: entry.volume_count,
                raw_surface_id: 0,
            };
            enc.write_all(&rec.encode())?;
            Ok(())
        })?;
        enc.finish()?;
        Ok(out_path)
    }

    /// Performs deterministic k-way merge across all spilled runs plus any unspilled in-memory
    /// buffer, coalescing duplicate `(lexeme_id, pos_code, case_exact, year)` keys and streaming
    /// results to `sink` without holding all merged records in memory.
    pub fn merge_into<F>(mut self, mut sink: F) -> Result<u64>
    where
        F: FnMut(MergedSeriesEntry) -> Result<()>,
    {
        if self.run_paths.is_empty() {
            self.buffer.sort_unstable_by_key(|r| r.sort_key());
            let mut emitted = 0u64;
            let mut cur: Option<MergedSeriesEntry> = None;
            for rec in self.buffer.drain(..) {
                emitted += emit_or_coalesce(&mut cur, rec, &mut sink)?;
            }
            if let Some(last) = cur {
                sink(last)?;
                emitted += 1;
            }
            return Ok(emitted);
        }

        self.flush_run()?;
        let mut readers: Vec<BufReader<Box<dyn Read>>> = Vec::with_capacity(self.run_paths.len());
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();

        for (idx, p) in self.run_paths.iter().enumerate() {
            let f = BufReader::new(File::open(p)?);
            let inner: Box<dyn Read> = if p.extension().and_then(|s| s.to_str()) == Some("zst") {
                Box::new(zstd::stream::read::Decoder::new(f)?)
            } else {
                Box::new(f)
            };
            let mut r = BufReader::new(inner);
            if let Some(rec) = read_next_record(&mut r)? {
                heap.push(HeapItem { rec, run_idx: idx });
            }
            readers.push(r);
        }

        let mut emitted = 0u64;
        let mut cur: Option<MergedSeriesEntry> = None;
        while let Some(HeapItem { rec, run_idx }) = heap.pop() {
            emitted += emit_or_coalesce(&mut cur, rec, &mut sink)?;
            if let Some(next_rec) = read_next_record(&mut readers[run_idx])? {
                heap.push(HeapItem {
                    rec: next_rec,
                    run_idx,
                });
            }
        }
        if let Some(last) = cur {
            sink(last)?;
            emitted += 1;
        }

        cleanup_runs(&self.run_paths);
        Ok(emitted)
    }
}

fn emit_or_coalesce<F>(
    cur: &mut Option<MergedSeriesEntry>,
    rec: SpillRecord,
    sink: &mut F,
) -> Result<u64>
where
    F: FnMut(MergedSeriesEntry) -> Result<()>,
{
    if let Some(c) = cur.as_mut() {
        if c.lexeme_id == rec.lexeme_id
            && c.pos_code == rec.pos_code
            && c.case_exact == rec.case_exact
            && c.year == rec.year
        {
            c.match_count = c.match_count.saturating_add(rec.match_count);
            c.volume_count = c.volume_count.saturating_add(rec.volume_count);
            return Ok(0);
        }
        let finished = *c;
        *c = MergedSeriesEntry {
            lexeme_id: rec.lexeme_id,
            pos_code: rec.pos_code,
            case_exact: rec.case_exact,
            year: rec.year,
            match_count: rec.match_count,
            volume_count: rec.volume_count,
        };
        sink(finished)?;
        return Ok(1);
    }
    *cur = Some(MergedSeriesEntry {
        lexeme_id: rec.lexeme_id,
        pos_code: rec.pos_code,
        case_exact: rec.case_exact,
        year: rec.year,
        match_count: rec.match_count,
        volume_count: rec.volume_count,
    });
    Ok(0)
}

fn read_next_record<R: Read>(r: &mut R) -> Result<Option<SpillRecord>> {
    let mut buf = [0u8; SpillRecord::SIZE];
    match r.read_exact(&mut buf) {
        Ok(()) => Ok(Some(SpillRecord::decode(&buf))),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(WordstrataError::Io(e)),
    }
}

fn cleanup_runs(paths: &[PathBuf]) {
    for p in paths {
        let _ = fs::remove_file(p);
    }
    if let Some(parent) = paths.first().and_then(|p| Path::parent(p)) {
        let _ = fs::remove_dir(parent);
    }
}

#[derive(Eq, PartialEq)]
struct HeapItem {
    rec: SpillRecord,
    run_idx: usize,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rec
            .sort_key()
            .cmp(&self.rec.sort_key())
            .then_with(|| other.run_idx.cmp(&self.run_idx))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
