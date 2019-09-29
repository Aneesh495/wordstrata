use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use ws_core::{
    crc32_bytes, sha256_bytes, sha256_hex, BinaryEnvelopeHeader, Result, WordstrataError,
    ENVELOPE_HEADER_LEN,
};

pub const WSSP_MAGIC: [u8; 8] = *b"WSSP0001";
pub const WSSP_VERSION_V1: u32 = 1;
pub const WSSP_VERSION_V2: u32 = 2;
pub const SERIES_PARTITION_COUNT: usize = 64;

/// Single annual observation stored inside a `.wsp` partition shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeriesPoint {
    pub year: i16,
    pub match_count: u64,
    pub volume_count: u64,
}

/// Directory index entry mapping `(lexeme_id, pos_code, case_exact)` to a compressed slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionIndexEntry {
    pub lexeme_id: u32,
    pub pos_code: u8,
    pub case_exact: u8,
    pub offset: u32,
    pub len: u32,
    pub crc32: u32,
}

impl PartitionIndexEntry {
    pub const KEY_SIZE: usize = 18;
}

/// Encodes unsigned `u64` via LEB128 varint.
pub fn write_uvarint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decodes unsigned `u64` via LEB128 varint.
pub fn read_uvarint(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let mut shift = 0u32;
    let mut out = 0u64;
    loop {
        if *pos >= bytes.len() || shift > 63 {
            return Err(WordstrataError::MalformedRecord(
                "truncated or overflowing uvarint".to_string(),
            ));
        }
        let b = bytes[*pos];
        *pos += 1;
        out |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
}

/// Delta-varint encodes a year-sorted series of `(year, match_count, volume_count)`.
pub fn encode_year_series(points: &[SeriesPoint]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(points.len() * 6 + 4);
    write_uvarint(points.len() as u64, &mut buf);
    let mut prev_year: i32 = 0;
    for (i, pt) in points.iter().enumerate() {
        if i == 0 {
            // Zigzag-encode signed first year relative to 1800 for small varints
            let centered = (pt.year as i32) - 1800;
            let zz = ((centered << 1) ^ (centered >> 31)) as u32;
            write_uvarint(zz as u64, &mut buf);
        } else {
            let delta = (pt.year as i32) - prev_year;
            let nonneg = delta.max(0) as u64;
            write_uvarint(nonneg, &mut buf);
        }
        prev_year = pt.year as i32;
        write_uvarint(pt.match_count, &mut buf);
        write_uvarint(pt.volume_count, &mut buf);
    }
    buf
}

/// Decodes a delta-varint year series back into `SeriesPoint` items.
pub fn decode_year_series(bytes: &[u8]) -> Result<Vec<SeriesPoint>> {
    let mut pos = 0usize;
    let len = read_uvarint(bytes, &mut pos)? as usize;
    let mut out = Vec::with_capacity(len);
    let mut prev_year: i32 = 0;
    for i in 0..len {
        let year = if i == 0 {
            let zz = read_uvarint(bytes, &mut pos)? as u32;
            let centered = ((zz >> 1) as i32) ^ (-((zz & 1) as i32));
            1800 + centered
        } else {
            let delta = read_uvarint(bytes, &mut pos)? as i32;
            prev_year + delta
        };
        prev_year = year;
        let match_count = read_uvarint(bytes, &mut pos)?;
        let volume_count = read_uvarint(bytes, &mut pos)?;
        out.push(SeriesPoint {
            year: year as i16,
            match_count,
            volume_count,
        });
    }
    Ok(out)
}

/// Writes one `.wsp` partition shard atomically with directory table + v2 checksums.
/// Binary layout inside payload (after 52-byte `BinaryEnvelopeHeader`):
/// - `dir_count`: u32 LE
/// - `dir_entries`: `dir_count` x 18 bytes (`lexeme_id: u32, pos: u8, case: u8, offset: u32, len: u32, crc32: u32`)
/// - `blob`: concatenated delta-varint series payloads
pub fn write_partition_file(
    path: &Path,
    series_map: &BTreeMap<(u32, u8, u8), Vec<SeriesPoint>>,
    version: u32,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut blob = Vec::new();
    let mut entries = Vec::with_capacity(series_map.len());
    for (&(lexeme_id, pos_code, case_exact), pts) in series_map {
        let encoded = encode_year_series(pts);
        let offset = blob.len() as u32;
        let len = encoded.len() as u32;
        let crc = crc32_bytes(&encoded);
        blob.extend_from_slice(&encoded);
        entries.push(PartitionIndexEntry {
            lexeme_id,
            pos_code,
            case_exact,
            offset,
            len,
            crc32: crc,
        });
    }

    let mut payload = Vec::with_capacity(4 + entries.len() * PartitionIndexEntry::KEY_SIZE + blob.len());
    payload.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in &entries {
        payload.extend_from_slice(&e.lexeme_id.to_le_bytes());
        payload.push(e.pos_code);
        payload.push(e.case_exact);
        payload.extend_from_slice(&e.offset.to_le_bytes());
        payload.extend_from_slice(&e.len.to_le_bytes());
        if version >= WSSP_VERSION_V2 {
            payload.extend_from_slice(&e.crc32.to_le_bytes());
        }
    }
    payload.extend_from_slice(&blob);

    let hdr = BinaryEnvelopeHeader {
        magic: WSSP_MAGIC,
        version,
        flags: if version >= WSSP_VERSION_V2 { 1 } else { 0 },
        payload_sha256: sha256_bytes(&payload),
    };

    let tmp = path.with_extension("wsp.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&hdr.encode())?;
        f.write_all(&payload)?;
        f.sync_all()?;
    }
    fs::rename(tmp, path)?;
    Ok(())
}

/// Reads and validates a single `(lexeme_id, pos_code, case_exact)` series directly from
/// a `.wsp` partition file using binary search on the sorted directory table, returning
/// `(Option<Vec<SeriesPoint>>, bytes_read)`.
pub fn lookup_series_in_partition(
    path: &Path,
    target_lexeme_id: u32,
    target_pos_code: u8,
    target_case_exact: u8,
    verify_full_payload_hash: bool,
) -> Result<(Option<Vec<SeriesPoint>>, u64)> {
    let mut f = File::open(path)?;
    let mut hdr_buf = [0u8; ENVELOPE_HEADER_LEN];
    f.read_exact(&mut hdr_buf)?;
    let version = u32::from_le_bytes(hdr_buf[8..12].try_into().unwrap());
    if version != WSSP_VERSION_V1 && version != WSSP_VERSION_V2 {
        return Err(WordstrataError::FormatVersionMismatch {
            context: path.display().to_string(),
            expected: WSSP_VERSION_V2,
            actual: version,
        });
    }
    let hdr = BinaryEnvelopeHeader::decode_and_verify(
        &hdr_buf,
        &WSSP_MAGIC,
        version,
        &path.display().to_string(),
    )?;

    if verify_full_payload_hash {
        let mut payload = Vec::new();
        f.read_to_end(&mut payload)?;
        let actual = sha256_bytes(&payload);
        if actual != hdr.payload_sha256 {
            return Err(WordstrataError::ChecksumMismatch {
                context: format!("{} payload sha256", path.display()),
                expected: sha256_hex(&hdr.payload_sha256),
                actual: sha256_hex(&actual),
            });
        }
        f.seek(SeekFrom::Start(ENVELOPE_HEADER_LEN as u64))?;
    }

    let mut count_buf = [0u8; 4];
    f.read_exact(&mut count_buf)?;
    let count = u32::from_le_bytes(count_buf) as usize;
    let entry_size = if version >= WSSP_VERSION_V2 { 18 } else { 14 };
    let mut dir_bytes = vec![0u8; count * entry_size];
    f.read_exact(&mut dir_bytes)?;
    let mut bytes_read = (ENVELOPE_HEADER_LEN + 4 + dir_bytes.len()) as u64;

    let target_key = (target_lexeme_id, target_pos_code, target_case_exact);
    let mut lo = 0usize;
    let mut hi = count;
    let mut found: Option<PartitionIndexEntry> = None;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = mid * entry_size;
        let lex_id = u32::from_le_bytes(dir_bytes[off..off + 4].try_into().unwrap());
        let pos_c = dir_bytes[off + 4];
        let case_c = dir_bytes[off + 5];
        let key = (lex_id, pos_c, case_c);
        match key.cmp(&target_key) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let offset = u32::from_le_bytes(dir_bytes[off + 6..off + 10].try_into().unwrap());
                let len = u32::from_le_bytes(dir_bytes[off + 10..off + 14].try_into().unwrap());
                let crc32 = if version >= WSSP_VERSION_V2 {
                    u32::from_le_bytes(dir_bytes[off + 14..off + 18].try_into().unwrap())
                } else {
                    0
                };
                found = Some(PartitionIndexEntry {
                    lexeme_id: lex_id,
                    pos_code: pos_c,
                    case_exact: case_c,
                    offset,
                    len,
                    crc32,
                });
                break;
            }
        }
    }

    let Some(entry) = found else {
        return Ok((None, bytes_read));
    };

    let blob_start = (ENVELOPE_HEADER_LEN + 4 + count * entry_size) as u64;
    f.seek(SeekFrom::Start(blob_start + entry.offset as u64))?;
    let mut slice = vec![0u8; entry.len as usize];
    f.read_exact(&mut slice)?;
    bytes_read += slice.len() as u64;

    if version >= WSSP_VERSION_V2 {
        let actual_crc = crc32_bytes(&slice);
        if actual_crc != entry.crc32 {
            return Err(WordstrataError::ChecksumMismatch {
                context: format!("{} entry crc32", path.display()),
                expected: format!("{:08x}", entry.crc32),
                actual: format!("{actual_crc:08x}"),
            });
        }
    }

    let pts = decode_year_series(&slice)?;
    Ok((Some(pts), bytes_read))
}

/// Reads all series from a `.wsp` partition file (supporting both v1 and v2) and verifies payload SHA-256.
pub fn read_partition_entries(
    path: &Path,
) -> Result<(u32, BTreeMap<(u32, u8, u8), Vec<SeriesPoint>>)> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < ENVELOPE_HEADER_LEN {
        return Err(WordstrataError::MalformedRecord(
            "partition shorter than envelope".to_string(),
        ));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != WSSP_VERSION_V1 && version != WSSP_VERSION_V2 {
        return Err(WordstrataError::FormatVersionMismatch {
            context: path.display().to_string(),
            expected: WSSP_VERSION_V2,
            actual: version,
        });
    }
    let hdr = BinaryEnvelopeHeader::decode_and_verify(
        &bytes,
        &WSSP_MAGIC,
        version,
        &path.display().to_string(),
    )?;
    let payload = &bytes[ENVELOPE_HEADER_LEN..];
    let actual_sha = sha256_bytes(payload);
    if actual_sha != hdr.payload_sha256 {
        return Err(WordstrataError::ChecksumMismatch {
            context: format!("{} payload sha256", path.display()),
            expected: sha256_hex(&hdr.payload_sha256),
            actual: sha256_hex(&actual_sha),
        });
    }

    let count = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let entry_size = if version >= WSSP_VERSION_V2 { 18 } else { 14 };
    let blob_start = 4 + count * entry_size;
    let mut map = BTreeMap::new();

    for i in 0..count {
        let off = 4 + i * entry_size;
        let lex_id = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
        let pos_c = payload[off + 4];
        let case_c = payload[off + 5];
        let offset = u32::from_le_bytes(payload[off + 6..off + 10].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(payload[off + 10..off + 14].try_into().unwrap()) as usize;
        let slice = &payload[blob_start + offset..blob_start + offset + len];
        if version >= WSSP_VERSION_V2 {
            let expected_crc = u32::from_le_bytes(payload[off + 14..off + 18].try_into().unwrap());
            let actual_crc = crc32_bytes(slice);
            if actual_crc != expected_crc {
                return Err(WordstrataError::ChecksumMismatch {
                    context: format!("{} entry {lex_id} crc32", path.display()),
                    expected: format!("{expected_crc:08x}"),
                    actual: format!("{actual_crc:08x}"),
                });
            }
        }
        let pts = decode_year_series(slice)?;
        map.insert((lex_id, pos_c, case_c), pts);
    }

    Ok((version, map))
}

/// Migrates a v1 `.wsp` partition shard to v2 with per-entry CRC32 checksums and verified SHA-256.
pub fn migrate_partition_v1_to_v2(src: &Path, dst: &Path) -> Result<usize> {
    let (_ver, map) = read_partition_entries(src)?;
    let n = map.len();
    write_partition_file(dst, &map, WSSP_VERSION_V2)?;
    Ok(n)
}
