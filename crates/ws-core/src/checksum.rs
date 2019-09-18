use crate::error::{Result, WordstrataError};
use sha2::{Digest, Sha256};

pub const ENVELOPE_HEADER_LEN: usize = 52;

/// Deterministic 64-bit FNV-1a hash used for compact `RawSurfaceId` keys.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

pub fn crc32_bytes(bytes: &[u8]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let out = hasher.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let arr = sha256_bytes(bytes);
    let mut s = String::with_capacity(64);
    for b in arr {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

/// Self-validating binary envelope header for `.wslx`, `.wsi`, and `.wsp` files.
/// Layout (52 bytes):
/// - `magic`: [u8; 8]
/// - `version`: u32 LE
/// - `flags`: u32 LE
/// - `payload_sha256`: [u8; 32]
/// - `header_crc32`: u32 LE (computed over bytes 0..48)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryEnvelopeHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub payload_sha256: [u8; 32],
}

impl BinaryEnvelopeHeader {
    pub fn encode(&self) -> [u8; ENVELOPE_HEADER_LEN] {
        let mut buf = [0u8; ENVELOPE_HEADER_LEN];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..48].copy_from_slice(&self.payload_sha256);
        let crc = crc32_bytes(&buf[0..48]);
        buf[48..52].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn decode_and_verify(
        bytes: &[u8],
        expected_magic: &[u8; 8],
        expected_version: u32,
        context: &str,
    ) -> Result<Self> {
        if bytes.len() < ENVELOPE_HEADER_LEN {
            return Err(WordstrataError::MalformedRecord(format!(
                "{context}: header shorter than {ENVELOPE_HEADER_LEN} bytes"
            )));
        }
        let stored_crc = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
        let actual_crc = crc32_bytes(&bytes[0..48]);
        if stored_crc != actual_crc {
            return Err(WordstrataError::ChecksumMismatch {
                context: format!("{context} header crc32"),
                expected: format!("{stored_crc:08x}"),
                actual: format!("{actual_crc:08x}"),
            });
        }

        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if &magic != expected_magic {
            return Err(WordstrataError::MalformedRecord(format!(
                "{context}: unexpected magic {:?}",
                magic
            )));
        }

        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != expected_version {
            return Err(WordstrataError::FormatVersionMismatch {
                context: context.to_string(),
                expected: expected_version,
                actual: version,
            });
        }

        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&bytes[16..48]);

        Ok(Self {
            magic,
            version,
            flags,
            payload_sha256,
        })
    }
}
