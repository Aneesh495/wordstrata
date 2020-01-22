//! Compact ZigZag + LEB128 varint bit/byte framing codec with roundtrip verification.

use crate::error::{Result, WordstrataError};
use serde::{Deserialize, Serialize};

/// Telemetry comparing compressed delta-encoded stream footprint against dense 64-bit array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarintCompressionStats {
    pub element_count: usize,
    pub raw_fixed_bytes: usize,
    pub compressed_bytes: usize,
    pub compression_ratio: f64,
}

/// Maps signed integer `n` bijectively to unsigned integer (`0, -1, 1, -2, 2, ...`).
#[inline]
pub fn zigzag_encode_i64(n: i64) -> u64 {
    ((n << 1) ^ (n >> 63)) as u64
}

/// Reverses `zigzag_encode_i64` deterministically without overflow.
#[inline]
pub fn zigzag_decode_u64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ (-((z & 1) as i64))
}

/// Appends unsigned LEB128 encoding of `val` into `out`.
pub fn encode_uleb128(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Decodes unsigned LEB128 starting at `offset`, returning `(value, next_offset)`.
pub fn decode_uleb128(data: &[u8], mut offset: usize) -> Result<(u64, usize)> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *data
            .get(offset)
            .ok_or_else(|| WordstrataError::MalformedRecord("unexpected eof in uleb128".into()))?;
        offset += 1;
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok((result, offset));
        }
        shift += 7;
        if shift >= 64 {
            return Err(WordstrataError::MalformedRecord("uleb128 overflow".into()));
        }
    }
}

/// Encodes signed sequential values using delta coding + ZigZag + ULEB128.
pub fn encode_signed_delta_stream(vals: &[i64]) -> (Vec<u8>, VarintCompressionStats) {
    let mut buf = Vec::with_capacity(vals.len() * 2 + 8);
    encode_uleb128(vals.len() as u64, &mut buf);
    let mut prev = 0i64;
    for &v in vals {
        let delta = v.wrapping_sub(prev);
        encode_uleb128(zigzag_encode_i64(delta), &mut buf);
        prev = v;
    }
    let raw_bytes = vals.len() * 8;
    let ratio = if !buf.is_empty() {
        (raw_bytes.max(1) as f64) / (buf.len() as f64)
    } else {
        1.0
    };
    let stats = VarintCompressionStats {
        element_count: vals.len(),
        raw_fixed_bytes: raw_bytes,
        compressed_bytes: buf.len(),
        compression_ratio: ratio,
    };
    (buf, stats)
}

/// Decodes a signed delta+ZigZag+ULEB128 buffer back to the exact original `Vec<i64>`.
pub fn decode_signed_delta_stream(data: &[u8]) -> Result<Vec<i64>> {
    let (count, mut off) = decode_uleb128(data, 0)?;
    let n = count as usize;
    let mut out = Vec::with_capacity(n);
    let mut prev = 0i64;
    for _ in 0..n {
        let (zz, next_off) = decode_uleb128(data, off)?;
        off = next_off;
        let delta = zigzag_decode_u64(zz);
        prev = prev.wrapping_add(delta);
        out.push(prev);
    }
    Ok(out)
}
