//! Adaptive palette `32^3` voxel brick with sparse `HVB2` Deflate serialization
//! and backward-compatible `HVB1` LZ4 decoding.

use std::collections::HashMap;
use std::fmt;
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use xxhash_rust::xxh32::xxh32;

use crate::coords::{BRICK_VOLUME, voxel_index};
use crate::voxel::PackedVoxel;

/// Legacy magic header for `HVB1` (LZ4 dense/palette) frames.
pub const BRICK_MAGIC: [u8; 4] = *b"HVB1";

/// Current magic header for `HVB2` (sparse + Deflate) frames.
pub const BRICK_MAGIC_V2: [u8; 4] = *b"HVB2";

/// Legacy binary format version for `HVB1` frames.
pub const BRICK_FORMAT_VERSION: u16 = 1;

/// Current binary format version for `HVB2` frames.
pub const BRICK_FORMAT_VERSION_V2: u16 = 2;

/// Codec identifier for uncompressed payloads (used for `Empty`/`Uniform` or incompressible frames).
const CODEC_NONE: u8 = 0;

/// Codec identifier for `lz4_flex` compression (`HVB1` and fallback).
const CODEC_LZ4: u8 = 1;

/// Codec identifier for raw Deflate compression (level 6 via `flate2` / `zlib-rs`).
const CODEC_DEFLATE: u8 = 2;

/// Raw Deflate compression level used by `HVB2`.
const DEFLATE_LEVEL: u32 = 6;

/// Storage tag for sparse delta-varint + bit-packed palette encoding in `HVB2`.
const TAG_SPARSE_PALETTE: u8 = 5;

/// Bricks with strictly fewer non-default voxels than this threshold use `TAG_SPARSE_PALETTE`.
const SPARSE_THRESHOLD: usize = 8192;

/// Serialized header size in bytes (shared by `HVB1` and `HVB2`).
const HEADER_LEN: usize = 20;

/// Maximum uncompressed payload size accepted during decode (Dense: `32768 * 8 = 262144` plus margin).
const MAX_RAW_PAYLOAD_LEN: usize = BRICK_VOLUME * 8 + 4096;

/// Error returned when decoding a serialized [`Brick32`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrickError {
    /// Input buffer was shorter than expected.
    Truncated,
    /// Magic header did not match `HVB1` or `HVB2`.
    BadMagic([u8; 4]),
    /// Format version is not supported by this build.
    UnsupportedVersion(u16),
    /// Compression codec ID is not recognized.
    UnsupportedCodec(u8),
    /// Storage variant tag is not recognized.
    InvalidStorageTag(u8),
    /// Declared payload length exceeds safety bounds or does not match data.
    InvalidLength { expected: usize, actual: usize },
    /// Payload checksum did not match the stored xxHash32 value.
    ChecksumMismatch { expected: u32, actual: u32 },
    /// Decompression failed.
    DecompressFailed(String),
    /// Palette index or payload contents are structurally invalid.
    CorruptData(&'static str),
}

impl fmt::Display for BrickError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "brick frame truncated"),
            Self::BadMagic(m) => write!(f, "invalid brick magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported brick format version: {v}"),
            Self::UnsupportedCodec(c) => write!(f, "unsupported brick codec: {c}"),
            Self::InvalidStorageTag(t) => write!(f, "invalid brick storage tag: {t}"),
            Self::InvalidLength { expected, actual } => {
                write!(
                    f,
                    "invalid brick payload length (expected {expected}, got {actual})"
                )
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "brick checksum mismatch (expected {expected:#010x}, got {actual:#010x})"
                )
            }
            Self::DecompressFailed(msg) => write!(f, "brick decompress failed: {msg}"),
            Self::CorruptData(msg) => write!(f, "corrupt brick payload: {msg}"),
        }
    }
}

impl std::error::Error for BrickError {}

/// Active in-memory representation of a [`Brick32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StorageKind {
    /// All voxels are [`PackedVoxel::AIR`]; zero heap allocation.
    Empty = 0,
    /// All voxels share one identical value.
    Uniform = 1,
    /// Up to 256 unique voxels stored with 8-bit indices.
    Palette8 = 2,
    /// Up to 16,384 unique voxels stored with 16-bit indices.
    Palette16 = 3,
    /// Direct dense array of 32,768 packed 64-bit voxels.
    Dense = 4,
}

impl StorageKind {
    fn from_tag(tag: u8) -> Result<Self, BrickError> {
        match tag {
            0 => Ok(Self::Empty),
            1 => Ok(Self::Uniform),
            2 => Ok(Self::Palette8),
            3 => Ok(Self::Palette16),
            4 => Ok(Self::Dense),
            other => Err(BrickError::InvalidStorageTag(other)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BrickStorage {
    Empty,
    Uniform(PackedVoxel),
    Palette8 {
        palette: Vec<PackedVoxel>,
        indices: Box<[u8; BRICK_VOLUME]>,
    },
    Palette16 {
        palette: Vec<PackedVoxel>,
        indices: Box<[u16; BRICK_VOLUME]>,
    },
    Dense(Box<[PackedVoxel; BRICK_VOLUME]>),
}

/// Adaptive-storage `32 x 32 x 32` voxel brick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Brick32 {
    storage: BrickStorage,
    non_empty: u32,
    version: u64,
}

impl Default for Brick32 {
    fn default() -> Self {
        Self::empty()
    }
}

impl Brick32 {
    /// Creates an empty all-air brick with zero heap allocations.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            storage: BrickStorage::Empty,
            non_empty: 0,
            version: 0,
        }
    }

    /// Creates a brick filled uniformly with `voxel`.
    #[inline]
    pub const fn uniform(voxel: PackedVoxel) -> Self {
        if voxel.raw() == 0 {
            return Self::empty();
        }
        let non_empty = if voxel.is_non_empty() {
            BRICK_VOLUME as u32
        } else {
            0
        };
        Self {
            storage: BrickStorage::Uniform(voxel),
            non_empty,
            version: 0,
        }
    }

    /// Returns the current storage representation kind.
    #[inline]
    pub const fn storage_kind(&self) -> StorageKind {
        match self.storage {
            BrickStorage::Empty => StorageKind::Empty,
            BrickStorage::Uniform(_) => StorageKind::Uniform,
            BrickStorage::Palette8 { .. } => StorageKind::Palette8,
            BrickStorage::Palette16 { .. } => StorageKind::Palette16,
            BrickStorage::Dense(_) => StorageKind::Dense,
        }
    }

    /// Returns `true` if there are no non-air (`block_id != 0`) voxels in the brick.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.non_empty == 0
    }

    /// Returns the count of non-air (`block_id != 0`) voxels in the brick.
    #[inline]
    pub const fn non_empty_count(&self) -> usize {
        self.non_empty as usize
    }

    /// Returns a 4-bit mask of horizontal `(ox, oz)` quadrants (`0..4`, bit = `(oz << 1) | ox`)
    /// that contain at least one non-empty voxel (`x >= 16` -> `ox = 1`, `z >= 16` -> `oz = 1`).
    pub fn occupied_quadrant_mask(&self) -> u8 {
        if self.non_empty == 0 {
            return 0;
        }
        match &self.storage {
            BrickStorage::Empty => 0,
            BrickStorage::Uniform(v) => {
                if v.is_non_empty() {
                    0x0F
                } else {
                    0
                }
            }
            BrickStorage::Palette8 { palette, indices } => {
                let mut mask = 0u8;
                for (idx, &p) in indices.iter().enumerate() {
                    if palette[p as usize].is_non_empty() {
                        let ox = ((idx >> 4) & 1) as u8;
                        let oz = ((idx >> 9) & 1) as u8;
                        mask |= 1u8 << ((oz << 1) | ox);
                        if mask == 0x0F {
                            return 0x0F;
                        }
                    }
                }
                mask
            }
            BrickStorage::Palette16 { palette, indices } => {
                let mut mask = 0u8;
                for (idx, &p) in indices.iter().enumerate() {
                    if palette[p as usize].is_non_empty() {
                        let ox = ((idx >> 4) & 1) as u8;
                        let oz = ((idx >> 9) & 1) as u8;
                        mask |= 1u8 << ((oz << 1) | ox);
                        if mask == 0x0F {
                            return 0x0F;
                        }
                    }
                }
                mask
            }
            BrickStorage::Dense(data) => {
                let mut mask = 0u8;
                for (idx, v) in data.iter().enumerate() {
                    if v.is_non_empty() {
                        let ox = ((idx >> 4) & 1) as u8;
                        let oz = ((idx >> 9) & 1) as u8;
                        mask |= 1u8 << ((oz << 1) | ox);
                        if mask == 0x0F {
                            return 0x0F;
                        }
                    }
                }
                mask
            }
        }
    }

    /// Returns `true` if at least one horizontal `(x, z)` column in this brick has
    /// zero non-empty voxels (i.e. the brick is partial / has unfilled columns).
    pub fn has_any_empty_column(&self) -> bool {
        if self.non_empty == 0 {
            return true;
        }
        match &self.storage {
            BrickStorage::Empty => true,
            BrickStorage::Uniform(v) => !v.is_non_empty(),
            BrickStorage::Palette8 { palette, indices } => {
                let mut col_bits = [0u32; 32];
                for (idx, &p) in indices.iter().enumerate() {
                    if palette[p as usize].is_non_empty() {
                        let x = idx & 31;
                        let z = (idx >> 5) & 31;
                        col_bits[z] |= 1u32 << x;
                    }
                }
                col_bits.iter().any(|&row| row != u32::MAX)
            }
            BrickStorage::Palette16 { palette, indices } => {
                let mut col_bits = [0u32; 32];
                for (idx, &p) in indices.iter().enumerate() {
                    if palette[p as usize].is_non_empty() {
                        let x = idx & 31;
                        let z = (idx >> 5) & 31;
                        col_bits[z] |= 1u32 << x;
                    }
                }
                col_bits.iter().any(|&row| row != u32::MAX)
            }
            BrickStorage::Dense(data) => {
                let mut col_bits = [0u32; 32];
                for (idx, v) in data.iter().enumerate() {
                    if v.is_non_empty() {
                        let x = idx & 31;
                        let z = (idx >> 5) & 31;
                        col_bits[z] |= 1u32 << x;
                    }
                }
                col_bits.iter().any(|&row| row != u32::MAX)
            }
        }
    }

    /// Returns the monotonic mutation counter for this brick.
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Fills the entire brick with `voxel`.
    pub fn fill(&mut self, voxel: PackedVoxel) {
        if voxel.raw() == 0 {
            self.storage = BrickStorage::Empty;
            self.non_empty = 0;
        } else {
            self.storage = BrickStorage::Uniform(voxel);
            self.non_empty = if voxel.is_non_empty() {
                BRICK_VOLUME as u32
            } else {
                0
            };
        }
        self.version = self.version.wrapping_add(1);
    }

    /// Reads the voxel at brick-local coordinates `(x, y, z)`.
    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> PackedVoxel {
        self.get_index(voxel_index(x, y, z))
    }

    /// Reads the voxel at linear index `idx` (see [`voxel_index`]).
    #[inline]
    pub fn get_index(&self, idx: usize) -> PackedVoxel {
        match &self.storage {
            BrickStorage::Empty => PackedVoxel::AIR,
            BrickStorage::Uniform(v) => *v,
            BrickStorage::Palette8 { palette, indices } => palette[indices[idx] as usize],
            BrickStorage::Palette16 { palette, indices } => palette[indices[idx] as usize],
            BrickStorage::Dense(data) => data[idx],
        }
    }

    /// Writes `voxel` at brick-local coordinates `(x, y, z)`.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: usize, voxel: PackedVoxel) {
        self.set_index(voxel_index(x, y, z), voxel);
    }

    /// Writes `voxel` at linear index `idx` (see [`voxel_index`]).
    pub fn set_index(&mut self, idx: usize, voxel: PackedVoxel) {
        let prev = self.get_index(idx);
        if prev == voxel {
            return;
        }

        match &mut self.storage {
            BrickStorage::Empty => {
                let mut indices = Box::new([0u8; BRICK_VOLUME]);
                indices[idx] = 1;
                self.storage = BrickStorage::Palette8 {
                    palette: vec![PackedVoxel::AIR, voxel],
                    indices,
                };
            }
            BrickStorage::Uniform(base) => {
                let base_v = *base;
                let mut indices = Box::new([0u8; BRICK_VOLUME]);
                indices[idx] = 1;
                self.storage = BrickStorage::Palette8 {
                    palette: vec![base_v, voxel],
                    indices,
                };
            }
            BrickStorage::Palette8 { palette, indices } => {
                if let Some(pos) = palette.iter().position(|&v| v == voxel) {
                    indices[idx] = pos as u8;
                } else if palette.len() < 256 {
                    let pos = palette.len() as u8;
                    palette.push(voxel);
                    indices[idx] = pos;
                } else {
                    let mut new_indices = Box::new([0u16; BRICK_VOLUME]);
                    for (dst, &src) in new_indices.iter_mut().zip(indices.iter()) {
                        *dst = src as u16;
                    }
                    let mut new_palette = palette.clone();
                    let pos = new_palette.len() as u16;
                    new_palette.push(voxel);
                    new_indices[idx] = pos;
                    self.storage = BrickStorage::Palette16 {
                        palette: new_palette,
                        indices: new_indices,
                    };
                }
            }
            BrickStorage::Palette16 { palette, indices } => {
                if let Some(pos) = palette.iter().position(|&v| v == voxel) {
                    indices[idx] = pos as u16;
                } else if palette.len() < 16_384 {
                    let pos = palette.len() as u16;
                    palette.push(voxel);
                    indices[idx] = pos;
                } else {
                    let mut dense = Box::new([PackedVoxel::AIR; BRICK_VOLUME]);
                    for (dst, &src) in dense.iter_mut().zip(indices.iter()) {
                        *dst = palette[src as usize];
                    }
                    dense[idx] = voxel;
                    self.storage = BrickStorage::Dense(dense);
                }
            }
            BrickStorage::Dense(data) => {
                data[idx] = voxel;
            }
        }

        match (prev.is_non_empty(), voxel.is_non_empty()) {
            (false, true) => self.non_empty += 1,
            (true, false) => self.non_empty -= 1,
            _ => {}
        }
        self.version = self.version.wrapping_add(1);
    }

    /// Rebuilds the brick using the most compact lossless storage representation.
    pub fn compact(&mut self) {
        let first = self.get_index(0);
        let mut all_same = true;
        let mut non_empty = 0u32;
        for i in 0..BRICK_VOLUME {
            let v = self.get_index(i);
            if v != first {
                all_same = false;
            }
            if v.is_non_empty() {
                non_empty += 1;
            }
        }
        self.non_empty = non_empty;

        if all_same {
            if first.raw() == 0 {
                self.storage = BrickStorage::Empty;
            } else {
                self.storage = BrickStorage::Uniform(first);
            }
            return;
        }

        let mut palette: Vec<PackedVoxel> = Vec::with_capacity(64);
        let mut lookup: HashMap<PackedVoxel, u16> = HashMap::with_capacity(64);
        let mut use_dense = false;

        for i in 0..BRICK_VOLUME {
            let v = self.get_index(i);
            if let std::collections::hash_map::Entry::Vacant(e) = lookup.entry(v) {
                if palette.len() >= 16_384 {
                    use_dense = true;
                    break;
                }
                let id = palette.len() as u16;
                palette.push(v);
                e.insert(id);
            }
        }

        if use_dense {
            if !matches!(self.storage, BrickStorage::Dense(_)) {
                let mut dense = Box::new([PackedVoxel::AIR; BRICK_VOLUME]);
                for (i, dst) in dense.iter_mut().enumerate() {
                    *dst = self.get_index(i);
                }
                self.storage = BrickStorage::Dense(dense);
            }
            return;
        }

        if palette.len() <= 256 {
            let mut indices = Box::new([0u8; BRICK_VOLUME]);
            for (i, dst) in indices.iter_mut().enumerate() {
                *dst = lookup[&self.get_index(i)] as u8;
            }
            self.storage = BrickStorage::Palette8 { palette, indices };
        } else {
            let mut indices = Box::new([0u16; BRICK_VOLUME]);
            for (i, dst) in indices.iter_mut().enumerate() {
                *dst = lookup[&self.get_index(i)];
            }
            self.storage = BrickStorage::Palette16 { palette, indices };
        }
    }

    /// Encodes the brick into the current `HVB2` format:
    /// - `Empty` / `Uniform` are stored uncompressed (`CODEC_NONE`).
    /// - Bricks with `< 8192` non-default voxels use `TAG_SPARSE_PALETTE`
    ///   (default voxel + palette + sorted delta-varint 15-bit indices +
    ///   bit-packed palette indices) compressed with raw Deflate (level 6).
    /// - Denser bricks use compact palette/dense payloads compressed with raw Deflate (level 6).
    /// - Protected by an `xxh32` checksum over the uncompressed raw payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut raw = Vec::new();
        let tag = match &self.storage {
            BrickStorage::Empty => StorageKind::Empty as u8,
            BrickStorage::Uniform(v) => {
                raw.extend_from_slice(&v.raw().to_le_bytes());
                StorageKind::Uniform as u8
            }
            _ => {
                let default_voxel = self.dominant_voxel();
                let sparse_count = self.count_not_equal(default_voxel);
                if sparse_count == 0 {
                    if default_voxel.raw() == 0 {
                        StorageKind::Empty as u8
                    } else {
                        raw.extend_from_slice(&default_voxel.raw().to_le_bytes());
                        StorageKind::Uniform as u8
                    }
                } else if sparse_count < SPARSE_THRESHOLD {
                    self.encode_sparse_payload(default_voxel, sparse_count, &mut raw);
                    TAG_SPARSE_PALETTE
                } else {
                    self.encode_dense_payload(&mut raw)
                }
            }
        };

        let checksum = xxh32(&raw, 0);
        let raw_len = raw.len();
        let (codec, payload) = if tag == StorageKind::Empty as u8
            || tag == StorageKind::Uniform as u8
            || raw.is_empty()
        {
            (CODEC_NONE, raw)
        } else {
            let compressed = compress_deflate(&raw);
            if compressed.len() < raw.len() {
                (CODEC_DEFLATE, compressed)
            } else {
                (CODEC_NONE, raw)
            }
        };

        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&BRICK_MAGIC_V2);
        out.extend_from_slice(&BRICK_FORMAT_VERSION_V2.to_le_bytes());
        out.push(tag);
        out.push(codec);
        out.extend_from_slice(&(raw_len as u32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Returns `true` if an encoded `HVB2`/`HVB1` brick frame represents an empty brick
    /// without decompressing its payload.
    #[inline]
    pub fn encoded_is_empty(bytes: &[u8]) -> bool {
        bytes.len() >= HEADER_LEN && bytes[6] == StorageKind::Empty as u8
    }

    /// Decodes either an `HVB2` frame or a legacy `HVB1` frame transparently.
    pub fn decode(bytes: &[u8]) -> Result<Self, BrickError> {
        if bytes.len() < HEADER_LEN {
            return Err(BrickError::Truncated);
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        match magic {
            BRICK_MAGIC => Self::decode_lz4(bytes),
            BRICK_MAGIC_V2 => Self::decode_v2(bytes),
            other => Err(BrickError::BadMagic(other)),
        }
    }

    fn decode_v2(bytes: &[u8]) -> Result<Self, BrickError> {
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != BRICK_FORMAT_VERSION_V2 {
            return Err(BrickError::UnsupportedVersion(version));
        }

        let tag = bytes[6];
        let codec = bytes[7];
        let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let expected_checksum = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);

        if raw_len > MAX_RAW_PAYLOAD_LEN {
            return Err(BrickError::InvalidLength {
                expected: MAX_RAW_PAYLOAD_LEN,
                actual: raw_len,
            });
        }

        let payload = &bytes[HEADER_LEN..];
        if payload.len() != payload_len {
            return Err(BrickError::InvalidLength {
                expected: payload_len,
                actual: payload.len(),
            });
        }

        let raw = match codec {
            CODEC_NONE => {
                if payload_len != raw_len {
                    return Err(BrickError::InvalidLength {
                        expected: raw_len,
                        actual: payload_len,
                    });
                }
                payload.to_vec()
            }
            CODEC_LZ4 => {
                if raw_len == 0 {
                    if payload_len != 0 {
                        return Err(BrickError::InvalidLength {
                            expected: 0,
                            actual: payload_len,
                        });
                    }
                    Vec::new()
                } else {
                    lz4_flex::block::decompress(payload, raw_len)
                        .map_err(|e| BrickError::DecompressFailed(e.to_string()))?
                }
            }
            CODEC_DEFLATE => decompress_deflate(payload, raw_len)?,
            other => return Err(BrickError::UnsupportedCodec(other)),
        };

        let actual_checksum = xxh32(&raw, 0);
        if actual_checksum != expected_checksum {
            return Err(BrickError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        let mut brick = if tag == TAG_SPARSE_PALETTE {
            Self::decode_sparse_payload(&raw)?
        } else {
            let kind = StorageKind::from_tag(tag)?;
            Self::decode_dense_payload(kind, &raw)?
        };
        brick.version = 0;
        Ok(brick)
    }

    /// Encodes the brick into a legacy `HVB1` LZ4 frame with an xxHash32 checksum.
    pub fn encode_lz4(&self) -> Vec<u8> {
        let mut raw = Vec::new();
        let tag = self.encode_dense_payload(&mut raw);
        let checksum = xxh32(&raw, 0);
        let compressed = if raw.is_empty() {
            Vec::new()
        } else {
            lz4_flex::block::compress(&raw)
        };

        let mut out = Vec::with_capacity(HEADER_LEN + compressed.len());
        out.extend_from_slice(&BRICK_MAGIC);
        out.extend_from_slice(&BRICK_FORMAT_VERSION.to_le_bytes());
        out.push(tag);
        out.push(CODEC_LZ4);
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&compressed);
        out
    }

    /// Decodes a legacy `HVB1` brick previously written by [`Self::encode_lz4`].
    pub fn decode_lz4(bytes: &[u8]) -> Result<Self, BrickError> {
        if bytes.len() < HEADER_LEN {
            return Err(BrickError::Truncated);
        }

        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != BRICK_MAGIC {
            return Err(BrickError::BadMagic(magic));
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != BRICK_FORMAT_VERSION {
            return Err(BrickError::UnsupportedVersion(version));
        }

        let kind = StorageKind::from_tag(bytes[6])?;
        let codec = bytes[7];
        if codec != CODEC_LZ4 {
            return Err(BrickError::UnsupportedCodec(codec));
        }

        let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let compressed_len =
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let expected_checksum = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);

        if raw_len > MAX_RAW_PAYLOAD_LEN {
            return Err(BrickError::InvalidLength {
                expected: MAX_RAW_PAYLOAD_LEN,
                actual: raw_len,
            });
        }

        let payload = &bytes[HEADER_LEN..];
        if payload.len() != compressed_len {
            return Err(BrickError::InvalidLength {
                expected: compressed_len,
                actual: payload.len(),
            });
        }

        let raw = if raw_len == 0 {
            if compressed_len != 0 {
                return Err(BrickError::InvalidLength {
                    expected: 0,
                    actual: compressed_len,
                });
            }
            Vec::new()
        } else {
            lz4_flex::block::decompress(payload, raw_len)
                .map_err(|e| BrickError::DecompressFailed(e.to_string()))?
        };

        let actual_checksum = xxh32(&raw, 0);
        if actual_checksum != expected_checksum {
            return Err(BrickError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        let mut brick = Self::decode_dense_payload(kind, &raw)?;
        brick.version = 0;
        Ok(brick)
    }

    fn dominant_voxel(&self) -> PackedVoxel {
        match &self.storage {
            BrickStorage::Empty => PackedVoxel::AIR,
            BrickStorage::Uniform(v) => *v,
            BrickStorage::Palette8 { palette, indices } => {
                let mut counts = [0u32; 256];
                for &idx in indices.iter() {
                    counts[idx as usize] += 1;
                }
                let mut best_i = 0usize;
                let mut best_c = counts[0];
                for (i, &c) in counts.iter().enumerate().take(palette.len()).skip(1) {
                    if c > best_c || (c == best_c && palette[i].raw() == 0) {
                        best_i = i;
                        best_c = c;
                    }
                }
                palette[best_i]
            }
            BrickStorage::Palette16 { palette, indices } => {
                let mut counts = vec![0u32; palette.len()];
                for &idx in indices.iter() {
                    counts[idx as usize] += 1;
                }
                let mut best_i = 0usize;
                let mut best_c = counts[0];
                for (i, &c) in counts.iter().enumerate().skip(1) {
                    if c > best_c || (c == best_c && palette[i].raw() == 0) {
                        best_i = i;
                        best_c = c;
                    }
                }
                palette[best_i]
            }
            BrickStorage::Dense(_) => PackedVoxel::AIR,
        }
    }

    fn count_not_equal(&self, default_voxel: PackedVoxel) -> usize {
        let mut count = 0usize;
        match &self.storage {
            BrickStorage::Empty => {
                if default_voxel.raw() != 0 {
                    count = BRICK_VOLUME;
                }
            }
            BrickStorage::Uniform(v) => {
                if *v != default_voxel {
                    count = BRICK_VOLUME;
                }
            }
            BrickStorage::Palette8 { palette, indices } => {
                for &idx in indices.iter() {
                    if palette[idx as usize] != default_voxel {
                        count += 1;
                    }
                }
            }
            BrickStorage::Palette16 { palette, indices } => {
                for &idx in indices.iter() {
                    if palette[idx as usize] != default_voxel {
                        count += 1;
                    }
                }
            }
            BrickStorage::Dense(data) => {
                for &v in data.iter() {
                    if v != default_voxel {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    fn encode_sparse_payload(
        &self,
        default_voxel: PackedVoxel,
        sparse_count: usize,
        raw: &mut Vec<u8>,
    ) {
        let mut palette: Vec<PackedVoxel> = Vec::with_capacity(64);
        let mut lookup: HashMap<PackedVoxel, u16> = HashMap::with_capacity(64);
        let mut deltas: Vec<u8> = Vec::with_capacity(sparse_count * 2);
        let mut pal_indices: Vec<u16> = Vec::with_capacity(sparse_count);

        let mut prev_idx: Option<usize> = None;
        for i in 0..BRICK_VOLUME {
            let v = self.get_index(i);
            if v == default_voxel {
                continue;
            }
            let pid = match lookup.get(&v) {
                Some(&id) => id,
                None => {
                    let id = palette.len() as u16;
                    palette.push(v);
                    lookup.insert(v, id);
                    id
                }
            };
            let delta = match prev_idx {
                None => i as u32,
                Some(prev) => (i - prev - 1) as u32,
            };
            write_uvarint(delta, &mut deltas);
            pal_indices.push(pid);
            prev_idx = Some(i);
        }

        let bits = palette_bit_width(palette.len());
        let packed_len = (pal_indices.len() * bits).div_ceil(8);
        raw.reserve(8 + 2 + palette.len() * 8 + 2 + deltas.len() + packed_len);
        raw.extend_from_slice(&default_voxel.raw().to_le_bytes());
        raw.extend_from_slice(&(palette.len() as u16).to_le_bytes());
        for v in &palette {
            raw.extend_from_slice(&v.raw().to_le_bytes());
        }
        raw.extend_from_slice(&(pal_indices.len() as u16).to_le_bytes());
        raw.extend_from_slice(&deltas);
        if bits > 0 {
            pack_bits(&pal_indices, bits, raw);
        }
    }

    fn decode_sparse_payload(raw: &[u8]) -> Result<Self, BrickError> {
        if raw.len() < 12 {
            return Err(BrickError::Truncated);
        }
        let default_voxel =
            PackedVoxel::from_raw(u64::from_le_bytes(raw[0..8].try_into().unwrap()));
        let pal_len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
        if pal_len == 0 || pal_len >= SPARSE_THRESHOLD {
            return Err(BrickError::CorruptData("invalid SparsePalette length"));
        }

        let pal_bytes = pal_len
            .checked_mul(8)
            .ok_or(BrickError::CorruptData("SparsePalette overflow"))?;
        let pal_end = 10usize
            .checked_add(pal_bytes)
            .ok_or(BrickError::CorruptData("SparsePalette overflow"))?;
        if raw.len() < pal_end + 2 {
            return Err(BrickError::Truncated);
        }

        let mut palette = Vec::with_capacity(pal_len + 1);
        palette.push(default_voxel);
        let mut cursor = 10;
        for _ in 0..pal_len {
            let v = PackedVoxel::from_raw(u64::from_le_bytes(
                raw[cursor..cursor + 8].try_into().unwrap(),
            ));
            palette.push(v);
            cursor += 8;
        }

        let entry_count = u16::from_le_bytes([raw[cursor], raw[cursor + 1]]) as usize;
        cursor += 2;
        if entry_count == 0 || entry_count >= SPARSE_THRESHOLD {
            return Err(BrickError::CorruptData("invalid SparsePalette entry count"));
        }

        let mut positions = Vec::with_capacity(entry_count);
        let mut prev_idx: Option<usize> = None;
        for _ in 0..entry_count {
            let delta = read_uvarint(raw, &mut cursor)? as usize;
            let idx = match prev_idx {
                None => delta,
                Some(prev) => prev
                    .checked_add(1)
                    .and_then(|p| p.checked_add(delta))
                    .ok_or(BrickError::CorruptData("sparse index overflow"))?,
            };
            if idx >= BRICK_VOLUME {
                return Err(BrickError::CorruptData("sparse index out of bounds"));
            }
            positions.push(idx);
            prev_idx = Some(idx);
        }

        let bits = palette_bit_width(pal_len);
        let packed_len = (entry_count * bits).div_ceil(8);
        let end = cursor
            .checked_add(packed_len)
            .ok_or(BrickError::CorruptData("sparse bitpack overflow"))?;
        if raw.len() != end {
            return Err(BrickError::InvalidLength {
                expected: end,
                actual: raw.len(),
            });
        }

        let pal_indices = if bits == 0 {
            vec![0u16; entry_count]
        } else {
            unpack_bits(&raw[cursor..end], entry_count, bits, pal_len)?
        };

        let mut brick = if palette.len() <= 256 {
            let mut indices = Box::new([0u8; BRICK_VOLUME]);
            for (&pos, &pid) in positions.iter().zip(pal_indices.iter()) {
                indices[pos] = (pid + 1) as u8;
            }
            Self {
                storage: BrickStorage::Palette8 { palette, indices },
                non_empty: 0,
                version: 0,
            }
        } else {
            let mut indices = Box::new([0u16; BRICK_VOLUME]);
            for (&pos, &pid) in positions.iter().zip(pal_indices.iter()) {
                indices[pos] = pid + 1;
            }
            Self {
                storage: BrickStorage::Palette16 { palette, indices },
                non_empty: 0,
                version: 0,
            }
        };
        brick.recount_non_empty();
        Ok(brick)
    }

    fn encode_dense_payload(&self, raw: &mut Vec<u8>) -> u8 {
        match &self.storage {
            BrickStorage::Empty => StorageKind::Empty as u8,
            BrickStorage::Uniform(v) => {
                raw.extend_from_slice(&v.raw().to_le_bytes());
                StorageKind::Uniform as u8
            }
            BrickStorage::Palette8 { palette, indices } => {
                raw.reserve(2 + palette.len() * 8 + BRICK_VOLUME);
                raw.extend_from_slice(&(palette.len() as u16).to_le_bytes());
                for v in palette {
                    raw.extend_from_slice(&v.raw().to_le_bytes());
                }
                raw.extend_from_slice(&indices[..]);
                StorageKind::Palette8 as u8
            }
            BrickStorage::Palette16 { palette, indices } => {
                raw.reserve(2 + palette.len() * 8 + BRICK_VOLUME * 2);
                raw.extend_from_slice(&(palette.len() as u16).to_le_bytes());
                for v in palette {
                    raw.extend_from_slice(&v.raw().to_le_bytes());
                }
                for &idx in indices.iter() {
                    raw.extend_from_slice(&idx.to_le_bytes());
                }
                StorageKind::Palette16 as u8
            }
            BrickStorage::Dense(data) => {
                raw.reserve(BRICK_VOLUME * 8);
                for v in data.iter() {
                    raw.extend_from_slice(&v.raw().to_le_bytes());
                }
                StorageKind::Dense as u8
            }
        }
    }

    fn decode_dense_payload(kind: StorageKind, raw: &[u8]) -> Result<Self, BrickError> {
        match kind {
            StorageKind::Empty => {
                if !raw.is_empty() {
                    return Err(BrickError::CorruptData("empty brick has payload"));
                }
                Ok(Self::empty())
            }
            StorageKind::Uniform => {
                if raw.len() != 8 {
                    return Err(BrickError::InvalidLength {
                        expected: 8,
                        actual: raw.len(),
                    });
                }
                let v = PackedVoxel::from_raw(u64::from_le_bytes(raw[0..8].try_into().unwrap()));
                Ok(Self::uniform(v))
            }
            StorageKind::Palette8 => {
                if raw.len() < 2 {
                    return Err(BrickError::Truncated);
                }
                let pal_len = u16::from_le_bytes([raw[0], raw[1]]) as usize;
                if pal_len == 0 || pal_len > 256 {
                    return Err(BrickError::CorruptData("invalid Palette8 length"));
                }
                let expected = 2 + pal_len * 8 + BRICK_VOLUME;
                if raw.len() != expected {
                    return Err(BrickError::InvalidLength {
                        expected,
                        actual: raw.len(),
                    });
                }
                let mut palette = Vec::with_capacity(pal_len);
                let mut cursor = 2;
                for _ in 0..pal_len {
                    let v = PackedVoxel::from_raw(u64::from_le_bytes(
                        raw[cursor..cursor + 8].try_into().unwrap(),
                    ));
                    palette.push(v);
                    cursor += 8;
                }
                let mut indices = Box::new([0u8; BRICK_VOLUME]);
                indices.copy_from_slice(&raw[cursor..cursor + BRICK_VOLUME]);
                if indices.iter().any(|&i| (i as usize) >= pal_len) {
                    return Err(BrickError::CorruptData("Palette8 index out of bounds"));
                }
                let mut b = Self {
                    storage: BrickStorage::Palette8 { palette, indices },
                    non_empty: 0,
                    version: 0,
                };
                b.recount_non_empty();
                Ok(b)
            }
            StorageKind::Palette16 => {
                if raw.len() < 2 {
                    return Err(BrickError::Truncated);
                }
                let pal_len = u16::from_le_bytes([raw[0], raw[1]]) as usize;
                if pal_len == 0 || pal_len > BRICK_VOLUME {
                    return Err(BrickError::CorruptData("invalid Palette16 length"));
                }
                let expected = 2 + pal_len * 8 + BRICK_VOLUME * 2;
                if raw.len() != expected {
                    return Err(BrickError::InvalidLength {
                        expected,
                        actual: raw.len(),
                    });
                }
                let mut palette = Vec::with_capacity(pal_len);
                let mut cursor = 2;
                for _ in 0..pal_len {
                    let v = PackedVoxel::from_raw(u64::from_le_bytes(
                        raw[cursor..cursor + 8].try_into().unwrap(),
                    ));
                    palette.push(v);
                    cursor += 8;
                }
                let mut indices = Box::new([0u16; BRICK_VOLUME]);
                for dst in indices.iter_mut() {
                    let idx = u16::from_le_bytes([raw[cursor], raw[cursor + 1]]);
                    if (idx as usize) >= pal_len {
                        return Err(BrickError::CorruptData("Palette16 index out of bounds"));
                    }
                    *dst = idx;
                    cursor += 2;
                }
                let mut b = Self {
                    storage: BrickStorage::Palette16 { palette, indices },
                    non_empty: 0,
                    version: 0,
                };
                b.recount_non_empty();
                Ok(b)
            }
            StorageKind::Dense => {
                let expected = BRICK_VOLUME * 8;
                if raw.len() != expected {
                    return Err(BrickError::InvalidLength {
                        expected,
                        actual: raw.len(),
                    });
                }
                let mut dense = Box::new([PackedVoxel::AIR; BRICK_VOLUME]);
                let mut cursor = 0;
                for dst in dense.iter_mut() {
                    *dst = PackedVoxel::from_raw(u64::from_le_bytes(
                        raw[cursor..cursor + 8].try_into().unwrap(),
                    ));
                    cursor += 8;
                }
                let mut b = Self {
                    storage: BrickStorage::Dense(dense),
                    non_empty: 0,
                    version: 0,
                };
                b.recount_non_empty();
                Ok(b)
            }
        }
    }

    fn recount_non_empty(&mut self) {
        let mut count = 0u32;
        for i in 0..BRICK_VOLUME {
            if self.get_index(i).is_non_empty() {
                count += 1;
            }
        }
        self.non_empty = count;
    }
}

#[inline]
fn palette_bit_width(pal_len: usize) -> usize {
    if pal_len <= 1 {
        0
    } else {
        (u32::BITS - ((pal_len - 1) as u32).leading_zeros()) as usize
    }
}

#[inline]
fn write_uvarint(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

#[inline]
fn read_uvarint(data: &[u8], cursor: &mut usize) -> Result<u32, BrickError> {
    let mut value = 0u32;
    let mut shift = 0u32;
    loop {
        let &byte = data.get(*cursor).ok_or(BrickError::Truncated)?;
        *cursor += 1;
        if shift >= 28 && (byte & 0xF0) != 0 {
            return Err(BrickError::CorruptData("varint overflow"));
        }
        value |= ((byte & 0x7F) as u32) << shift;
        if (byte & 0x80) == 0 {
            return Ok(value);
        }
        shift += 7;
        if shift >= 35 {
            return Err(BrickError::CorruptData("varint too long"));
        }
    }
}

fn pack_bits(values: &[u16], bits: usize, out: &mut Vec<u8>) {
    let mut acc = 0u64;
    let mut acc_bits = 0usize;
    let mask = (1u64 << bits) - 1;
    for &v in values {
        acc |= (v as u64 & mask) << acc_bits;
        acc_bits += bits;
        while acc_bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push(acc as u8);
    }
}

fn unpack_bits(
    data: &[u8],
    count: usize,
    bits: usize,
    pal_len: usize,
) -> Result<Vec<u16>, BrickError> {
    let mut out = Vec::with_capacity(count);
    let mut acc = 0u64;
    let mut acc_bits = 0usize;
    let mut cursor = 0usize;
    let mask = (1u64 << bits) - 1;
    for _ in 0..count {
        while acc_bits < bits {
            let &byte = data.get(cursor).ok_or(BrickError::Truncated)?;
            cursor += 1;
            acc |= (byte as u64) << acc_bits;
            acc_bits += 8;
        }
        let val = (acc & mask) as u16;
        if (val as usize) >= pal_len {
            return Err(BrickError::CorruptData("SparsePalette index out of bounds"));
        }
        out.push(val);
        acc >>= bits;
        acc_bits -= bits;
    }
    Ok(out)
}

fn compress_deflate(raw: &[u8]) -> Vec<u8> {
    let mut encoder = DeflateEncoder::new(
        Vec::with_capacity(raw.len() / 2),
        Compression::new(DEFLATE_LEVEL),
    );
    encoder.write_all(raw).expect("in-memory deflate write");
    encoder.finish().expect("in-memory deflate finish")
}

fn decompress_deflate(payload: &[u8], raw_len: usize) -> Result<Vec<u8>, BrickError> {
    if raw_len == 0 {
        if !payload.is_empty() {
            return Err(BrickError::InvalidLength {
                expected: 0,
                actual: payload.len(),
            });
        }
        return Ok(Vec::new());
    }
    let mut raw = Vec::with_capacity(raw_len);
    let mut decoder = DeflateDecoder::new(payload);
    (&mut decoder)
        .take(raw_len as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|e| BrickError::DecompressFailed(e.to_string()))?;
    if raw.len() != raw_len {
        return Err(BrickError::InvalidLength {
            expected: raw_len,
            actual: raw.len(),
        });
    }
    if decoder.total_in() != payload.len() as u64 {
        return Err(BrickError::CorruptData("trailing bytes in deflate stream"));
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::{OpacityClass, ShapeHint};

    fn make_voxel(id: u32) -> PackedVoxel {
        PackedVoxel::new(
            id,
            (id % 64) as u16,
            (id % 16) as u8,
            ((id / 3) % 16) as u8,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        )
    }

    #[test]
    fn palette_transitions_and_compaction() {
        let mut b = Brick32::empty();
        assert_eq!(b.storage_kind(), StorageKind::Empty);
        assert!(b.is_empty());

        // Empty -> Uniform
        let stone = make_voxel(1);
        b.fill(stone);
        assert_eq!(b.storage_kind(), StorageKind::Uniform);
        assert_eq!(b.non_empty_count(), BRICK_VOLUME);

        // Uniform -> Palette8
        for i in 0..10 {
            b.set_index(i, make_voxel(i as u32 + 2));
        }
        assert_eq!(b.storage_kind(), StorageKind::Palette8);

        // Palette8 -> Palette16
        for i in 0..300 {
            b.set_index(i, make_voxel(i as u32 + 10));
        }
        assert_eq!(b.storage_kind(), StorageKind::Palette16);

        // Palette16 -> Dense (exceeds 16,384 unique entries)
        for i in 0..17_000 {
            b.set_index(i, make_voxel(i as u32 + 1000));
        }
        assert_eq!(b.storage_kind(), StorageKind::Dense);

        // Round-trip Dense through both HVB1 and HVB2 before compacting.
        let encoded_dense_v1 = b.encode_lz4();
        let decoded_dense_v1 = Brick32::decode(&encoded_dense_v1).expect("decode dense hvb1");
        assert_eq!(decoded_dense_v1.storage_kind(), StorageKind::Dense);
        assert_eq!(decoded_dense_v1.get_index(42), b.get_index(42));
        assert_eq!(decoded_dense_v1.get_index(16_999), b.get_index(16_999));

        let encoded_dense_v2 = b.encode();
        assert_eq!(&encoded_dense_v2[0..4], b"HVB2");
        let decoded_dense_v2 = Brick32::decode(&encoded_dense_v2).expect("decode dense hvb2");
        assert_eq!(decoded_dense_v2.storage_kind(), StorageKind::Dense);
        for i in [0, 42, 16_999, 32_767] {
            assert_eq!(decoded_dense_v2.get_index(i), b.get_index(i));
        }

        // Compact down: Dense -> Palette16 -> Palette8 -> Uniform -> Empty
        for i in 0..17_000 {
            b.set_index(i, make_voxel((i % 500) as u32 + 1));
        }
        b.compact();
        assert_eq!(b.storage_kind(), StorageKind::Palette16);

        for i in 0..BRICK_VOLUME {
            b.set_index(i, make_voxel((i % 10) as u32 + 1));
        }
        b.compact();
        assert_eq!(b.storage_kind(), StorageKind::Palette8);

        let dirt = make_voxel(5);
        for i in 0..BRICK_VOLUME {
            b.set_index(i, dirt);
        }
        b.compact();
        assert_eq!(b.storage_kind(), StorageKind::Uniform);

        for i in 0..BRICK_VOLUME {
            b.set_index(i, PackedVoxel::AIR);
        }
        b.compact();
        assert_eq!(b.storage_kind(), StorageKind::Empty);
        assert!(b.is_empty());
    }

    #[test]
    fn hvb2_sparse_roundtrip_backward_compat_and_size_reduction() {
        // Construct a realistic sparse surface brick (1024 flat surface blocks + trees).
        let mut sparse = Brick32::empty();
        let grass = make_voxel(10);
        let leaves = PackedVoxel::new(11, 2, 14, 0, OpacityClass::Transparent, ShapeHint::FullCube);
        let flower = PackedVoxel::new(12, 2, 15, 0, OpacityClass::Transparent, ShapeHint::Cross);
        for z in 0..32 {
            for x in 0..32 {
                sparse.set(x, 8, z, grass);
                if (x + z) % 7 == 0 {
                    sparse.set(x, 9, z, flower);
                }
                if (8..13).contains(&x) && (8..13).contains(&z) {
                    sparse.set(x, 12, z, leaves);
                }
            }
        }
        assert!(sparse.non_empty_count() < SPARSE_THRESHOLD);

        let v1 = sparse.encode_lz4();
        let v2 = sparse.encode();
        assert_eq!(&v1[0..4], b"HVB1");
        assert_eq!(&v2[0..4], b"HVB2");
        assert_eq!(v2[6], TAG_SPARSE_PALETTE);
        assert!(
            v2.len() < v1.len(),
            "expected HVB2 ({} B) to be smaller than HVB1 ({} B)",
            v2.len(),
            v1.len()
        );

        let dec_v1 = Brick32::decode(&v1).expect("backward-compat HVB1 decode");
        let dec_v2 = Brick32::decode(&v2).expect("HVB2 sparse decode");
        assert_eq!(dec_v1.non_empty_count(), sparse.non_empty_count());
        assert_eq!(dec_v2.non_empty_count(), sparse.non_empty_count());
        for i in 0..BRICK_VOLUME {
            assert_eq!(dec_v1.get_index(i), sparse.get_index(i));
            assert_eq!(dec_v2.get_index(i), sparse.get_index(i));
        }

        // Verify sparse brick with non-zero air_with_light default preserves exact light values.
        let lit_air = PackedVoxel::air_with_light(15, 0);
        let mut lit_brick = Brick32::uniform(lit_air);
        for x in 0..32 {
            for z in 0..32 {
                lit_brick.set(x, 4, z, grass);
            }
        }
        let lit_enc = lit_brick.encode();
        assert_eq!(lit_enc[6], TAG_SPARSE_PALETTE);
        let lit_dec = Brick32::decode(&lit_enc).expect("HVB2 lit sparse decode");
        for i in 0..BRICK_VOLUME {
            assert_eq!(lit_dec.get_index(i), lit_brick.get_index(i));
        }
    }

    #[test]
    fn hvb2_dense_and_corruption_rejected() {
        let mut cases = Vec::new();
        cases.push(Brick32::empty());
        cases.push(Brick32::uniform(make_voxel(7)));

        let mut p8 = Brick32::empty();
        for i in 0..128 {
            p8.set_index(i * 3, make_voxel(i as u32 + 1));
        }
        cases.push(p8);

        let mut p16 = Brick32::empty();
        for i in 0..400 {
            p16.set_index(i, make_voxel(i as u32 + 1));
        }
        cases.push(p16);

        // Dense palette brick (>= 8192 non-default voxels).
        let mut dense_p8 = Brick32::empty();
        for i in 0..BRICK_VOLUME {
            dense_p8.set_index(i, make_voxel((i % 20) as u32 + 1));
        }
        dense_p8.compact();
        assert_eq!(dense_p8.storage_kind(), StorageKind::Palette8);
        cases.push(dense_p8);

        for case in &cases {
            let enc = case.encode();
            let dec = Brick32::decode(&enc).expect("roundtrip decode hvb2");
            assert_eq!(dec.non_empty_count(), case.non_empty_count());
            for i in [0, 1, 31, 1024, 15_000, BRICK_VOLUME - 1] {
                assert_eq!(dec.get_index(i), case.get_index(i));
            }
        }

        // Flip a byte in the payload of a non-empty brick and expect checksum/decompress error.
        let mut tampered = cases[2].encode();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xFF;
        assert!(Brick32::decode(&tampered).is_err());

        // Also ensure legacy HVB1 corruption is rejected.
        let mut tampered_v1 = cases[2].encode_lz4();
        let last_v1 = tampered_v1.len() - 1;
        tampered_v1[last_v1] ^= 0xFF;
        assert!(Brick32::decode_lz4(&tampered_v1).is_err());

        // Trailing garbage bytes after a valid Deflate stream must be rejected.
        let mut with_trailing = cases[2].encode();
        assert_eq!(with_trailing[7], CODEC_DEFLATE);
        with_trailing.push(0xAA);
        let new_len =
            (u32::from_le_bytes(with_trailing[12..16].try_into().unwrap()) + 1).to_le_bytes();
        with_trailing[12..16].copy_from_slice(&new_len);
        assert!(Brick32::decode(&with_trailing).is_err());

        // Truncated frame must fail.
        assert_eq!(Brick32::decode(&[0u8; 5]), Err(BrickError::Truncated));
        assert_eq!(Brick32::decode_lz4(&[0u8; 5]), Err(BrickError::Truncated));
    }
}
