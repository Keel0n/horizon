//! Adaptive palette `32^3` voxel brick with LZ4 binary serialization.

use std::collections::HashMap;
use std::fmt;

use xxhash_rust::xxh32::xxh32;

use crate::coords::{BRICK_VOLUME, voxel_index};
use crate::voxel::PackedVoxel;

/// Magic header for serialized `Brick32` frames.
pub const BRICK_MAGIC: [u8; 4] = *b"HVB1";

/// Current binary format version for serialized `Brick32` frames.
pub const BRICK_FORMAT_VERSION: u16 = 1;

/// Codec identifier for `lz4_flex` compression.
const CODEC_LZ4: u8 = 1;

/// Serialized header size in bytes.
const HEADER_LEN: usize = 20;

/// Maximum uncompressed payload size accepted during decode (Dense: `32768 * 8 = 262144` plus margin).
const MAX_RAW_PAYLOAD_LEN: usize = BRICK_VOLUME * 8 + 4096;

/// Error returned when decoding a serialized [`Brick32`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrickError {
    /// Input buffer was shorter than expected.
    Truncated,
    /// Magic header did not match [`BRICK_MAGIC`].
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
    /// LZ4 decompression failed.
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
            Self::DecompressFailed(msg) => write!(f, "brick lz4 decode failed: {msg}"),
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
    /// Up to 32,768 unique voxels stored with 16-bit indices.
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

    /// Encodes the brick into a versioned LZ4 frame with an xxHash32 checksum.
    pub fn encode_lz4(&self) -> Vec<u8> {
        let mut raw = Vec::new();
        let tag = match &self.storage {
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
        };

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

    /// Decodes a brick previously written by [`Self::encode_lz4`].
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

        let mut brick = match kind {
            StorageKind::Empty => {
                if !raw.is_empty() {
                    return Err(BrickError::CorruptData("empty brick has payload"));
                }
                Self::empty()
            }
            StorageKind::Uniform => {
                if raw.len() != 8 {
                    return Err(BrickError::InvalidLength {
                        expected: 8,
                        actual: raw.len(),
                    });
                }
                let v = PackedVoxel::from_raw(u64::from_le_bytes(raw[0..8].try_into().unwrap()));
                Self::uniform(v)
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
                b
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
                b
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
                b
            }
        };

        brick.version = 0;
        Ok(brick)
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

        // Round-trip Dense through LZ4 before compacting.
        let encoded_dense = b.encode_lz4();
        let decoded_dense = Brick32::decode_lz4(&encoded_dense).expect("decode dense");
        assert_eq!(decoded_dense.storage_kind(), StorageKind::Dense);
        assert_eq!(decoded_dense.get_index(42), b.get_index(42));
        assert_eq!(decoded_dense.get_index(16_999), b.get_index(16_999));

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
    fn lz4_roundtrip_all_variants_and_corruption_rejected() {
        let mut cases = Vec::new();

        cases.push(Brick32::empty());
        cases.push(Brick32::uniform(make_voxel(7)));

        let mut p8 = Brick32::empty();
        for i in 0..128 {
            p8.set_index(i * 3, make_voxel(i as u32 + 1));
        }
        assert_eq!(p8.storage_kind(), StorageKind::Palette8);
        cases.push(p8);

        let mut p16 = Brick32::empty();
        for i in 0..400 {
            p16.set_index(i, make_voxel(i as u32 + 1));
        }
        assert_eq!(p16.storage_kind(), StorageKind::Palette16);
        cases.push(p16);

        for case in &cases {
            let enc = case.encode_lz4();
            let dec = Brick32::decode_lz4(&enc).expect("roundtrip decode");
            assert_eq!(dec.storage_kind(), case.storage_kind());
            assert_eq!(dec.non_empty_count(), case.non_empty_count());
            for i in [0, 1, 31, 1024, 15_000, BRICK_VOLUME - 1] {
                assert_eq!(dec.get_index(i), case.get_index(i));
            }
        }

        // Flip a byte in the payload of a non-empty brick and expect checksum error.
        let mut tampered = cases[2].encode_lz4();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xFF;
        assert!(Brick32::decode_lz4(&tampered).is_err());

        // Truncated frame must fail.
        assert_eq!(Brick32::decode_lz4(&[0u8; 5]), Err(BrickError::Truncated));
    }
}
