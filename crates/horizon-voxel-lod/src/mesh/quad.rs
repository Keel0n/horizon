use bytemuck::{Pod, Zeroable};

use crate::brick::Brick32;
use crate::coords::{BRICK_SIZE, BrickKey};

/// Maximum span (length or width) of a single greedy-merged quad.
///
/// Stored as `len_minus_1` / `wid_minus_1` in 4 bits each (`0..=15` -> `1..=16`).
pub const MAX_QUAD_SPAN: usize = 16;

/// Number of output quad buckets in a [`BrickMesh`].
pub const BUCKET_COUNT: usize = 8;

/// Sentinel value for [`SectionMeta::aabb_packed`] representing an empty section
/// (`min = (31, 31, 31)`, `max = (0, 0, 0)` so `min_x > max_x`).
pub const EMPTY_AABB_PACKED: u32 = 31u32 | (31u32 << 5) | (31u32 << 10);

// -----------------------------------------------------------------------------
// PackedQuad bitfield layout (specification §6.3 verbatim)
// -----------------------------------------------------------------------------
//
// `word0` (`lo`):
// - `[2..0]`   (3b): `face` (`0=-Y, 1=+Y, 2=-Z, 3=+Z, 4=-X, 5=+X, 6=CrossA, 7=CrossB`)
// - `[6..3]`   (4b): `len_minus_1` (`0..=15` -> `1..=16` voxels along face U axis)
// - `[10..7]`  (4b): `wid_minus_1` (`0..=15` -> `1..=16` voxels along face V axis)
// - `[15..11]` (5b): `pos_z` (`0..=31` inside brick)
// - `[20..16]` (5b): `pos_y` (`0..=31` inside brick)
// - `[25..21]` (5b): `pos_x` (`0..=31` inside brick)
// - `[31..26]` (6b): `model_id[5..0]` (low 6 bits of 16-bit `model_id`)
//
// `word1` (`hi`):
// - `[9..0]`   (10b): `model_id[15..6]` (high 10 bits of 16-bit `model_id`)
// - `[13..10]` (4b):  `reserved` (must be `0`)
// - `[22..14]` (9b):  `biome_id` (`0..=511`)
// - `[26..23]` (4b):  `sky_light` (`0..=15`)
// - `[30..27]` (4b):  `block_light` (`0..=15`)
// - `[31]`     (1b):  `reserved` (must be `0`)

/// Shift of 3-bit `face` inside `PackedQuad.0[0]`.
pub const QUAD_FACE_SHIFT: u32 = 0;
/// Shift of 4-bit `len_minus_1` inside `PackedQuad.0[0]`.
pub const QUAD_LEN_SHIFT: u32 = 3;
/// Shift of 4-bit `wid_minus_1` inside `PackedQuad.0[0]`.
pub const QUAD_WID_SHIFT: u32 = 7;
/// Shift of 5-bit `pos_z` inside `PackedQuad.0[0]`.
pub const QUAD_Z_SHIFT: u32 = 11;
/// Shift of 5-bit `pos_y` inside `PackedQuad.0[0]`.
pub const QUAD_Y_SHIFT: u32 = 16;
/// Shift of 5-bit `pos_x` inside `PackedQuad.0[0]`.
pub const QUAD_X_SHIFT: u32 = 21;
/// Shift of low 6 bits of `model_id` inside `PackedQuad.0[0]`.
pub const QUAD_MODEL_LO_SHIFT: u32 = 26;

/// Shift of high 10 bits of `model_id` inside `PackedQuad.0[1]`.
pub const QUAD_MODEL_HI_SHIFT: u32 = 0;
/// Shift of 9-bit `biome_id` inside `PackedQuad.0[1]`.
pub const QUAD_BIOME_SHIFT: u32 = 14;
/// Shift of 4-bit `sky_light` inside `PackedQuad.0[1]`.
pub const QUAD_SKY_LIGHT_SHIFT: u32 = 23;
/// Shift of 4-bit `block_light` inside `PackedQuad.0[1]`.
pub const QUAD_BLOCK_LIGHT_SHIFT: u32 = 27;

const FACE_MASK: u32 = 0x07;
const SPAN_MASK: u32 = 0x0F;
const POS_MASK: u32 = 0x1F;
const MODEL_LO_MASK: u32 = 0x3F;
const MODEL_HI_MASK: u32 = 0x3FF;
pub(super) const BIOME_MASK: u32 = 0x1FF;
pub(super) const LIGHT_MASK: u32 = 0x0F;

/// Face direction stored in the 3-bit `face` field of [`PackedQuad`].
///
/// Cardinal indices `0..6` match [`crate::ModelFace`] (`[DOWN, UP, NORTH, SOUTH, WEST, EAST]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FaceDir {
    /// Cardinal `-Y` (Down) face.
    NegY = 0,
    /// Cardinal `+Y` (Up) face.
    PosY = 1,
    /// Cardinal `-Z` (North) face.
    NegZ = 2,
    /// Cardinal `+Z` (South) face.
    PosZ = 3,
    /// Cardinal `-X` (West) face.
    NegX = 4,
    /// Cardinal `+X` (East) face.
    PosX = 5,
    /// Diagonal cross-quad A (`(0,0,0) -> (1,1,1)`).
    CrossA = 6,
    /// Diagonal cross-quad B (`(0,0,1) -> (1,1,0)`).
    CrossB = 7,
}

impl FaceDir {
    /// The 6 cardinal face directions in canonical `ModelFace` / spec §6.3 order.
    pub const CARDINALS: [Self; 6] = [
        Self::NegY,
        Self::PosY,
        Self::NegZ,
        Self::PosZ,
        Self::NegX,
        Self::PosX,
    ];

    /// Decodes a 3-bit value into a [`FaceDir`].
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x07 {
            0 => Self::NegY,
            1 => Self::PosY,
            2 => Self::NegZ,
            3 => Self::PosZ,
            4 => Self::NegX,
            5 => Self::PosX,
            6 => Self::CrossA,
            _ => Self::CrossB,
        }
    }

    /// Returns the opposite cardinal face direction.
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::NegY => Self::PosY,
            Self::PosY => Self::NegY,
            Self::NegZ => Self::PosZ,
            Self::PosZ => Self::NegZ,
            Self::NegX => Self::PosX,
            Self::PosX => Self::NegX,
            Self::CrossA => Self::CrossA,
            Self::CrossB => Self::CrossB,
        }
    }

    /// Returns the directional opaque/cutout [`MeshBucket`] index (`2..=7`) for a cardinal face,
    /// or [`MeshBucket::DoubleSided`] (`1`) for cross quads.
    #[inline]
    pub const fn solid_bucket(self) -> MeshBucket {
        match self {
            Self::NegY => MeshBucket::NegY,
            Self::PosY => MeshBucket::PosY,
            Self::NegZ => MeshBucket::NegZ,
            Self::PosZ => MeshBucket::PosZ,
            Self::NegX => MeshBucket::NegX,
            Self::PosX => MeshBucket::PosX,
            Self::CrossA | Self::CrossB => MeshBucket::DoubleSided,
        }
    }
}

/// Output bucket order for [`BrickMesh::quads`] and [`SectionMeta::counts`] (spec §6.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MeshBucket {
    /// Translucent fluids, glass, ice.
    Translucent = 0,
    /// Double-sided crossed vegetation / thin models.
    DoubleSided = 1,
    /// Opaque/cutout `-Y` faces.
    NegY = 2,
    /// Opaque/cutout `+Y` faces.
    PosY = 3,
    /// Opaque/cutout `-Z` faces.
    NegZ = 4,
    /// Opaque/cutout `+Z` faces.
    PosZ = 5,
    /// Opaque/cutout `-X` faces.
    NegX = 6,
    /// Opaque/cutout `+X` faces.
    PosX = 7,
}

impl MeshBucket {
    /// All 8 buckets in canonical spec §6.4 order.
    pub const ALL: [Self; BUCKET_COUNT] = [
        Self::Translucent,
        Self::DoubleSided,
        Self::NegY,
        Self::PosY,
        Self::NegZ,
        Self::PosZ,
        Self::NegX,
        Self::PosX,
    ];
}

/// Exact 8-byte GPU-ready quad encoded as `[u32; 2]` (`vec2<u32>` in WGSL, spec §6.3).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug, Pod, Zeroable)]
#[repr(C, align(8))]
pub struct PackedQuad(pub [u32; 2]);

const _: () = assert!(std::mem::size_of::<PackedQuad>() == 8);
const _: () = assert!(std::mem::align_of::<PackedQuad>() == 8);

impl PackedQuad {
    /// Packs all spec §6.3 quad fields into two 32-bit words.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub const fn new(
        x: u8,
        y: u8,
        z: u8,
        len: u8,
        wid: u8,
        face: FaceDir,
        model_id: u16,
        biome_id: u16,
        sky_light: u8,
        block_light: u8,
    ) -> Self {
        debug_assert!(x < BRICK_SIZE as u8 && y < BRICK_SIZE as u8 && z < BRICK_SIZE as u8);
        debug_assert!(len >= 1 && len <= MAX_QUAD_SPAN as u8);
        debug_assert!(wid >= 1 && wid <= MAX_QUAD_SPAN as u8);
        debug_assert!(biome_id <= BIOME_MASK as u16);

        let len_m1 = (len - 1) as u32 & SPAN_MASK;
        let wid_m1 = (wid - 1) as u32 & SPAN_MASK;
        let model_lo = (model_id as u32) & MODEL_LO_MASK;
        let model_hi = ((model_id as u32) >> 6) & MODEL_HI_MASK;

        let w0 = ((face as u32) & FACE_MASK) << QUAD_FACE_SHIFT
            | len_m1 << QUAD_LEN_SHIFT
            | wid_m1 << QUAD_WID_SHIFT
            | ((z as u32) & POS_MASK) << QUAD_Z_SHIFT
            | ((y as u32) & POS_MASK) << QUAD_Y_SHIFT
            | ((x as u32) & POS_MASK) << QUAD_X_SHIFT
            | model_lo << QUAD_MODEL_LO_SHIFT;

        let w1 = model_hi << QUAD_MODEL_HI_SHIFT
            | ((biome_id as u32) & BIOME_MASK) << QUAD_BIOME_SHIFT
            | ((sky_light as u32) & LIGHT_MASK) << QUAD_SKY_LIGHT_SHIFT
            | ((block_light as u32) & LIGHT_MASK) << QUAD_BLOCK_LIGHT_SHIFT;

        Self([w0, w1])
    }

    /// Returns the raw `[w0, w1]` words for GPU upload.
    #[inline]
    pub const fn to_words(self) -> [u32; 2] {
        self.0
    }

    /// Wraps raw `[w0, w1]` words.
    #[inline]
    pub const fn from_words(words: [u32; 2]) -> Self {
        Self(words)
    }

    /// Decodes this quad into its unpacked representation.
    #[inline]
    pub const fn decode(self) -> DecodedQuad {
        decode_quad(self)
    }
}

/// Unpacked fields of a [`PackedQuad`], mirroring the WGSL vertex decode math.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedQuad {
    /// Local brick X coordinate (`0..=31`).
    pub x: u8,
    /// Local brick Y coordinate (`0..=31`).
    pub y: u8,
    /// Local brick Z coordinate (`0..=31`).
    pub z: u8,
    /// Quad extent along the face U axis (`1..=16`).
    pub len: u8,
    /// Quad extent along the face V axis (`1..=16`).
    pub wid: u8,
    /// Face orientation / cross plane.
    pub face: FaceDir,
    /// Compact 16-bit model ID (`0..=65535`).
    pub model_id: u16,
    /// Compact 9-bit biome ID (`0..=511`).
    pub biome_id: u16,
    /// Baked sky light (`0..=15`).
    pub sky_light: u8,
    /// Baked block light (`0..=15`).
    pub block_light: u8,
}

impl DecodedQuad {
    /// Computes the 4 brick-local corner positions of this quad in voxel units (outward CCW).
    ///
    /// Axis mapping matches [`mesh_brick`] and the WGSL vertex shader:
    /// - `-Y` / `+Y`: `u = X` (`len`), `v = Z` (`wid`)
    /// - `-Z` / `+Z`: `u = X` (`len`), `v = Y` (`wid`)
    /// - `-X` / `+X`: `u = Z` (`len`), `v = Y` (`wid`)
    /// - `CrossA`: diagonal `(0,0,0) -> (1,1,1)`
    /// - `CrossB`: diagonal `(0,0,1) -> (1,1,0)`
    pub const fn corners(self) -> [[f32; 3]; 4] {
        let x = self.x as f32;
        let y = self.y as f32;
        let z = self.z as f32;
        let du = self.len as f32;
        let dv = self.wid as f32;
        match self.face {
            FaceDir::NegY => [
                [x, y, z + dv],
                [x, y, z],
                [x + du, y, z],
                [x + du, y, z + dv],
            ],
            FaceDir::PosY => [
                [x, y + 1.0, z],
                [x, y + 1.0, z + dv],
                [x + du, y + 1.0, z + dv],
                [x + du, y + 1.0, z],
            ],
            FaceDir::NegZ => [
                [x + du, y, z],
                [x, y, z],
                [x, y + dv, z],
                [x + du, y + dv, z],
            ],
            FaceDir::PosZ => [
                [x, y, z + 1.0],
                [x + du, y, z + 1.0],
                [x + du, y + dv, z + 1.0],
                [x, y + dv, z + 1.0],
            ],
            FaceDir::NegX => [
                [x, y, z],
                [x, y, z + du],
                [x, y + dv, z + du],
                [x, y + dv, z],
            ],
            FaceDir::PosX => [
                [x + 1.0, y, z + du],
                [x + 1.0, y, z],
                [x + 1.0, y + dv, z],
                [x + 1.0, y + dv, z + du],
            ],
            FaceDir::CrossA => [
                [x, y, z],
                [x + 1.0, y, z + 1.0],
                [x + 1.0, y + 1.0, z + 1.0],
                [x, y + 1.0, z],
            ],
            FaceDir::CrossB => [
                [x, y, z + 1.0],
                [x + 1.0, y, z],
                [x + 1.0, y + 1.0, z],
                [x, y + 1.0, z + 1.0],
            ],
        }
    }

    /// Returns inclusive voxel bounds `(min, max)` in `[0..=31]^3` for this quad.
    #[inline]
    pub const fn voxel_bounds(self) -> ([u8; 3], [u8; 3]) {
        quad_voxel_bounds(self.x, self.y, self.z, self.len, self.wid, self.face)
    }
}

/// Computes inclusive voxel bounds `(min, max)` in `[0..=31]^3` for a quad.
#[inline]
pub const fn quad_voxel_bounds(
    x: u8,
    y: u8,
    z: u8,
    len: u8,
    wid: u8,
    face: FaceDir,
) -> ([u8; 3], [u8; 3]) {
    let lm = len.saturating_sub(1);
    let wm = wid.saturating_sub(1);
    match face {
        FaceDir::NegY | FaceDir::PosY => ([x, y, z], [x + lm, y, z + wm]),
        FaceDir::NegZ | FaceDir::PosZ => ([x, y, z], [x + lm, y + wm, z]),
        FaceDir::NegX | FaceDir::PosX => ([x, y, z], [x, y + wm, z + lm]),
        FaceDir::CrossA | FaceDir::CrossB => ([x, y, z], [x, y, z]),
    }
}

/// Pure-Rust decoder matching the exact WGSL bit-unpack math (spec §6.3).
#[inline]
pub const fn decode_quad(quad: PackedQuad) -> DecodedQuad {
    let w0 = quad.0[0];
    let w1 = quad.0[1];
    let model_lo = (w0 >> QUAD_MODEL_LO_SHIFT) & MODEL_LO_MASK;
    let model_hi = (w1 >> QUAD_MODEL_HI_SHIFT) & MODEL_HI_MASK;
    DecodedQuad {
        face: FaceDir::from_bits(((w0 >> QUAD_FACE_SHIFT) & FACE_MASK) as u8),
        len: (((w0 >> QUAD_LEN_SHIFT) & SPAN_MASK) as u8) + 1,
        wid: (((w0 >> QUAD_WID_SHIFT) & SPAN_MASK) as u8) + 1,
        z: ((w0 >> QUAD_Z_SHIFT) & POS_MASK) as u8,
        y: ((w0 >> QUAD_Y_SHIFT) & POS_MASK) as u8,
        x: ((w0 >> QUAD_X_SHIFT) & POS_MASK) as u8,
        model_id: (model_lo | (model_hi << 6)) as u16,
        biome_id: ((w1 >> QUAD_BIOME_SHIFT) & BIOME_MASK) as u16,
        sky_light: ((w1 >> QUAD_SKY_LIGHT_SHIFT) & LIGHT_MASK) as u8,
        block_light: ((w1 >> QUAD_BLOCK_LIGHT_SHIFT) & LIGHT_MASK) as u8,
    }
}

// -----------------------------------------------------------------------------
// Tight 30-bit AABB and 32-byte SectionMeta (specification §6.4)
// -----------------------------------------------------------------------------

/// Unpacked tight inclusive voxel AABB inside `[0..=31]^3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedAabb {
    /// Inclusive minimum voxel coordinate `[x, y, z]` in `0..=31`.
    pub min: [u8; 3],
    /// Inclusive maximum voxel coordinate `[x, y, z]` in `0..=31`.
    pub max: [u8; 3],
}

impl PackedAabb {
    /// Sentinel empty AABB (`min = [31, 31, 31]`, `max = [0, 0, 0]`).
    pub const EMPTY: Self = Self {
        min: [31, 31, 31],
        max: [0, 0, 0],
    };

    /// Creates a new packed AABB clamped to `[0..=31]`.
    #[inline]
    pub const fn new(min: [u8; 3], max: [u8; 3]) -> Self {
        Self { min, max }
    }

    /// Returns `true` if the AABB contains no voxels (`min_x > max_x`).
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1] || self.min[2] > self.max[2]
    }

    /// Extends this AABB to enclose `[min, max]` inclusive.
    #[inline]
    pub fn expand(&mut self, min: [u8; 3], max: [u8; 3]) {
        if self.is_empty() {
            self.min = min;
            self.max = max;
        } else {
            self.min[0] = self.min[0].min(min[0]);
            self.min[1] = self.min[1].min(min[1]);
            self.min[2] = self.min[2].min(min[2]);
            self.max[0] = self.max[0].max(max[0]);
            self.max[1] = self.max[1].max(max[1]);
            self.max[2] = self.max[2].max(max[2]);
        }
    }

    /// Returns the exclusive extent `[dx, dy, dz]` in `1..=32` (`[0, 0, 0]` if empty).
    #[inline]
    pub const fn size(self) -> [u8; 3] {
        if self.is_empty() {
            [0, 0, 0]
        } else {
            [
                self.max[0] - self.min[0] + 1,
                self.max[1] - self.min[1] + 1,
                self.max[2] - self.min[2] + 1,
            ]
        }
    }

    /// Packs into 30 bits: `min_x:5 | min_y:5 | min_z:5 | max_x:5 | max_y:5 | max_z:5`.
    /// Bits `[31..30]` are always `0`.
    #[inline]
    pub const fn pack(self) -> u32 {
        (self.min[0] as u32 & 0x1F)
            | ((self.min[1] as u32 & 0x1F) << 5)
            | ((self.min[2] as u32 & 0x1F) << 10)
            | ((self.max[0] as u32 & 0x1F) << 15)
            | ((self.max[1] as u32 & 0x1F) << 20)
            | ((self.max[2] as u32 & 0x1F) << 25)
    }

    /// Unpacks a 30-bit packed AABB word back into [`PackedAabb`].
    #[inline]
    pub const fn unpack(bits: u32) -> Self {
        Self {
            min: [
                (bits & 0x1F) as u8,
                ((bits >> 5) & 0x1F) as u8,
                ((bits >> 10) & 0x1F) as u8,
            ],
            max: [
                ((bits >> 15) & 0x1F) as u8,
                ((bits >> 20) & 0x1F) as u8,
                ((bits >> 25) & 0x1F) as u8,
            ],
        }
    }
}

/// Exact 32-byte GPU section metadata record (`8 × u32`, spec §6.4).
///
/// Layout:
/// - Bytes `0..4`:   `pos_lo: u32` — low 32 bits of 64-bit `SectionKey` (spec §4.2)
/// - Bytes `4..8`:   `pos_hi: u32` — high 32 bits of 64-bit `SectionKey`
/// - Bytes `8..12`:  `quad_start: u32` — base offset in global GPU quad arena (in 8B quads)
/// - Bytes `12..16`: `aabb_packed: u32` — tight 30-bit inclusive AABB
///   (`min_x:5 | min_y:5 | min_z:5 | max_x:5 | max_y:5 | max_z:5`, bits `[31..30] = 0`)
/// - Bytes `16..32`: `counts: [u32; 4]` — 8 packed `u16` quad counts (2 per `u32`),
///   in [`MeshBucket`] order (`[0: Translucent, 1: DoubleSided, 2: -Y, 3: +Y, 4: -Z, 5: +Z, 6: -X, 7: +X]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SectionMeta {
    /// Low 32 bits of the 64-bit `SectionKey`.
    pub pos_lo: u32,
    /// High 32 bits of the 64-bit `SectionKey`.
    pub pos_hi: u32,
    /// First `PackedQuad` index in the global GPU geometry arena.
    pub quad_start: u32,
    /// Tight 30-bit inclusive voxel AABB (`min_x:5 | min_y:5 | min_z:5 | max_x:5 | max_y:5 | max_z:5`).
    pub aabb_packed: u32,
    /// 8 packed `u16` bucket counts (`lo = even bucket`, `hi = odd bucket`).
    pub counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SectionMeta>() == 32);
const _: () = assert!(std::mem::align_of::<SectionMeta>() == 4);

impl Default for SectionMeta {
    fn default() -> Self {
        Self {
            pos_lo: 0,
            pos_hi: 0,
            quad_start: 0,
            aabb_packed: EMPTY_AABB_PACKED,
            counts: [0; 4],
        }
    }
}

impl SectionMeta {
    /// Packs a `SectionMeta` from key, arena quad offset, tight AABB, and per-bucket counts.
    ///
    /// Returns `None` if any bucket count exceeds `u16::MAX` (`65_535`).
    pub fn checked_new(
        key: BrickKey,
        quad_start: u32,
        aabb: PackedAabb,
        bucket_counts: [u32; BUCKET_COUNT],
    ) -> Option<Self> {
        let mut counts = [0u32; 4];
        for i in 0..4 {
            let lo = u16::try_from(bucket_counts[i * 2]).ok()?;
            let hi = u16::try_from(bucket_counts[i * 2 + 1]).ok()?;
            counts[i] = u32::from(lo) | (u32::from(hi) << 16);
        }
        let sec_key = key.to_section_key();
        Some(Self {
            pos_lo: sec_key as u32,
            pos_hi: (sec_key >> 32) as u32,
            quad_start,
            aabb_packed: aabb.pack(),
            counts,
        })
    }

    /// Packs a `SectionMeta`, saturating individual bucket counts at `u16::MAX`.
    pub fn from_mesh(key: BrickKey, quad_start: u32, mesh: &BrickMesh) -> Self {
        let mut counts = [0u32; 4];
        for i in 0..4 {
            let lo = mesh.bucket_counts[i * 2].min(u16::MAX as u32);
            let hi = mesh.bucket_counts[i * 2 + 1].min(u16::MAX as u32);
            counts[i] = lo | (hi << 16);
        }
        let sec_key = key.to_section_key();
        Self {
            pos_lo: sec_key as u32,
            pos_hi: (sec_key >> 32) as u32,
            quad_start,
            aabb_packed: mesh.tight_aabb.pack(),
            counts,
        }
    }

    /// Decodes the 64-bit `SectionKey` back into a [`BrickKey`].
    #[inline]
    pub const fn brick_key(self) -> BrickKey {
        let raw = (self.pos_lo as u64) | ((self.pos_hi as u64) << 32);
        BrickKey::from_section_key(raw)
    }

    /// Decodes the tight 30-bit inclusive voxel AABB.
    #[inline]
    pub const fn aabb(self) -> PackedAabb {
        PackedAabb::unpack(self.aabb_packed)
    }

    /// Returns the `u16` quad count stored for `bucket`.
    #[inline]
    pub const fn bucket_count(self, bucket: MeshBucket) -> u32 {
        let i = bucket as usize;
        let word = self.counts[i >> 1];
        if (i & 1) == 0 {
            word & 0xFFFF
        } else {
            word >> 16
        }
    }

    /// Computes the starting quad index in the GPU arena for `bucket`.
    #[inline]
    pub const fn bucket_offset(self, bucket: MeshBucket) -> u32 {
        let target = bucket as usize;
        let mut off = self.quad_start;
        let mut i = 0;
        while i < target {
            let word = self.counts[i >> 1];
            let c = if (i & 1) == 0 {
                word & 0xFFFF
            } else {
                word >> 16
            };
            off += c;
            i += 1;
        }
        off
    }

    /// Returns total quads across all 8 buckets.
    #[inline]
    pub const fn total_quads(self) -> u32 {
        (self.counts[0] & 0xFFFF)
            + (self.counts[0] >> 16)
            + (self.counts[1] & 0xFFFF)
            + (self.counts[1] >> 16)
            + (self.counts[2] & 0xFFFF)
            + (self.counts[2] >> 16)
            + (self.counts[3] & 0xFFFF)
            + (self.counts[3] >> 16)
    }
}

// -----------------------------------------------------------------------------
// Neighbor set & BrickMesh output
// -----------------------------------------------------------------------------

/// Optional references to the 6 face-adjacent neighbor bricks for cross-brick culling.
#[derive(Clone, Copy, Default)]
pub struct BrickNeighbors<'a> {
    /// Brick at `x + 1`.
    pub pos_x: Option<&'a Brick32>,
    /// Brick at `x - 1`.
    pub neg_x: Option<&'a Brick32>,
    /// Brick at `y + 1`.
    pub pos_y: Option<&'a Brick32>,
    /// Brick at `y - 1`.
    pub neg_y: Option<&'a Brick32>,
    /// Brick at `z + 1`.
    pub pos_z: Option<&'a Brick32>,
    /// Brick at `z - 1`.
    pub neg_z: Option<&'a Brick32>,
}

impl<'a> BrickNeighbors<'a> {
    /// Returns a neighbor set with no adjacent bricks loaded.
    #[inline]
    pub const fn none() -> Self {
        Self {
            pos_x: None,
            neg_x: None,
            pos_y: None,
            neg_y: None,
            pos_z: None,
            neg_z: None,
        }
    }

    /// Returns the neighbor brick along `face` (`0=-Y, 1=+Y, 2=-Z, 3=+Z, 4=-X, 5=+X`).
    #[inline]
    pub const fn get(self, face: FaceDir) -> Option<&'a Brick32> {
        match face {
            FaceDir::NegY => self.neg_y,
            FaceDir::PosY => self.pos_y,
            FaceDir::NegZ => self.neg_z,
            FaceDir::PosZ => self.pos_z,
            FaceDir::NegX => self.neg_x,
            FaceDir::PosX => self.pos_x,
            FaceDir::CrossA | FaceDir::CrossB => None,
        }
    }
}

/// Contiguous bucketed quad mesh produced for a single [`Brick32`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BrickMesh {
    /// All emitted quads packed contiguously across the 8 [`MeshBucket`] ranges.
    pub quads: Vec<PackedQuad>,
    /// Starting index of each bucket inside [`Self::quads`].
    pub bucket_offsets: [u32; BUCKET_COUNT],
    /// Number of quads in each bucket.
    pub bucket_counts: [u32; BUCKET_COUNT],
    /// Tight inclusive voxel AABB computed over all emitted quads.
    pub tight_aabb: PackedAabb,
    /// 6-bit mask of neighbor faces (`1 << face as u8`) that touched non-empty border voxels.
    pub neighbor_acquire_mask: u8,
}

impl Default for BrickMesh {
    fn default() -> Self {
        Self::empty()
    }
}

impl BrickMesh {
    /// Returns an empty mesh with zero quads and empty AABB.
    #[inline]
    pub fn empty() -> Self {
        Self {
            quads: Vec::new(),
            bucket_offsets: [0; BUCKET_COUNT],
            bucket_counts: [0; BUCKET_COUNT],
            tight_aabb: PackedAabb::EMPTY,
            neighbor_acquire_mask: 0,
        }
    }

    /// Returns the quad slice belonging to `bucket`.
    #[inline]
    pub fn bucket(&self, bucket: MeshBucket) -> &[PackedQuad] {
        let i = bucket as usize;
        let start = self.bucket_offsets[i] as usize;
        let len = self.bucket_counts[i] as usize;
        &self.quads[start..start + len]
    }

    /// Returns the total number of quads across all buckets.
    #[inline]
    pub fn quad_count(&self) -> usize {
        self.quads.len()
    }

    /// Returns `true` if no quads were emitted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.quads.is_empty()
    }

    /// Builds a 32-byte GPU [`SectionMeta`] for this mesh.
    #[inline]
    pub fn to_section_meta(&self, key: BrickKey, quad_start: u32) -> SectionMeta {
        SectionMeta::from_mesh(key, quad_start, self)
    }
}

// -----------------------------------------------------------------------------
// Compact CPU metadata table bridged from Stage 1 GpuBlockModel
// -----------------------------------------------------------------------------

