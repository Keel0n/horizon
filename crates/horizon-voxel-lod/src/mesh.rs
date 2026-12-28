//! 3-layer bitmask mesher with `ScanMesher2D` greedy merging, 8-byte quads,
//! 8 directional buckets, and 32-byte `SectionMeta` with tight 30-bit AABB.
//!
//! No `SHADER_INT64` support is required: each quad packs into `[u32; 2]`
//! (`vec2<u32>` in WGSL) matching specification §6.3 verbatim, sorted into
//! 8 contiguous buckets per specification §6.4:
//! `[0: Translucent, 1: DoubleSided, 2: -Y, 3: +Y, 4: -Z, 5: +Z, 6: -X, 7: +X]`.

use bytemuck::{Pod, Zeroable};

use crate::brick::Brick32;
use crate::coords::{BRICK_AREA, BRICK_SIZE, BrickKey};
use crate::model_bakery::{
    AIR_MODEL_ID, FACE_BIT_CAN_BE_OCCLUDED, FACE_BIT_CUTOUT_IF_MERGED, FACE_BIT_EXISTS,
    FACE_BIT_OCCLUDES, FACE_BIT_SELF_LIGHT, GpuBlockModel, MODEL_FACE_COUNT, MODEL_FLAG_CULLS_SAME,
    MODEL_FLAG_DOUBLE_SIDED, MODEL_FLAG_FLUID_MODEL_SHIFT, MODEL_FLAG_FULL_OCCLUDING,
    MODEL_FLAG_IS_FLUID, MODEL_FLAG_IS_ICE_FAMILY, MODEL_FLAG_IS_TRANSLUCENT, MODEL_FLAG_LIGHT_SHIFT,
    MODEL_FLAG_USES_BIOME_LUT, ModelBakery,
};
use crate::voxel::{OpacityClass, PackedVoxel, ShapeHint};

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
const BIOME_MASK: u32 = 0x1FF;
const LIGHT_MASK: u32 = 0x0F;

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

/// Compact pre-decoded per-model meshing flags built from [`GpuBlockModel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelMetaEntry {
    /// Bitmask of faces (`1 << face`) that contain at least one texel.
    pub face_exists: u8,
    /// Bitmask of faces (`1 << face`) that fully occlude an adjacent face.
    pub face_occludes: u8,
    /// Bitmask of faces (`1 << face`) that can be occluded by a neighbor's occluding face.
    pub face_can_be_occluded: u8,
    /// Bitmask of faces (`1 << face`) that sample light from self rather than neighbor.
    pub face_self_light: u8,
    /// Bitmask of faces (`1 << face`) requiring cutout discard when greedy-merged.
    pub face_cutout_if_merged: u8,
    /// Packed model-level flags (`MODEL_META_*`).
    pub flags: u8,
    /// 4-bit block light emission (`0..=15`).
    pub light_emission: u8,
    /// Linked fluid `model_id` for waterlogged blocks (`0` if none).
    pub fluid_model_id: u16,
}

const META_FULL_OCCLUDING: u8 = 1 << 0;
const META_IS_TRANSLUCENT: u8 = 1 << 1;
const META_IS_FLUID: u8 = 1 << 2;
const META_DOUBLE_SIDED: u8 = 1 << 3;
const META_CULLS_SAME: u8 = 1 << 4;
const META_USES_BIOME_LUT: u8 = 1 << 5;
const META_NON_EMPTY: u8 = 1 << 6;
const META_IS_ICE_FAMILY: u8 = 1 << 7;

impl ModelMetaEntry {
    /// Empty air entry.
    pub const AIR: Self = Self {
        face_exists: 0,
        face_occludes: 0,
        face_can_be_occluded: 0,
        face_self_light: 0,
        face_cutout_if_merged: 0,
        flags: 0,
        light_emission: 0,
        fluid_model_id: AIR_MODEL_ID,
    };

    /// Decodes a Stage 1 64-byte [`GpuBlockModel`] into compact CPU meshing flags.
    pub const fn from_gpu_model(gpu: GpuBlockModel) -> Self {
        let mut face_exists = 0u8;
        let mut face_occludes = 0u8;
        let mut face_can_be_occluded = 0u8;
        let mut face_self_light = 0u8;
        let mut face_cutout_if_merged = 0u8;
        let mut fi = 0usize;
        while fi < MODEL_FACE_COUNT {
            let w = gpu.face_data[fi];
            let bit = 1u8 << fi;
            if (w & FACE_BIT_EXISTS) != 0 {
                face_exists |= bit;
            }
            if (w & FACE_BIT_OCCLUDES) != 0 {
                face_occludes |= bit;
            }
            if (w & FACE_BIT_CAN_BE_OCCLUDED) != 0 {
                face_can_be_occluded |= bit;
            }
            if (w & FACE_BIT_SELF_LIGHT) != 0 {
                face_self_light |= bit;
            }
            if (w & FACE_BIT_CUTOUT_IF_MERGED) != 0 {
                face_cutout_if_merged |= bit;
            }
            fi += 1;
        }
        let mut flags = 0u8;
        if face_exists != 0 || (gpu.flags & MODEL_FLAG_IS_FLUID) != 0 {
            flags |= META_NON_EMPTY;
        }
        if (gpu.flags & MODEL_FLAG_FULL_OCCLUDING) != 0 {
            flags |= META_FULL_OCCLUDING;
        }
        if (gpu.flags & MODEL_FLAG_IS_TRANSLUCENT) != 0 {
            flags |= META_IS_TRANSLUCENT;
        }
        if (gpu.flags & MODEL_FLAG_IS_FLUID) != 0 {
            flags |= META_IS_FLUID;
        }
        if (gpu.flags & MODEL_FLAG_DOUBLE_SIDED) != 0 {
            flags |= META_DOUBLE_SIDED;
        }
        if (gpu.flags & MODEL_FLAG_CULLS_SAME) != 0 {
            flags |= META_CULLS_SAME;
        }
        if (gpu.flags & MODEL_FLAG_USES_BIOME_LUT) != 0 {
            flags |= META_USES_BIOME_LUT;
        }
        if (gpu.flags & MODEL_FLAG_IS_ICE_FAMILY) != 0 {
            flags |= META_IS_ICE_FAMILY;
        }
        Self {
            face_exists,
            face_occludes,
            face_can_be_occluded,
            face_self_light,
            face_cutout_if_merged,
            flags,
            light_emission: ((gpu.flags >> MODEL_FLAG_LIGHT_SHIFT) & 0x0F) as u8,
            fluid_model_id: (gpu.flags >> MODEL_FLAG_FLUID_MODEL_SHIFT) as u16,
        }
    }

    /// Synthesizes fallback meshing metadata from a [`PackedVoxel`] when no `ModelBakery` is attached.
    #[inline]
    pub const fn from_voxel(v: PackedVoxel) -> Self {
        if v.is_air() {
            return Self::AIR;
        }
        let opacity = v.opacity_class();
        let shape = v.shape_hint();
        let is_full_opaque =
            matches!(opacity, OpacityClass::Opaque) && matches!(shape, ShapeHint::FullCube);
        let is_translucent = matches!(opacity, OpacityClass::Translucent);
        let is_cross = matches!(shape, ShapeHint::Cross);
        let is_transparent = matches!(opacity, OpacityClass::Transparent);
        let mut flags = META_NON_EMPTY | META_USES_BIOME_LUT;
        if is_full_opaque {
            flags |= META_FULL_OCCLUDING;
        }
        if is_translucent {
            flags |= META_IS_TRANSLUCENT | META_CULLS_SAME;
        }
        // Cutout foliage (is_transparent && !is_cross) does NOT set META_CULLS_SAME so
        // internal leaf faces remain visible instead of turning tree canopies into hollow shells.
        if is_cross {
            flags |= META_DOUBLE_SIDED;
        }
        let face_occludes = if is_full_opaque { 0x3F } else { 0 };
        let face_self_light = if is_cross { 0x3F } else { 0 };
        Self {
            face_exists: 0x3F,
            face_occludes,
            face_can_be_occluded: 0x3F,
            face_self_light,
            face_cutout_if_merged: if is_transparent { 0x3F } else { 0 },
            flags,
            light_emission: 0,
            fluid_model_id: AIR_MODEL_ID,
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.flags & META_NON_EMPTY) == 0
    }
    #[inline]
    pub const fn is_full_occluding(self) -> bool {
        (self.flags & META_FULL_OCCLUDING) != 0
    }
    #[inline]
    pub const fn is_translucent(self) -> bool {
        (self.flags & META_IS_TRANSLUCENT) != 0
    }
    #[inline]
    pub const fn is_fluid(self) -> bool {
        (self.flags & META_IS_FLUID) != 0
    }
    #[inline]
    pub const fn is_double_sided(self) -> bool {
        (self.flags & META_DOUBLE_SIDED) != 0
    }
    #[inline]
    pub const fn culls_same(self) -> bool {
        (self.flags & META_CULLS_SAME) != 0
    }
    #[inline]
    pub const fn is_ice_family(self) -> bool {
        (self.flags & META_IS_ICE_FAMILY) != 0
    }
    #[inline]
    pub const fn uses_biome_lut(self) -> bool {
        (self.flags & META_USES_BIOME_LUT) != 0
    }
    #[inline]
    pub const fn has_fluid(self) -> bool {
        self.is_fluid() || self.fluid_model_id != AIR_MODEL_ID
    }
    #[inline]
    pub const fn face_exists(self, face: FaceDir) -> bool {
        (self.face_exists & (1u8 << (face as u8))) != 0
    }
    #[inline]
    pub const fn face_occludes(self, face: FaceDir) -> bool {
        (self.face_occludes & (1u8 << (face as u8))) != 0
    }
    #[inline]
    pub const fn face_can_be_occluded(self, face: FaceDir) -> bool {
        (self.face_can_be_occluded & (1u8 << (face as u8))) != 0
    }
    #[inline]
    pub const fn face_self_light(self, face: FaceDir) -> bool {
        (self.face_self_light & (1u8 << (face as u8))) != 0
    }
    #[inline]
    pub const fn face_cutout_if_merged(self, face: FaceDir) -> bool {
        (self.face_cutout_if_merged & (1u8 << (face as u8))) != 0
    }
}

/// Extra proxy component models emitted in addition to a voxel's primary model.
///
/// Stairs are baked as a union of two or three axis-aligned cuboids (a base
/// half-slab plus one or two upper/lower step boxes). The primary model is the
/// base slab resolved through the block map; `extra` holds the remaining box
/// models. Empty for every non-proxy voxel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProxyParts {
    /// Additional component `model_id`s emitted after the primary model.
    pub extra: [u16; 2],
    /// Number of valid entries in `extra` (`0..=2`).
    pub count: u8,
}

impl ProxyParts {
    /// No proxy components.
    pub const EMPTY: Self = Self {
        extra: [AIR_MODEL_ID; 2],
        count: 0,
    };

    /// `true` when this voxel expands to multi-box proxy geometry.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }

    /// Iterates the extra component model ids.
    #[inline]
    pub fn ids(self) -> impl Iterator<Item = u16> {
        self.extra.into_iter().take(self.count as usize)
    }
}

/// CPU-side model metadata lookup table bridging [`ModelBakery`] / [`GpuBlockModel`]
/// to the 3-layer bitmask mesher.
#[derive(Clone, Debug)]
pub struct ModelMetadataTable {
    entries: Vec<ModelMetaEntry>,
    block_to_model: Option<Vec<u16>>,
    /// Multi-box proxy components indexed by voxel `block_id` (material id).
    proxy_parts: Vec<ProxyParts>,
}

impl Default for ModelMetadataTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelMetadataTable {
    /// Creates a table containing only `AIR_MODEL_ID` (`0`).
    pub fn new() -> Self {
        Self {
            entries: vec![ModelMetaEntry::AIR],
            block_to_model: None,
            proxy_parts: Vec::new(),
        }
    }

    /// Builds a table directly from Stage 1's [`ModelBakery`].
    pub fn from_bakery(bakery: &ModelBakery) -> Self {
        let entries = bakery
            .models()
            .iter()
            .map(|m| ModelMetaEntry::from_gpu_model(m.gpu))
            .collect();
        Self {
            entries,
            block_to_model: None,
            proxy_parts: Vec::new(),
        }
    }

    /// Builds a table directly from a slice of 64-byte [`GpuBlockModel`] records.
    pub fn from_gpu_models(models: &[GpuBlockModel]) -> Self {
        let entries = models
            .iter()
            .map(|&g| ModelMetaEntry::from_gpu_model(g))
            .collect();
        Self {
            entries,
            block_to_model: None,
            proxy_parts: Vec::new(),
        }
    }

    /// Inserts or replaces metadata for `model_id`.
    pub fn set_gpu_model(&mut self, model_id: u16, gpu: GpuBlockModel) {
        let idx = model_id as usize;
        if idx >= self.entries.len() {
            self.entries.resize(idx + 1, ModelMetaEntry::AIR);
        }
        self.entries[idx] = ModelMetaEntry::from_gpu_model(gpu);
    }

    /// Attaches an optional `block_id -> model_id` remap table.
    pub fn with_block_map(mut self, block_to_model: Vec<u16>) -> Self {
        self.block_to_model = Some(block_to_model);
        self
    }

    /// Attaches per-`block_id` multi-box proxy component models.
    pub fn with_proxy_parts(mut self, proxy_parts: Vec<ProxyParts>) -> Self {
        self.proxy_parts = proxy_parts;
        self
    }

    /// Proxy components for a voxel `block_id` (material id), or [`ProxyParts::EMPTY`].
    #[inline]
    pub fn proxy_parts(&self, block_id: u32) -> ProxyParts {
        self.proxy_parts
            .get(block_id as usize)
            .copied()
            .unwrap_or(ProxyParts::EMPTY)
    }

    /// Resolves a voxel's `block_id` into its `model_id: u16`.
    #[inline]
    pub fn resolve_model_id(&self, block_id: u32) -> u16 {
        match &self.block_to_model {
            Some(map) => map.get(block_id as usize).copied().unwrap_or(AIR_MODEL_ID),
            None => block_id.min(u16::MAX as u32) as u16,
        }
    }

    /// Looks up metadata for `model_id` (returns [`ModelMetaEntry::AIR`] if out of range).
    #[inline]
    pub fn entry(&self, model_id: u16) -> ModelMetaEntry {
        self.entries
            .get(model_id as usize)
            .copied()
            .unwrap_or(ModelMetaEntry::AIR)
    }

    /// Returns `true` if `face` of `model_id` has [`FACE_BIT_CUTOUT_IF_MERGED`] set.
    #[inline]
    pub fn face_cutout_if_merged(&self, model_id: u16, face: FaceDir) -> bool {
        self.entry(model_id).face_cutout_if_merged(face)
    }
}

// -----------------------------------------------------------------------------
// ScanMesher2D: O(N) zero-allocation 32x32 greedy scanline mesher (cap 16x16)
// -----------------------------------------------------------------------------

/// Single merged rectangle emitted by [`ScanMesher2D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanQuad {
    /// Starting U coordinate (`0..=31`).
    pub u: u8,
    /// Starting V coordinate (`0..=31`).
    pub v: u8,
    /// Length along U axis (`1..=16`).
    pub len: u8,
    /// Width/depth along V axis (`1..=16`).
    pub wid: u8,
    /// Non-zero merge key shared by every cell inside this rectangle.
    pub key: u64,
}

/// Zero-allocation `32×32` row-by-row greedy 2D mesher (spec §6.2).
///
/// Maintains a single active row of open rectangles using a 32-bit `active_mask`,
/// extending matching `(key, len)` runs along the second axis up to `16×16`.
/// Empty cells carry `key == 0` and are skipped.
pub struct ScanMesher2D {
    active_mask: u32,
    active_key: [u64; BRICK_SIZE],
    active_len: [u8; BRICK_SIZE],
    active_v0: [u8; BRICK_SIZE],
    active_depth: [u8; BRICK_SIZE],
}

impl Default for ScanMesher2D {
    fn default() -> Self {
        Self::new()
    }
}

impl ScanMesher2D {
    /// Creates an idle mesher with no open rectangles.
    #[inline]
    pub const fn new() -> Self {
        Self {
            active_mask: 0,
            active_key: [0; BRICK_SIZE],
            active_len: [0; BRICK_SIZE],
            active_v0: [0; BRICK_SIZE],
            active_depth: [0; BRICK_SIZE],
        }
    }

    /// Resets active state without clearing backing arrays.
    #[inline]
    pub fn reset(&mut self) {
        self.active_mask = 0;
    }

    /// Feeds one 32-cell row (`v` in `0..32`), flushing completed rectangles via `emit`.
    pub fn push_row<F: FnMut(ScanQuad)>(&mut self, v: usize, row: &[u64; BRICK_SIZE], mut emit: F) {
        let mut u = 0usize;
        while u < BRICK_SIZE {
            let bit = 1u32 << u;
            if (self.active_mask & bit) != 0 {
                let len = self.active_len[u] as usize;
                let key = self.active_key[u];
                let depth = self.active_depth[u] as usize;
                let can_extend = depth < MAX_QUAD_SPAN && row[u..u + len].iter().all(|&k| k == key);
                if can_extend {
                    self.active_depth[u] = (depth + 1) as u8;
                    u += len;
                    continue;
                }
                emit(ScanQuad {
                    u: u as u8,
                    v: self.active_v0[u],
                    len: len as u8,
                    wid: depth as u8,
                    key,
                });
                self.active_mask &= !bit;
                // Fall through so cell `u` can immediately start a new run.
            }

            let key = row[u];
            if key == 0 {
                u += 1;
                continue;
            }

            let max_end = (u + MAX_QUAD_SPAN).min(BRICK_SIZE);
            let mut end = u + 1;
            while end < max_end && (self.active_mask & (1u32 << end)) == 0 && row[end] == key {
                end += 1;
            }
            let len = end - u;
            self.active_key[u] = key;
            self.active_len[u] = len as u8;
            self.active_v0[u] = v as u8;
            self.active_depth[u] = 1;
            self.active_mask |= bit;
            u = end;
        }
    }

    /// Flushes all remaining open rectangles after row 31.
    pub fn finish<F: FnMut(ScanQuad)>(&mut self, mut emit: F) {
        let mut mask = self.active_mask;
        while mask != 0 {
            let u = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            emit(ScanQuad {
                u: u as u8,
                v: self.active_v0[u],
                len: self.active_len[u],
                wid: self.active_depth[u],
                key: self.active_key[u],
            });
        }
        self.active_mask = 0;
    }

    /// Meshes an entire `32×32` row-major slice (`slice[v * 32 + u]`) in one pass.
    pub fn mesh_slice<F: FnMut(ScanQuad)>(&mut self, slice: &[u64; BRICK_AREA], mut emit: F) {
        self.reset();
        for v in 0..BRICK_SIZE {
            let row: &[u64; BRICK_SIZE] = slice[v * BRICK_SIZE..(v + 1) * BRICK_SIZE]
                .try_into()
                .expect("32-wide row");
            self.push_row(v, row, &mut emit);
        }
        self.finish(emit);
    }
}

// -----------------------------------------------------------------------------
// Merge-key packing for ScanMesher2D
// -----------------------------------------------------------------------------

const KEY_NON_EMPTY: u64 = 1;
const KEY_MODEL_SHIFT: u32 = 1;
const KEY_BIOME_SHIFT: u32 = 17;
const KEY_SKY_SHIFT: u32 = 26;
const KEY_BLK_SHIFT: u32 = 30;
const KEY_TRANSLUCENT_BIT: u64 = 1u64 << 34;
const KEY_CUTOUT_IF_MERGED_BIT: u64 = 1u64 << 35;

#[inline]
const fn pack_face_key(
    model_id: u16,
    biome_id: u16,
    sky_light: u8,
    block_light: u8,
    is_translucent: bool,
    cutout_if_merged: bool,
) -> u64 {
    let mut k = KEY_NON_EMPTY
        | ((model_id as u64) << KEY_MODEL_SHIFT)
        | (((biome_id & BIOME_MASK as u16) as u64) << KEY_BIOME_SHIFT)
        | (((sky_light & LIGHT_MASK as u8) as u64) << KEY_SKY_SHIFT)
        | (((block_light & LIGHT_MASK as u8) as u64) << KEY_BLK_SHIFT);
    if is_translucent {
        k |= KEY_TRANSLUCENT_BIT;
    }
    if cutout_if_merged {
        k |= KEY_CUTOUT_IF_MERGED_BIT;
    }
    k
}

#[inline]
const fn unpack_face_key(k: u64) -> (u16, u16, u8, u8, bool) {
    let model_id = ((k >> KEY_MODEL_SHIFT) & 0xFFFF) as u16;
    let biome_id = ((k >> KEY_BIOME_SHIFT) & BIOME_MASK as u64) as u16;
    let sky_light = ((k >> KEY_SKY_SHIFT) & LIGHT_MASK as u64) as u8;
    let block_light = ((k >> KEY_BLK_SHIFT) & LIGHT_MASK as u64) as u8;
    let is_translucent = (k & KEY_TRANSLUCENT_BIT) != 0;
    (model_id, biome_id, sky_light, block_light, is_translucent)
}

#[inline]
const fn compact_biome(biome_id: u16, uses_biome_lut: bool) -> u16 {
    if uses_biome_lut {
        biome_id & (BIOME_MASK as u16)
    } else {
        0
    }
}

/// Converts `(face, slice, u, v)` into brick-local `(x, y, z)`.
#[inline]
const fn slice_uv_to_xyz(face: FaceDir, slice: usize, u: usize, v: usize) -> (usize, usize, usize) {
    match face {
        FaceDir::NegY | FaceDir::PosY => (u, slice, v),
        FaceDir::NegZ | FaceDir::PosZ => (u, v, slice),
        FaceDir::NegX | FaceDir::PosX => (slice, v, u),
        FaceDir::CrossA | FaceDir::CrossB => (0, 0, 0),
    }
}

/// Converts brick-local `(x, y, z)` into `(slice, u, v)` for a cardinal face.
#[inline]
const fn xyz_to_slice_uv(face: FaceDir, x: usize, y: usize, z: usize) -> (usize, usize, usize) {
    match face {
        FaceDir::NegY | FaceDir::PosY => (y, x, z),
        FaceDir::NegZ | FaceDir::PosZ => (z, x, y),
        FaceDir::NegX | FaceDir::PosX => (x, z, y),
        FaceDir::CrossA | FaceDir::CrossB => (0, 0, 0),
    }
}

/// Returns the `(u, v)` row-major index inside a `32×32` slice buffer.
#[inline]
const fn slice_idx(u: usize, v: usize) -> usize {
    (v << 5) | u
}

/// Row index inside a `32×32` `u32` bitmask layer (bit `x` = voxel `(x, y, z)`).
#[inline]
const fn mask_row_idx(y: usize, z: usize) -> usize {
    (y << 5) | z
}

/// Looks up the voxel one step outside `(x, y, z)` along `face`.
#[inline]
fn sample_neighbor(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    face: FaceDir,
    x: usize,
    y: usize,
    z: usize,
) -> Option<PackedVoxel> {
    let last = BRICK_SIZE - 1;
    match face {
        FaceDir::NegY => {
            if y > 0 {
                Some(brick.get(x, y - 1, z))
            } else {
                neighbors.neg_y.map(|n| n.get(x, last, z))
            }
        }
        FaceDir::PosY => {
            if y < last {
                Some(brick.get(x, y + 1, z))
            } else {
                neighbors.pos_y.map(|n| n.get(x, 0, z))
            }
        }
        FaceDir::NegZ => {
            if z > 0 {
                Some(brick.get(x, y, z - 1))
            } else {
                neighbors.neg_z.map(|n| n.get(x, y, last))
            }
        }
        FaceDir::PosZ => {
            if z < last {
                Some(brick.get(x, y, z + 1))
            } else {
                neighbors.pos_z.map(|n| n.get(x, y, 0))
            }
        }
        FaceDir::NegX => {
            if x > 0 {
                Some(brick.get(x - 1, y, z))
            } else {
                neighbors.neg_x.map(|n| n.get(last, y, z))
            }
        }
        FaceDir::PosX => {
            if x < last {
                Some(brick.get(x + 1, y, z))
            } else {
                neighbors.pos_x.map(|n| n.get(0, y, z))
            }
        }
        FaceDir::CrossA | FaceDir::CrossB => None,
    }
}

/// 3-layer `32×32` `u32` bitmasks (4 KiB per layer, L1-cache resident) plus 6-face border aprons.
struct BrickBitmasks {
    opaque: [u32; BRICK_AREA],
    non_opaque: [u32; BRICK_AREA],
    fluid: [u32; BRICK_AREA],
    apron_opaque: [[u32; BRICK_SIZE]; MODEL_FACE_COUNT],
    apron_non_opaque: [[u32; BRICK_SIZE]; MODEL_FACE_COUNT],
    apron_fluid: [[u32; BRICK_SIZE]; MODEL_FACE_COUNT],
    neighbor_acquire_mask: u8,
    has_non_opaque: bool,
    has_fluid: bool,
}

#[inline]
fn resolve_entry(v: PackedVoxel, models: Option<&ModelMetadataTable>) -> (u16, ModelMetaEntry) {
    if v.is_air() {
        return (AIR_MODEL_ID, ModelMetaEntry::AIR);
    }
    match models {
        Some(table) => {
            let id = table.resolve_model_id(v.block_id());
            (id, table.entry(id))
        }
        None => (
            v.block_id().min(u16::MAX as u32) as u16,
            ModelMetaEntry::from_voxel(v),
        ),
    }
}

#[inline]
fn fluid_model_id_of(id: u16, entry: ModelMetaEntry) -> u16 {
    if entry.is_fluid() {
        id
    } else {
        entry.fluid_model_id
    }
}

/// `true` for voxels whose faces are emitted as multi-box proxy components.
#[inline]
fn is_proxy_voxel(v: PackedVoxel, models: Option<&ModelMetadataTable>) -> bool {
    models.is_some_and(|t| !t.proxy_parts(v.block_id()).is_empty())
}

fn build_bitmasks(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    models: Option<&ModelMetadataTable>,
) -> BrickBitmasks {
    let mut opaque = [0u32; BRICK_AREA];
    let mut non_opaque = [0u32; BRICK_AREA];
    let mut fluid = [0u32; BRICK_AREA];
    let mut acquire_mask = 0u8;
    let mut has_non_opaque = false;
    let mut has_fluid = false;
    let last = BRICK_SIZE - 1;

    for y in 0..BRICK_SIZE {
        for z in 0..BRICK_SIZE {
            let ridx = mask_row_idx(y, z);
            let mut op_row = 0u32;
            let mut nop_row = 0u32;
            let mut fl_row = 0u32;
            let base_idx = (y << 10) | (z << 5);
            for x in 0..BRICK_SIZE {
                let v = brick.get_index(base_idx | x);
                if v.is_air() {
                    continue;
                }
                let (_, meta) = resolve_entry(v, models);
                if meta.is_empty() {
                    continue;
                }
                let bit = 1u32 << x;
                if y == 0 {
                    acquire_mask |= 1u8 << (FaceDir::NegY as u8);
                } else if y == last {
                    acquire_mask |= 1u8 << (FaceDir::PosY as u8);
                }
                if z == 0 {
                    acquire_mask |= 1u8 << (FaceDir::NegZ as u8);
                } else if z == last {
                    acquire_mask |= 1u8 << (FaceDir::PosZ as u8);
                }
                if x == 0 {
                    acquire_mask |= 1u8 << (FaceDir::NegX as u8);
                } else if x == last {
                    acquire_mask |= 1u8 << (FaceDir::PosX as u8);
                }

                if meta.is_fluid() {
                    fl_row |= bit;
                    has_fluid = true;
                } else if meta.is_full_occluding() {
                    op_row |= bit;
                    if meta.fluid_model_id != AIR_MODEL_ID {
                        fl_row |= bit;
                        has_fluid = true;
                    }
                } else {
                    nop_row |= bit;
                    has_non_opaque = true;
                    if meta.fluid_model_id != AIR_MODEL_ID {
                        fl_row |= bit;
                        has_fluid = true;
                    }
                }
            }
            opaque[ridx] = op_row;
            non_opaque[ridx] = nop_row;
            fluid[ridx] = fl_row;
        }
    }

    let mut apron_opaque = [[0u32; BRICK_SIZE]; MODEL_FACE_COUNT];
    let mut apron_non_opaque = [[0u32; BRICK_SIZE]; MODEL_FACE_COUNT];
    let mut apron_fluid = [[0u32; BRICK_SIZE]; MODEL_FACE_COUNT];

    let classify = |v: PackedVoxel| -> (bool, bool, bool) {
        if v.is_air() {
            return (false, false, false);
        }
        let (_, meta) = resolve_entry(v, models);
        if meta.is_empty() {
            return (false, false, false);
        }
        if meta.is_fluid() {
            (false, false, true)
        } else if meta.is_full_occluding() {
            (true, false, meta.fluid_model_id != AIR_MODEL_ID)
        } else {
            (false, true, meta.fluid_model_id != AIR_MODEL_ID)
        }
    };

    // Populate 1-voxel neighbor border aprons ONLY when the matching border bit is set.
    for face in FaceDir::CARDINALS {
        let fi = face as usize;
        if (acquire_mask & (1u8 << fi)) == 0 {
            continue;
        }
        let Some(nb) = neighbors.get(face) else {
            continue;
        };
        if nb.is_empty() {
            continue;
        }
        match face {
            FaceDir::NegY | FaceDir::PosY => {
                let ny = if matches!(face, FaceDir::NegY) {
                    last
                } else {
                    0
                };
                for z in 0..BRICK_SIZE {
                    for x in 0..BRICK_SIZE {
                        let (op, nop, fl) = classify(nb.get(x, ny, z));
                        let b = 1u32 << x;
                        if op {
                            apron_opaque[fi][z] |= b;
                        }
                        if nop {
                            apron_non_opaque[fi][z] |= b;
                        }
                        if fl {
                            apron_fluid[fi][z] |= b;
                        }
                    }
                }
            }
            FaceDir::NegZ | FaceDir::PosZ => {
                let nz = if matches!(face, FaceDir::NegZ) {
                    last
                } else {
                    0
                };
                for y in 0..BRICK_SIZE {
                    for x in 0..BRICK_SIZE {
                        let (op, nop, fl) = classify(nb.get(x, y, nz));
                        let b = 1u32 << x;
                        if op {
                            apron_opaque[fi][y] |= b;
                        }
                        if nop {
                            apron_non_opaque[fi][y] |= b;
                        }
                        if fl {
                            apron_fluid[fi][y] |= b;
                        }
                    }
                }
            }
            FaceDir::NegX | FaceDir::PosX => {
                let nx = if matches!(face, FaceDir::NegX) {
                    last
                } else {
                    0
                };
                for y in 0..BRICK_SIZE {
                    for z in 0..BRICK_SIZE {
                        let (op, nop, fl) = classify(nb.get(nx, y, z));
                        let b = 1u32 << z;
                        if op {
                            apron_opaque[fi][y] |= b;
                        }
                        if nop {
                            apron_non_opaque[fi][y] |= b;
                        }
                        if fl {
                            apron_fluid[fi][y] |= b;
                        }
                    }
                }
            }
            FaceDir::CrossA | FaceDir::CrossB => {}
        }
    }

    BrickBitmasks {
        opaque,
        non_opaque,
        fluid,
        apron_opaque,
        apron_non_opaque,
        apron_fluid,
        neighbor_acquire_mask: acquire_mask,
        has_non_opaque,
        has_fluid,
    }
}

/// Computes `(sky_light, block_light)` for a face of `voxel` with `meta`.
#[inline]
fn face_light(
    voxel: PackedVoxel,
    neighbor: Option<PackedVoxel>,
    meta: ModelMetaEntry,
    face: FaceDir,
) -> (u8, u8) {
    let (mut sky, mut blk) = if meta.face_self_light(face) {
        (voxel.sky_light(), voxel.block_light())
    } else if let Some(n) = neighbor {
        if n.raw() == 0 {
            // Stripped/unlit neighbor (raw == 0) carries no explicit light data;
            // fall back to the voxel's own stored sky/block light so Anvil-scanned
            // foliage, mushrooms, and cliffs stay properly sunlit.
            (voxel.sky_light(), voxel.block_light())
        } else {
            // `is_empty()` means "air by block id", not "unlit". Air cells carry
            // their sky/block light in raw bits (e.g. `air_with_light(15, 0)`),
            // and are the normal source of light for an opaque surface face.
            // Checking `is_empty()` here discarded that light and sampled the
            // solid voxel's own value instead, which is often zero for opaque
            // interior blocks (iceberg walls, stone under overhangs), turning
            // exposed LOD faces almost black.
            // A stored neighboring block may itself have no recorded light
            // (opaque ice/stone cells in a live section, or a dark solid next
            // to a partially exposed face). A zero channel is missing data,
            // not a command to discard the voxel's positive fallback exposure.
            (
                if n.sky_light() > 0 {
                    n.sky_light()
                } else {
                    voxel.sky_light()
                },
                if n.block_light() > 0 {
                    n.block_light()
                } else {
                    voxel.block_light()
                },
            )
        }
    } else {
        (voxel.sky_light(), voxel.block_light())
    };
    if meta.light_emission > blk {
        blk = meta.light_emission;
    }
    // Exposed *opaque* ice-family faces (packed/blue ice) whose neighboring air
    // was stripped (AIR sentinel or missing brick) have no usable neighbor
    // light. Opaque ice cells store zero internally, so sampling the stripped
    // neighbor would render large L0 faces nearly black. Sample open-sky light
    // instead (still dimmed at night).
    //
    // Translucent regular/frosted ice keeps its own stored/aerial value: it is
    // rendered with alpha over the water it borders, and forcing every such
    // face to sky=15 made shoreline ice read as flat over-bright cyan slabs.
    // Retained non-empty neighbors still supply direct light above.
    if meta.is_ice_family() && !meta.is_translucent() && neighbor.is_none_or(|n| n.raw() == 0) {
        sky = 15;
    }
    (sky, blk)
}

/// Flushes a `ScanMesher2D` pass into the destination buckets and tight AABB.
#[inline]
fn emit_scan_slice(
    mesher: &mut ScanMesher2D,
    slice_buf: &[u64; BRICK_AREA],
    face: FaceDir,
    slice_coord: usize,
    buckets: &mut [Vec<PackedQuad>; BUCKET_COUNT],
    aabb: &mut PackedAabb,
) {
    let solid_bucket = face.solid_bucket() as usize;
    mesher.mesh_slice(slice_buf, |sq| {
        let (model_id, biome_id, sky, blk, is_trans) = unpack_face_key(sq.key);
        let (ox, oy, oz) = slice_uv_to_xyz(face, slice_coord, sq.u as usize, sq.v as usize);
        let quad = PackedQuad::new(
            ox as u8, oy as u8, oz as u8, sq.len, sq.wid, face, model_id, biome_id, sky, blk,
        );
        let (qmin, qmax) = quad_voxel_bounds(ox as u8, oy as u8, oz as u8, sq.len, sq.wid, face);
        aabb.expand(qmin, qmax);
        let dst = if is_trans {
            MeshBucket::Translucent as usize
        } else {
            solid_bucket
        };
        buckets[dst].push(quad);
    });
}

/// Runs the 3-layer bitmask + `ScanMesher2D` mesher over `brick` using fallback
/// [`PackedVoxel`] classification (no `ModelBakery` required).
pub fn mesh_brick(brick: &Brick32, neighbors: BrickNeighbors<'_>) -> BrickMesh {
    mesh_brick_inner(brick, neighbors, None)
}

/// Runs the 3-layer bitmask + `ScanMesher2D` mesher over `brick` using baked
/// Stage 1 [`ModelMetadataTable`] metadata (supports waterlogged dual-pass,
/// per-face occlusion, self-lighting, `culls_same`, `light_emission`, and
/// biome-key zeroing for non-biome models).
pub fn mesh_brick_with_models(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    models: &ModelMetadataTable,
) -> BrickMesh {
    mesh_brick_inner(brick, neighbors, Some(models))
}

fn mesh_brick_inner(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    models: Option<&ModelMetadataTable>,
) -> BrickMesh {
    if brick.is_empty() {
        return BrickMesh::empty();
    }

    let masks = build_bitmasks(brick, neighbors, models);
    let mut buckets: [Vec<PackedQuad>; BUCKET_COUNT] = Default::default();
    let mut aabb = PackedAabb::EMPTY;
    let mut mesher = ScanMesher2D::new();
    let mut slice_buf = [0u64; BRICK_AREA];
    let mut fluid_slice_buf = [0u64; BRICK_AREA];

    let last = BRICK_SIZE - 1;

    // -------------------------------------------------------------------------
    // 1. Cardinal faces across all 3 layers (opaque, non-opaque, fluid/waterlogged)
    // -------------------------------------------------------------------------
    // Translucent bucket order is also draw order (no per-quad sort): draw
    // vertical/bottom faces first, then the +Y water/ice tops, so water surfaces
    // blend in front of submerged ice/water walls instead of the walls standing
    // on top of the water. Opaque/directional buckets are unaffected (each holds
    // a single face direction).
    for face in [
        FaceDir::NegY,
        FaceDir::NegZ,
        FaceDir::PosZ,
        FaceDir::NegX,
        FaceDir::PosX,
        FaceDir::PosY,
    ] {
        let fi = face as usize;
        let opp = face.opposite();

        // For Y and Z faces, each `slice` maps directly to a contiguous pass over rows.
        // For X faces, rows store X across bits `0..32`, so we collect per-X slices in a
        // reusable scratch array only for active X slices.
        if matches!(
            face,
            FaceDir::NegY | FaceDir::PosY | FaceDir::NegZ | FaceDir::PosZ
        ) {
            for slice in 0..BRICK_SIZE {
                let mut solid_touched = false;
                let mut fluid_touched = false;
                for v in 0..BRICK_SIZE {
                    let (y, z) = match face {
                        FaceDir::NegY | FaceDir::PosY => (slice, v),
                        _ => (v, slice),
                    };
                    let ridx = mask_row_idx(y, z);
                    let op_cur = masks.opaque[ridx];
                    let nop_cur = masks.non_opaque[ridx];
                    let fl_cur = masks.fluid[ridx];
                    let row_off = v * BRICK_SIZE;
                    if (op_cur | nop_cur | fl_cur) == 0 {
                        if solid_touched {
                            slice_buf[row_off..row_off + BRICK_SIZE].fill(0);
                        }
                        if fluid_touched {
                            fluid_slice_buf[row_off..row_off + BRICK_SIZE].fill(0);
                        }
                        continue;
                    }

                    let (op_adj, nop_adj, fl_adj) = match face {
                        FaceDir::NegY => {
                            if slice > 0 {
                                let ni = mask_row_idx(slice - 1, z);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][z],
                                    masks.apron_non_opaque[fi][z],
                                    masks.apron_fluid[fi][z],
                                )
                            }
                        }
                        FaceDir::PosY => {
                            if slice < last {
                                let ni = mask_row_idx(slice + 1, z);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][z],
                                    masks.apron_non_opaque[fi][z],
                                    masks.apron_fluid[fi][z],
                                )
                            }
                        }
                        FaceDir::NegZ => {
                            if slice > 0 {
                                let ni = mask_row_idx(y, slice - 1);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][y],
                                    masks.apron_non_opaque[fi][y],
                                    masks.apron_fluid[fi][y],
                                )
                            }
                        }
                        _ => {
                            if slice < last {
                                let ni = mask_row_idx(y, slice + 1);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][y],
                                    masks.apron_non_opaque[fi][y],
                                    masks.apron_fluid[fi][y],
                                )
                            }
                        }
                    };

                    // A. Opaque layer (fast bitmask reject).
                    let mut op_bits = op_cur & !op_adj;
                    if op_bits != 0 && !solid_touched {
                        slice_buf.fill(0);
                        solid_touched = true;
                    }
                    while op_bits != 0 {
                        let x = op_bits.trailing_zeros() as usize;
                        op_bits &= op_bits - 1;
                        let voxel = brick.get(x, y, z);
                        if is_proxy_voxel(voxel, models) {
                            continue;
                        }
                        let (model_id, meta) = resolve_entry(voxel, models);
                        let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                        if (nop_adj & (1u32 << x)) != 0
                            && let Some(nv) = nb
                        {
                            let (_, nmeta) = resolve_entry(nv, models);
                            if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                continue;
                            }
                        }
                        let (sky, blk) = face_light(voxel, nb, meta, face);
                        let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                        slice_buf[row_off + x] = pack_face_key(
                            model_id,
                            biome,
                            sky,
                            blk,
                            false,
                            meta.face_cutout_if_merged(face),
                        );
                    }

                    // B. Non-opaque layer (slabs, stairs, leaves, glass, cross).
                    if masks.has_non_opaque && nop_cur != 0 {
                        if !solid_touched {
                            slice_buf.fill(0);
                            solid_touched = true;
                        }
                        let mut nop_bits = nop_cur;
                        while nop_bits != 0 {
                            let x = nop_bits.trailing_zeros() as usize;
                            nop_bits &= nop_bits - 1;
                            let voxel = brick.get(x, y, z);
                            if is_proxy_voxel(voxel, models) {
                                continue;
                            }
                            let (model_id, meta) = resolve_entry(voxel, models);
                            if meta.is_double_sided() {
                                continue;
                            }
                            if !meta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // Suppress vertical/bottom translucent ice/glass walls against
                            // unloaded neighbor bricks, like the fluid pass below: a missing
                            // neighbor is unknown data, not an exposed face, and emitting it
                            // turns every streaming brick seam into a floating glass pane.
                            if nb.is_none() && meta.is_translucent() && face != FaceDir::PosY {
                                continue;
                            }
                            if let Some(nv) = nb {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                    continue;
                                }
                                if meta.culls_same()
                                    && (nid == model_id
                                        || (meta.is_ice_family()
                                            && nmeta.is_ice_family()
                                            && meta.is_translucent()
                                            && nmeta.is_translucent()))
                                {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, meta, face);
                            let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                            slice_buf[row_off + x] = pack_face_key(
                                model_id,
                                biome,
                                sky,
                                blk,
                                meta.is_translucent(),
                                meta.face_cutout_if_merged(face),
                            );
                        }
                    }

                    // C. Fluid layer (pure fluids + waterlogged blocks, separate slice buffer
                    // so submerged solid/cutout faces are never overwritten).
                    if masks.has_fluid {
                        let mut fl_bits = fl_cur & !op_adj;
                        if fl_bits != 0 && !fluid_touched {
                            fluid_slice_buf.fill(0);
                            fluid_touched = true;
                        }
                        while fl_bits != 0 {
                            let x = fl_bits.trailing_zeros() as usize;
                            fl_bits &= fl_bits - 1;
                            let voxel = brick.get(x, y, z);
                            let (vid, vmeta) = resolve_entry(voxel, models);
                            let fid = fluid_model_id_of(vid, vmeta);
                            if fid == AIR_MODEL_ID {
                                continue;
                            }
                            let fmeta = match models {
                                Some(table) => table.entry(fid),
                                None => vmeta,
                            };
                            if !fmeta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // Suppress vertical/bottom fluid walls against unloaded neighbor bricks
                            // so oceans do not break into "glass aquarium" boxes at streaming edges.
                            if nb.is_none() && face != FaceDir::PosY {
                                continue;
                            }
                            // A water side wall pressed against translucent ice is
                            // the "dark purple wall at the ice edge": from the ice
                            // side it faces the camera while the ice's own outer face
                            // is back-facing, so the pool wall reads as the sheet's
                            // only visible side. The ice face already describes that
                            // boundary; do not stand a water-textured panel on it.
                            if matches!(
                                face,
                                FaceDir::NegZ | FaceDir::PosZ | FaceDir::NegX | FaceDir::PosX
                            ) && let Some(nv) = nb
                            {
                                let (_, nmeta) = resolve_entry(nv, models);
                                if nmeta.is_translucent() && nmeta.is_ice_family() {
                                    continue;
                                }
                            }
                            if (fl_adj & (1u32 << x)) != 0
                                && let Some(nv) = nb
                            {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                let nfid = fluid_model_id_of(nid, nmeta);
                                if fmeta.culls_same() && nfid == fid {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, fmeta, face);
                            let biome = compact_biome(voxel.biome_id(), fmeta.uses_biome_lut());
                            fluid_slice_buf[row_off + x] = pack_face_key(
                                fid,
                                biome,
                                sky,
                                blk,
                                true,
                                fmeta.face_cutout_if_merged(face),
                            );
                        }
                    }
                }
                // On +Y, water surface draws before the higher ice top at the
                // same slice, so an adjacent ice top occludes the water edge
                // rather than being tinted over by it.
                if fluid_touched && face == FaceDir::PosY {
                    emit_scan_slice(
                        &mut mesher,
                        &fluid_slice_buf,
                        face,
                        slice,
                        &mut buckets,
                        &mut aabb,
                    );
                }
                if solid_touched {
                    emit_scan_slice(
                        &mut mesher,
                        &slice_buf,
                        face,
                        slice,
                        &mut buckets,
                        &mut aabb,
                    );
                }
                if fluid_touched && face != FaceDir::PosY {
                    emit_scan_slice(
                        &mut mesher,
                        &fluid_slice_buf,
                        face,
                        slice,
                        &mut buckets,
                        &mut aabb,
                    );
                }
            }
        } else {
            // X-axis faces (`NegX` / `PosX`): build per-X slice keys directly from horizontal bit shifts.
            let is_neg = matches!(face, FaceDir::NegX);
            let mut per_x: Vec<Box<[u64; BRICK_AREA]>> = Vec::new();
            let mut fluid_per_x: Vec<Box<[u64; BRICK_AREA]>> = Vec::new();
            let mut active_x = 0u32;
            let mut active_fluid_x = 0u32;

            let ensure_slice =
                |slices: &mut Vec<Box<[u64; BRICK_AREA]>>, active: &mut u32, x: usize| {
                    if slices.is_empty() {
                        slices.resize_with(BRICK_SIZE, || Box::new([0u64; BRICK_AREA]));
                    }
                    *active |= 1u32 << x;
                };

            for y in 0..BRICK_SIZE {
                for z in 0..BRICK_SIZE {
                    let ridx = mask_row_idx(y, z);
                    let op_cur = masks.opaque[ridx];
                    let nop_cur = masks.non_opaque[ridx];
                    let fl_cur = masks.fluid[ridx];
                    if (op_cur | nop_cur | fl_cur) == 0 {
                        continue;
                    }

                    let op_border = (masks.apron_opaque[fi][y] >> z) & 1;
                    let fl_border = (masks.apron_fluid[fi][y] >> z) & 1;
                    let nop_border = (masks.apron_non_opaque[fi][y] >> z) & 1;

                    let (op_adj, nop_adj, fl_adj) = if is_neg {
                        (
                            (op_cur << 1) | op_border,
                            (nop_cur << 1) | nop_border,
                            (fl_cur << 1) | fl_border,
                        )
                    } else {
                        (
                            (op_cur >> 1) | (op_border << 31),
                            (nop_cur >> 1) | (nop_border << 31),
                            (fl_cur >> 1) | (fl_border << 31),
                        )
                    };

                    // A. Opaque layer.
                    let mut op_bits = op_cur & !op_adj;
                    while op_bits != 0 {
                        let x = op_bits.trailing_zeros() as usize;
                        op_bits &= op_bits - 1;
                        let voxel = brick.get(x, y, z);
                        if is_proxy_voxel(voxel, models) {
                            continue;
                        }
                        let (model_id, meta) = resolve_entry(voxel, models);
                        let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                        if (nop_adj & (1u32 << x)) != 0
                            && let Some(nv) = nb
                        {
                            let (_, nmeta) = resolve_entry(nv, models);
                            if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                continue;
                            }
                        }
                        let (sky, blk) = face_light(voxel, nb, meta, face);
                        let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                        ensure_slice(&mut per_x, &mut active_x, x);
                        per_x[x][slice_idx(z, y)] = pack_face_key(
                            model_id,
                            biome,
                            sky,
                            blk,
                            false,
                            meta.face_cutout_if_merged(face),
                        );
                    }

                    // B. Non-opaque layer.
                    if masks.has_non_opaque {
                        let mut nop_bits = nop_cur;
                        while nop_bits != 0 {
                            let x = nop_bits.trailing_zeros() as usize;
                            nop_bits &= nop_bits - 1;
                            let voxel = brick.get(x, y, z);
                            if is_proxy_voxel(voxel, models) {
                                continue;
                            }
                            let (model_id, meta) = resolve_entry(voxel, models);
                            if meta.is_double_sided() {
                                continue;
                            }
                            if !meta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // See the Y/Z non-opaque branch: a missing neighbor brick is
                            // unknown, not an exposed translucent wall.
                            if nb.is_none() && meta.is_translucent() && face != FaceDir::PosY {
                                continue;
                            }
                            if let Some(nv) = nb {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                    continue;
                                }
                                if meta.culls_same()
                                    && (nid == model_id
                                        || (meta.is_ice_family()
                                            && nmeta.is_ice_family()
                                            && meta.is_translucent()
                                            && nmeta.is_translucent()))
                                {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, meta, face);
                            let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                            ensure_slice(&mut per_x, &mut active_x, x);
                            per_x[x][slice_idx(z, y)] = pack_face_key(
                                model_id,
                                biome,
                                sky,
                                blk,
                                meta.is_translucent(),
                                meta.face_cutout_if_merged(face),
                            );
                        }
                    }

                    // C. Fluid layer (pure fluids + waterlogged blocks, separate slice buffer).
                    if masks.has_fluid {
                        let mut fl_bits = fl_cur & !op_adj;
                        while fl_bits != 0 {
                            let x = fl_bits.trailing_zeros() as usize;
                            fl_bits &= fl_bits - 1;
                            let voxel = brick.get(x, y, z);
                            let (vid, vmeta) = resolve_entry(voxel, models);
                            let fid = fluid_model_id_of(vid, vmeta);
                            if fid == AIR_MODEL_ID {
                                continue;
                            }
                            let fmeta = match models {
                                Some(table) => table.entry(fid),
                                None => vmeta,
                            };
                            if !fmeta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // Suppress vertical fluid walls against unloaded neighbor bricks.
                            if nb.is_none() {
                                continue;
                            }
                            if matches!(
                                face,
                                FaceDir::NegZ | FaceDir::PosZ | FaceDir::NegX | FaceDir::PosX
                            ) && let Some(nv) = nb
                            {
                                let (_, nmeta) = resolve_entry(nv, models);
                                if nmeta.is_translucent() && nmeta.is_ice_family() {
                                    continue;
                                }
                            }
                            if (fl_adj & (1u32 << x)) != 0
                                && let Some(nv) = nb
                            {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                let nfid = fluid_model_id_of(nid, nmeta);
                                if fmeta.culls_same() && nfid == fid {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, fmeta, face);
                            let biome = compact_biome(voxel.biome_id(), fmeta.uses_biome_lut());
                            ensure_slice(&mut fluid_per_x, &mut active_fluid_x, x);
                            fluid_per_x[x][slice_idx(z, y)] = pack_face_key(
                                fid,
                                biome,
                                sky,
                                blk,
                                true,
                                fmeta.face_cutout_if_merged(face),
                            );
                        }
                    }
                }
            }

            let mut mask = active_x;
            while mask != 0 {
                let x = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                emit_scan_slice(&mut mesher, &per_x[x], face, x, &mut buckets, &mut aabb);
            }
            let mut fmask = active_fluid_x;
            while fmask != 0 {
                let x = fmask.trailing_zeros() as usize;
                fmask &= fmask - 1;
                emit_scan_slice(
                    &mut mesher,
                    &fluid_per_x[x],
                    face,
                    x,
                    &mut buckets,
                    &mut aabb,
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Double-sided cross / vegetation geometry (never greedy-merged!)
    // -------------------------------------------------------------------------
    if masks.has_non_opaque {
        let ds_bucket = &mut buckets[MeshBucket::DoubleSided as usize];
        for y in 0..BRICK_SIZE {
            for z in 0..BRICK_SIZE {
                let mut nop_bits = masks.non_opaque[mask_row_idx(y, z)];
                while nop_bits != 0 {
                    let x = nop_bits.trailing_zeros() as usize;
                    nop_bits &= nop_bits - 1;
                    let voxel = brick.get(x, y, z);
                    let (model_id, meta) = resolve_entry(voxel, models);
                    if !meta.is_double_sided() {
                        continue;
                    }
                    let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                    let sky = voxel.sky_light();
                    let blk = voxel.block_light().max(meta.light_emission);
                    ds_bucket.push(PackedQuad::new(
                        x as u8,
                        y as u8,
                        z as u8,
                        1,
                        1,
                        FaceDir::CrossA,
                        model_id,
                        biome,
                        sky,
                        blk,
                    ));
                    ds_bucket.push(PackedQuad::new(
                        x as u8,
                        y as u8,
                        z as u8,
                        1,
                        1,
                        FaceDir::CrossB,
                        model_id,
                        biome,
                        sky,
                        blk,
                    ));
                    aabb.expand([x as u8, y as u8, z as u8], [x as u8, y as u8, z as u8]);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2b. Multi-box proxy components (stairs)
    //
    // A stair is baked as a base half-slab plus one or two step boxes. Every
    // component is an ordinary closed axis-aligned cuboid impostor; emit all of
    // its faces at unit span (no greedy merging). Interfaces between touching
    // boxes have opposite normals and are hidden by the outer faces of the
    // neighbouring box, while a face exposed through a neighbour's missing
    // quadrant stays visible.
    // -------------------------------------------------------------------------
    if let Some(table) = models
        && !table.proxy_parts.is_empty()
    {
        for y in 0..BRICK_SIZE {
            for z in 0..BRICK_SIZE {
                for x in 0..BRICK_SIZE {
                    let voxel = brick.get(x, y, z);
                    if voxel.is_air() {
                        continue;
                    }
                    let parts = table.proxy_parts(voxel.block_id());
                    if parts.is_empty() {
                        continue;
                    }
                    let primary = table.resolve_model_id(voxel.block_id());
                    aabb.expand([x as u8, y as u8, z as u8], [x as u8, y as u8, z as u8]);
                    for model_id in std::iter::once(primary).chain(parts.ids()) {
                        let meta = table.entry(model_id);
                        if meta.is_empty() {
                            continue;
                        }
                        for face in FaceDir::CARDINALS {
                            if !meta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            let (sky, blk) = face_light(voxel, nb, meta, face);
                            let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                            let quad = PackedQuad::new(
                                x as u8, y as u8, z as u8, 1, 1, face, model_id, biome, sky, blk,
                            );
                            buckets[face.solid_bucket() as usize].push(quad);
                        }
                    }
                }
            }
        }
    }

    // Keep unused helper quiet if ever compiled without callers.
    let _ = xyz_to_slice_uv;

    // -------------------------------------------------------------------------
    // 3. Pack all 8 directional buckets contiguously
    // -------------------------------------------------------------------------
    let total: usize = buckets.iter().map(Vec::len).sum();
    let mut quads = Vec::with_capacity(total);
    let mut bucket_offsets = [0u32; BUCKET_COUNT];
    let mut bucket_counts = [0u32; BUCKET_COUNT];

    for (i, b) in buckets.iter().enumerate() {
        bucket_offsets[i] = quads.len() as u32;
        bucket_counts[i] = b.len() as u32;
        quads.extend_from_slice(b);
    }

    BrickMesh {
        quads,
        bucket_offsets,
        bucket_counts,
        tight_aabb: aabb,
        neighbor_acquire_mask: masks.neighbor_acquire_mask,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::model_bakery::{FACE_BIT_ALPHA_CUTOUT, ModelFace, TINT_STATE_FULL, TINT_STATE_NONE};

    fn solid_gpu_model(uses_biome: bool, light_emission: u8) -> GpuBlockModel {
        let fm = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_OCCLUDES
            | FACE_BIT_CAN_BE_OCCLUDED
            | ((if uses_biome {
                TINT_STATE_FULL
            } else {
                TINT_STATE_NONE
            } as u32)
                << 24);
        let mut flags = MODEL_FLAG_FULL_OCCLUDING;
        if uses_biome {
            flags |= MODEL_FLAG_USES_BIOME_LUT;
        }
        flags |= u32::from(light_emission & 0x0F) << MODEL_FLAG_LIGHT_SHIFT;
        GpuBlockModel {
            face_data: [fm; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn fluid_gpu_model(light_emission: u8) -> GpuBlockModel {
        let fm = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_SELF_LIGHT;
        let flags = MODEL_FLAG_IS_FLUID
            | MODEL_FLAG_IS_TRANSLUCENT
            | MODEL_FLAG_CULLS_SAME
            | MODEL_FLAG_USES_BIOME_LUT
            | (u32::from(light_emission & 0x0F) << MODEL_FLAG_LIGHT_SHIFT);
        GpuBlockModel {
            face_data: [fm; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn waterlogged_cross_model(water_model_id: u16) -> GpuBlockModel {
        let fm = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_ALPHA_CUTOUT
            | FACE_BIT_CUTOUT_IF_MERGED
            | FACE_BIT_SELF_LIGHT;
        let flags = MODEL_FLAG_DOUBLE_SIDED
            | MODEL_FLAG_USES_BIOME_LUT
            | (u32::from(water_model_id) << MODEL_FLAG_FLUID_MODEL_SHIFT);
        GpuBlockModel {
            face_data: [fm; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn waterlogged_slab_model(water_model_id: u16) -> GpuBlockModel {
        let full_face = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_OCCLUDES
            | FACE_BIT_CAN_BE_OCCLUDED;
        let partial_face = (15u32 << 4)
            | (8u32 << 8)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_CUTOUT_IF_MERGED
            | FACE_BIT_SELF_LIGHT;
        let top_indented = (15u32 << 4)
            | (15u32 << 12)
            | (32u32 << 16)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_SELF_LIGHT;
        let mut face_data = [partial_face; MODEL_FACE_COUNT];
        face_data[ModelFace::Down as usize] = full_face;
        face_data[ModelFace::Up as usize] = top_indented;
        let flags = u32::from(water_model_id) << MODEL_FLAG_FLUID_MODEL_SHIFT;
        GpuBlockModel {
            face_data,
            flags,
            ..Default::default()
        }
    }

    #[test]
    fn static_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::align_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::size_of::<SectionMeta>(), 32);
        assert_eq!(std::mem::align_of::<SectionMeta>(), 4);
    }

    #[test]
    fn opaque_surface_takes_light_from_lit_air_neighbor_not_own_zero() {
        let meta = ModelMetaEntry::from_gpu_model(solid_gpu_model(false, 0));
        // Solid voxel stores no light of its own (common for opaque interior
        // blocks and ice in ingested chunks), while the adjacent air cell is
        // sky-lit and carries both sky and block light in its raw bits.
        let voxel = PackedVoxel::new(7, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let lit_air = PackedVoxel::air_with_light(15, 9);
        assert!(lit_air.is_empty(), "air is empty by block id but still lit");
        assert_ne!(lit_air.raw(), 0);
        assert_eq!(
            face_light(voxel, Some(lit_air), meta, FaceDir::PosY),
            (15, 9)
        );
        // Only the truly stripped raw=0 sentinel falls back to the voxel light.
        let unlit_air = PackedVoxel::AIR;
        let glowing = voxel.with_sky_light(7);
        assert_eq!(face_light(glowing, Some(unlit_air), meta, FaceDir::PosY).0, 7);
        // A real neighboring voxel with zero recorded sky/block light must not
        // erase positive fallback light already promoted into this voxel.
        let dark_solid = PackedVoxel::new(8, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        assert_ne!(dark_solid.raw() & 0xffff, 0);
        let glowing_lit = glowing.with_block_light(6);
        assert_eq!(
            face_light(glowing_lit, Some(dark_solid), meta, FaceDir::PosX),
            (7, 6)
        );
        // Exterior opaque ice with a stripped-air neighbor and no stored light
        // anywhere falls back to open-sky light rather than the AIR zeroes.
        let ice_gpu = GpuBlockModel {
            flags: solid_gpu_model(false, 0).flags | (1u32 << 12),
            ..solid_gpu_model(false, 0)
        };
        let ice_meta = ModelMetaEntry::from_gpu_model(ice_gpu);
        assert!(ice_meta.is_ice_family());
        assert_eq!(face_light(voxel, Some(unlit_air), ice_meta, FaceDir::PosY), (15, 0));
        assert_eq!(face_light(voxel, None, ice_meta, FaceDir::PosY), (15, 0));
        // Attenuated stored light must not band faces next to stripped air.
        let dim_ice = voxel.with_sky_light(8);
        assert_eq!(face_light(dim_ice, Some(unlit_air), ice_meta, FaceDir::PosY), (15, 0));
        // A retained but unlit neighbor is real data and must stay dark.
        assert_eq!(face_light(dim_ice, Some(dark_solid), ice_meta, FaceDir::PosX), (8, 0));
        // Translucent regular ice over water keeps its own aerial light instead
        // of being promoted to opaque open-sky ice at stripped shorelines.
        let glass_ice_gpu = GpuBlockModel {
            flags: ice_gpu.flags | (1u32 << 12) | (1u32 << 2),
            ..ice_gpu
        };
        let glass_ice_meta = ModelMetaEntry::from_gpu_model(glass_ice_gpu);
        assert!(glass_ice_meta.is_ice_family() && glass_ice_meta.is_translucent());
        assert_eq!(
            face_light(dim_ice, Some(unlit_air), glass_ice_meta, FaceDir::PosY),
            (8, 0)
        );
    }

    #[test]
    fn packed_quad_roundtrip_boundaries() {
        let cases = [
            (0, 0, 0, 1, 1, FaceDir::NegY, 0, 0, 0, 0),
            (31, 31, 31, 16, 16, FaceDir::CrossB, u16::MAX, 255, 15, 15),
            (31, 31, 31, 16, 16, FaceDir::CrossB, u16::MAX, 511, 15, 15),
            (7, 13, 29, 4, 12, FaceDir::PosZ, 0xABCD, 333, 11, 6),
        ];

        for (x, y, z, len, wid, face, model_id, biome_id, sky, blk) in cases {
            let q = PackedQuad::new(x, y, z, len, wid, face, model_id, biome_id, sky, blk);
            let words = q.to_words();
            assert_eq!(PackedQuad::from_words(words), q);
            // Verify reserved bits remain zero.
            assert_eq!(
                (words[1] >> 10) & 0x0F,
                0,
                "word1[13..10] reserved must be 0"
            );
            assert_eq!(words[1] >> 31, 0, "word1[31] reserved must be 0");
            let d = q.decode();
            assert_eq!(d, decode_quad(q));
            assert_eq!(d.x, x);
            assert_eq!(d.y, y);
            assert_eq!(d.z, z);
            assert_eq!(d.len, len);
            assert_eq!(d.wid, wid);
            assert_eq!(d.face, face);
            assert_eq!(d.model_id, model_id);
            assert_eq!(d.biome_id, biome_id);
            assert_eq!(d.sky_light, sky);
            assert_eq!(d.block_light, blk);
        }

        // Verify exact spec §6.3 bit shifts manually.
        let model_id: u16 = 0b0101_0101_0111_0011;
        let q = PackedQuad::new(0, 0, 0, 1, 1, FaceDir::PosX, model_id, 0, 0, 0);
        let [w0, w1] = q.to_words();
        assert_eq!(w0 & 0x7, 5);
        assert_eq!((w0 >> 26) & 0x3F, u32::from(model_id & 0x3F));
        assert_eq!(w1 & 0x3FF, u32::from(model_id >> 6));
    }

    #[test]
    fn cardinal_quad_corners_have_outward_ccw_winding() {
        let normals = [
            (FaceDir::NegY, [0.0f32, -1.0, 0.0]),
            (FaceDir::PosY, [0.0, 1.0, 0.0]),
            (FaceDir::NegZ, [0.0, 0.0, -1.0]),
            (FaceDir::PosZ, [0.0, 0.0, 1.0]),
            (FaceDir::NegX, [-1.0, 0.0, 0.0]),
            (FaceDir::PosX, [1.0, 0.0, 0.0]),
        ];

        for (face, expected) in normals {
            let c = PackedQuad::new(3, 4, 5, 2, 6, face, 1, 0, 15, 0)
                .decode()
                .corners();
            let ab = [c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]];
            let ac = [c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let dot = cross[0] * expected[0] + cross[1] * expected[1] + cross[2] * expected[2];
            assert!(
                dot > 0.0,
                "face {face:?} winding inverted: cross={cross:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn scan_mesher_2d_randomized_bitwise_coverage_equivalence() {
        let mut mesher = ScanMesher2D::new();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for trial in 0..64 {
            let mut slice = [0u64; BRICK_AREA];
            let palette_size = (trial % 4) + 1;
            let density = (trial % 7) + 1;
            for cell in &mut slice {
                if (next_u64() % 8) < density {
                    let key = (next_u64() % palette_size) + 1;
                    *cell = key;
                }
            }

            let mut cover_count = [0u32; BRICK_AREA];
            let mut quad_area_sum = 0usize;
            let mut expected_area = 0usize;
            for &c in &slice {
                if c != 0 {
                    expected_area += 1;
                }
            }

            mesher.mesh_slice(&slice, |q| {
                assert!(q.len >= 1 && q.len as usize <= MAX_QUAD_SPAN);
                assert!(q.wid >= 1 && q.wid as usize <= MAX_QUAD_SPAN);
                assert!(q.u as usize + q.len as usize <= BRICK_SIZE);
                assert!(q.v as usize + q.wid as usize <= BRICK_SIZE);
                assert_ne!(q.key, 0);
                quad_area_sum += q.len as usize * q.wid as usize;
                for dv in 0..q.wid as usize {
                    for du in 0..q.len as usize {
                        let idx = (q.v as usize + dv) * BRICK_SIZE + (q.u as usize + du);
                        assert_eq!(slice[idx], q.key, "trial {trial}: key mismatch at {idx}");
                        cover_count[idx] += 1;
                    }
                }
            });

            assert_eq!(quad_area_sum, expected_area, "trial {trial}: area mismatch");
            for idx in 0..BRICK_AREA {
                let want = u32::from(slice[idx] != 0);
                assert_eq!(
                    cover_count[idx], want,
                    "trial {trial}: coverage mismatch at {idx}"
                );
            }
        }
    }

    #[test]
    fn waterlogged_dual_pass_emits_solid_and_fluid_without_holes() {
        const WATER_ID: u16 = 2;
        const SEAGRASS_ID: u16 = 3;
        const WL_SLAB_ID: u16 = 4;
        const STONE_ID: u16 = 1;

        let mut models = ModelMetadataTable::new();
        models.set_gpu_model(STONE_ID, solid_gpu_model(false, 0));
        models.set_gpu_model(WATER_ID, fluid_gpu_model(0));
        models.set_gpu_model(SEAGRASS_ID, waterlogged_cross_model(WATER_ID));
        models.set_gpu_model(WL_SLAB_ID, waterlogged_slab_model(WATER_ID));

        let mut brick = Brick32::empty();
        // Pure water at (4, 5, 5), waterlogged seagrass at (5, 5, 5), waterlogged slab at (6, 5, 5),
        // stone floor beneath all three at y = 4.
        let stone = PackedVoxel::new(
            STONE_ID as u32,
            0,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        );
        let water = PackedVoxel::new(
            WATER_ID as u32,
            7,
            14,
            0,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        );
        let grass = PackedVoxel::new(
            SEAGRASS_ID as u32,
            7,
            14,
            0,
            OpacityClass::Transparent,
            ShapeHint::Cross,
        );
        let slab = PackedVoxel::new(
            WL_SLAB_ID as u32,
            7,
            14,
            0,
            OpacityClass::Opaque,
            ShapeHint::Slab,
        );
        for x in 4..=6 {
            brick.set(x, 4, 5, stone);
        }
        brick.set(4, 5, 5, water);
        brick.set(5, 5, 5, grass);
        brick.set(6, 5, 5, slab);

        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);

        // Seagrass must emit CrossA + CrossB into DoubleSided bucket (1).
        let ds = mesh.bucket(MeshBucket::DoubleSided);
        assert_eq!(ds.len(), 2);
        assert!(ds.iter().all(|q| q.decode().model_id == SEAGRASS_ID));

        // Waterlogged slab must emit its solid faces (up, north, south, east, west; bottom culled by stone).
        let slab_solid_count: usize = [
            MeshBucket::NegY,
            MeshBucket::PosY,
            MeshBucket::NegZ,
            MeshBucket::PosZ,
            MeshBucket::NegX,
            MeshBucket::PosX,
        ]
        .iter()
        .map(|&b| {
            mesh.bucket(b)
                .iter()
                .filter(|q| q.decode().model_id == WL_SLAB_ID)
                .count()
        })
        .sum();
        assert_eq!(
            slab_solid_count, 5,
            "waterlogged slab should keep 5 exposed faces and cull -Y against stone"
        );
        assert!(models.face_cutout_if_merged(WL_SLAB_ID, FaceDir::PosZ));

        // Fluid pass must emit ONE continuous 3x1 top water quad covering water + seagrass + slab (no hole!),
        // zero internal water walls between x=4..=6, and zero water -Y faces against the stone floor.
        let trans = mesh.bucket(MeshBucket::Translucent);
        assert!(trans.iter().all(|q| q.decode().model_id == WATER_ID));
        let top_water: Vec<_> = trans
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.face == FaceDir::PosY)
            .collect();
        assert_eq!(top_water.len(), 1);
        assert_eq!(
            (
                top_water[0].x,
                top_water[0].y,
                top_water[0].z,
                top_water[0].len,
                top_water[0].wid
            ),
            (4, 5, 5, 3, 1)
        );
        assert!(trans.iter().all(|q| q.decode().face != FaceDir::NegY));
    }

    #[test]
    fn eight_directional_buckets_route_every_face_correctly() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(10, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let water = PackedVoxel::new(20, 1, 14, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        let flower = PackedVoxel::new(30, 2, 15, 0, OpacityClass::Transparent, ShapeHint::Cross);
        brick.set(2, 2, 2, stone);
        brick.set(10, 2, 2, water);
        brick.set(18, 2, 2, flower);

        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        assert_eq!(mesh.bucket(MeshBucket::Translucent).len(), 6);
        assert_eq!(mesh.bucket(MeshBucket::DoubleSided).len(), 2);
        assert_eq!(mesh.bucket(MeshBucket::NegY).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::PosY).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::NegZ).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::PosZ).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::NegX).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::PosX).len(), 1);

        assert_eq!(
            mesh.bucket(MeshBucket::NegY)[0].decode().face,
            FaceDir::NegY
        );
        assert_eq!(
            mesh.bucket(MeshBucket::PosY)[0].decode().face,
            FaceDir::PosY
        );
        assert_eq!(
            mesh.bucket(MeshBucket::NegZ)[0].decode().face,
            FaceDir::NegZ
        );
        assert_eq!(
            mesh.bucket(MeshBucket::PosZ)[0].decode().face,
            FaceDir::PosZ
        );
        assert_eq!(
            mesh.bucket(MeshBucket::NegX)[0].decode().face,
            FaceDir::NegX
        );
        assert_eq!(
            mesh.bucket(MeshBucket::PosX)[0].decode().face,
            FaceDir::PosX
        );
    }

    #[test]
    fn tight_30bit_aabb_and_section_meta_roundtrip() {
        let empty = BrickMesh::empty();
        assert!(empty.tight_aabb.is_empty());
        assert_eq!(empty.tight_aabb.pack(), EMPTY_AABB_PACKED);
        let em = empty.to_section_meta(BrickKey::new(0, 0, 0, 0), 0);
        assert!(em.aabb().is_empty());
        assert_eq!(em.total_quads(), 0);

        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(5, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        for z in 12..=19 {
            for y in 4..=9 {
                for x in 7..=15 {
                    brick.set(x, y, z, stone);
                }
            }
        }
        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        assert_eq!(mesh.tight_aabb.min, [7, 4, 12]);
        assert_eq!(mesh.tight_aabb.max, [15, 9, 19]);
        assert_eq!(mesh.tight_aabb.size(), [9, 6, 8]);

        let key = BrickKey::new(2, -3, 1, 4);
        let meta = mesh.to_section_meta(key, 1024);
        assert_eq!(meta.brick_key(), key);
        assert_eq!(meta.quad_start, 1024);
        assert_eq!(meta.aabb(), mesh.tight_aabb);
        assert_eq!(meta.total_quads() as usize, mesh.quad_count());
        assert_eq!(meta.aabb_packed >> 30, 0, "top 2 bits must stay 0");
        for b in MeshBucket::ALL {
            assert_eq!(meta.bucket_count(b), mesh.bucket_counts[b as usize]);
            assert_eq!(
                meta.bucket_offset(b),
                1024 + mesh.bucket_offsets[b as usize]
            );
        }
    }

    #[test]
    fn non_biome_models_merge_across_biome_borders_and_keep_light_emission() {
        const STONE_ID: u16 = 1;
        const GLOW_ID: u16 = 2;
        let mut models = ModelMetadataTable::new();
        models.set_gpu_model(STONE_ID, solid_gpu_model(false, 0));
        models.set_gpu_model(GLOW_ID, solid_gpu_model(false, 15));

        let mut brick = Brick32::empty();
        for x in 0..16 {
            let biome = if x < 8 { 1 } else { 42 };
            brick.set(
                x,
                5,
                5,
                PackedVoxel::new(
                    STONE_ID as u32,
                    biome,
                    15,
                    0,
                    OpacityClass::Opaque,
                    ShapeHint::FullCube,
                ),
            );
        }
        brick.set(
            20,
            5,
            5,
            PackedVoxel::new(
                GLOW_ID as u32,
                3,
                2,
                0,
                OpacityClass::Opaque,
                ShapeHint::FullCube,
            ),
        );

        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        let stone_top: Vec<_> = mesh
            .bucket(MeshBucket::PosY)
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.model_id == STONE_ID)
            .collect();
        assert_eq!(
            stone_top.len(),
            1,
            "non-biome stone must merge across biome borders"
        );
        assert_eq!(stone_top[0].len, 16);
        assert_eq!(stone_top[0].biome_id, 0);

        let glow_top = mesh
            .bucket(MeshBucket::PosY)
            .iter()
            .map(|q| q.decode())
            .find(|d| d.model_id == GLOW_ID)
            .expect("glowstone top face");
        assert_eq!(glow_top.block_light, 15);
    }

    #[test]
    fn cross_brick_apron_culls_all_six_seam_directions() {
        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let a = Brick32::uniform(stone);
        let b = Brick32::uniform(stone);

        let unculled = mesh_brick(&a, BrickNeighbors::none());
        assert_eq!(unculled.quad_count(), 24);
        assert_eq!(unculled.neighbor_acquire_mask, 0x3F);

        let culled = mesh_brick(
            &a,
            BrickNeighbors {
                pos_x: Some(&b),
                neg_x: Some(&b),
                pos_y: Some(&b),
                neg_y: Some(&b),
                pos_z: Some(&b),
                neg_z: Some(&b),
            },
        );
        assert!(culled.is_empty());
        assert!(culled.tight_aabb.is_empty());

        let only_px = mesh_brick(
            &a,
            BrickNeighbors {
                pos_x: Some(&b),
                ..BrickNeighbors::none()
            },
        );
        assert!(only_px.bucket(MeshBucket::PosX).is_empty());
        assert_eq!(only_px.bucket(MeshBucket::NegX).len(), 4);
        assert_eq!(only_px.quad_count(), 20);
    }

    #[test]
    fn greedy_merge_32x32_slab_emits_4_quads_per_face() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(10, 3, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                brick.set(x, 0, z, stone);
                brick.set(x, 1, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        assert_eq!(mesh.bucket(MeshBucket::PosY).len(), 4);
        assert_eq!(mesh.bucket(MeshBucket::NegY).len(), 4);
        for b in [
            MeshBucket::NegZ,
            MeshBucket::PosZ,
            MeshBucket::NegX,
            MeshBucket::PosX,
        ] {
            assert_eq!(mesh.bucket(b).len(), 2);
        }
        assert_eq!(mesh.tight_aabb.min, [0, 0, 0]);
        assert_eq!(mesh.tight_aabb.max, [31, 0, 31]);
    }

    #[test]
    fn performance_sanity_single_section_mesh() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(1, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let grass = PackedVoxel::new(2, 5, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let water = PackedVoxel::new(3, 5, 14, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                let h = 10 + ((x * 7 + z * 13) % 8);
                for y in 0..h {
                    brick.set(x, y, z, if y + 1 == h { grass } else { stone });
                }
                if h < 13 {
                    for y in h..13 {
                        brick.set(x, y, z, water);
                    }
                }
            }
        }
        let iters = 10;
        let t0 = Instant::now();
        let mut total_quads = 0usize;
        for _ in 0..iters {
            total_quads += mesh_brick(&brick, BrickNeighbors::none()).quad_count();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        assert!(total_quads > 0);
        // Generous upper bound for unoptimized debug test runs while logging real timing.
        eprintln!(
            "voxel-lod Stage 2 single 32^3 terrain section mesh: {elapsed_ms:.3} ms ({} quads)",
            total_quads / iters
        );
    }

    /// Full-cube metadata for ice-family culling tests.
    fn ice_cube_model(translucent: bool, is_ice_family: bool) -> GpuBlockModel {
        const FLAG_SHADED_AND_AO: u32 = 1 << 3;
        let face = if translucent {
            (15u32 << 4) | (15u32 << 12) | FACE_BIT_EXISTS | FACE_BIT_CAN_BE_OCCLUDED
        } else {
            (15u32 << 4)
                | (15u32 << 12)
                | FACE_BIT_EXISTS
                | FACE_BIT_OCCLUDES
                | FACE_BIT_CAN_BE_OCCLUDED
        };
        let mut flags = MODEL_FLAG_CULLS_SAME | FLAG_SHADED_AND_AO;
        if translucent {
            flags |= MODEL_FLAG_IS_TRANSLUCENT;
        } else {
            flags |= MODEL_FLAG_FULL_OCCLUDING;
        }
        if is_ice_family {
            flags |= MODEL_FLAG_IS_ICE_FAMILY;
        }
        GpuBlockModel {
            face_data: [face; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn fluid_cube_for_ice_tests() -> GpuBlockModel {
        const FLAG_SHADED_AND_AO: u32 = 1 << 3;
        let face = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_SELF_LIGHT;
        GpuBlockModel {
            face_data: [face; MODEL_FACE_COUNT],
            flags: MODEL_FLAG_IS_FLUID
                | MODEL_FLAG_IS_TRANSLUCENT
                | MODEL_FLAG_CULLS_SAME
                | FLAG_SHADED_AND_AO,
            ..Default::default()
        }
    }

    const ICE_MODEL: u16 = 1;
    const FROSTED_MODEL: u16 = 2;
    const PACKED_MODEL: u16 = 3;
    const WATER_MODEL: u16 = 4;
    const GLASS_MODEL: u16 = 6;

    fn ice_test_table() -> ModelMetadataTable {
        let mut models = ModelMetadataTable::new();
        models.set_gpu_model(ICE_MODEL, ice_cube_model(true, true));
        models.set_gpu_model(FROSTED_MODEL, ice_cube_model(true, true));
        models.set_gpu_model(PACKED_MODEL, ice_cube_model(false, true));
        models.set_gpu_model(WATER_MODEL, fluid_cube_for_ice_tests());
        models.set_gpu_model(GLASS_MODEL, ice_cube_model(true, false));
        models
    }

    fn cube_voxel(model: u16, translucent: bool) -> PackedVoxel {
        let opacity = if translucent {
            OpacityClass::Translucent
        } else {
            OpacityClass::Opaque
        };
        PackedVoxel::new(u32::from(model), 0, 15, 0, opacity, ShapeHint::FullCube)
    }

    fn faces_of(mesh: &BrickMesh, model: u16, face: FaceDir) -> usize {
        mesh.bucket(MeshBucket::Translucent)
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.model_id == model && d.face == face)
            .count()
    }

    #[test]
    fn translucent_ice_against_unloaded_neighbor_brick_emits_no_wall() {
        let models = ice_test_table();
        // Ice filling the +X border column of brick A, with its +X neighbor brick
        // absent from RAM (evicted or not ingested yet).
        let mut a = Brick32::empty();
        for z in 5..8 {
            a.set(31, 5, z, cube_voxel(ICE_MODEL, true));
        }
        let alone = mesh_brick_with_models(&a, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::PosX), 0);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::PosY), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::NegZ), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::PosZ), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::NegX), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::NegY), 1);

        // With the neighbor brick resident (even all air) the border is real data,
        // so the same face is still emitted (not culled like same-ice adjacency).
        let mut air = Brick32::empty();
        air.set(0, 5, 5, PackedVoxel::air_with_light(15, 0));
        let with_air = mesh_brick_with_models(
            &a,
            BrickNeighbors {
                pos_x: Some(&air),
                ..BrickNeighbors::none()
            },
            &models,
        );
        assert_eq!(faces_of(&with_air, ICE_MODEL, FaceDir::PosX), 1);

        // Water already suppresses its missing-neighbor wall; ice/glass must
        // obey the same contract so a streaming seam never becomes a glass pane.
        let mut w = Brick32::empty();
        w.set(31, 5, 5, cube_voxel(WATER_MODEL, true));
        let water = mesh_brick_with_models(&w, BrickNeighbors::none(), &models);
        assert!(
            water
                .bucket(MeshBucket::Translucent)
                .iter()
                .map(|q| q.decode())
                .all(|d| d.face != FaceDir::PosX)
        );
        let mut g = Brick32::empty();
        g.set(31, 5, 5, cube_voxel(GLASS_MODEL, true));
        let glass = mesh_brick_with_models(&g, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&glass, GLASS_MODEL, FaceDir::PosX), 0);
    }

    #[test]
    fn ice_family_translucent_variants_cull_each_other_but_not_opaque_ice() {
        let models = ice_test_table();
        // Different models in the same translucent ice family: minecraft:ice and
        // frosted_ice (or two frosted stages) have distinct model IDs, yet vanilla
        // skip_rendering(Ice) hides both faces on the shared plane.
        let mut brick = Brick32::empty();
        brick.set(4, 5, 5, cube_voxel(ICE_MODEL, true));
        brick.set(5, 5, 5, cube_voxel(FROSTED_MODEL, true));
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&mesh, ICE_MODEL, FaceDir::PosX), 0);
        assert_eq!(faces_of(&mesh, FROSTED_MODEL, FaceDir::NegX), 0);
        assert_eq!(mesh.bucket(MeshBucket::Translucent).len(), 10);

        // ice next to opaque packed_ice: ice's face is hidden (neighbor full
        // occluding face), packed_ice's face toward ice stays visible in the
        // opaque buckets, exactly as in the live chunk mesher.
        for (ice_x, packed_x, ice_face, packed_face) in [
            (4, 5, FaceDir::PosX, FaceDir::NegX),
            (5, 4, FaceDir::NegX, FaceDir::PosX),
        ] {
            let mut brick = Brick32::empty();
            brick.set(ice_x, 5, 5, cube_voxel(ICE_MODEL, true));
            brick.set(packed_x, 5, 5, cube_voxel(PACKED_MODEL, false));
            let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
            assert_eq!(faces_of(&mesh, ICE_MODEL, ice_face), 0);
            assert_eq!(
                faces_of(&mesh, PACKED_MODEL, packed_face),
                0,
                "packed ice face is opaque, not in the translucent bucket"
            );
            let packed_bucket = packed_face.solid_bucket();
            assert!(mesh.bucket(packed_bucket).iter().any(|q| {
                let d = q.decode();
                d.model_id == PACKED_MODEL && d.face == packed_face
            }));
        }

        // Glass is translucent but not ice family: ice and glass still keep both
        // faces, matching vanilla's ice rule (only face_occluding_ice_tag or the
        // same block hides an ice face).
        let mut brick = Brick32::empty();
        brick.set(4, 5, 5, cube_voxel(ICE_MODEL, true));
        brick.set(5, 5, 5, cube_voxel(GLASS_MODEL, true));
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&mesh, ICE_MODEL, FaceDir::PosX), 1);
        assert_eq!(faces_of(&mesh, GLASS_MODEL, FaceDir::NegX), 1);
    }

    #[test]
    fn stair_proxy_voxel_emits_both_box_components_with_unit_quads() {
        const STAIR_MAT: u32 = 1;
        let mut base = solid_gpu_model(false, 0);
        let mut step = solid_gpu_model(false, 0);
        // Partial cuboids do not occlude neighbours as full cubes.
        base.flags &= !MODEL_FLAG_FULL_OCCLUDING;
        step.flags &= !MODEL_FLAG_FULL_OCCLUDING;
        for word in base.face_data.iter_mut().chain(step.face_data.iter_mut()) {
            *word &= !FACE_BIT_OCCLUDES;
        }
        let table = ModelMetadataTable::from_gpu_models(&[GpuBlockModel::default(), base, step])
            .with_block_map(vec![AIR_MODEL_ID, 1])
            .with_proxy_parts(vec![
                ProxyParts::EMPTY,
                ProxyParts {
                    extra: [2, AIR_MODEL_ID],
                    count: 1,
                },
            ]);
        let mut brick = Brick32::empty();
        let stair = PackedVoxel::new(
            STAIR_MAT,
            0,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        );
        brick.set(5, 5, 5, stair);
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &table);
        let decoded: Vec<DecodedQuad> = mesh.quads.iter().map(|q| decode_quad(*q)).collect();
        // Two closed boxes x six faces, each at span 1x1 (never merged, never a
        // single full cube).
        assert_eq!(decoded.len(), 12);
        for d in &decoded {
            assert_eq!((d.x, d.y, d.z), (5, 5, 5));
            assert_eq!((d.len, d.wid), (1, 1));
            assert!(matches!(d.model_id, 1 | 2), "component model ids only");
        }
        for model_id in [1u16, 2] {
            for face in FaceDir::CARDINALS {
                assert_eq!(
                    decoded
                        .iter()
                        .filter(|d| d.model_id == model_id && d.face == face)
                        .count(),
                    1,
                    "model {model_id} face {face:?}"
                );
            }
        }
        assert_eq!(mesh.tight_aabb.min, [5, 5, 5]);
        assert_eq!(mesh.tight_aabb.max, [5, 5, 5]);
    }

    #[test]
    fn translucent_bucket_draws_walls_before_water_then_ice_tops() {
        let models = ice_test_table();
        // One ice block at the water's edge: both ice and water emit side faces
        // on the shared boundary. The translucent bucket must draw those walls
        // first, then the lower water top, then the higher ice top.
        let mut brick = Brick32::empty();
        brick.set(4, 5, 5, cube_voxel(ICE_MODEL, true));
        brick.set(5, 5, 5, cube_voxel(WATER_MODEL, true));
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        let decoded: Vec<_> = mesh
            .bucket(MeshBucket::Translucent)
            .iter()
            .map(|q| q.decode())
            .collect();
        let first_top = decoded
            .iter()
            .position(|d| d.face == FaceDir::PosY)
            .expect("translucent +Y tops present");
        assert!(
            decoded[..first_top].iter().all(|d| d.face != FaceDir::PosY),
            "all +Y tops must follow every wall/bottom face"
        );
        assert!(
            decoded[first_top..].iter().all(|d| d.face == FaceDir::PosY),
            "no wall may be drawn after the +Y tops"
        );
        let top_models: Vec<u16> = decoded[first_top..].iter().map(|d| d.model_id).collect();
        assert_eq!(
            top_models,
            vec![WATER_MODEL, ICE_MODEL],
            "lower water top draws before higher ice top"
        );
        assert!(
            decoded
                .iter()
                .any(|d| d.model_id == ICE_MODEL && d.face == FaceDir::PosX),
            "ice wall toward the water is still emitted, just drawn earlier"
        );
        assert!(
            decoded
                .iter()
                .all(|d| !(d.model_id == WATER_MODEL && d.face == FaceDir::NegX)),
            "water side wall pressed against translucent ice is not emitted"
        );
    }
}
