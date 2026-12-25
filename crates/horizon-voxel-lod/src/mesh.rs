//! 2D greedy mesher emitting 8-byte (`[u32; 2]` / `vec2<u32>`) quads.
//!
//! No `SHADER_INT64` support is required: each quad packs into two 32-bit words
//! sorted into 8 contiguous buckets:
//! `[+X, -X, +Y, -Y, +Z, -Z, DoubleSidedCross, Translucent]`.

use crate::brick::Brick32;
use crate::coords::BRICK_SIZE;
use crate::voxel::{PackedVoxel, ShapeHint};

/// Maximum span (width or height) of a single greedy-merged quad.
///
/// Stored as `du_m1` / `dv_m1` in 4 bits each (`0..=15` -> `1..=16`).
pub const MAX_QUAD_SPAN: usize = 16;

/// Number of output quad buckets in a [`BrickMesh`].
pub const BUCKET_COUNT: usize = 8;

/// Bitfield layout for [`PackedQuad`] word 0 (`w0`):
/// - `[0..5]`   (5b): `x` (`0..32`)
/// - `[5..10]`  (5b): `y` (`0..32`)
/// - `[10..15]` (5b): `z` (`0..32`)
/// - `[15..19]` (4b): `du_m1` (`0..=15` -> width `1..=16`)
/// - `[19..23]` (4b): `dv_m1` (`0..=15` -> height `1..=16`)
/// - `[23..26]` (3b): `face` (`0..6` cardinal, `6` = CrossA, `7` = CrossB)
/// - `[26]`     (1b): `translucent`
/// - `[27..29]` (2b): `ao` (`0..=3` -> `[1.00, 0.88, 0.76, 0.64]`)
/// - `[29..32]` (3b): reserved (must be `0`)
const X_SHIFT: u32 = 0;
const Y_SHIFT: u32 = 5;
const Z_SHIFT: u32 = 10;
const POS_MASK: u32 = 0x1F;

const DU_SHIFT: u32 = 15;
const DV_SHIFT: u32 = 19;
const SPAN_MASK: u32 = 0x0F;

const FACE_SHIFT: u32 = 23;
const FACE_MASK: u32 = 0x07;

const TRANSLUCENT_SHIFT: u32 = 26;
const TRANSLUCENT_MASK: u32 = 0x01;

const AO_SHIFT: u32 = 27;
const AO_MASK: u32 = 0x03;

/// Bitfield layout for [`PackedQuad`] word 1 (`w1`):
/// - `[0..16]`  (16b): `block_id` (compact material/LUT ID, `0..=65535`)
/// - `[16..24]` (8b):  `biome_id` (`0..=255`)
/// - `[24..28]` (4b):  `sky_light` (`0..=15`)
/// - `[28..32]` (4b):  `block_light` (`0..=15`)
const BLOCK_ID_SHIFT: u32 = 0;
const BLOCK_ID_MASK: u32 = 0xFFFF;

const BIOME_ID_SHIFT: u32 = 16;
const BIOME_ID_MASK: u32 = 0xFF;

const SKY_LIGHT_SHIFT: u32 = 24;
const BLOCK_LIGHT_SHIFT: u32 = 28;
const LIGHT_MASK: u32 = 0x0F;

/// Face direction stored in the 3-bit `face` field of [`PackedQuad`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FaceDir {
    /// Cardinal `+X` face.
    PosX = 0,
    /// Cardinal `-X` face.
    NegX = 1,
    /// Cardinal `+Y` face.
    PosY = 2,
    /// Cardinal `-Y` face.
    NegY = 3,
    /// Cardinal `+Z` face.
    PosZ = 4,
    /// Cardinal `-Z` face.
    NegZ = 5,
    /// Diagonal cross-quad A (`(0,0,0) -> (1,1,1)`).
    CrossA = 6,
    /// Diagonal cross-quad B (`(0,0,1) -> (1,1,0)`).
    CrossB = 7,
}

impl FaceDir {
    /// The 6 cardinal face directions in canonical bucket order.
    pub const CARDINALS: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// Decodes a 3-bit value into a [`FaceDir`].
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x07 {
            0 => Self::PosX,
            1 => Self::NegX,
            2 => Self::PosY,
            3 => Self::NegY,
            4 => Self::PosZ,
            5 => Self::NegZ,
            6 => Self::CrossA,
            _ => Self::CrossB,
        }
    }
}

/// Output bucket order for [`BrickMesh::quads`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MeshBucket {
    /// Opaque/cutout `+X` faces.
    PosX = 0,
    /// Opaque/cutout `-X` faces.
    NegX = 1,
    /// Opaque/cutout `+Y` faces.
    PosY = 2,
    /// Opaque/cutout `-Y` faces.
    NegY = 3,
    /// Opaque/cutout `+Z` faces.
    PosZ = 4,
    /// Opaque/cutout `-Z` faces.
    NegZ = 5,
    /// Double-sided crossed vegetation quads (`ShapeHint::Cross`).
    DoubleSidedCross = 6,
    /// Translucent fluid/glass/ice faces.
    Translucent = 7,
}

/// Compact 8-byte GPU-ready quad encoded as `[u32; 2]` (`vec2<u32>` in WGSL).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
#[repr(C, align(8))]
pub struct PackedQuad(pub [u32; 2]);

impl PackedQuad {
    /// Packs a quad into two 32-bit words with `ao = 0`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub const fn new(
        x: u8,
        y: u8,
        z: u8,
        du: u8,
        dv: u8,
        face: FaceDir,
        translucent: bool,
        block_id: u16,
        biome_id: u8,
        sky_light: u8,
        block_light: u8,
    ) -> Self {
        Self::new_with_ao(
            x,
            y,
            z,
            du,
            dv,
            face,
            translucent,
            0,
            block_id,
            biome_id,
            sky_light,
            block_light,
        )
    }

    /// Packs a quad into two 32-bit words including 2-bit quantized ambient occlusion (`0..=3`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub const fn new_with_ao(
        x: u8,
        y: u8,
        z: u8,
        du: u8,
        dv: u8,
        face: FaceDir,
        translucent: bool,
        ao: u8,
        block_id: u16,
        biome_id: u8,
        sky_light: u8,
        block_light: u8,
    ) -> Self {
        debug_assert!(x < BRICK_SIZE as u8 && y < BRICK_SIZE as u8 && z < BRICK_SIZE as u8);
        debug_assert!(du >= 1 && du <= MAX_QUAD_SPAN as u8);
        debug_assert!(dv >= 1 && dv <= MAX_QUAD_SPAN as u8);
        debug_assert!(ao <= 3);

        let du_m1 = (du - 1) as u32 & SPAN_MASK;
        let dv_m1 = (dv - 1) as u32 & SPAN_MASK;
        let w0 = ((x as u32) & POS_MASK) << X_SHIFT
            | ((y as u32) & POS_MASK) << Y_SHIFT
            | ((z as u32) & POS_MASK) << Z_SHIFT
            | du_m1 << DU_SHIFT
            | dv_m1 << DV_SHIFT
            | ((face as u32) & FACE_MASK) << FACE_SHIFT
            | (translucent as u32) << TRANSLUCENT_SHIFT
            | ((ao as u32) & AO_MASK) << AO_SHIFT;

        let w1 = ((block_id as u32) & BLOCK_ID_MASK) << BLOCK_ID_SHIFT
            | ((biome_id as u32) & BIOME_ID_MASK) << BIOME_ID_SHIFT
            | ((sky_light as u32) & LIGHT_MASK) << SKY_LIGHT_SHIFT
            | ((block_light as u32) & LIGHT_MASK) << BLOCK_LIGHT_SHIFT;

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
    /// Local brick X coordinate (`0..32`).
    pub x: u8,
    /// Local brick Y coordinate (`0..32`).
    pub y: u8,
    /// Local brick Z coordinate (`0..32`).
    pub z: u8,
    /// Quad extent along the face U axis (`1..=16`).
    pub du: u8,
    /// Quad extent along the face V axis (`1..=16`).
    pub dv: u8,
    /// Face orientation / cross plane.
    pub face: FaceDir,
    /// `true` if the quad belongs to the translucent pass.
    pub translucent: bool,
    /// Quantized per-quad ambient occlusion level (`0..=3` -> `[1.00, 0.88, 0.76, 0.64]`).
    pub ao: u8,
    /// Compact 16-bit block/material ID (`0..=65535`).
    pub block_id: u16,
    /// Compact 8-bit biome ID (`0..=255`).
    pub biome_id: u8,
    /// Baked sky light (`0..=15`).
    pub sky_light: u8,
    /// Baked block light (`0..=15`).
    pub block_light: u8,
}

impl DecodedQuad {
    /// Computes the 4 brick-local corner positions of this quad in voxel units.
    ///
    /// Matches the exact axis mapping used by [`mesh_brick`] and the WGSL vertex shader:
    /// - `+X` / `-X`: `u = Z`, `v = Y`
    /// - `+Y` / `-Y`: `u = X`, `v = Z`
    /// - `+Z` / `-Z`: `u = X`, `v = Y`
    /// - `CrossA`: diagonal `(0,0,0) -> (1,1,1)`
    /// - `CrossB`: diagonal `(0,0,1) -> (1,1,0)`
    pub const fn corners(self) -> [[f32; 3]; 4] {
        let x = self.x as f32;
        let y = self.y as f32;
        let z = self.z as f32;
        let du = self.du as f32;
        let dv = self.dv as f32;
        match self.face {
            FaceDir::PosX => [
                [x + 1.0, y, z + du],
                [x + 1.0, y, z],
                [x + 1.0, y + dv, z],
                [x + 1.0, y + dv, z + du],
            ],
            FaceDir::NegX => [
                [x, y, z],
                [x, y, z + du],
                [x, y + dv, z + du],
                [x, y + dv, z],
            ],
            FaceDir::PosY => [
                [x, y + 1.0, z],
                [x, y + 1.0, z + dv],
                [x + du, y + 1.0, z + dv],
                [x + du, y + 1.0, z],
            ],
            FaceDir::NegY => [
                [x, y, z + dv],
                [x, y, z],
                [x + du, y, z],
                [x + du, y, z + dv],
            ],
            FaceDir::PosZ => [
                [x, y, z + 1.0],
                [x + du, y, z + 1.0],
                [x + du, y + dv, z + 1.0],
                [x, y + dv, z + 1.0],
            ],
            FaceDir::NegZ => [
                [x + du, y, z],
                [x, y, z],
                [x, y + dv, z],
                [x + du, y + dv, z],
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
}

/// Pure-Rust decoder matching the exact WGSL bit-unpack math for Milestone 3.
#[inline]
pub const fn decode_quad(quad: PackedQuad) -> DecodedQuad {
    let w0 = quad.0[0];
    let w1 = quad.0[1];
    DecodedQuad {
        x: ((w0 >> X_SHIFT) & POS_MASK) as u8,
        y: ((w0 >> Y_SHIFT) & POS_MASK) as u8,
        z: ((w0 >> Z_SHIFT) & POS_MASK) as u8,
        du: (((w0 >> DU_SHIFT) & SPAN_MASK) as u8) + 1,
        dv: (((w0 >> DV_SHIFT) & SPAN_MASK) as u8) + 1,
        face: FaceDir::from_bits(((w0 >> FACE_SHIFT) & FACE_MASK) as u8),
        translucent: ((w0 >> TRANSLUCENT_SHIFT) & TRANSLUCENT_MASK) != 0,
        ao: ((w0 >> AO_SHIFT) & AO_MASK) as u8,
        block_id: ((w1 >> BLOCK_ID_SHIFT) & BLOCK_ID_MASK) as u16,
        biome_id: ((w1 >> BIOME_ID_SHIFT) & BIOME_ID_MASK) as u8,
        sky_light: ((w1 >> SKY_LIGHT_SHIFT) & LIGHT_MASK) as u8,
        block_light: ((w1 >> BLOCK_LIGHT_SHIFT) & LIGHT_MASK) as u8,
    }
}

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
}

/// Contiguous bucketed quad mesh produced for a single [`Brick32`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BrickMesh {
    /// All emitted quads packed contiguously across the 8 [`MeshBucket`] ranges.
    pub quads: Vec<PackedQuad>,
    /// Starting index of each bucket inside [`Self::quads`].
    pub bucket_offsets: [u32; BUCKET_COUNT],
    /// Number of quads in each bucket.
    pub bucket_counts: [u32; BUCKET_COUNT],
}

impl BrickMesh {
    /// Returns an empty mesh with zero quads.
    #[inline]
    pub fn empty() -> Self {
        Self::default()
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
}

/// Exact merge key for 2D greedy face merging.
///
/// Two adjacent faces merge only when every encoded attribute matches identically.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FaceCell {
    block_id: u16,
    biome_id: u8,
    sky_light: u8,
    block_light: u8,
    translucent: bool,
    ao: u8,
}

#[inline]
fn compact_block_id(id: u32) -> u16 {
    if id == 0 {
        0
    } else {
        id.min(u16::MAX as u32) as u16
    }
}

#[inline]
fn compact_biome_id(id: u16) -> u8 {
    id.min(u8::MAX as u16) as u8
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
        FaceDir::PosX => {
            if x < last {
                Some(brick.get(x + 1, y, z))
            } else {
                neighbors.pos_x.map(|n| n.get(0, y, z))
            }
        }
        FaceDir::NegX => {
            if x > 0 {
                Some(brick.get(x - 1, y, z))
            } else {
                neighbors.neg_x.map(|n| n.get(last, y, z))
            }
        }
        FaceDir::PosY => {
            if y < last {
                Some(brick.get(x, y + 1, z))
            } else {
                neighbors.pos_y.map(|n| n.get(x, 0, z))
            }
        }
        FaceDir::NegY => {
            if y > 0 {
                Some(brick.get(x, y - 1, z))
            } else {
                neighbors.neg_y.map(|n| n.get(x, last, z))
            }
        }
        FaceDir::PosZ => {
            if z < last {
                Some(brick.get(x, y, z + 1))
            } else {
                neighbors.pos_z.map(|n| n.get(x, y, 0))
            }
        }
        FaceDir::NegZ => {
            if z > 0 {
                Some(brick.get(x, y, z - 1))
            } else {
                neighbors.neg_z.map(|n| n.get(x, y, last))
            }
        }
        FaceDir::CrossA | FaceDir::CrossB => None,
    }
}

/// Converts `(slice, u, v)` back into brick-local `(x, y, z)` for a cardinal face.
#[inline]
const fn slice_uv_to_xyz(face: FaceDir, slice: usize, u: usize, v: usize) -> (usize, usize, usize) {
    match face {
        FaceDir::PosX | FaceDir::NegX => (slice, v, u),
        FaceDir::PosY | FaceDir::NegY => (u, slice, v),
        FaceDir::PosZ | FaceDir::NegZ => (u, v, slice),
        FaceDir::CrossA | FaceDir::CrossB => (0, 0, 0),
    }
}

/// Looks up a voxel at signed brick-local coordinates using the 6 face-adjacent
/// neighbor bricks (returns `None` for out-of-range diagonal corners or unloaded neighbors).
#[inline]
fn sample_signed(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    x: i32,
    y: i32,
    z: i32,
) -> Option<PackedVoxel> {
    let n = BRICK_SIZE as i32;
    let in_x = x >= 0 && x < n;
    let in_y = y >= 0 && y < n;
    let in_z = z >= 0 && z < n;
    if in_x && in_y && in_z {
        return Some(brick.get(x as usize, y as usize, z as usize));
    }
    if x >= n && in_y && in_z {
        let lx = x - n;
        if lx < n {
            return neighbors
                .pos_x
                .map(|b| b.get(lx as usize, y as usize, z as usize));
        }
    } else if x < 0 && in_y && in_z {
        let lx = x + n;
        if lx >= 0 {
            return neighbors
                .neg_x
                .map(|b| b.get(lx as usize, y as usize, z as usize));
        }
    } else if y >= n && in_x && in_z {
        let ly = y - n;
        if ly < n {
            return neighbors
                .pos_y
                .map(|b| b.get(x as usize, ly as usize, z as usize));
        }
    } else if y < 0 && in_x && in_z {
        let ly = y + n;
        if ly >= 0 {
            return neighbors
                .neg_y
                .map(|b| b.get(x as usize, ly as usize, z as usize));
        }
    } else if z >= n && in_x && in_y {
        let lz = z - n;
        if lz < n {
            return neighbors
                .pos_z
                .map(|b| b.get(x as usize, y as usize, lz as usize));
        }
    } else if z < 0 && in_x && in_y {
        let lz = z + n;
        if lz >= 0 {
            return neighbors
                .neg_z
                .map(|b| b.get(x as usize, y as usize, lz as usize));
        }
    }
    None
}

/// Returns `true` when `v` is an opaque full-cube occluder for neighbor/crevice AO.
#[inline]
fn is_ao_occluder(v: Option<PackedVoxel>) -> bool {
    v.is_some_and(|vox| vox.is_opaque() && vox.shape_hint() == ShapeHint::FullCube)
}

/// Computes quantized 2-bit neighbor/crevice AO (`0..=3` -> `[1.00, 0.88, 0.76, 0.64]`).
///
/// Flat open plains have zero occluders in the plane adjacent to the face (`ao = 0`),
/// preserving maximal greedy quad merging.
#[inline]
fn compute_face_ao(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    face: FaceDir,
    x: usize,
    y: usize,
    z: usize,
) -> u8 {
    let (ix, iy, iz) = (x as i32, y as i32, z as i32);
    let (px, py, pz, u_axis, v_axis) = match face {
        FaceDir::PosX => (ix + 1, iy, iz, (0, 0, 1), (0, 1, 0)),
        FaceDir::NegX => (ix - 1, iy, iz, (0, 0, 1), (0, 1, 0)),
        FaceDir::PosY => (ix, iy + 1, iz, (1, 0, 0), (0, 0, 1)),
        FaceDir::NegY => (ix, iy - 1, iz, (1, 0, 0), (0, 0, 1)),
        FaceDir::PosZ => (ix, iy, iz + 1, (1, 0, 0), (0, 1, 0)),
        FaceDir::NegZ => (ix, iy, iz - 1, (1, 0, 0), (0, 1, 0)),
        FaceDir::CrossA | FaceDir::CrossB => return 0,
    };

    let mut occ = 0u8;
    for (dx, dy, dz) in [
        u_axis,
        (-u_axis.0, -u_axis.1, -u_axis.2),
        v_axis,
        (-v_axis.0, -v_axis.1, -v_axis.2),
    ] {
        if is_ao_occluder(sample_signed(brick, neighbors, px + dx, py + dy, pz + dz)) {
            occ += 1;
        }
    }
    occ.min(3)
}

/// Evaluates whether a cardinal face of `v` facing `neighbor` should be emitted.
#[inline]
fn build_face_cell(v: PackedVoxel, neighbor: Option<PackedVoxel>, ao: u8) -> Option<FaceCell> {
    if v.is_air() || v.shape_hint() == ShapeHint::Cross {
        return None;
    }

    let v_translucent = v.is_translucent();

    let (sky_light, block_light) = match neighbor {
        None => {
            // Unloaded neighbor brick: emit boundary face using the voxel's own light.
            (v.sky_light(), v.block_light())
        }
        Some(n) => {
            if n.is_opaque() && n.shape_hint() == ShapeHint::FullCube {
                // Hidden behind a full solid cube (in-brick or cross-brick).
                return None;
            }
            if v_translucent {
                // Cull internal faces between identical translucent voxels (e.g. water-to-water).
                if n.is_translucent() && n.block_id() == v.block_id() {
                    return None;
                }
            }
            if v.is_transparent() && n.is_transparent() && n.block_id() == v.block_id() {
                return None;
            }
            // Use the adjacent non-opaque cell's baked light so faces never go black.
            (n.sky_light(), n.block_light())
        }
    };

    Some(FaceCell {
        block_id: compact_block_id(v.block_id()),
        biome_id: compact_biome_id(v.biome_id()),
        sky_light,
        block_light,
        translucent: v_translucent,
        ao: if v_translucent { 0 } else { ao },
    })
}

/// Runs the 2D greedy mesher over `brick` using optional cross-brick `neighbors`.
pub fn mesh_brick(brick: &Brick32, neighbors: BrickNeighbors<'_>) -> BrickMesh {
    if brick.is_empty() {
        return BrickMesh::empty();
    }

    let mut buckets: [Vec<PackedQuad>; BUCKET_COUNT] = Default::default();
    let mut mask: [Option<FaceCell>; BRICK_SIZE * BRICK_SIZE] = [None; BRICK_SIZE * BRICK_SIZE];

    // 1. Cardinal faces: 2D slice-by-slice greedy merge capped at 16x16 per quad.
    for face in FaceDir::CARDINALS {
        let solid_bucket = face as usize;
        for slice in 0..BRICK_SIZE {
            for v in 0..BRICK_SIZE {
                let row_off = v * BRICK_SIZE;
                for u in 0..BRICK_SIZE {
                    let (x, y, z) = slice_uv_to_xyz(face, slice, u, v);
                    let voxel = brick.get(x, y, z);
                    if voxel.is_air() || voxel.shape_hint() == ShapeHint::Cross {
                        mask[row_off + u] = None;
                        continue;
                    }
                    let neighbor = sample_neighbor(brick, neighbors, face, x, y, z);
                    let ao = if voxel.is_translucent() {
                        0
                    } else {
                        compute_face_ao(brick, neighbors, face, x, y, z)
                    };
                    mask[row_off + u] = build_face_cell(voxel, neighbor, ao);
                }
            }

            // Greedy rectangle extraction on the 32x32 slice mask.
            for v in 0..BRICK_SIZE {
                let mut u = 0;
                while u < BRICK_SIZE {
                    let Some(cell) = mask[v * BRICK_SIZE + u] else {
                        u += 1;
                        continue;
                    };

                    let max_du = (BRICK_SIZE - u).min(MAX_QUAD_SPAN);
                    let mut du = 1;
                    while du < max_du && mask[v * BRICK_SIZE + u + du] == Some(cell) {
                        du += 1;
                    }

                    let max_dv = (BRICK_SIZE - v).min(MAX_QUAD_SPAN);
                    let mut dv = 1;
                    'grow_v: while dv < max_dv {
                        let next_row = (v + dv) * BRICK_SIZE;
                        for k in 0..du {
                            if mask[next_row + u + k] != Some(cell) {
                                break 'grow_v;
                            }
                        }
                        dv += 1;
                    }

                    // Clear consumed cells in the mask.
                    for dy in 0..dv {
                        let row = (v + dy) * BRICK_SIZE;
                        for dx in 0..du {
                            mask[row + u + dx] = None;
                        }
                    }

                    let (ox, oy, oz) = slice_uv_to_xyz(face, slice, u, v);
                    let quad = PackedQuad::new_with_ao(
                        ox as u8,
                        oy as u8,
                        oz as u8,
                        du as u8,
                        dv as u8,
                        face,
                        cell.translucent,
                        cell.ao,
                        cell.block_id,
                        cell.biome_id,
                        cell.sky_light,
                        cell.block_light,
                    );

                    if cell.translucent {
                        buckets[MeshBucket::Translucent as usize].push(quad);
                    } else {
                        buckets[solid_bucket].push(quad);
                    }

                    u += du;
                }
            }
        }
    }

    // 2. Crossed double-sided vegetation quads (`ShapeHint::Cross`).
    let cross_bucket = &mut buckets[MeshBucket::DoubleSidedCross as usize];
    for y in 0..BRICK_SIZE {
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                let voxel = brick.get(x, y, z);
                if voxel.is_air() || voxel.shape_hint() != ShapeHint::Cross {
                    continue;
                }
                let block_id = compact_block_id(voxel.block_id());
                let biome_id = compact_biome_id(voxel.biome_id());
                let sky_light = voxel.sky_light();
                let block_light = voxel.block_light();
                cross_bucket.push(PackedQuad::new(
                    x as u8,
                    y as u8,
                    z as u8,
                    1,
                    1,
                    FaceDir::CrossA,
                    false,
                    block_id,
                    biome_id,
                    sky_light,
                    block_light,
                ));
                cross_bucket.push(PackedQuad::new(
                    x as u8,
                    y as u8,
                    z as u8,
                    1,
                    1,
                    FaceDir::CrossB,
                    false,
                    block_id,
                    biome_id,
                    sky_light,
                    block_light,
                ));
            }
        }
    }

    // Pack all 8 buckets contiguously.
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::OpacityClass;

    #[test]
    fn packed_quad_roundtrip_and_no_overlap() {
        let cases = [
            PackedQuad::new(0, 0, 0, 1, 1, FaceDir::PosX, false, 0, 0, 0, 0),
            PackedQuad::new(
                31,
                31,
                31,
                16,
                16,
                FaceDir::CrossB,
                true,
                u16::MAX,
                u8::MAX,
                15,
                15,
            ),
            PackedQuad::new(7, 13, 29, 4, 12, FaceDir::NegY, true, 4321, 99, 11, 6),
        ];

        for q in cases {
            let words = q.to_words();
            assert_eq!(PackedQuad::from_words(words), q);
            let d = q.decode();
            assert_eq!(d, decode_quad(q));
        }

        let max = cases[1].decode();
        assert_eq!(max.x, 31);
        assert_eq!(max.y, 31);
        assert_eq!(max.z, 31);
        assert_eq!(max.du, 16);
        assert_eq!(max.dv, 16);
        assert_eq!(max.face, FaceDir::CrossB);
        assert!(max.translucent);
        assert_eq!(max.block_id, u16::MAX);
        assert_eq!(max.biome_id, u8::MAX);
        assert_eq!(max.sky_light, 15);
        assert_eq!(max.block_light, 15);

        // Verify reserved bits [29..32] stay zero and AO bits round-trip cleanly.
        assert_eq!(cases[1].to_words()[0] >> 29, 0);
        assert_eq!(max.ao, 0);
        for ao in 0..=3u8 {
            let qa =
                PackedQuad::new_with_ao(3, 7, 11, 5, 9, FaceDir::PosY, false, ao, 123, 45, 14, 2);
            assert_eq!(qa.to_words()[0] >> 29, 0);
            let da = qa.decode();
            assert_eq!(da.ao, ao);
            assert_eq!((da.x, da.y, da.z, da.du, da.dv), (3, 7, 11, 5, 9));
            assert_eq!(da.face, FaceDir::PosY);
            assert!(!da.translucent);
        }

        let mid = cases[2].decode();
        assert_eq!(mid.x, 7);
        assert_eq!(mid.y, 13);
        assert_eq!(mid.z, 29);
        assert_eq!(mid.du, 4);
        assert_eq!(mid.dv, 12);
        assert_eq!(mid.face, FaceDir::NegY);
        assert!(mid.translucent);
        assert_eq!(mid.block_id, 4321);
        assert_eq!(mid.biome_id, 99);
        assert_eq!(mid.sky_light, 11);
        assert_eq!(mid.block_light, 6);
    }

    #[test]
    fn cardinal_quad_corners_have_outward_ccw_winding() {
        let normals = [
            (FaceDir::PosX, [1.0f32, 0.0, 0.0]),
            (FaceDir::NegX, [-1.0, 0.0, 0.0]),
            (FaceDir::PosY, [0.0, 1.0, 0.0]),
            (FaceDir::NegY, [0.0, -1.0, 0.0]),
            (FaceDir::PosZ, [0.0, 0.0, 1.0]),
            (FaceDir::NegZ, [0.0, 0.0, -1.0]),
        ];

        for (face, expected) in normals {
            let c = PackedQuad::new(3, 4, 5, 2, 6, face, false, 1, 0, 15, 0)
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

        // Verify WGSL vec2<u32>-compatible size and alignment.
        assert_eq!(std::mem::size_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::align_of::<PackedQuad>(), 8);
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
        let top = mesh.bucket(MeshBucket::PosY);
        assert_eq!(
            top.len(),
            4,
            "32x32 top face should merge into 4x 16x16 quads"
        );
        for q in top {
            let d = q.decode();
            assert_eq!(d.du, 16);
            assert_eq!(d.dv, 16);
            assert_eq!(d.y, 0);
            assert_eq!(d.face, FaceDir::PosY);
            assert_eq!(d.block_id, 10);
            assert_eq!(d.biome_id, 3);
            assert_eq!(d.sky_light, 15);
        }

        let bottom = mesh.bucket(MeshBucket::NegY);
        assert_eq!(bottom.len(), 4);

        // Each thin side strip is 32x1 -> 2 quads of 16x1.
        for b in [
            MeshBucket::PosX,
            MeshBucket::NegX,
            MeshBucket::PosZ,
            MeshBucket::NegZ,
        ] {
            assert_eq!(mesh.bucket(b).len(), 2);
        }
        assert!(mesh.bucket(MeshBucket::DoubleSidedCross).is_empty());
        assert!(mesh.bucket(MeshBucket::Translucent).is_empty());
    }

    #[test]
    fn greedy_merge_preserves_light_boundaries() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(5, 1, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                brick.set(x, 0, z, stone);
                let blk = if x < 16 { 12 } else { 4 };
                brick.set(x, 1, z, PackedVoxel::air_with_light(15, blk));
            }
        }

        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        let top = mesh.bucket(MeshBucket::PosY);
        assert_eq!(top.len(), 4);
        for q in top {
            let d = q.decode();
            let expected_blk = if d.x < 16 { 12 } else { 4 };
            assert_eq!(d.block_light, expected_blk);
            assert_eq!(d.sky_light, 15);
        }
    }

    #[test]
    fn cross_brick_neighbor_culls_internal_seam_faces() {
        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let a = Brick32::uniform(stone);
        let b = Brick32::uniform(stone);

        // Without neighbor, all 6 faces of `a` are emitted (4 quads each = 24).
        let unculled = mesh_brick(&a, BrickNeighbors::none());
        assert_eq!(unculled.bucket(MeshBucket::PosX).len(), 4);

        // With solid +X neighbor `b`, internal +X seam faces disappear completely.
        let neighbors = BrickNeighbors {
            pos_x: Some(&b),
            ..BrickNeighbors::none()
        };
        let culled = mesh_brick(&a, neighbors);
        assert!(culled.bucket(MeshBucket::PosX).is_empty());
        assert_eq!(culled.bucket(MeshBucket::NegX).len(), 4);
        assert_eq!(culled.quad_count(), 20);
    }

    #[test]
    fn cross_vegetation_emits_double_sided_bucket_with_biome_and_light() {
        let mut brick = Brick32::empty();
        let flower = PackedVoxel::new(200, 42, 13, 7, OpacityClass::Transparent, ShapeHint::Cross);
        brick.set(5, 6, 7, flower);

        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        let cross = mesh.bucket(MeshBucket::DoubleSidedCross);
        assert_eq!(cross.len(), 2);
        let a = cross[0].decode();
        let b = cross[1].decode();
        assert_eq!(a.face, FaceDir::CrossA);
        assert_eq!(b.face, FaceDir::CrossB);
        for d in [a, b] {
            assert_eq!((d.x, d.y, d.z), (5, 6, 7));
            assert_eq!(d.block_id, 200);
            assert_eq!(d.biome_id, 42);
            assert_eq!(d.sky_light, 13);
            assert_eq!(d.block_light, 7);
            assert!(!d.translucent);
        }
        assert_eq!(mesh.quad_count(), 2);
    }

    #[test]
    fn translucent_water_emits_top_and_culls_internal_faces() {
        let mut brick = Brick32::empty();
        let water = PackedVoxel::new(9, 2, 14, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        for y in 0..2 {
            for z in 0..4 {
                for x in 0..4 {
                    brick.set(x, y, z, water);
                }
            }
        }
        for z in 0..4 {
            for x in 0..4 {
                brick.set(x, 2, z, PackedVoxel::air_with_light(15, 0));
            }
        }

        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        let trans = mesh.bucket(MeshBucket::Translucent);
        // Expected shell of a 4x2x4 box: 1 top + 1 bottom + 4 sides = 6 merged quads.
        assert_eq!(trans.len(), 6);
        assert!(
            trans
                .iter()
                .all(|q| q.decode().translucent && q.decode().block_id == 9)
        );
        let top_faces: Vec<_> = trans
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.face == FaceDir::PosY)
            .collect();
        assert_eq!(top_faces.len(), 1);
        assert_eq!(top_faces[0].y, 1);
        assert_eq!(top_faces[0].du, 4);
        assert_eq!(top_faces[0].dv, 4);
        assert_eq!(top_faces[0].sky_light, 15);
    }

    #[test]
    fn ao_flat_plains_zero_and_crevices_darken_progressively() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(10, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        // Flat 32x32 floor at y=0 -> all PosY faces have ao=0 and merge into 4 quads.
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                brick.set(x, 0, z, stone);
            }
        }
        let flat = mesh_brick(&brick, BrickNeighbors::none());
        let flat_top = flat.bucket(MeshBucket::PosY);
        assert_eq!(flat_top.len(), 4);
        assert!(flat_top.iter().all(|q| q.decode().ao == 0));

        // Add walls at y=1 to form:
        // - open cell at (10, 0, 10) -> ao = 0
        // - 1-wall step at (5, 0, 5) with wall at (4, 1, 5) -> ao = 1
        // - 2-wall inner corner at (5, 0, 15) with walls at (4, 1, 15) and (5, 1, 14) -> ao = 2
        // - 3-wall crevice at (15, 0, 15) with walls on -X, -Z, +X -> ao = 3
        brick.set(4, 1, 5, stone);

        brick.set(4, 1, 15, stone);
        brick.set(5, 1, 14, stone);

        brick.set(14, 1, 15, stone);
        brick.set(16, 1, 15, stone);
        brick.set(15, 1, 14, stone);

        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        let ao_at = |tx: u8, ty: u8, tz: u8| -> u8 {
            mesh.bucket(MeshBucket::PosY)
                .iter()
                .map(|q| q.decode())
                .find(|d| d.y == ty && tx >= d.x && tx < d.x + d.du && tz >= d.z && tz < d.z + d.dv)
                .expect("expected PosY quad covering target cell")
                .ao
        };
        assert_eq!(ao_at(10, 0, 10), 0);
        assert_eq!(ao_at(5, 0, 5), 1);
        assert_eq!(ao_at(5, 0, 15), 2);
        assert_eq!(ao_at(15, 0, 15), 3);
    }

    #[test]
    fn cross_vegetation_never_greedy_merges() {
        let mut brick = Brick32::empty();
        let bush = PackedVoxel::new(77, 1, 15, 0, OpacityClass::Transparent, ShapeHint::Cross);
        // Place a 4x4 patch of identical cross vegetation; every voxel must emit
        // exactly two 1x1 quads (CrossA + CrossB) and never merge into larger quads.
        for z in 0..4 {
            for x in 0..4 {
                brick.set(x, 0, z, bush);
            }
        }
        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        for b in 0..6 {
            assert!(
                mesh.bucket(unsafe { std::mem::transmute::<usize, MeshBucket>(b) })
                    .is_empty()
            );
        }
        let cross = mesh.bucket(MeshBucket::DoubleSidedCross);
        assert_eq!(cross.len(), 32);
        for q in cross {
            let d = q.decode();
            assert_eq!(d.du, 1);
            assert_eq!(d.dv, 1);
            assert!(matches!(d.face, FaceDir::CrossA | FaceDir::CrossB));
            assert_eq!(d.sky_light, 15);
        }
    }
}
