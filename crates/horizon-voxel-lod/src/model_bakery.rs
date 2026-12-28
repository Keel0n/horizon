//! Pure-Rust 6-face orthographic block model bakery for 3D voxel LOD impostors.
//!
//! Converts arbitrary block models (cubes, slabs, stairs, fences, cross plants,
//! fluids, waterlogged states) into compact 6-face `16×16` RGBA8 impostors with:
//! - Tight per-face bounds (`min_u, max_u, min_v, max_v` in `0..=15`)
//! - Quantized face indentation (`0..=62` in `1/64` steps; `63` decodes as `64/64`)
//! - Occlusion, cutout, translucent, fluid, double-sided, self-light, and AO flags
//! - Partial-tint mask encoded in the LSB of mip-0 alpha (after mip generation)
//! - Multi-source BFS color dilation (`solidify`) to prevent dark cutout fringes
//! - Full 4-level mipmap chain (`16×16 -> 8×8 -> 4×4 -> 2×2` per face)
//! - Exact deterministic deduplication into compact `model_id: u16` (`<= 65_536`)
//! - 64-byte aligned [`GpuBlockModel`] and flat `biome_color_buffer` layouts
//!
//! ## Orthographic Face Coordinate Convention
//!
//! Face indices match `[DOWN, UP, NORTH, SOUTH, WEST, EAST] = [0, 1, 2, 3, 4, 5]`.
//! Looking into the unit cube `[0, 1]^3` from each exterior boundary (`v = 0` top):
//! - `Down  (-Y, 0)`: `u = x`,       `v = 1.0 - z`, `d = y`
//! - `Up    (+Y, 1)`: `u = x`,       `v = z`,       `d = 1.0 - y`
//! - `North (-Z, 2)`: `u = 1.0 - x`, `v = 1.0 - y`, `d = z`
//! - `South (+Z, 3)`: `u = x`,       `v = 1.0 - y`, `d = 1.0 - z`
//! - `West  (-X, 4)`: `u = z`,       `v = 1.0 - y`, `d = x`
//! - `East  (+X, 5)`: `u = 1.0 - z`, `v = 1.0 - y`, `d = 1.0 - x`
//!
//! ## Texture2DArray Tile Layout
//!
//! Each baked model packs its 6 faces into a `3×2` grid (`48×32` texels at mip 0):
//! - `(0, 0)` = `DOWN`, `(1, 0)` = `UP`,   `(2, 0)` = `NORTH`
//! - `(0, 1)` = `SOUTH`, `(1, 1)` = `WEST`, `(2, 1)` = `EAST`
//!
//! Two array packing modes are supported:
//! - [`AtlasPacking::PerModel`]: layer size `48×32` (mip chain `48×32 -> 24×16 -> 12×8 -> 6×4`),
//!   `layer = model_id`.
//! - [`AtlasPacking::Grid8x4`]: layer size `384×128` (`8×4 = 32` models per layer,
//!   mip chain `384×128 -> 192×64 -> 96×32 -> 48×16`), `layer = model_id >> 5`,
//!   `tile_col = model_id & 7`, `tile_row = (model_id >> 3) & 3`.

use std::collections::{HashMap, VecDeque};

use bytemuck::{Pod, Zeroable};

/// Resolution of a single rasterized face along both axes (`16×16` texels).
pub const MODEL_TEX_SIZE: usize = 16;

/// Number of texels in a single `16×16` mip-0 face.
pub const MODEL_FACE_PIXELS: usize = MODEL_TEX_SIZE * MODEL_TEX_SIZE;

/// Number of faces per baked block model (`[DOWN, UP, NORTH, SOUTH, WEST, EAST]`).
pub const MODEL_FACE_COUNT: usize = 6;

/// Number of mip levels per face (`16×16`, `8×8`, `4×4`, `2×2`).
pub const MODEL_MIP_COUNT: usize = 4;

/// Maximum number of deduplicated models (`model_id: u16`).
pub const MAX_MODEL_COUNT: usize = 65_536;

/// Width in texels of one model's `3×2` face tile at mip 0.
pub const MODEL_TILE_WIDTH: usize = MODEL_TEX_SIZE * 3; // 48

/// Height in texels of one model's `3×2` face tile at mip 0.
pub const MODEL_TILE_HEIGHT: usize = MODEL_TEX_SIZE * 2; // 32

/// Models per row in [`AtlasPacking::Grid8x4`].
pub const GRID_MODELS_X: usize = 8;

/// Models per column in [`AtlasPacking::Grid8x4`].
pub const GRID_MODELS_Y: usize = 4;

/// Models per array layer in [`AtlasPacking::Grid8x4`].
pub const GRID_MODELS_PER_LAYER: usize = GRID_MODELS_X * GRID_MODELS_Y; // 32

/// Width in texels of one [`AtlasPacking::Grid8x4`] array layer at mip 0.
pub const GRID_LAYER_WIDTH: usize = MODEL_TILE_WIDTH * GRID_MODELS_X; // 384

/// Height in texels of one [`AtlasPacking::Grid8x4`] array layer at mip 0.
pub const GRID_LAYER_HEIGHT: usize = MODEL_TILE_HEIGHT * GRID_MODELS_Y; // 128

/// Tint mode: no tint applied.
pub const TINT_STATE_NONE: u8 = 0;

/// Tint mode: partial tint; LSB of mip-0 alpha (`alpha & 1`) marks tinted texels.
pub const TINT_STATE_PARTIAL: u8 = 1;

/// Tint mode: full tint applied to all texels of the face.
pub const TINT_STATE_FULL: u8 = 2;

/// Reserved `model_id` for empty air.
pub const AIR_MODEL_ID: u16 = 0;

/// `face_data` bit flag: alpha cutout discard enabled.
pub const FACE_BIT_ALPHA_CUTOUT: u32 = 1 << 22;
/// `face_data` bit flag: cutout required when greedy-merged.
pub const FACE_BIT_CUTOUT_IF_MERGED: u32 = 1 << 23;
/// `face_data` bit flag: at least one texel was written on this face.
pub const FACE_BIT_EXISTS: u32 = 1 << 26;
/// `face_data` bit flag: this face fully occludes an adjacent full face.
pub const FACE_BIT_OCCLUDES: u32 = 1 << 27;
/// `face_data` bit flag: this face can be occluded by a neighbor's occluding face.
pub const FACE_BIT_CAN_BE_OCCLUDED: u32 = 1 << 28;
/// `face_data` bit flag: sample light from self rather than neighbor voxel.
pub const FACE_BIT_SELF_LIGHT: u32 = 1 << 29;

/// `GpuBlockModel::flags` bit: model uses any tint (constant or biome).
pub const MODEL_FLAG_HAS_TINT: u32 = 1 << 0;
/// `GpuBlockModel::flags` bit: `tint_or_lut_base` indexes `biome_color_buffer`.
pub const MODEL_FLAG_USES_BIOME_LUT: u32 = 1 << 1;
/// `GpuBlockModel::flags` bit: model has translucent geometry/blending.
pub const MODEL_FLAG_IS_TRANSLUCENT: u32 = 1 << 2;
/// `GpuBlockModel::flags` bit: model receives directional shading and AO.
pub const MODEL_FLAG_SHADED_AND_AO: u32 = 1 << 3;
/// `GpuBlockModel::flags` bit: model is a fluid volume/surface.
pub const MODEL_FLAG_IS_FLUID: u32 = 1 << 4;
/// `GpuBlockModel::flags` bit: all 6 faces occlude neighboring faces.
pub const MODEL_FLAG_FULL_OCCLUDING: u32 = 1 << 5;
/// `GpuBlockModel::flags` bit: cross-like or missing opposite face pair (double-sided).
pub const MODEL_FLAG_DOUBLE_SIDED: u32 = 1 << 6;
/// `GpuBlockModel::flags` bit: hides adjacent faces of the same block/model (water, glass, ice).
pub const MODEL_FLAG_CULLS_SAME: u32 = 1 << 7;
/// Shift of 4-bit light emission (`0..=15`) inside `GpuBlockModel::flags`.
pub const MODEL_FLAG_LIGHT_SHIFT: u32 = 8;
/// `GpuBlockModel::flags` bit: this is an ice-family full cube. Adjacent ice
/// variants (ice, packed_ice, blue_ice, frosted_ice) must cull each other's
/// internal faces even though their sprites resolve to distinct model IDs.
pub const MODEL_FLAG_IS_ICE_FAMILY: u32 = 1 << 12;
/// Shift of 16-bit `fluid_model_id` (for waterlogged blocks) inside `GpuBlockModel::flags`.
pub const MODEL_FLAG_FLUID_MODEL_SHIFT: u32 = 16;

/// Canonical 6-face ordering matching Horizon's `Direction` enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ModelFace {
    /// `-Y` bottom face.
    Down = 0,
    /// `+Y` top face.
    Up = 1,
    /// `-Z` north face.
    North = 2,
    /// `+Z` south face.
    South = 3,
    /// `-X` west face.
    West = 4,
    /// `+X` east face.
    East = 5,
}

impl ModelFace {
    /// All 6 faces in canonical order `[DOWN, UP, NORTH, SOUTH, WEST, EAST]`.
    pub const ALL: [Self; MODEL_FACE_COUNT] = [
        Self::Down,
        Self::Up,
        Self::North,
        Self::South,
        Self::West,
        Self::East,
    ];

    /// `(cell_x, cell_y)` position of this face inside a `3×2` model tile.
    #[inline]
    pub const fn tile_cell(self) -> (usize, usize) {
        let i = self as usize;
        (i % 3, i / 3)
    }

    /// Projects a unit-cube point `[x, y, z]` into `(u, v, depth)` for this face.
    #[inline]
    pub fn project(self, p: [f32; 3]) -> [f32; 3] {
        let [x, y, z] = p;
        match self {
            Self::Down => [x, 1.0 - z, y],
            Self::Up => [x, z, 1.0 - y],
            Self::North => [1.0 - x, 1.0 - y, z],
            Self::South => [x, 1.0 - y, 1.0 - z],
            Self::West => [z, 1.0 - y, x],
            Self::East => [1.0 - z, 1.0 - y, 1.0 - x],
        }
    }
}

/// Packing strategy for the `Texture2DArray` holding baked 6-face model impostors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtlasPacking {
    /// One model per array layer (`48×32` at mip 0, `layer = model_id`).
    PerModel,
    /// `8×4 = 32` models per array layer (`384×128` at mip 0, `layer = model_id >> 5`).
    Grid8x4,
}

impl AtlasPacking {
    /// Selects [`Self::PerModel`] if `model_count` fits within `max_array_layers`,
    /// otherwise falls back to [`Self::Grid8x4`].
    #[inline]
    pub const fn choose(model_count: usize, max_array_layers: u32) -> Self {
        if model_count <= max_array_layers as usize {
            Self::PerModel
        } else {
            Self::Grid8x4
        }
    }

    /// Array layer `(width, height)` in texels at `mip` (`0..MODEL_MIP_COUNT`).
    #[inline]
    pub const fn layer_size(self, mip: usize) -> (u32, u32) {
        let (base_w, base_h) = match self {
            Self::PerModel => (MODEL_TILE_WIDTH, MODEL_TILE_HEIGHT),
            Self::Grid8x4 => (GRID_LAYER_WIDTH, GRID_LAYER_HEIGHT),
        };
        ((base_w >> mip) as u32, (base_h >> mip) as u32)
    }

    /// Number of array layers needed to store `model_count` models (minimum 1).
    #[inline]
    pub const fn layer_count(self, model_count: usize) -> u32 {
        let count = if model_count == 0 { 1 } else { model_count };
        match self {
            Self::PerModel => count as u32,
            Self::Grid8x4 => count.div_ceil(GRID_MODELS_PER_LAYER) as u32,
        }
    }

    /// Maps `(model_id, face)` to `(layer, pixel_origin_x, pixel_origin_y)` at mip 0.
    #[inline]
    pub const fn face_origin_mip0(self, model_id: u16, face: ModelFace) -> (u32, usize, usize) {
        let (cx, cy) = face.tile_cell();
        match self {
            Self::PerModel => (model_id as u32, cx * MODEL_TEX_SIZE, cy * MODEL_TEX_SIZE),
            Self::Grid8x4 => {
                let id = model_id as usize;
                let layer = (id >> 5) as u32;
                let slot = id & 31;
                let tile_col = slot & 7;
                let tile_row = slot >> 3;
                (
                    layer,
                    tile_col * MODEL_TILE_WIDTH + cx * MODEL_TEX_SIZE,
                    tile_row * MODEL_TILE_HEIGHT + cy * MODEL_TEX_SIZE,
                )
            }
        }
    }

    /// Maps `(model_id, face)` to normalized `(layer, u_base, v_base, u_size, v_size)`.
    #[inline]
    pub fn face_uv_rect(self, model_id: u16, face: ModelFace) -> (u32, [f32; 4]) {
        let (layer, ox, oy) = self.face_origin_mip0(model_id, face);
        let (lw, lh) = self.layer_size(0);
        let inv_w = 1.0 / lw as f32;
        let inv_h = 1.0 / lh as f32;
        (
            layer,
            [
                ox as f32 * inv_w,
                oy as f32 * inv_h,
                MODEL_TEX_SIZE as f32 * inv_w,
                MODEL_TEX_SIZE as f32 * inv_h,
            ],
        )
    }
}

/// Biome tint channel selector for biome-dependent models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BiomeTintChannel {
    /// Grass colormap tint.
    Grass = 0,
    /// Foliage colormap tint.
    Foliage = 1,
    /// Dry foliage colormap tint.
    DryFoliage = 2,
    /// Water colormap tint.
    Water = 3,
}

/// Render layer of an input quad before software rasterization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuadLayer {
    /// Fully opaque quad (Pass 1, no alpha discard except coplanar overlay zeros).
    Solid,
    /// Alpha-cutout quad (Pass 1, discards `alpha == 0`).
    Cutout,
    /// Translucent quad (Pass 2, software source-over alpha blending).
    Translucent,
}

/// Tint source attached to a single input quad.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuadTint {
    /// Untinted quad.
    None,
    /// Constant `0x00RRGGBB` tint.
    Constant(u32),
    /// Biome-dependent tint channel.
    Biome(BiomeTintChannel),
}

/// Single quad fed into [`ModelBakery`]'s `16×16` orthographic rasterizer.
#[derive(Clone, Debug)]
pub struct ModelQuadInput {
    /// Quad corner positions in block space `[0, 1]^3`.
    pub positions: [[f32; 3]; 4],
    /// Normalized sprite UVs `[0, 1]` for each corner.
    pub uvs: [[f32; 2]; 4],
    /// Sprite identifier resolved through [`SpriteSource`].
    pub sprite_id: u32,
    /// Solid, cutout, or translucent pass selection.
    pub layer: QuadLayer,
    /// Optional tint source for this quad.
    pub tint: QuadTint,
    /// If `true`, disables winding culling so both sides of thin/cross quads rasterize.
    pub double_sided: bool,
    /// Optional cull face hint from the baked model.
    pub cull_face: Option<ModelFace>,
}

/// Complete block-state description fed into [`ModelBakery::bake_model`].
#[derive(Clone, Debug)]
pub struct ModelBakeInput {
    /// Baked quads belonging to this block state.
    pub quads: Vec<ModelQuadInput>,
    /// `true` for pure fluid blocks (water, lava, bubble column).
    pub is_fluid: bool,
    /// Fluid surface height in `[0, 1]` (e.g. `14.0 / 16.0` for still water).
    pub fluid_height: f32,
    /// Sprite ID used when synthesizing fluid faces (if `quads` is empty).
    pub fluid_sprite_id: u32,
    /// Tint source used for synthesized fluid faces.
    pub fluid_tint: QuadTint,
    /// For waterlogged blocks: already-baked `model_id` of the contained fluid.
    pub fluid_model_id: u16,
    /// Block light emission (`0..=15`).
    pub light_emission: u8,
    /// Whether this model receives directional shading and ambient occlusion.
    pub has_ao: bool,
    /// Whether adjacent faces of the same model cull each other (glass, water, ice).
    pub culls_same: bool,
    /// Whether this model belongs to the translucent ice family whose members
    /// cull each other's internal faces across adjacent blocks.
    pub is_ice_family: bool,
    /// Optional custom material ID for shader-pack integration.
    pub custom_material_id: u32,
}

impl Default for ModelBakeInput {
    fn default() -> Self {
        Self {
            quads: Vec::new(),
            is_fluid: false,
            fluid_height: 1.0,
            fluid_sprite_id: 0,
            fluid_tint: QuadTint::None,
            fluid_model_id: AIR_MODEL_ID,
            light_emission: 0,
            has_ao: true,
            culls_same: false,
            is_ice_family: false,
            custom_material_id: 0,
        }
    }
}

/// CPU-accessible RGBA8 sprite pixel lookup used during software rasterization.
pub trait SpriteSource {
    /// Returns `(width, height, rgba8_bytes)` for `sprite_id`, or `None` if unavailable.
    fn sprite_rgba(&self, sprite_id: u32) -> Option<(u32, u32, &[u8])>;
}

/// Unpacked per-face metadata extracted from the `16×16` software framebuffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaceMetadata {
    /// `true` if at least one texel was written on this face.
    pub exists: bool,
    /// Tight inclusive texel bounds `[min_u, max_u, min_v, max_v]` in `0..=15`.
    pub bounds: [u8; 4],
    /// Quantized face indentation in `1/64` steps (`0..=62`; `63` decodes as `64/64`).
    pub indent_64: u8,
    /// `true` if alpha-cutout discard should run when sampling this face.
    pub alpha_cutout: bool,
    /// `true` if cutout check is required when greedy-merged with neighbors.
    pub cutout_if_merged: bool,
    /// `0` = none, `1` = partial (LSB of mip-0 alpha), `2` = full.
    pub tint_state: u8,
    /// `true` if this face fully occludes an adjacent full face.
    pub occludes_face: bool,
    /// `true` if this face can be occluded by a neighbor's occluding face.
    pub can_be_occluded: bool,
    /// `true` if lighting should be sampled at the voxel itself rather than its neighbor.
    pub uses_self_lighting: bool,
}

impl FaceMetadata {
    /// Returns `true` if `bounds` spans the full `[0, 15] × [0, 15]` face.
    #[inline]
    pub const fn covers_full_block(self) -> bool {
        self.exists
            && self.bounds[0] == 0
            && self.bounds[1] == 15
            && self.bounds[2] == 0
            && self.bounds[3] == 15
    }

    /// Returns indentation as a normalized float in `[0.0, 1.0]`.
    #[inline]
    pub fn indentation(self) -> f32 {
        decode_indent_64(self.indent_64)
    }

    /// Packs this face metadata into the 32-bit `GpuBlockModel::face_data[f]` word.
    #[inline]
    pub const fn pack(self) -> u32 {
        let mut word = (self.bounds[0] as u32 & 0xF)
            | ((self.bounds[1] as u32 & 0xF) << 4)
            | ((self.bounds[2] as u32 & 0xF) << 8)
            | ((self.bounds[3] as u32 & 0xF) << 12)
            | ((self.indent_64 as u32 & 0x3F) << 16)
            | (((self.tint_state as u32) & 0x3) << 24);
        if self.alpha_cutout {
            word |= FACE_BIT_ALPHA_CUTOUT;
        }
        if self.cutout_if_merged {
            word |= FACE_BIT_CUTOUT_IF_MERGED;
        }
        if self.exists {
            word |= FACE_BIT_EXISTS;
        }
        if self.occludes_face {
            word |= FACE_BIT_OCCLUDES;
        }
        if self.can_be_occluded {
            word |= FACE_BIT_CAN_BE_OCCLUDED;
        }
        if self.uses_self_lighting {
            word |= FACE_BIT_SELF_LIGHT;
        }
        word
    }

    /// Unpacks a `GpuBlockModel::face_data[f]` word back into [`FaceMetadata`].
    #[inline]
    pub const fn unpack(word: u32) -> Self {
        Self {
            bounds: [
                (word & 0xF) as u8,
                ((word >> 4) & 0xF) as u8,
                ((word >> 8) & 0xF) as u8,
                ((word >> 12) & 0xF) as u8,
            ],
            indent_64: ((word >> 16) & 0x3F) as u8,
            alpha_cutout: (word & FACE_BIT_ALPHA_CUTOUT) != 0,
            cutout_if_merged: (word & FACE_BIT_CUTOUT_IF_MERGED) != 0,
            tint_state: ((word >> 24) & 0x3) as u8,
            exists: (word & FACE_BIT_EXISTS) != 0,
            occludes_face: (word & FACE_BIT_OCCLUDES) != 0,
            can_be_occluded: (word & FACE_BIT_CAN_BE_OCCLUDED) != 0,
            uses_self_lighting: (word & FACE_BIT_SELF_LIGHT) != 0,
        }
    }
}

/// Decodes a quantized 6-bit indentation value into `[0.0, 1.0]`.
/// Value `63` decodes as `64 / 64 = 1.0` per specification §5.2.
#[inline]
pub fn decode_indent_64(enc: u8) -> f32 {
    let steps = if enc >= 63 { 64 } else { enc };
    steps as f32 / 64.0
}

/// Exact 64-byte GPU representation of a baked 6-face block model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuBlockModel {
    /// Per-face packed metadata for `[DOWN, UP, NORTH, SOUTH, WEST, EAST]`.
    pub face_data: [u32; MODEL_FACE_COUNT],
    /// Model-wide flags (`MODEL_FLAG_*`), 4-bit `light_emission`, and 16-bit `fluid_model_id`.
    pub flags: u32,
    /// Constant tint (`0xAABBGGRR` / `0x00RRGGBB`) or base index in `biome_color_buffer`.
    pub tint_or_lut_base: u32,
    /// Optional custom material ID for shader-pack integration.
    pub custom_material_id: u32,
    /// Explicit padding to 64 bytes.
    pub pad: [u32; 7],
}

const _: () = assert!(std::mem::size_of::<GpuBlockModel>() == 64);
const _: () = assert!(std::mem::align_of::<GpuBlockModel>() == 4);

impl GpuBlockModel {
    /// Unpacks metadata for `face`.
    #[inline]
    pub const fn face(self, face: ModelFace) -> FaceMetadata {
        FaceMetadata::unpack(self.face_data[face as usize])
    }

    /// Returns `true` if all 6 faces occlude adjacent full faces.
    #[inline]
    pub const fn is_full_occluding(self) -> bool {
        (self.flags & MODEL_FLAG_FULL_OCCLUDING) != 0
    }

    /// Returns `true` if the model contains translucent pixels/quads.
    #[inline]
    pub const fn has_translucency(self) -> bool {
        (self.flags & MODEL_FLAG_IS_TRANSLUCENT) != 0
    }

    /// Returns `true` if any face requires alpha-cutout discard.
    #[inline]
    pub const fn is_cutout(self) -> bool {
        (self.face_data[0]
            | self.face_data[1]
            | self.face_data[2]
            | self.face_data[3]
            | self.face_data[4]
            | self.face_data[5])
            & FACE_BIT_ALPHA_CUTOUT
            != 0
    }

    /// Returns `true` if the model represents a pure fluid.
    #[inline]
    pub const fn is_fluid(self) -> bool {
        (self.flags & MODEL_FLAG_IS_FLUID) != 0
    }

    /// Returns `true` if the model is marked double-sided (cross vegetation or missing opposite pair).
    #[inline]
    pub const fn is_double_sided(self) -> bool {
        (self.flags & MODEL_FLAG_DOUBLE_SIDED) != 0
    }

    /// Returns `true` if the model self-culls against identical neighbors.
    #[inline]
    pub const fn culls_same(self) -> bool {
        (self.flags & MODEL_FLAG_CULLS_SAME) != 0
    }

    /// Returns `true` if the model uses directional shading and ambient occlusion.
    #[inline]
    pub const fn has_ao(self) -> bool {
        (self.flags & MODEL_FLAG_SHADED_AND_AO) != 0
    }

    /// Returns `true` if any face emits light via `self_light`.
    #[inline]
    pub const fn has_self_light(self) -> bool {
        (self.face_data[0]
            | self.face_data[1]
            | self.face_data[2]
            | self.face_data[3]
            | self.face_data[4]
            | self.face_data[5])
            & FACE_BIT_SELF_LIGHT
            != 0
    }

    /// Returns the 4-bit block light emission (`0..=15`).
    #[inline]
    pub const fn light_emission(self) -> u8 {
        ((self.flags >> MODEL_FLAG_LIGHT_SHIFT) & 0xF) as u8
    }

    /// Returns the linked fluid `model_id` for waterlogged blocks (`0` if none).
    #[inline]
    pub const fn fluid_model_id(self) -> u16 {
        (self.flags >> MODEL_FLAG_FLUID_MODEL_SHIFT) as u16
    }

    /// Returns `true` if the model depends on `biome_color_buffer`.
    #[inline]
    pub const fn uses_biome_lut(self) -> bool {
        (self.flags & MODEL_FLAG_USES_BIOME_LUT) != 0
    }
}

/// Finalized mip chain for a single rasterized `16×16` face.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BakedFaceMips {
    /// `16×16` RGBA8 bytes (post-solidify, with partial-tint LSB encoded in alpha bit 0).
    pub mip0: Box<[u8; 16 * 16 * 4]>,
    /// `8×8` RGBA8 bytes (computed before partial-tint LSB injection).
    pub mip1: Box<[u8; 8 * 8 * 4]>,
    /// `4×4` RGBA8 bytes.
    pub mip2: Box<[u8; 4 * 4 * 4]>,
    /// `2×2` RGBA8 bytes.
    pub mip3: Box<[u8; 2 * 2 * 4]>,
}

impl BakedFaceMips {
    /// Empty zeroed mip chain for absent faces.
    pub fn empty() -> Self {
        Self {
            mip0: Box::new([0u8; 16 * 16 * 4]),
            mip1: Box::new([0u8; 8 * 8 * 4]),
            mip2: Box::new([0u8; 4 * 4 * 4]),
            mip3: Box::new([0u8; 2 * 2 * 4]),
        }
    }

    /// Returns `(edge_size, rgba8_bytes)` for `mip` (`0..MODEL_MIP_COUNT`).
    #[inline]
    pub fn level(&self, mip: usize) -> (usize, &[u8]) {
        match mip {
            0 => (16, &*self.mip0),
            1 => (8, &*self.mip1),
            2 => (4, &*self.mip2),
            _ => (2, &*self.mip3),
        }
    }
}

/// CPU-resident baked impostor record stored in [`ModelBakery`].
#[derive(Clone, Debug)]
pub struct BakedImpostorModel {
    /// Exact 64-byte GPU record.
    pub gpu: GpuBlockModel,
    /// Per-face metadata (mirrors `gpu.face_data`).
    pub faces: [FaceMetadata; MODEL_FACE_COUNT],
    /// Finalized 4-level RGBA8 mip chains for all 6 faces.
    pub face_mips: [BakedFaceMips; MODEL_FACE_COUNT],
    /// Biome tint channel if `uses_biome_lut` is set.
    pub biome_channel: Option<BiomeTintChannel>,
    /// Index among biome-dependent models (row index in `biome_color_buffer`).
    pub biome_model_index: Option<u32>,
}

/// Exact deduplication key for [`ModelBakery`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ModelDedupKey {
    face_data: [u32; MODEL_FACE_COUNT],
    flags: u32,
    constant_tint: u32,
    biome_channel: Option<BiomeTintChannel>,
    custom_material_id: u32,
    face_depths: Box<[[u32; MODEL_FACE_PIXELS]; MODEL_FACE_COUNT]>,
    face_mip0: Box<[[u8; MODEL_FACE_PIXELS * 4]; MODEL_FACE_COUNT]>,
}

/// Pure-Rust 6-face block model bakery with exact deduplication, BFS `solidify`,
/// 4-level mip generation, and `biome_color_buffer` construction.
#[derive(Clone, Debug)]
pub struct ModelBakery {
    models: Vec<BakedImpostorModel>,
    dedup: HashMap<ModelDedupKey, u16>,
    biome_dependent_count: u32,
    biome_colors: Vec<u32>,
    biome_count: usize,
}

impl Default for ModelBakery {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelBakery {
    /// Creates a new bakery with `model_id = 0` reserved for `AIR`.
    pub fn new() -> Self {
        let air = BakedImpostorModel {
            gpu: GpuBlockModel::default(),
            faces: [FaceMetadata::default(); MODEL_FACE_COUNT],
            face_mips: std::array::from_fn(|_| BakedFaceMips::empty()),
            biome_channel: None,
            biome_model_index: None,
        };
        Self {
            models: vec![air],
            dedup: HashMap::new(),
            biome_dependent_count: 0,
            biome_colors: vec![0xFFFF_FFFF],
            biome_count: 1,
        }
    }

    /// Number of unique baked models (including reserved air at index `0`).
    #[inline]
    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    /// Returns all baked models indexed by `model_id`.
    #[inline]
    pub fn models(&self) -> &[BakedImpostorModel] {
        &self.models
    }

    /// Returns a single baked model by `model_id`.
    #[inline]
    pub fn model(&self, model_id: u16) -> Option<&BakedImpostorModel> {
        self.models.get(model_id as usize)
    }

    /// Returns all 64-byte [`GpuBlockModel`] records ready for SSBO upload.
    pub fn gpu_models(&self) -> Vec<GpuBlockModel> {
        self.models.iter().map(|m| m.gpu).collect()
    }

    /// Returns the number of biome-dependent models allocated in `biome_color_buffer`.
    #[inline]
    pub fn biome_dependent_count(&self) -> u32 {
        self.biome_dependent_count
    }

    /// Returns the current flat `biome_color_buffer` (`RGBA8` packed `u32`).
    #[inline]
    pub fn biome_color_buffer(&self) -> &[u32] {
        &self.biome_colors
    }

    /// Clears all baked models back to the empty air-only state (e.g. on resource-pack reload).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Bakes `input` across all 6 orthographic faces, runs BFS `solidify` and
    /// mip generation, encodes partial-tint LSB at mip 0, and deduplicates into a
    /// compact `model_id: u16`.
    ///
    /// Returns `AIR_MODEL_ID` (`0`) if no face produces any pixels, or saturates
    /// cleanly to the last allocated ID if `MAX_MODEL_COUNT` is reached.
    pub fn bake_model<S: SpriteSource>(&mut self, input: &ModelBakeInput, sprites: &S) -> u16 {
        let mut owned_fluid_quads;
        let quads: &[ModelQuadInput] = if input.is_fluid && input.quads.is_empty() {
            owned_fluid_quads = synthesize_fluid_quads(
                input.fluid_height.clamp(1.0 / 16.0, 1.0),
                input.fluid_sprite_id,
                input.fluid_tint,
            );
            // Fluid quads are generated with outward winding for all 6 faces.
            for q in &mut owned_fluid_quads {
                q.double_sided = false;
            }
            &owned_fluid_quads
        } else {
            &input.quads
        };

        if quads.is_empty() {
            return AIR_MODEL_ID;
        }

        let mut model_tint = QuadTint::None;
        let mut any_translucent_quad = input.is_fluid;
        let mut any_cutout_quad = false;
        let mut any_double_sided_quad = false;
        for q in quads {
            if matches!(q.layer, QuadLayer::Translucent) {
                any_translucent_quad = true;
            }
            if matches!(q.layer, QuadLayer::Cutout) {
                any_cutout_quad = true;
            }
            if q.double_sided {
                any_double_sided_quad = true;
            }
            if model_tint == QuadTint::None && q.tint != QuadTint::None {
                model_tint = q.tint;
            }
        }

        let mut faces = [FaceMetadata::default(); MODEL_FACE_COUNT];
        let mut face_mips: [BakedFaceMips; MODEL_FACE_COUNT] =
            std::array::from_fn(|_| BakedFaceMips::empty());
        let mut face_depths = Box::new([[0x00FF_FFFFu32; MODEL_FACE_PIXELS]; MODEL_FACE_COUNT]);
        let mut face_mip0 = Box::new([[0u8; MODEL_FACE_PIXELS * 4]; MODEL_FACE_COUNT]);
        let mut any_face = false;
        let mut any_translucent_pixel = false;

        for face in ModelFace::ALL {
            let fi = face as usize;
            let fb = rasterize_face(face, quads, sprites, input.is_fluid);
            let mut written_count = 0usize;
            let mut tinted_count = 0usize;
            let mut min_u = MODEL_TEX_SIZE;
            let mut max_u = 0usize;
            let mut min_v = MODEL_TEX_SIZE;
            let mut max_v = 0usize;
            let mut depth_sum = 0.0f64;
            let mut depth_min = 0x00FF_FFFFu32;
            let mut rgba_raw = [0u8; MODEL_FACE_PIXELS * 4];
            let mut tint_mask = [false; MODEL_FACE_PIXELS];
            let mut face_has_translucent = input.is_fluid;
            let mut face_has_cutout = false;
            let mut face_any_alpha_zero = false;

            for py in 0..MODEL_TEX_SIZE {
                for px in 0..MODEL_TEX_SIZE {
                    let idx = py * MODEL_TEX_SIZE + px;
                    let cell = fb[idx];
                    let depth = ((cell >> 40) & 0x00FF_FFFF) as u32;
                    let tinted = ((cell >> 39) & 1) != 0;
                    let stencil = ((cell >> 32) & 0x7F) as u8;
                    let r = (cell & 0xFF) as u8;
                    let g = ((cell >> 8) & 0xFF) as u8;
                    let b = ((cell >> 16) & 0xFF) as u8;
                    let mut a = ((cell >> 24) & 0xFF) as u8;
                    // Preserve translucent appearance for pure water-like fluids whose
                    // pack sprite stores opaque alpha=255 (unless lava/emissive).
                    if input.is_fluid && input.light_emission == 0 && stencil > 0 && a == 255 {
                        a = 184;
                    }

                    face_depths[fi][idx] = depth;
                    rgba_raw[idx * 4] = r;
                    rgba_raw[idx * 4 + 1] = g;
                    rgba_raw[idx * 4 + 2] = b;
                    rgba_raw[idx * 4 + 3] = a;

                    if stencil > 0 && a > 0 {
                        written_count += 1;
                        if tinted {
                            tinted_count += 1;
                            tint_mask[idx] = true;
                        }
                        min_u = min_u.min(px);
                        max_u = max_u.max(px);
                        min_v = min_v.min(py);
                        max_v = max_v.max(py);
                        depth_sum += depth as f64 / 0x00FF_FFFFu32 as f64;
                        depth_min = depth_min.min(depth);
                        if a < 255 && !any_cutout_quad {
                            face_has_translucent = true;
                        }
                        if any_cutout_quad && a < 255 {
                            face_has_cutout = true;
                        }
                    } else {
                        face_any_alpha_zero = true;
                    }
                }
            }

            if any_cutout_quad && face_any_alpha_zero {
                face_has_cutout = true;
            }

            if written_count == 0 {
                continue;
            }
            any_face = true;

            let is_translucent = any_translucent_quad || face_has_translucent;
            if is_translucent {
                any_translucent_pixel = true;
            }

            let bounds_area = ((max_u - min_u + 1) * (max_v - min_v + 1)) as f32;
            let coverage = written_count as f32 / MODEL_FACE_PIXELS as f32;
            let bounds_fill = written_count as f32 / bounds_area.max(1.0);
            let alpha_cutout = !is_translucent && (face_has_cutout || bounds_fill < 0.90);
            let covers_full = min_u == 0 && max_u == 15 && min_v == 0 && max_v == 15;
            let cutout_if_merged = alpha_cutout || !covers_full;

            let indentation = if !alpha_cutout && !is_translucent {
                (depth_sum / written_count as f64) as f32
            } else {
                depth_min as f32 / 0x00FF_FFFFu32 as f32
            };
            let indent_64 = (indentation * 64.0).round().clamp(0.0, 62.0) as u8;
            let occludes_face =
                !is_translucent && !alpha_cutout && indentation < 0.1 && coverage > 0.90;
            let can_be_occluded = indentation < 0.3;
            // Ice is alpha-blended only so the sprite keeps its vanilla
            // translucency; its faces are still lit by the adjacent air/water,
            // like any opaque terrain cube. Self-lighting would instead take
            // the ice voxel's own skylight, which has already lost one level per
            // voxel of ice depth and reaches zero inside tall/stacked icebergs,
            // turning exposed ice walls into near-black holes.
            let uses_self_lighting =
                indentation > 0.01 || (is_translucent && !input.is_ice_family);

            let tint_state = if tinted_count == 0 {
                TINT_STATE_NONE
            } else if tinted_count < written_count {
                TINT_STATE_PARTIAL
            } else {
                TINT_STATE_FULL
            };

            faces[fi] = FaceMetadata {
                exists: true,
                bounds: [min_u as u8, max_u as u8, min_v as u8, max_v as u8],
                indent_64,
                alpha_cutout,
                cutout_if_merged,
                tint_state,
                occludes_face,
                can_be_occluded,
                uses_self_lighting,
            };

            // Step 1: BFS color dilation into transparent texels before mip generation.
            solidify_face(&mut rgba_raw);

            // Step 2: Generate mip1..=mip3 BEFORE injecting partial-tint LSB into mip 0.
            let mip1 = downsample_rgba(&rgba_raw, 16);
            let mip2 = downsample_rgba(&mip1, 8);
            let mip3 = downsample_rgba(&mip2, 4);

            // Step 3: Encode partial-tint mask in LSB of mip-0 alpha ONLY.
            if tint_state == TINT_STATE_PARTIAL {
                for idx in 0..MODEL_FACE_PIXELS {
                    let a = &mut rgba_raw[idx * 4 + 3];
                    if tint_mask[idx] {
                        *a |= 1;
                    } else {
                        *a &= !1;
                    }
                }
            }

            face_mip0[fi] = rgba_raw;
            face_mips[fi] = BakedFaceMips {
                mip0: Box::new(rgba_raw),
                mip1: Box::new(mip1.try_into().expect("8x8x4")),
                mip2: Box::new(mip2.try_into().expect("4x4x4")),
                mip3: Box::new(mip3.try_into().expect("2x2x4")),
            };
        }

        if !any_face {
            return AIR_MODEL_ID;
        }

        let face_data = std::array::from_fn(|i| faces[i].pack());
        let full_occluding = faces.iter().all(|f| f.occludes_face);
        // Only mark models double-sided when explicitly tagged as cross/double-sided
        // geometry (not merely because one face pair happens to be absent or uncullable).
        let double_sided = any_double_sided_quad;
        let is_translucent = any_translucent_quad || any_translucent_pixel;

        let (constant_tint, biome_channel) = match model_tint {
            QuadTint::None => (0u32, None),
            QuadTint::Constant(rgb) => (rgb & 0x00FF_FFFF, None),
            QuadTint::Biome(ch) => (0u32, Some(ch)),
        };

        let mut flags = 0u32;
        if model_tint != QuadTint::None {
            flags |= MODEL_FLAG_HAS_TINT;
        }
        if biome_channel.is_some() {
            flags |= MODEL_FLAG_USES_BIOME_LUT;
        }
        if is_translucent {
            flags |= MODEL_FLAG_IS_TRANSLUCENT;
        }
        if input.has_ao {
            flags |= MODEL_FLAG_SHADED_AND_AO;
        }
        if input.is_fluid {
            flags |= MODEL_FLAG_IS_FLUID;
        }
        if full_occluding {
            flags |= MODEL_FLAG_FULL_OCCLUDING;
        }
        if double_sided {
            flags |= MODEL_FLAG_DOUBLE_SIDED;
        }
        if input.culls_same || input.is_fluid {
            flags |= MODEL_FLAG_CULLS_SAME;
        }
        if input.is_ice_family {
            flags |= MODEL_FLAG_IS_ICE_FAMILY;
        }
        flags |= (u32::from(input.light_emission) & 0xF) << MODEL_FLAG_LIGHT_SHIFT;
        flags |= u32::from(input.fluid_model_id) << MODEL_FLAG_FLUID_MODEL_SHIFT;

        let key = ModelDedupKey {
            face_data,
            flags,
            constant_tint,
            biome_channel,
            custom_material_id: input.custom_material_id,
            face_depths,
            face_mip0,
        };

        if let Some(&existing) = self.dedup.get(&key) {
            return existing;
        }
        if self.models.len() >= MAX_MODEL_COUNT {
            return (self.models.len() - 1) as u16;
        }

        let model_id = self.models.len() as u16;
        let biome_model_index = biome_channel.map(|_| {
            let idx = self.biome_dependent_count;
            self.biome_dependent_count += 1;
            idx
        });
        let tint_or_lut_base = match biome_model_index {
            Some(row) => row * self.biome_count as u32,
            None => constant_tint,
        };

        let gpu = GpuBlockModel {
            face_data,
            flags,
            tint_or_lut_base,
            custom_material_id: input.custom_material_id,
            pad: [0; 7],
        };

        self.models.push(BakedImpostorModel {
            gpu,
            faces,
            face_mips,
            biome_channel,
            biome_model_index,
        });
        self.dedup.insert(key, model_id);
        model_id
    }

    /// Rebuilds the flat `biome_color_buffer` (`[biome_dep_idx * biome_count + biome_id]`)
    /// in packed `RGBA8` (`R | (G << 8) | (B << 16) | (0xFF << 24)`) format and updates
    /// `tint_or_lut_base` on all biome-dependent models.
    ///
    /// Each entry in `biome_rgb_table` is `[grass, foliage, dry_foliage, water]` as `0x00RRGGBB`.
    pub fn rebuild_biome_colors(&mut self, biome_rgb_table: &[[u32; 4]]) -> &[u32] {
        let biome_count = biome_rgb_table.len().max(1);
        self.biome_count = biome_count;
        let row_count = self.biome_dependent_count as usize;
        if row_count == 0 {
            self.biome_colors = vec![0xFFFF_FFFF];
            return &self.biome_colors;
        }

        let mut buf = vec![0xFFFF_FFFFu32; row_count * biome_count];
        for model in &mut self.models {
            let (Some(row), Some(channel)) = (model.biome_model_index, model.biome_channel) else {
                continue;
            };
            let base = row as usize * biome_count;
            model.gpu.tint_or_lut_base = base as u32;
            let ch = channel as usize;
            for (biome_id, entry) in biome_rgb_table.iter().enumerate() {
                let rgb = entry[ch];
                let r = (rgb >> 16) & 0xFF;
                let g = (rgb >> 8) & 0xFF;
                let b = rgb & 0xFF;
                buf[base + biome_id] = r | (g << 8) | (b << 16) | (0xFF << 24);
            }
        }
        self.biome_colors = buf;
        &self.biome_colors
    }

    /// Packs a single `Texture2DArray` layer at `mip` (`0..MODEL_MIP_COUNT`) as tight RGBA8 bytes.
    pub fn pack_layer_mip(&self, packing: AtlasPacking, layer: u32, mip: usize) -> Vec<u8> {
        let (lw, lh) = packing.layer_size(mip);
        let lw = lw as usize;
        let lh = lh as usize;
        let mut out = vec![0u8; lw * lh * 4];

        let (start_id, end_id) = match packing {
            AtlasPacking::PerModel => {
                let id = layer as usize;
                (id, (id + 1).min(self.models.len()))
            }
            AtlasPacking::Grid8x4 => {
                let start = layer as usize * GRID_MODELS_PER_LAYER;
                (
                    start,
                    (start + GRID_MODELS_PER_LAYER).min(self.models.len()),
                )
            }
        };

        for id in start_id..end_id {
            let model = &self.models[id];
            for face in ModelFace::ALL {
                let (_, ox0, oy0) = packing.face_origin_mip0(id as u16, face);
                let ox = ox0 >> mip;
                let oy = oy0 >> mip;
                let (edge, src) = model.face_mips[face as usize].level(mip);
                for row in 0..edge {
                    let dst_off = ((oy + row) * lw + ox) * 4;
                    let src_off = row * edge * 4;
                    let len = edge * 4;
                    out[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
                }
            }
        }
        out
    }
}

/// Multi-source 4-neighbor BFS color dilation (`solidify`) into transparent texels.
///
/// Copies RGB from the nearest pixel with `alpha > 0` while preserving `alpha = 0`,
/// eliminating dark borders when hardware/software filtering or mipmapping cutout faces.
pub fn solidify_face(rgba: &mut [u8; MODEL_FACE_PIXELS * 4]) {
    let mut visited = [false; MODEL_FACE_PIXELS];
    let mut queue = VecDeque::with_capacity(MODEL_FACE_PIXELS);

    for idx in 0..MODEL_FACE_PIXELS {
        if rgba[idx * 4 + 3] > 0 {
            visited[idx] = true;
            queue.push_back(idx);
        }
    }
    if queue.is_empty() {
        return;
    }

    const DIRS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(idx) = queue.pop_front() {
        let x = (idx % MODEL_TEX_SIZE) as i32;
        let y = (idx / MODEL_TEX_SIZE) as i32;
        let sr = rgba[idx * 4];
        let sg = rgba[idx * 4 + 1];
        let sb = rgba[idx * 4 + 2];

        for (dx, dy) in DIRS {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= MODEL_TEX_SIZE as i32 || ny >= MODEL_TEX_SIZE as i32 {
                continue;
            }
            let nidx = ny as usize * MODEL_TEX_SIZE + nx as usize;
            if visited[nidx] {
                continue;
            }
            visited[nidx] = true;
            rgba[nidx * 4] = sr;
            rgba[nidx * 4 + 1] = sg;
            rgba[nidx * 4 + 2] = sb;
            // Preserve transparent alpha = 0.
            rgba[nidx * 4 + 3] = 0;
            queue.push_back(nidx);
        }
    }
}

/// Generates a half-resolution mip level from `src` (`edge × edge` RGBA8).
///
/// RGB uses alpha-weighted averaging when any child has `alpha > 0`; when all four
/// children are transparent, it averages their BFS-solidified RGB so fringes never darken.
fn downsample_rgba(src: &[u8], edge: usize) -> Vec<u8> {
    let dst_edge = edge / 2;
    let mut dst = vec![0u8; dst_edge * dst_edge * 4];
    for dy in 0..dst_edge {
        for dx in 0..dst_edge {
            let mut r_w = 0u32;
            let mut g_w = 0u32;
            let mut b_w = 0u32;
            let mut r_s = 0u32;
            let mut g_s = 0u32;
            let mut b_s = 0u32;
            let mut a_sum = 0u32;
            for sy in 0..2 {
                for sx in 0..2 {
                    let sidx = ((dy * 2 + sy) * edge + (dx * 2 + sx)) * 4;
                    let r = u32::from(src[sidx]);
                    let g = u32::from(src[sidx + 1]);
                    let b = u32::from(src[sidx + 2]);
                    let a = u32::from(src[sidx + 3]);
                    r_w += r * a;
                    g_w += g * a;
                    b_w += b * a;
                    r_s += r;
                    g_s += g;
                    b_s += b;
                    a_sum += a;
                }
            }
            let didx = (dy * dst_edge + dx) * 4;
            if let Some(denom) = std::num::NonZeroU32::new(a_sum) {
                dst[didx] = (r_w / denom) as u8;
                dst[didx + 1] = (g_w / denom) as u8;
                dst[didx + 2] = (b_w / denom) as u8;
            } else {
                dst[didx] = (r_s / 4) as u8;
                dst[didx + 1] = (g_s / 4) as u8;
                dst[didx + 2] = (b_s / 4) as u8;
            }
            dst[didx + 3] = (a_sum / 4) as u8;
        }
    }
    dst
}

fn synthesize_fluid_quads(height: f32, sprite_id: u32, tint: QuadTint) -> Vec<ModelQuadInput> {
    let h = height;
    let make = |positions: [[f32; 3]; 4], cull_face: ModelFace| ModelQuadInput {
        positions,
        uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        sprite_id,
        layer: QuadLayer::Translucent,
        tint,
        double_sided: false,
        cull_face: Some(cull_face),
    };
    vec![
        // Down (-Y)
        make(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
            ],
            ModelFace::Down,
        ),
        // Up (+Y)
        make(
            [[0.0, h, 0.0], [0.0, h, 1.0], [1.0, h, 1.0], [1.0, h, 0.0]],
            ModelFace::Up,
        ),
        // North (-Z)
        make(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, h, 0.0],
                [1.0, h, 0.0],
            ],
            ModelFace::North,
        ),
        // South (+Z)
        make(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, h, 1.0],
                [0.0, h, 1.0],
            ],
            ModelFace::South,
        ),
        // West (-X)
        make(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, h, 1.0],
                [0.0, h, 0.0],
            ],
            ModelFace::West,
        ),
        // East (+X)
        make(
            [
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, h, 0.0],
                [1.0, h, 1.0],
            ],
            ModelFace::East,
        ),
    ]
}

/// Software framebuffer cell encoding:
/// `[63..40]` 24-bit depth | `[39]` tinted bit | `[38..32]` 7-bit write count | `[31..0]` RGBA8
const CLEAR_CELL: u64 = 0x00FF_FFFFu64 << 40;

#[inline]
fn sample_sprite_nearest(data: &[u8], w: u32, h: u32, u: f32, v: f32) -> [u8; 4] {
    if w == 0 || h == 0 || data.len() < (w as usize * h as usize * 4) {
        return [255, 0, 255, 255];
    }
    let uw = u.rem_euclid(1.0);
    let vw = v.rem_euclid(1.0);
    // Avoid wrapping 1.0 back to 0.0 on exact edge samples inside [0, 1].
    let u_clamped = if (u - 1.0).abs() < 1e-5 { 0.9999 } else { uw };
    let v_clamped = if (v - 1.0).abs() < 1e-5 { 0.9999 } else { vw };
    let px = ((u_clamped * w as f32).floor() as usize).min(w as usize - 1);
    let py = ((v_clamped * h as f32).floor() as usize).min(h as usize - 1);
    let off = (py * w as usize + px) * 4;
    [data[off], data[off + 1], data[off + 2], data[off + 3]]
}

#[inline]
fn edge_fn(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

#[inline]
fn blend_over(dst: [u8; 4], src: [u8; 4]) -> [u8; 4] {
    let sa = src[3] as f32 / 255.0;
    let da = dst[3] as f32 / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0, 0, 0, 0];
    }
    let inv = 1.0 / out_a;
    let r = (src[0] as f32 * sa + dst[0] as f32 * da * (1.0 - sa)) * inv;
    let g = (src[1] as f32 * sa + dst[1] as f32 * da * (1.0 - sa)) * inv;
    let b = (src[2] as f32 * sa + dst[2] as f32 * da * (1.0 - sa)) * inv;
    [
        r.round().clamp(0.0, 255.0) as u8,
        g.round().clamp(0.0, 255.0) as u8,
        b.round().clamp(0.0, 255.0) as u8,
        (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

fn rasterize_face<S: SpriteSource>(
    face: ModelFace,
    quads: &[ModelQuadInput],
    sprites: &S,
    is_fluid: bool,
) -> [u64; MODEL_FACE_PIXELS] {
    let mut fb = [CLEAR_CELL; MODEL_FACE_PIXELS];

    // Pass 1: opaque & cutout quads; Pass 2: translucent quads.
    for pass in 0..2 {
        for q in quads {
            let is_trans_quad = matches!(q.layer, QuadLayer::Translucent);
            if (pass == 0 && is_trans_quad) || (pass == 1 && !is_trans_quad) {
                continue;
            }
            // For pure fluid faces, simulate air neighbor only on `face`.
            if is_fluid
                && let Some(cf) = q.cull_face
                && cf != face
            {
                continue;
            }

            let Some((sw, sh, rgba)) = sprites.sprite_rgba(q.sprite_id) else {
                continue;
            };
            let proj: [[f32; 3]; 4] = q.positions.map(|p| face.project(p));
            let is_tinted = q.tint != QuadTint::None;
            let is_cutout = matches!(q.layer, QuadLayer::Cutout);

            for tri in [[0usize, 1, 2], [0, 2, 3]] {
                let p0 = [proj[tri[0]][0], proj[tri[0]][1]];
                let p1 = [proj[tri[1]][0], proj[tri[1]][1]];
                let p2 = [proj[tri[2]][0], proj[tri[2]][1]];
                let d0 = proj[tri[0]][2];
                let d1 = proj[tri[1]][2];
                let d2 = proj[tri[2]][2];
                let uv0 = q.uvs[tri[0]];
                let uv1 = q.uvs[tri[1]];
                let uv2 = q.uvs[tri[2]];

                let area = edge_fn(p0, p1, p2);
                if area.abs() < 1e-6 {
                    continue;
                }
                // Outward-facing triangles in right-handed (u, v, d) with v pointing down
                // have negative signed area when facing the camera. Accept either sign for
                // double-sided quads or when winding was specified CW.
                let accept_any = q.double_sided;
                if !accept_any && area > 0.0 {
                    // Check if any quad is actually facing this side via cull_face match.
                    if q.cull_face != Some(face) {
                        continue;
                    }
                }
                let sign = if area < 0.0 { -1.0 } else { 1.0 };
                let inv_area = 1.0 / (area * sign);

                let min_x = (p0[0].min(p1[0]).min(p2[0]) * MODEL_TEX_SIZE as f32)
                    .floor()
                    .clamp(0.0, (MODEL_TEX_SIZE - 1) as f32) as usize;
                let max_x = (p0[0].max(p1[0]).max(p2[0]) * MODEL_TEX_SIZE as f32)
                    .ceil()
                    .clamp(0.0, (MODEL_TEX_SIZE - 1) as f32) as usize;
                let min_y = (p0[1].min(p1[1]).min(p2[1]) * MODEL_TEX_SIZE as f32)
                    .floor()
                    .clamp(0.0, (MODEL_TEX_SIZE - 1) as f32) as usize;
                let max_y = (p0[1].max(p1[1]).max(p2[1]) * MODEL_TEX_SIZE as f32)
                    .ceil()
                    .clamp(0.0, (MODEL_TEX_SIZE - 1) as f32) as usize;

                for py in min_y..=max_y {
                    let cy = (py as f32 + 0.5) / MODEL_TEX_SIZE as f32;
                    for px in min_x..=max_x {
                        let cx = (px as f32 + 0.5) / MODEL_TEX_SIZE as f32;
                        let p = [cx, cy];
                        let w0 = edge_fn(p1, p2, p) * sign;
                        let w1 = edge_fn(p2, p0, p) * sign;
                        let w2 = edge_fn(p0, p1, p) * sign;
                        const EPS: f32 = -1e-4;
                        if w0 < EPS || w1 < EPS || w2 < EPS {
                            continue;
                        }
                        let b0 = (w0 * inv_area).clamp(0.0, 1.0);
                        let b1 = (w1 * inv_area).clamp(0.0, 1.0);
                        let b2 = (w2 * inv_area).clamp(0.0, 1.0);
                        let depth_f = (b0 * d0 + b1 * d1 + b2 * d2).clamp(0.0, 1.0);
                        let depth_u24 = (depth_f * 0x00FF_FFFFu32 as f32).round() as u32;

                        let u = b0 * uv0[0] + b1 * uv1[0] + b2 * uv2[0];
                        let v = b0 * uv0[1] + b1 * uv1[1] + b2 * uv2[1];
                        let src = sample_sprite_nearest(rgba, sw, sh, u, v);

                        // Skip transparent pixels on cutout quads and overlays so underlying
                        // opaque layers (e.g. grass block side dirt) remain intact.
                        if src[3] == 0 && (is_cutout || is_trans_quad || pass == 0) {
                            continue;
                        }

                        let idx = py * MODEL_TEX_SIZE + px;
                        let old = fb[idx];
                        let old_depth = ((old >> 40) & 0x00FF_FFFF) as u32;
                        let old_stencil = ((old >> 32) & 0x7F) as u8;

                        // `<=` lets coplanar overlays (grass side overlay) paint over base dirt.
                        if depth_u24 > old_depth {
                            continue;
                        }

                        let out_rgba = if pass == 1 && old_stencil > 0 {
                            let dst = [
                                (old & 0xFF) as u8,
                                ((old >> 8) & 0xFF) as u8,
                                ((old >> 16) & 0xFF) as u8,
                                ((old >> 24) & 0xFF) as u8,
                            ];
                            blend_over(dst, src)
                        } else {
                            src
                        };

                        let new_stencil = old_stencil.saturating_add(1).min(127);
                        let tinted_bit = if is_tinted { 1u64 } else { 0u64 };
                        let packed_rgba = u64::from(out_rgba[0])
                            | (u64::from(out_rgba[1]) << 8)
                            | (u64::from(out_rgba[2]) << 16)
                            | (u64::from(out_rgba[3]) << 24);
                        fb[idx] = (u64::from(depth_u24) << 40)
                            | (tinted_bit << 39)
                            | (u64::from(new_stencil) << 32)
                            | packed_rgba;
                    }
                }
            }
        }
    }

    fb
}

/// Simple slice-backed [`SpriteSource`] for tests and pre-extracted sprite tables.
#[derive(Clone, Debug, Default)]
pub struct VecSpriteSource {
    sprites: Vec<(u32, u32, Vec<u8>)>,
}

impl VecSpriteSource {
    /// Creates an empty sprite source.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an RGBA8 sprite and returns its `sprite_id`.
    pub fn add(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> u32 {
        debug_assert_eq!(rgba.len(), width as usize * height as usize * 4);
        let id = self.sprites.len() as u32;
        self.sprites.push((width, height, rgba));
        id
    }
}

impl SpriteSource for VecSpriteSource {
    fn sprite_rgba(&self, sprite_id: u32) -> Option<(u32, u32, &[u8])> {
        let (w, h, data) = self.sprites.get(sprite_id as usize)?;
        Some((*w, *h, data.as_slice()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_sprite(color: [u8; 4]) -> Vec<u8> {
        color.into_iter().cycle().take(16 * 16 * 4).collect()
    }

    fn box_quads(
        min: [f32; 3],
        max: [f32; 3],
        sprite_id: u32,
        layer: QuadLayer,
        tint: QuadTint,
    ) -> Vec<ModelQuadInput> {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let make = |positions: [[f32; 3]; 4], cull: ModelFace| ModelQuadInput {
            positions,
            uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            sprite_id,
            layer,
            tint,
            double_sided: false,
            cull_face: Some(cull),
        };
        vec![
            make(
                [[x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1]],
                ModelFace::Down,
            ),
            make(
                [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
                ModelFace::Up,
            ),
            make(
                [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
                ModelFace::North,
            ),
            make(
                [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                ModelFace::South,
            ),
            make(
                [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                ModelFace::West,
            ),
            make(
                [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
                ModelFace::East,
            ),
        ]
    }

    #[test]
    fn gpu_block_model_size_and_alignment() {
        assert_eq!(std::mem::size_of::<GpuBlockModel>(), 64);
        assert_eq!(std::mem::align_of::<GpuBlockModel>(), 4);
    }

    #[test]
    fn golden_full_opaque_cube() {
        let mut sprites = VecSpriteSource::new();
        let stone = sprites.add(16, 16, solid_sprite([128, 128, 128, 255]));
        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    stone,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                ..Default::default()
            },
            &sprites,
        );
        assert_ne!(id, AIR_MODEL_ID);
        let m = bakery.model(id).unwrap();
        assert!(m.gpu.is_full_occluding());
        assert!(!m.gpu.has_translucency());
        assert!(!m.gpu.is_cutout());
        assert!(!m.gpu.is_fluid());
        for f in ModelFace::ALL {
            let fm = m.faces[f as usize];
            assert!(fm.exists, "face {f:?} must exist");
            assert_eq!(fm.bounds, [0, 15, 0, 15], "face {f:?} full bounds");
            assert_eq!(fm.indent_64, 0, "face {f:?} zero indentation");
            assert!(fm.occludes_face);
            assert!(fm.can_be_occluded);
            assert!(!fm.uses_self_lighting);
            assert_eq!(fm.tint_state, TINT_STATE_NONE);
            // Pack/unpack round-trip.
            assert_eq!(FaceMetadata::unpack(fm.pack()), fm);
        }
    }

    #[test]
    fn golden_bottom_slab() {
        let mut sprites = VecSpriteSource::new();
        let oak = sprites.add(16, 16, solid_sprite([180, 140, 90, 255]));
        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 0.5, 1.0],
                    oak,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                ..Default::default()
            },
            &sprites,
        );
        let m = bakery.model(id).unwrap();
        assert!(!m.gpu.is_full_occluding());
        // Top face is pushed down halfway -> 32/64 = 0.5.
        let up = m.faces[ModelFace::Up as usize];
        assert!(up.exists);
        assert_eq!(up.bounds, [0, 15, 0, 15]);
        assert_eq!(up.indent_64, 32);
        assert!(!up.occludes_face);
        assert!(up.uses_self_lighting);
        // Bottom face sits on y=0.
        let down = m.faces[ModelFace::Down as usize];
        assert_eq!(down.indent_64, 0);
        assert!(down.occludes_face);
        // Side faces span lower half (v in 8..=15 since v=0 is top y=1).
        for side in [
            ModelFace::North,
            ModelFace::South,
            ModelFace::West,
            ModelFace::East,
        ] {
            let s = m.faces[side as usize];
            assert!(s.exists);
            assert_eq!(s.bounds, [0, 15, 8, 15], "side {side:?} half-height bounds");
            assert_eq!(s.indent_64, 0);
            assert!(!s.occludes_face);
        }
    }

    #[test]
    fn golden_water_fluid() {
        let mut sprites = VecSpriteSource::new();
        let water = sprites.add(16, 16, solid_sprite([60, 120, 220, 180]));
        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                is_fluid: true,
                fluid_height: 14.0 / 16.0,
                fluid_sprite_id: water,
                fluid_tint: QuadTint::Biome(BiomeTintChannel::Water),
                ..Default::default()
            },
            &sprites,
        );
        let m = bakery.model(id).unwrap();
        assert!(m.gpu.is_fluid());
        assert!(m.gpu.has_translucency());
        assert!(m.gpu.culls_same());
        assert!(m.gpu.uses_biome_lut());
        assert!(!m.gpu.is_full_occluding());
        // Water top is 2/16 down = 8/64.
        let up = m.faces[ModelFace::Up as usize];
        assert!(up.exists);
        assert_eq!(up.indent_64, 8);
        assert_eq!(up.tint_state, TINT_STATE_FULL);
        assert!(up.uses_self_lighting);
    }

    #[test]
    fn golden_cutout_leaves_solidify_eliminates_black_fringe() {
        let mut pixels = vec![0u8; 16 * 16 * 4];
        // Checkerboard leaf pixels: green opaque + transparent holes with BLACK rgb (0,0,0,0).
        for y in 0..16 {
            for x in 0..16 {
                let off = (y * 16 + x) * 4;
                if (x + y) % 2 == 0 {
                    pixels[off] = 64;
                    pixels[off + 1] = 160;
                    pixels[off + 2] = 48;
                    pixels[off + 3] = 255;
                }
            }
        }
        let mut sprites = VecSpriteSource::new();
        let leaves = sprites.add(16, 16, pixels);
        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    leaves,
                    QuadLayer::Cutout,
                    QuadTint::Biome(BiomeTintChannel::Foliage),
                ),
                ..Default::default()
            },
            &sprites,
        );
        let m = bakery.model(id).unwrap();
        assert!(m.gpu.is_cutout());
        assert!(!m.gpu.is_full_occluding());
        let mip0 = &m.face_mips[ModelFace::North as usize].mip0;
        for px in mip0.as_chunks::<4>().0 {
            // Every pixel (even transparent ones!) must have non-black RGB after BFS solidify.
            assert_eq!(
                [px[0], px[1], px[2]],
                [64, 160, 48],
                "solidify must dilate leaf RGB"
            );
        }
        // Every mip level 1..=3 must also retain exact non-black green RGB.
        for mip in 1..MODEL_MIP_COUNT {
            let (_, data) = m.face_mips[ModelFace::North as usize].level(mip);
            for px in data.as_chunks::<4>().0 {
                assert!(
                    px[1] >= 150 && px[0] >= 55 && px[2] >= 40,
                    "mip {mip} must have no dark fringe, got {px:?}"
                );
            }
        }
    }

    #[test]
    fn golden_grass_block_side_partial_tint_lsb() {
        let mut dirt_rgba = solid_sprite([134, 96, 67, 255]);
        // Ensure even alpha so untinted dirt starts with LSB = 0 (254 or 255 -> cleared to 254).
        for px in dirt_rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut overlay_rgba = vec![0u8; 16 * 16 * 4];
        // Top 4 rows (y = 0..4) are opaque grass overlay; rest transparent.
        for y in 0..4 {
            for x in 0..16 {
                let off = (y * 16 + x) * 4;
                overlay_rgba[off] = 140;
                overlay_rgba[off + 1] = 140;
                overlay_rgba[off + 2] = 140;
                overlay_rgba[off + 3] = 254; // even before LSB injection!
            }
        }
        let mut sprites = VecSpriteSource::new();
        let dirt = sprites.add(16, 16, dirt_rgba);
        let overlay = sprites.add(16, 16, overlay_rgba);

        let mut quads = box_quads(
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            dirt,
            QuadLayer::Solid,
            QuadTint::None,
        );
        // Add tinted grass overlay on South (+Z) face at the exact same plane z = 1.0.
        quads.push(ModelQuadInput {
            positions: [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            sprite_id: overlay,
            layer: QuadLayer::Cutout,
            tint: QuadTint::Biome(BiomeTintChannel::Grass),
            double_sided: false,
            cull_face: Some(ModelFace::South),
        });

        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                quads,
                ..Default::default()
            },
            &sprites,
        );
        let m = bakery.model(id).unwrap();
        let south = m.faces[ModelFace::South as usize];
        assert_eq!(south.tint_state, TINT_STATE_PARTIAL);
        // North face has only untinted dirt.
        assert_eq!(
            m.faces[ModelFace::North as usize].tint_state,
            TINT_STATE_NONE
        );

        let mip0 = &m.face_mips[ModelFace::South as usize].mip0;
        for y in 0..16 {
            for x in 0..16 {
                let a = mip0[(y * 16 + x) * 4 + 3];
                if y < 4 {
                    assert_eq!(a & 1, 1, "overlay texel ({x},{y}) must have LSB=1");
                } else {
                    assert_eq!(a & 1, 0, "dirt texel ({x},{y}) must have LSB=0");
                }
            }
        }
    }

    #[test]
    fn model_deduplication_and_fluid_link() {
        let mut sprites = VecSpriteSource::new();
        let s1 = sprites.add(16, 16, solid_sprite([100, 100, 100, 255]));
        let s2 = sprites.add(16, 16, solid_sprite([100, 100, 100, 255]));
        let water_s = sprites.add(16, 16, solid_sprite([50, 100, 220, 180]));
        let mut bakery = ModelBakery::new();

        let id1 = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    s1,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                ..Default::default()
            },
            &sprites,
        );
        let id2 = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    s2,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                ..Default::default()
            },
            &sprites,
        );
        assert_eq!(id1, id2, "identical models must deduplicate");
        assert_eq!(bakery.model_count(), 2); // air + 1 cube

        let water_id = bakery.bake_model(
            &ModelBakeInput {
                is_fluid: true,
                fluid_height: 14.0 / 16.0,
                fluid_sprite_id: water_s,
                fluid_tint: QuadTint::Biome(BiomeTintChannel::Water),
                ..Default::default()
            },
            &sprites,
        );
        let logged_id = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 0.5, 1.0],
                    s1,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                fluid_model_id: water_id,
                ..Default::default()
            },
            &sprites,
        );
        assert_eq!(
            bakery.model(logged_id).unwrap().gpu.fluid_model_id(),
            water_id
        );
    }

    #[test]
    fn atlas_packing_and_biome_color_buffer() {
        assert_eq!(AtlasPacking::choose(100, 2048), AtlasPacking::PerModel);
        assert_eq!(AtlasPacking::choose(3000, 2048), AtlasPacking::Grid8x4);
        assert_eq!(AtlasPacking::PerModel.layer_size(0), (48, 32));
        assert_eq!(AtlasPacking::PerModel.layer_size(3), (6, 4));
        assert_eq!(AtlasPacking::Grid8x4.layer_size(0), (384, 128));
        assert_eq!(AtlasPacking::Grid8x4.layer_size(3), (48, 16));
        assert_eq!(
            AtlasPacking::Grid8x4.face_origin_mip0(32, ModelFace::Down),
            (1, 0, 0)
        );
        assert_eq!(
            AtlasPacking::Grid8x4.face_origin_mip0(1, ModelFace::East),
            (0, 48 + 32, 16)
        );

        let mut sprites = VecSpriteSource::new();
        let leaf = sprites.add(16, 16, solid_sprite([200, 200, 200, 255]));
        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    leaf,
                    QuadLayer::Cutout,
                    QuadTint::Biome(BiomeTintChannel::Foliage),
                ),
                ..Default::default()
            },
            &sprites,
        );
        let table = [
            [0x112233, 0x445566, 0x778899, 0xAABBCC],
            [0x010203, 0x040506, 0x070809, 0x0A0B0C],
        ];
        let buf = bakery.rebuild_biome_colors(&table).to_vec();
        assert_eq!(buf.len(), 2);
        let base = bakery.model(id).unwrap().gpu.tint_or_lut_base as usize;
        assert_eq!(base, 0);
        // Packed RGBA8: 0x445566 -> R=0x44, G=0x55, B=0x66, A=0xFF.
        assert_eq!(buf[0], 0x44 | (0x55 << 8) | (0x66 << 16) | (0xFF << 24));
        assert_eq!(buf[1], 0x04 | (0x05 << 8) | (0x06 << 16) | (0xFF << 24));

        let layer0_mip0 = bakery.pack_layer_mip(AtlasPacking::PerModel, id as u32, 0);
        assert_eq!(layer0_mip0.len(), 48 * 32 * 4);
        assert_eq!(&layer0_mip0[0..4], &[200, 200, 200, 255]);
    }

    #[test]
    fn resource_pack_reload_rebakes_models_without_clearing_world() {
        let mut world = crate::VoxelLodWorld::new(64);
        let stone_voxel = crate::PackedVoxel::new(
            1,
            0,
            15,
            0,
            crate::OpacityClass::Opaque,
            crate::ShapeHint::FullCube,
        );
        let mut sec = crate::DenseSection::empty();
        sec.set(0, 0, 0, stone_voxel);
        world.ingest_section(0, 0, 0, &sec);
        let brick_count_before = world.cached_brick_count();
        assert!(brick_count_before > 0);
        // Simulate initial mesh drain before resource-pack reload.
        assert!(!world.take_dirty_mesh(64).is_empty());
        let key = crate::BrickKey::new(0, 0, 0, 0);
        assert_eq!(world.get_brick(key).unwrap().get(0, 0, 0), stone_voxel);

        // Bake initial pack, reset (pack reload), rebake with different sprite color.
        let mut sprites1 = VecSpriteSource::new();
        let s1 = sprites1.add(16, 16, solid_sprite([120, 120, 120, 255]));
        let mut bakery = ModelBakery::new();
        let m1 = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    s1,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                ..Default::default()
            },
            &sprites1,
        );
        assert_eq!(bakery.model(m1).unwrap().face_mips[0].mip0[0], 120);

        bakery.reset();
        assert_eq!(bakery.model_count(), 1); // only air after reset

        let mut sprites2 = VecSpriteSource::new();
        let s2 = sprites2.add(16, 16, solid_sprite([200, 100, 50, 255]));
        let m2 = bakery.bake_model(
            &ModelBakeInput {
                quads: box_quads(
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    s2,
                    QuadLayer::Solid,
                    QuadTint::None,
                ),
                ..Default::default()
            },
            &sprites2,
        );
        assert_eq!(bakery.model(m2).unwrap().face_mips[0].mip0[0], 200);

        // Voxel world storage and requeued bricks remain completely intact.
        assert_eq!(world.cached_brick_count(), brick_count_before);
        assert_eq!(world.get_brick(key).unwrap().get(0, 0, 0), stone_voxel);
        assert!(world.requeue_all_meshes() > 0);
    }
}
