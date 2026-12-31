use super::quad::FaceDir;
use crate::model_bakery::{
    AIR_MODEL_ID, FACE_BIT_CAN_BE_OCCLUDED, FACE_BIT_CUTOUT_IF_MERGED, FACE_BIT_EXISTS,
    FACE_BIT_OCCLUDES, FACE_BIT_SELF_LIGHT, GpuBlockModel, MODEL_FACE_COUNT, MODEL_FLAG_CULLS_SAME,
    MODEL_FLAG_DOUBLE_SIDED, MODEL_FLAG_FLUID_MODEL_SHIFT, MODEL_FLAG_FULL_OCCLUDING,
    MODEL_FLAG_IS_FLUID, MODEL_FLAG_IS_ICE_FAMILY, MODEL_FLAG_IS_TRANSLUCENT, MODEL_FLAG_LIGHT_SHIFT,
    MODEL_FLAG_USES_BIOME_LUT, ModelBakery,
};
use crate::voxel::{OpacityClass, PackedVoxel, ShapeHint};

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
    pub(super) proxy_parts: Vec<ProxyParts>,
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

