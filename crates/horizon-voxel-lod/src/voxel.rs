//! Compact 64-bit packed voxel representation for `Brick32` storage.

/// Opacity classification used by downsampling and meshing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum OpacityClass {
    /// Empty air voxel.
    #[default]
    Air = 0,
    /// Cutout or thin transparent geometry (foliage, flowers, grass, saplings).
    Transparent = 1,
    /// Translucent volume or surface (water, ice, stained glass).
    Translucent = 2,
    /// Fully opaque solid voxel.
    Opaque = 3,
}

impl OpacityClass {
    /// Decodes a 2-bit integer into an `OpacityClass`.
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0 => Self::Air,
            1 => Self::Transparent,
            2 => Self::Translucent,
            _ => Self::Opaque,
        }
    }

    /// Returns the mip-downsampling dominance weight for this class.
    #[inline]
    pub const fn mip_weight(self) -> u32 {
        match self {
            Self::Air => 0,
            Self::Transparent => 2,
            Self::Translucent => 4,
            Self::Opaque => 8,
        }
    }
}

/// Coarse geometry hint preserved during downsampling and meshing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShapeHint {
    /// Empty space.
    #[default]
    Empty = 0,
    /// Full cube block.
    FullCube = 1,
    /// Crossed-quad vegetation (flowers, tall grass, saplings).
    Cross = 2,
    /// Slab or half-height geometry.
    Slab = 3,
    /// Other non-full custom geometry.
    Custom = 4,
}

impl ShapeHint {
    /// Decodes a 3-bit integer into a `ShapeHint`.
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0b111 {
            0 => Self::Empty,
            1 => Self::FullCube,
            2 => Self::Cross,
            3 => Self::Slab,
            _ => Self::Custom,
        }
    }
}

/// Bitfield offsets and masks for [`PackedVoxel`].
///
/// Layout (43 active bits, 21 reserved bits):
/// - `[0..20]`  (20b): `block_id` (`0` = air/empty)
/// - `[20..30]` (10b): `biome_id`
/// - `[30..34]`  (4b): `sky_light` (`0..=15`)
/// - `[34..38]`  (4b): `block_light` (`0..=15`)
/// - `[38..40]`  (2b): `opacity_class`
/// - `[40..43]`  (3b): `shape_hint`
/// - `[43..64]` (21b): reserved
const BLOCK_ID_SHIFT: u32 = 0;
const BLOCK_ID_MASK: u64 = (1u64 << 20) - 1;

const BIOME_ID_SHIFT: u32 = 20;
const BIOME_ID_MASK: u64 = (1u64 << 10) - 1;

const SKY_LIGHT_SHIFT: u32 = 30;
const SKY_LIGHT_MASK: u64 = (1u64 << 4) - 1;

const BLOCK_LIGHT_SHIFT: u32 = 34;
const BLOCK_LIGHT_MASK: u64 = (1u64 << 4) - 1;

const OPACITY_SHIFT: u32 = 38;
const OPACITY_MASK: u64 = (1u64 << 2) - 1;

const SHAPE_SHIFT: u32 = 40;
const SHAPE_MASK: u64 = (1u64 << 3) - 1;

/// Packed 64-bit voxel value stored inside [`crate::Brick32`].
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PackedVoxel(pub u64);

impl PackedVoxel {
    /// Completely empty air voxel with zero light.
    pub const AIR: Self = Self(0);

    /// Packs all fields into a `PackedVoxel`, masking each field to its bit width.
    #[inline]
    pub const fn new(
        block_id: u32,
        biome_id: u16,
        sky_light: u8,
        block_light: u8,
        opacity_class: OpacityClass,
        shape_hint: ShapeHint,
    ) -> Self {
        let bits = ((block_id as u64) & BLOCK_ID_MASK) << BLOCK_ID_SHIFT
            | ((biome_id as u64) & BIOME_ID_MASK) << BIOME_ID_SHIFT
            | ((sky_light as u64) & SKY_LIGHT_MASK) << SKY_LIGHT_SHIFT
            | ((block_light as u64) & BLOCK_LIGHT_MASK) << BLOCK_LIGHT_SHIFT
            | ((opacity_class as u64) & OPACITY_MASK) << OPACITY_SHIFT
            | ((shape_hint as u64) & SHAPE_MASK) << SHAPE_SHIFT;
        Self(bits)
    }

    /// Creates an air voxel carrying baked light values.
    #[inline]
    pub const fn air_with_light(sky_light: u8, block_light: u8) -> Self {
        Self::new(
            0,
            0,
            sky_light,
            block_light,
            OpacityClass::Air,
            ShapeHint::Empty,
        )
    }

    /// Returns the raw 64-bit encoding.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Wraps a raw 64-bit encoding.
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Block state/material ID (`0` = air/empty).
    #[inline]
    pub const fn block_id(self) -> u32 {
        ((self.0 >> BLOCK_ID_SHIFT) & BLOCK_ID_MASK) as u32
    }

    /// Biome palette ID (`0..=1023`).
    #[inline]
    pub const fn biome_id(self) -> u16 {
        ((self.0 >> BIOME_ID_SHIFT) & BIOME_ID_MASK) as u16
    }

    /// Baked sky light (`0..=15`).
    #[inline]
    pub const fn sky_light(self) -> u8 {
        ((self.0 >> SKY_LIGHT_SHIFT) & SKY_LIGHT_MASK) as u8
    }

    /// Baked block light (`0..=15`).
    #[inline]
    pub const fn block_light(self) -> u8 {
        ((self.0 >> BLOCK_LIGHT_SHIFT) & BLOCK_LIGHT_MASK) as u8
    }

    /// Opacity classification.
    #[inline]
    pub const fn opacity_class(self) -> OpacityClass {
        OpacityClass::from_bits(((self.0 >> OPACITY_SHIFT) & OPACITY_MASK) as u8)
    }

    /// Geometry shape hint.
    #[inline]
    pub const fn shape_hint(self) -> ShapeHint {
        ShapeHint::from_bits(((self.0 >> SHAPE_SHIFT) & SHAPE_MASK) as u8)
    }

    /// Returns a copy with an updated `block_id`.
    #[inline]
    pub const fn with_block_id(self, block_id: u32) -> Self {
        let cleared = self.0 & !(BLOCK_ID_MASK << BLOCK_ID_SHIFT);
        Self(cleared | (((block_id as u64) & BLOCK_ID_MASK) << BLOCK_ID_SHIFT))
    }

    /// Returns a copy with an updated `biome_id`.
    #[inline]
    pub const fn with_biome_id(self, biome_id: u16) -> Self {
        let cleared = self.0 & !(BIOME_ID_MASK << BIOME_ID_SHIFT);
        Self(cleared | (((biome_id as u64) & BIOME_ID_MASK) << BIOME_ID_SHIFT))
    }

    /// Returns a copy with updated `sky_light`.
    #[inline]
    pub const fn with_sky_light(self, sky_light: u8) -> Self {
        let cleared = self.0 & !(SKY_LIGHT_MASK << SKY_LIGHT_SHIFT);
        Self(cleared | (((sky_light as u64) & SKY_LIGHT_MASK) << SKY_LIGHT_SHIFT))
    }

    /// Returns a copy with updated `block_light`.
    #[inline]
    pub const fn with_block_light(self, block_light: u8) -> Self {
        let cleared = self.0 & !(BLOCK_LIGHT_MASK << BLOCK_LIGHT_SHIFT);
        Self(cleared | (((block_light as u64) & BLOCK_LIGHT_MASK) << BLOCK_LIGHT_SHIFT))
    }

    /// Returns a copy with updated `opacity_class`.
    #[inline]
    pub const fn with_opacity_class(self, opacity_class: OpacityClass) -> Self {
        let cleared = self.0 & !(OPACITY_MASK << OPACITY_SHIFT);
        Self(cleared | (((opacity_class as u64) & OPACITY_MASK) << OPACITY_SHIFT))
    }

    /// Returns a copy with updated `shape_hint`.
    #[inline]
    pub const fn with_shape_hint(self, shape_hint: ShapeHint) -> Self {
        let cleared = self.0 & !(SHAPE_MASK << SHAPE_SHIFT);
        Self(cleared | (((shape_hint as u64) & SHAPE_MASK) << SHAPE_SHIFT))
    }

    /// Returns `true` if `block_id == 0`.
    #[inline]
    pub const fn is_air(self) -> bool {
        self.block_id() == 0
    }

    /// Returns `true` if the voxel has no block geometry (`block_id == 0`).
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.block_id() == 0
    }

    /// Returns `true` if the voxel contains non-air block geometry (`block_id != 0`).
    #[inline]
    pub const fn is_non_empty(self) -> bool {
        self.block_id() != 0
    }

    /// Returns `true` if the voxel is opaque and non-empty.
    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.is_non_empty() && matches!(self.opacity_class(), OpacityClass::Opaque)
    }

    /// Returns `true` if the voxel is translucent and non-empty.
    #[inline]
    pub const fn is_translucent(self) -> bool {
        self.is_non_empty() && matches!(self.opacity_class(), OpacityClass::Translucent)
    }

    /// Returns `true` if the voxel is cutout/transparent and non-empty.
    #[inline]
    pub const fn is_transparent(self) -> bool {
        self.is_non_empty() && matches!(self.opacity_class(), OpacityClass::Transparent)
    }
}

impl std::fmt::Debug for PackedVoxel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedVoxel")
            .field("block_id", &self.block_id())
            .field("biome_id", &self.biome_id())
            .field("sky_light", &self.sky_light())
            .field("block_light", &self.block_light())
            .field("opacity_class", &self.opacity_class())
            .field("shape_hint", &self.shape_hint())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitfield_roundtrip_and_no_overlap() {
        let samples = [
            PackedVoxel::new(0, 0, 0, 0, OpacityClass::Air, ShapeHint::Empty),
            PackedVoxel::new(
                BLOCK_ID_MASK as u32,
                0,
                0,
                0,
                OpacityClass::Air,
                ShapeHint::Empty,
            ),
            PackedVoxel::new(
                0,
                BIOME_ID_MASK as u16,
                0,
                0,
                OpacityClass::Air,
                ShapeHint::Empty,
            ),
            PackedVoxel::new(0, 0, 15, 0, OpacityClass::Air, ShapeHint::Empty),
            PackedVoxel::new(0, 0, 0, 15, OpacityClass::Air, ShapeHint::Empty),
            PackedVoxel::new(0, 0, 0, 0, OpacityClass::Opaque, ShapeHint::Empty),
            PackedVoxel::new(0, 0, 0, 0, OpacityClass::Air, ShapeHint::Custom),
            PackedVoxel::new(
                123_456,
                789,
                11,
                6,
                OpacityClass::Translucent,
                ShapeHint::Slab,
            ),
        ];

        // Verify distinct field masks never overlap.
        let masks = [
            BLOCK_ID_MASK << BLOCK_ID_SHIFT,
            BIOME_ID_MASK << BIOME_ID_SHIFT,
            SKY_LIGHT_MASK << SKY_LIGHT_SHIFT,
            BLOCK_LIGHT_MASK << BLOCK_LIGHT_SHIFT,
            OPACITY_MASK << OPACITY_SHIFT,
            SHAPE_MASK << SHAPE_SHIFT,
        ];
        for i in 0..masks.len() {
            for j in (i + 1)..masks.len() {
                assert_eq!(masks[i] & masks[j], 0, "masks {i} and {j} overlap");
            }
        }

        let max = PackedVoxel::new(
            BLOCK_ID_MASK as u32,
            BIOME_ID_MASK as u16,
            15,
            15,
            OpacityClass::Opaque,
            ShapeHint::Custom,
        );
        assert_eq!(max.block_id(), BLOCK_ID_MASK as u32);
        assert_eq!(max.biome_id(), BIOME_ID_MASK as u16);
        assert_eq!(max.sky_light(), 15);
        assert_eq!(max.block_light(), 15);
        assert_eq!(max.opacity_class(), OpacityClass::Opaque);
        assert_eq!(max.shape_hint(), ShapeHint::Custom);
        assert!(max.is_non_empty());
        assert!(max.is_opaque());
        assert!(!max.is_air());
        assert!(!max.is_translucent());
        assert!(!max.is_transparent());

        for s in samples {
            let rebuilt = PackedVoxel::AIR
                .with_block_id(s.block_id())
                .with_biome_id(s.biome_id())
                .with_sky_light(s.sky_light())
                .with_block_light(s.block_light())
                .with_opacity_class(s.opacity_class())
                .with_shape_hint(s.shape_hint());
            assert_eq!(rebuilt, s);
        }
    }
}
