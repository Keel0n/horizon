use std::collections::HashSet;
use std::sync::Arc;

use horizon_voxel_lod::{BRICK_SIZE, Brick32, BrickKey, SECTION_SIZE};

use crate::game::voxel_lod_bridge::{BlockLodClass, MaterialLut};

/// Maximum background pregen worker threads (leaves 4 threads for render/server/OS).
pub(super) const MAX_PREGEN_THREADS: usize = 12;

/// Bounded output queue from pregen workers to the `horizon-voxel-lod` worker thread.
pub(super) const PREGEN_OUT_CAP: usize = 128;

/// Inner ring radius (in chunks) where direct `L3` (`256x256` block) bricks refine `L4`.
pub(in crate::game) const PREGEN_L3_MAX_RADIUS_CHUNKS: u32 = 256;

/// Inner ring radius (in chunks) where direct `L2` (`128x128` block) bricks refine `L3`.
pub(in crate::game) const PREGEN_L2_MAX_RADIUS_CHUNKS: u32 = 64;

/// Inner ring radius (in chunks) where direct `L1` (`64x64` block) bricks refine `L2`
/// right outside the near-world render distance border.
pub(in crate::game) const PREGEN_L1_MAX_RADIUS_CHUNKS: u32 = 48;

/// Immediate inner ring radius (in chunks) where direct `L0` (`32x32` block) bricks
/// are pregenerated first around the player so low-RD worlds (e.g. RD = 2) show
/// crisp 1-block LODs right in front of the player before distant tiles generate.
pub(in crate::game) const PREGEN_L0_MAX_RADIUS_CHUNKS: u32 = 16;

/// Equivalent chunk counts covered horizontally by one brick at each pyramid level.
pub(in crate::game) const fn equiv_chunks_per_brick(level: u8) -> u64 {
    let side_chunks = (BRICK_SIZE as u64 / SECTION_SIZE as u64) << level;
    side_chunks * side_chunks
}

/// Configuration for the direct hierarchical surface pregenerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::game) struct PregenConfig {
    pub(in crate::game) radius_chunks: u32,
    pub(in crate::game) l3_radius_chunks: u32,
    pub(in crate::game) l2_radius_chunks: u32,
    pub(in crate::game) l1_radius_chunks: u32,
    pub(in crate::game) l0_radius_chunks: u32,
}

impl PregenConfig {
    pub(in crate::game) fn from_distance(radius_chunks: u32) -> Self {
        let r = radius_chunks.max(64);
        Self {
            radius_chunks: r,
            l3_radius_chunks: r.min(PREGEN_L3_MAX_RADIUS_CHUNKS),
            l2_radius_chunks: r.min(PREGEN_L2_MAX_RADIUS_CHUNKS),
            l1_radius_chunks: r.min(PREGEN_L1_MAX_RADIUS_CHUNKS),
            l0_radius_chunks: r.min(PREGEN_L0_MAX_RADIUS_CHUNKS),
        }
    }
}

/// Snapshot of direct pregeneration progress exposed in telemetry and logs.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::game) struct PregenStats {
    pub(in crate::game) l4_bricks: u64,
    pub(in crate::game) l3_bricks: u64,
    pub(in crate::game) l2_bricks: u64,
    pub(in crate::game) l1_bricks: u64,
    pub(in crate::game) l0_bricks: u64,
    #[allow(dead_code)]
    pub(in crate::game) l0_chunks: u64,
    #[allow(dead_code)]
    pub(in crate::game) rate_bps: f32,
    pub(in crate::game) equiv_chunks: u64,
    pub(in crate::game) radius_chunks: u32,
    pub(in crate::game) tasks_done: u64,
    pub(in crate::game) tasks_pending: u64,
    pub(in crate::game) tasks_total: u64,
    pub(in crate::game) active_workers: u32,
    pub(in crate::game) total_workers: u32,
}

/// Lightweight palette of leaf block classes used for deterministic distant
/// biome canopy hints at `L0..=L4`.
#[derive(Clone, Copy, Default)]
pub(in crate::game) struct CanopyPalette {
    pub(in crate::game) oak: BlockLodClass,
    pub(in crate::game) dark_oak: BlockLodClass,
    pub(in crate::game) birch: BlockLodClass,
    pub(in crate::game) spruce: BlockLodClass,
    pub(in crate::game) jungle: BlockLodClass,
    pub(in crate::game) cherry: BlockLodClass,
    pub(in crate::game) acacia: BlockLodClass,
    pub(in crate::game) mangrove: BlockLodClass,
    pub(in crate::game) azalea: BlockLodClass,
    pub(in crate::game) pale_oak: BlockLodClass,
}

/// Lightweight palette of log block classes used for deterministic `L0`/`L1`
/// tree trunks during direct surface pregeneration.
#[derive(Clone, Copy, Default)]
pub(in crate::game) struct TrunkPalette {
    pub(in crate::game) oak: BlockLodClass,
    pub(in crate::game) dark_oak: BlockLodClass,
    pub(in crate::game) birch: BlockLodClass,
    pub(in crate::game) spruce: BlockLodClass,
    pub(in crate::game) jungle: BlockLodClass,
    pub(in crate::game) cherry: BlockLodClass,
    pub(in crate::game) acacia: BlockLodClass,
    pub(in crate::game) mangrove: BlockLodClass,
    pub(in crate::game) pale_oak: BlockLodClass,
}

/// Snow and ice block classes used for deterministic cold-biome snow cover,
/// frozen water surfaces, and frozen-ocean icebergs during pregeneration.
#[derive(Clone, Copy, Default)]
pub(in crate::game) struct WinterPalette {
    pub(in crate::game) snow_layer: BlockLodClass,
    pub(in crate::game) snow_block: BlockLodClass,
    pub(in crate::game) ice: BlockLodClass,
    pub(in crate::game) packed_ice: BlockLodClass,
    pub(in crate::game) blue_ice: BlockLodClass,
}

/// Read-only lookup tables shared across pregen worker threads.
pub(in crate::game) struct PregenContext {
    pub(in crate::game) terrain: Arc<horizon_client::vanillagen::VanillaTerrain>,
    pub(in crate::game) state_to_class: Arc<Vec<BlockLodClass>>,
    pub(in crate::game) biome_map: Arc<Vec<u16>>,
    pub(in crate::game) biome_id_to_name: Arc<Vec<String>>,
    pub(in crate::game) canopy: CanopyPalette,
    pub(in crate::game) trunks: TrunkPalette,
    pub(in crate::game) winter: WinterPalette,
    pub(in crate::game) default_biome_id: u16,
    pub(in crate::game) water_mat_ids: Arc<HashSet<u16>>,
    pub(in crate::game) stone_class: BlockLodClass,
    pub(in crate::game) default_water_class: BlockLodClass,
    pub(in crate::game) sea_level: i32,
    pub(in crate::game) lut: Arc<MaterialLut>,
}

/// Deterministic fast 2D integer hash (zero allocation, identical across threads).
#[inline]
pub(super) fn world_hash(wx: i32, wz: i32) -> u32 {
    let mut h = (wx as u32).wrapping_mul(0x9E37_79B1) ^ (wz as u32).wrapping_mul(0x85EB_CA77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    h
}

/// Smooth deterministic 2D value noise in `[0.0, 1.0]` on a grid of `cell_size` blocks,
/// identical across all LOD levels `L0..=L4`.
#[inline]
pub(super) fn smooth_noise_2d(wx: i32, wz: i32, cell_size: i32) -> f32 {
    let cs = cell_size.max(1);
    let gx = wx.div_euclid(cs);
    let gz = wz.div_euclid(cs);
    let fx = wx.rem_euclid(cs) as f32 / cs as f32;
    let fz = wz.rem_euclid(cs) as f32 / cs as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sz = fz * fz * (3.0 - 2.0 * fz);
    let hash01 = |x: i32, z: i32| -> f32 { (world_hash(x, z) & 0xFFFF) as f32 / 65535.0 };
    let v00 = hash01(gx, gz);
    let v10 = hash01(gx + 1, gz);
    let v01 = hash01(gx, gz + 1);
    let v11 = hash01(gx + 1, gz + 1);
    let a = v00 + (v10 - v00) * sx;
    let b = v01 + (v11 - v01) * sx;
    a + (b - a) * sz
}

#[inline]
pub(super) fn biome_short_name(biome_name: &str) -> &str {
    biome_name
        .split_once(':')
        .map_or(biome_name, |(_, short)| short)
}

#[inline]
pub(super) fn is_frozen_water_biome(short: &str) -> bool {
    matches!(
        short,
        "frozen_river"
            | "frozen_ocean"
            | "deep_frozen_ocean"
            | "snowy_plains"
            | "snowy_taiga"
            | "snowy_slopes"
            | "ice_spikes"
            | "frozen_peaks"
    ) || short.contains("frozen")
}

/// Returns `(leaf_class, trunk_class, density_pct, max_extra_height_blocks, is_conifer)`
/// for vanilla and modded/datapack forested biomes.
#[inline]
pub(super) fn biome_tree_spec(
    biome_name: &str,
    canopy: &CanopyPalette,
    trunks: &TrunkPalette,
) -> Option<(BlockLodClass, BlockLodClass, u32, i32, bool)> {
    let short = biome_short_name(biome_name);
    let (cls, trunk, density, max_h, conifer) = match short {
        "cherry_grove" => (canopy.cherry, trunks.cherry, 58, 9, false),
        "dark_forest" => (canopy.dark_oak, trunks.dark_oak, 82, 10, false),
        "pale_garden" => (canopy.pale_oak, trunks.pale_oak, 78, 10, false),
        // Dappled bamboo-jungle accent (never thick opaque cubic bamboo poles).
        "bamboo_jungle" => (canopy.jungle, trunks.jungle, 46, 11, false),
        "jungle" => (canopy.jungle, trunks.jungle, 78, 13, false),
        "sparse_jungle" => (canopy.jungle, trunks.jungle, 40, 10, false),
        "birch_forest" | "old_growth_birch_forest" => (canopy.birch, trunks.birch, 62, 8, false),
        "taiga" | "snowy_taiga" | "old_growth_pine_taiga" | "old_growth_spruce_taiga" => {
            (canopy.spruce, trunks.spruce, 68, 11, true)
        }
        "forest" | "flower_forest" => (canopy.oak, trunks.oak, 64, 8, false),
        "grove" => (canopy.spruce, trunks.spruce, 56, 9, true),
        "windswept_forest" => (canopy.spruce, trunks.spruce, 44, 9, true),
        "windswept_hills" | "windswept_gravelly_hills" => (canopy.spruce, trunks.spruce, 14, 8, true),
        "meadow" => (canopy.oak, trunks.oak, 14, 6, false),
        "plains" | "sunflower_plains" => (canopy.oak, trunks.oak, 6, 6, false),
        "snowy_plains" => (canopy.spruce, trunks.spruce, 6, 8, true),
        "savanna" | "savanna_plateau" | "windswept_savanna" => {
            (canopy.acacia, trunks.acacia, 32, 6, false)
        }
        "swamp" => (canopy.oak, trunks.oak, 42, 7, false),
        "mangrove_swamp" => (canopy.mangrove, trunks.mangrove, 62, 8, false),
        "wooded_badlands" => (canopy.oak, trunks.oak, 34, 6, false),
        "lush_caves" => (canopy.azalea, trunks.oak, 30, 5, false),
        _ => {
            // Keyword fallback for modded/datapack forested & autumn biomes (e.g. Terralith, BOP).
            if short.contains("cherry") || short.contains("sakura") {
                (canopy.cherry, trunks.cherry, 56, 9, false)
            } else if short.contains("taiga")
                || short.contains("spruce")
                || short.contains("pine")
                || short.contains("redwood")
                || short.contains("sequoia")
                || short.contains("conifer")
                || short.contains("boreal")
            {
                (canopy.spruce, trunks.spruce, 62, 11, true)
            } else if short.contains("birch") || short.contains("aspen") {
                (canopy.birch, trunks.birch, 58, 8, false)
            } else if short.contains("jungle") || short.contains("rainforest") {
                (canopy.jungle, trunks.jungle, 72, 12, false)
            } else if short.contains("autumn")
                || short.contains("maple")
                || short.contains("maple_forest")
                || short.contains("amber")
                || short.contains("crimson_woods")
                || short.contains("orchard")
                || short.contains("forest")
                || short.contains("wood")
                || short.contains("grove")
                || short.contains("thicket")
            {
                (canopy.oak, trunks.oak, 60, 8, false)
            } else if short.contains("savanna") || short.contains("chaparral") {
                (canopy.acacia, trunks.acacia, 30, 6, false)
            } else if short.contains("swamp") || short.contains("bayou") || short.contains("marsh") {
                (canopy.oak, trunks.oak, 38, 7, false)
            } else {
                return None;
            }
        }
    };
    if cls.mat_id == 0 {
        None
    } else {
        Some((cls, trunk, density, max_h, conifer))
    }
}

/// Legacy wrapper returning `(leaf_class, density_pct, max_extra_height_blocks)`.
#[cfg(test)]
#[inline]
pub(super) fn biome_canopy_spec(
    biome_name: &str,
    canopy: &CanopyPalette,
) -> Option<(BlockLodClass, u32, i32)> {
    biome_tree_spec(biome_name, canopy, &TrunkPalette::default())
        .map(|(cls, _, density, max_h, _)| (cls, density, max_h))
}

/// One generated batch of bricks for a single tile (or `2x2` sibling group).
pub(in crate::game) struct PregenBatch {
    pub(in crate::game) generation: u64,
    pub(in crate::game) level: u8,
    pub(in crate::game) bricks: Vec<(BrickKey, Brick32)>,
}

/// A unit of work dispatched to a pregen thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PregenTask {
    pub(super) generation: u64,
    /// `4`: single `L4` brick `(bx, bz)`.
    /// `3` / `2`: complete `2x2` horizontal sibling group `(parent_x * 2 + 0..2, parent_z * 2 + 0..2)`.
    pub(super) level: u8,
    /// Brick `(x, z)` for `L4`, or parent `(x, z)` for `L3`/`L2` `2x2` sibling groups.
    pub(super) x: i32,
    pub(super) z: i32,
}

/// Generates unique integer coordinates `(cx + dx, cz + dz)` within a circular
/// radius `max_radius` ordered outward from `center` (center first).
pub(in crate::game) fn spiral_coords(center: (i32, i32), max_radius: i32) -> Vec<(i32, i32)> {
    if max_radius < 0 {
        return Vec::new();
    }
    let r = max_radius.min(512);
    let r2 = i64::from(r) * i64::from(r);
    let mut out = Vec::new();
    out.push(center);
    if r == 0 {
        return out;
    }

    // True square-ring spiral walk filtered to the circular disk so order is
    // strictly outward and every coordinate is emitted exactly once.
    let mut dx = 0i32;
    let mut dz = 0i32;
    let mut step = 1i32;
    let max_steps = r * 2 + 2;
    while step <= max_steps {
        for (sx, sz) in [(1, 0), (0, 1), (-1, 0), (0, -1)] {
            for _ in 0..step {
                dx += sx;
                dz += sz;
                if dx.abs() <= r && dz.abs() <= r {
                    let d2 = i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
                    if d2 <= r2 {
                        out.push((center.0 + dx, center.1 + dz));
                    }
                }
            }
            if sx == 0 {
                step += 1;
            }
        }
    }
    // Sort stably by squared distance so the disk expands radially rather than square-corners-first.
    out.sort_by_key(|&(x, z)| {
        let rx = i64::from(x - center.0);
        let rz = i64::from(z - center.1);
        rx * rx + rz * rz
    });
    out
}

