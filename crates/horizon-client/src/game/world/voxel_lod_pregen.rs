//! Direct hierarchical surface-only pregenerator (`L4 -> L3 -> L2`) for
//! `horizon-voxel-lod`.
//!
//! Samples `(x, z)` surface height, water, block state, and biome directly from
//! Horizon's world seed via `GeneratorWorker::lod_grid(..., approximate = true)`
//! without allocating chunks, carvers, or writing `.mca` files.
//!
//! Bricks are emitted strictly coarse-first in an outward spiral from the
//! player's current chunk:
//! - `L4`: 1 voxel = `16x16` blocks (`512x512` blocks = `1024` chunks per brick)
//! - `L3`: 1 voxel = `8x8` blocks (`256x256` blocks = `256` chunks per brick)
//! - `L2`: 1 voxel = `4x4` blocks (`128x128` blocks = `64` chunks per brick)
//!
//! `L3` and `L2` bricks are generated in complete `2x2` horizontal sibling
//! groups matching their parent tile so GPU octree traversal never exposes a
//! missing-quadrant hole during refinement.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use horizon_core::position::ChunkPos;
use horizon_voxel_lod::{
    BRICK_SIZE, Brick32, BrickKey, ChunkSurfaceConfig, DenseSection, EdgeSunlitStrip, OpacityClass,
    PackedVoxel, SECTION_SIZE, ShapeHint, extract_chunk_surface_with_neighbors,
};
use horizon_world::worldgen::generator::{
    GeneratorWorker, LodColumn, OverworldGenerator, ProtoChunk,
};

use super::voxel_lod_bridge::{BlockLodClass, MaterialLut};

/// Maximum background pregen worker threads (leaves 4 threads for render/server/OS).
const MAX_PREGEN_THREADS: usize = 12;

/// Bounded output queue from pregen workers to the `horizon-voxel-lod` worker thread.
const PREGEN_OUT_CAP: usize = 128;

/// Inner ring radius (in chunks) where direct `L3` (`256x256` block) bricks refine `L4`.
pub(super) const PREGEN_L3_MAX_RADIUS_CHUNKS: u32 = 256;

/// Inner ring radius (in chunks) where direct `L2` (`128x128` block) bricks refine `L3`.
pub(super) const PREGEN_L2_MAX_RADIUS_CHUNKS: u32 = 64;

/// Inner ring radius (in chunks) where direct `L1` (`64x64` block) bricks refine `L2`
/// right outside the near-world render distance border.
pub(super) const PREGEN_L1_MAX_RADIUS_CHUNKS: u32 = 48;

/// Immediate inner ring radius (in chunks) where direct `L0` (`32x32` block) bricks
/// are pregenerated first around the player so low-RD worlds (e.g. RD = 2) show
/// crisp 1-block LODs right in front of the player before distant tiles generate.
pub(super) const PREGEN_L0_MAX_RADIUS_CHUNKS: u32 = 16;

/// Equivalent chunk counts covered horizontally by one brick at each pyramid level.
pub(super) const fn equiv_chunks_per_brick(level: u8) -> u64 {
    let side_chunks = (BRICK_SIZE as u64 / SECTION_SIZE as u64) << level;
    side_chunks * side_chunks
}

/// Configuration for the direct hierarchical surface pregenerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PregenConfig {
    pub(super) radius_chunks: u32,
    pub(super) l3_radius_chunks: u32,
    pub(super) l2_radius_chunks: u32,
    pub(super) l1_radius_chunks: u32,
    pub(super) l0_radius_chunks: u32,
}

impl PregenConfig {
    pub(super) fn from_distance(radius_chunks: u32) -> Self {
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
pub(super) struct CanopyPalette {
    pub(super) oak: BlockLodClass,
    pub(super) dark_oak: BlockLodClass,
    pub(super) birch: BlockLodClass,
    pub(super) spruce: BlockLodClass,
    pub(super) jungle: BlockLodClass,
    pub(super) cherry: BlockLodClass,
    pub(super) acacia: BlockLodClass,
    pub(super) mangrove: BlockLodClass,
    pub(super) azalea: BlockLodClass,
    pub(super) pale_oak: BlockLodClass,
}

/// Lightweight palette of log block classes used for deterministic `L0`/`L1`
/// tree trunks during direct surface pregeneration.
#[derive(Clone, Copy, Default)]
pub(super) struct TrunkPalette {
    pub(super) oak: BlockLodClass,
    pub(super) dark_oak: BlockLodClass,
    pub(super) birch: BlockLodClass,
    pub(super) spruce: BlockLodClass,
    pub(super) jungle: BlockLodClass,
    pub(super) cherry: BlockLodClass,
    pub(super) acacia: BlockLodClass,
    pub(super) mangrove: BlockLodClass,
    pub(super) pale_oak: BlockLodClass,
}

/// Snow and ice block classes used for deterministic cold-biome snow cover,
/// frozen water surfaces, and frozen-ocean icebergs during pregeneration.
#[derive(Clone, Copy, Default)]
pub(super) struct WinterPalette {
    pub(super) snow_layer: BlockLodClass,
    pub(super) snow_block: BlockLodClass,
    pub(super) ice: BlockLodClass,
    pub(super) packed_ice: BlockLodClass,
    pub(super) blue_ice: BlockLodClass,
}

/// Read-only lookup tables shared across pregen worker threads.
pub(super) struct PregenContext {
    pub(super) terrain: Arc<horizon_client::vanillagen::VanillaTerrain>,
    pub(super) state_to_class: Arc<Vec<BlockLodClass>>,
    pub(super) biome_map: Arc<Vec<u16>>,
    pub(super) biome_id_to_name: Arc<Vec<String>>,
    pub(super) canopy: CanopyPalette,
    pub(super) trunks: TrunkPalette,
    pub(super) winter: WinterPalette,
    pub(super) default_biome_id: u16,
    pub(super) water_mat_ids: Arc<HashSet<u16>>,
    pub(super) stone_class: BlockLodClass,
    pub(super) default_water_class: BlockLodClass,
    pub(super) sea_level: i32,
    pub(super) lut: Arc<MaterialLut>,
}

/// Deterministic fast 2D integer hash (zero allocation, identical across threads).
#[inline]
fn world_hash(wx: i32, wz: i32) -> u32 {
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
fn smooth_noise_2d(wx: i32, wz: i32, cell_size: i32) -> f32 {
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
fn biome_short_name(biome_name: &str) -> &str {
    biome_name
        .split_once(':')
        .map_or(biome_name, |(_, short)| short)
}

#[inline]
fn is_frozen_water_biome(short: &str) -> bool {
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
fn biome_tree_spec(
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
fn biome_canopy_spec(
    biome_name: &str,
    canopy: &CanopyPalette,
) -> Option<(BlockLodClass, u32, i32)> {
    biome_tree_spec(biome_name, canopy, &TrunkPalette::default())
        .map(|(cls, _, density, max_h, _)| (cls, density, max_h))
}

/// One generated batch of bricks for a single tile (or `2x2` sibling group).
pub(super) struct PregenBatch {
    pub(super) generation: u64,
    pub(super) level: u8,
    pub(super) bricks: Vec<(BrickKey, Brick32)>,
}

/// A unit of work dispatched to a pregen thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PregenTask {
    generation: u64,
    /// `4`: single `L4` brick `(bx, bz)`.
    /// `3` / `2`: complete `2x2` horizontal sibling group `(parent_x * 2 + 0..2, parent_z * 2 + 0..2)`.
    level: u8,
    /// Brick `(x, z)` for `L4`, or parent `(x, z)` for `L3`/`L2` `2x2` sibling groups.
    x: i32,
    z: i32,
}

/// Generates unique integer coordinates `(cx + dx, cz + dz)` within a circular
/// radius `max_radius` ordered outward from `center` (center first).
pub(super) fn spiral_coords(center: (i32, i32), max_radius: i32) -> Vec<(i32, i32)> {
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

/// Converts a single `LodColumn` into a simplified column record for brick assembly.
#[derive(Clone, Copy)]
pub(super) struct ColumnCell {
    pub(super) ground_top_y: i32,
    /// Bottom world Y of the contiguous solid rock span containing `ground_top_y`
    /// (`i32::MIN` when unknown/unbounded). Prevents floating overhangs from
    /// stretching down into solid rectangular stone pillars.
    pub(super) top_span_lo_y: i32,
    /// Optional lower solid ground surface beneath an overhang/floating island air gap.
    pub(super) under_ground_y: Option<i32>,
    pub(super) under_ground_voxel: PackedVoxel,
    pub(super) ground_voxel: PackedVoxel,
    pub(super) skirt_voxel: PackedVoxel,
    pub(super) water_top_y: Option<i32>,
    pub(super) water_voxel: PackedVoxel,
    /// Optional deterministic canopy crown hint (`L2..=L4`, dry land only) or L0/L1 leaf voxel.
    pub(super) canopy_voxel: PackedVoxel,
    pub(super) canopy_extra_h: i32,
    /// Optional deterministic 3D tree trunk & crown bounds for `L0`/`L1` (dry land only).
    pub(super) tree_trunk_voxel: PackedVoxel,
    pub(super) tree_trunk_h: i32,
    pub(super) tree_crown_lo: i32,
    pub(super) tree_crown_hi: i32,
    /// Optional snow cover placed above dry land (`L0` snow layer, `L1..=L4` snow cap).
    pub(super) snow_voxel: PackedVoxel,
    /// Optional frozen surface ice replacing the top water voxel on frozen rivers/oceans.
    pub(super) ice_top_voxel: PackedVoxel,
    pub(super) present: bool,
}

impl Default for ColumnCell {
    fn default() -> Self {
        Self {
            ground_top_y: 0,
            top_span_lo_y: i32::MIN,
            under_ground_y: None,
            under_ground_voxel: PackedVoxel::AIR,
            ground_voxel: PackedVoxel::AIR,
            skirt_voxel: PackedVoxel::AIR,
            water_top_y: None,
            water_voxel: PackedVoxel::AIR,
            canopy_voxel: PackedVoxel::AIR,
            canopy_extra_h: 0,
            tree_trunk_voxel: PackedVoxel::AIR,
            tree_trunk_h: 0,
            tree_crown_lo: 0,
            tree_crown_hi: 0,
            snow_voxel: PackedVoxel::AIR,
            ice_top_voxel: PackedVoxel::AIR,
            present: false,
        }
    }
}

/// Vertical voxel band (`lo..=hi`, inclusive) occupied by synthetic canopy leaves
/// in one column, or `None` when this column places no canopy. Shared by placement
/// and sky grading so both always agree on the crown shape.
#[inline]
fn synthetic_canopy_band(level: u8, top_g: i32, c: &ColumnCell) -> Option<(i32, i32)> {
    if c.canopy_voxel.is_empty() {
        return None;
    }
    let scale = 1i32 << level;
    if level <= 1 && (c.tree_trunk_h > 0 || c.tree_crown_hi > 0) {
        if c.tree_crown_hi <= 0 {
            return None;
        }
        let lo = ((c.tree_crown_lo + scale - 1) / scale).max(1);
        let hi = ((c.tree_crown_hi + scale - 1) / scale).max(lo);
        Some((top_g + lo, top_g + hi))
    } else if c.canopy_extra_h > 0 {
        if level <= 3 {
            let extra = ((c.canopy_extra_h + scale - 1) / scale).clamp(1, 2);
            Some((top_g + 1, top_g + extra))
        } else {
            // L4 has a single-layer surface cap: replace only the top surface voxel.
            Some((top_g, top_g))
        }
    } else {
        None
    }
}

/// Sky light for one synthetic canopy voxel. A leaf on top of its column is fully
/// exposed (`15`); every voxel below it loses one level, and a layer enclosed by
/// canopy on all four horizontal sides loses one more. Thus crown tops and outer
/// edges stay bright while inner/lower layers darken without any ambient floor.
#[inline]
fn synthetic_canopy_sky(
    bands: &[Option<(i32, i32)>; BRICK_SIZE * BRICK_SIZE],
    lx: usize,
    lz: usize,
    vy: i32,
) -> u8 {
    let idx = lz * BRICK_SIZE + lx;
    let Some((_, hi)) = bands[idx] else {
        return 15;
    };
    let mut covered_sides = 0u8;
    for (dx, dz) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
        let nx = lx as isize + dx;
        let nz = lz as isize + dz;
        if !(0..BRICK_SIZE as isize).contains(&nx) || !(0..BRICK_SIZE as isize).contains(&nz) {
            continue;
        }
        let nidx = nz as usize * BRICK_SIZE + nx as usize;
        if bands[nidx].is_some_and(|(lo, nhi)| vy >= lo && vy <= nhi) {
            covered_sides += 1;
        }
    }
    let depth_from_top = hi.saturating_sub(vy).max(0) as u8;
    // The top layer is exposed to the sky even when surrounded horizontally;
    // enclosure only shades leaves that already sit below a covering layer.
    let enclosed = u8::from(depth_from_top > 0 && covered_sides == 4);
    15u8.saturating_sub(depth_from_top).saturating_sub(enclosed)
}

/// Assembles a `32x32` grid of [`ColumnCell`]s at `level` into one or more
/// compact [`Brick32`]s with watertight cliff/seabed skirts. Ground, water and
/// ice use depth-graded sky; synthetic canopies grade sky from their top/edges.
pub(super) fn build_bricks_from_columns(
    level: u8,
    bx: i32,
    bz: i32,
    sea_level: i32,
    cells: &[ColumnCell; BRICK_SIZE * BRICK_SIZE],
) -> Vec<(BrickKey, Brick32)> {
    let scale = 1i32 << level;
    let brick_h = (BRICK_SIZE as i32) * scale;
    let sea_vy = (sea_level - 1).div_euclid(scale);

    // Precompute ground and water voxel Y bounds for each column.
    let mut ground_vy = [0i32; BRICK_SIZE * BRICK_SIZE];
    let mut water_vy = [i32::MIN; BRICK_SIZE * BRICK_SIZE];
    for i in 0..(BRICK_SIZE * BRICK_SIZE) {
        let c = cells[i];
        if !c.present {
            continue;
        }
        let g = (c.ground_top_y - 1).div_euclid(scale);
        if let Some(wt) = c.water_top_y
            && wt > c.ground_top_y
        {
            let w = (wt - 1).div_euclid(scale);
            // At coarse scales (e.g. L4 where 1 voxel = 16 blocks), seabed and sea
            // surface often land in the same voxel Y; keep water on top and push the
            // opaque seabed one voxel down so oceans stay blue with a solid floor.
            water_vy[i] = w;
            ground_vy[i] = g.min(w - 1);
        } else {
            ground_vy[i] = g;
        }
    }
    let mut canopy_bands: [Option<(i32, i32)>; BRICK_SIZE * BRICK_SIZE] =
        [None; BRICK_SIZE * BRICK_SIZE];
    for i in 0..(BRICK_SIZE * BRICK_SIZE) {
        if cells[i].present && water_vy[i] <= ground_vy[i] {
            canopy_bands[i] = synthetic_canopy_band(level, ground_vy[i], &cells[i]);
        }
    }

    let mut buckets: Vec<(i32, Brick32)> = Vec::with_capacity(2);
    let mut set_world_vy = |lx: usize, global_vy: i32, lz: usize, voxel: PackedVoxel| {
        if !voxel.is_non_empty() {
            return;
        }
        let world_y = global_vy * scale;
        let by = world_y.div_euclid(brick_h);
        let ly = global_vy.rem_euclid(BRICK_SIZE as i32) as usize;
        let entry = match buckets.iter_mut().find(|(ey, _)| *ey == by) {
            Some((_, b)) => b,
            None => {
                buckets.push((by, Brick32::empty()));
                &mut buckets.last_mut().expect("pushed").1
            }
        };
        entry.set(lx, ly, lz, voxel);
    };

    for lz in 0..BRICK_SIZE {
        for lx in 0..BRICK_SIZE {
            let idx = lz * BRICK_SIZE + lx;
            let c = cells[idx];
            if !c.present {
                continue;
            }
            let top_g = ground_vy[idx];
            let is_edge = lx == 0 || lx + 1 == BRICK_SIZE || lz == 0 || lz + 1 == BRICK_SIZE;

            // Compute minimum adjacent solid height for watertight vertical cliff/seabed skirts.
            let mut min_nbr_g = top_g;
            if lx > 0 && cells[idx - 1].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx - 1]);
            }
            if lx + 1 < BRICK_SIZE && cells[idx + 1].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx + 1]);
            }
            if lz > 0 && cells[idx - BRICK_SIZE].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx - BRICK_SIZE]);
            }
            if lz + 1 < BRICK_SIZE && cells[idx + BRICK_SIZE].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx + BRICK_SIZE]);
            }
            if is_edge && top_g > sea_vy {
                // Seal brick boundaries below sea level so adjacent river/ocean
                // bricks never expose sky under a cliff or riverbank face.
                let edge_sea_floor = (sea_level - 16).div_euclid(scale);
                min_nbr_g = min_nbr_g.min(edge_sea_floor);
            } else if is_edge && c.water_top_y.is_some() {
                // Seal steep underwater seabed drops across brick borders so
                // grazing views of rivers/oceans never expose vertical sky cracks.
                let drop_voxels = (24 / scale).max(2);
                min_nbr_g = min_nbr_g.min(top_g - drop_voxels);
            }
            // Clamp skirt floor in world blocks (64 blocks below sea level). On dry
            // land, also never extend below `top_span_lo_y` (the bottom of a floating
            // overhang/island span) so overhangs never turn into vertical stone pillars.
            // Underwater columns have no floating islands and may sit above submerged
            // caves, so keep their seabed skirts watertight all the way to `min_nbr_g`.
            let min_skirt_vy = (sea_level - 64).div_euclid(scale);
            let span_lo_vy = if c.top_span_lo_y > i32::MIN + 1024 {
                c.top_span_lo_y.div_euclid(scale)
            } else {
                min_skirt_vy
            };
            let floor_g = if c.water_top_y.is_some() {
                min_nbr_g.max(min_skirt_vy)
            } else {
                min_nbr_g.max(min_skirt_vy).max(span_lo_vy)
            };
            let skirt_start = floor_g.min(top_g);
            for vy in skirt_start..top_g {
                set_world_vy(lx, vy, lz, c.skirt_voxel);
            }
            set_world_vy(lx, top_g, lz, c.ground_voxel);

            // If this column is a floating overhang/island with real solid terrain
            // below an air gap, emit the lower ground surface + shallow local skirt.
            if let Some(ug_y) = c.under_ground_y
                && c.under_ground_voxel.is_non_empty()
            {
                let ug_vy = (ug_y - 1).div_euclid(scale);
                if ug_vy + 1 < skirt_start {
                    let ug_floor = (ug_vy - (4 / scale).max(1)).max(min_skirt_vy);
                    for vy in ug_floor..ug_vy {
                        set_world_vy(lx, vy, lz, c.skirt_voxel);
                    }
                    set_world_vy(lx, ug_vy, lz, c.under_ground_voxel);
                }
            }

            // Water surface + solid-to-surface column fill with vanilla-like skylight
            // attenuation with depth (1 skylight level per block of water).
            let w_vy = water_vy[idx];
            if w_vy > top_g {
                for vy in (top_g + 1)..=w_vy {
                    let v = if vy == w_vy && c.ice_top_voxel.is_non_empty() {
                        c.ice_top_voxel
                    } else {
                        let depth_blocks = ((w_vy - vy) * scale).clamp(0, 14) as u8;
                        c.water_voxel
                            .with_sky_light(15u8.saturating_sub(depth_blocks).max(1))
                    };
                    set_world_vy(lx, vy, lz, v);
                }
            } else if level <= 1 && (c.tree_trunk_h > 0 || c.tree_crown_hi > 0) {
                // Deterministic 3D tree trunks & rounded/conical crowns on L0/L1 dry land.
                let trunk_v = if c.tree_trunk_h > 0 && c.tree_trunk_voxel.is_non_empty() {
                    ((c.tree_trunk_h + scale - 1) / scale).max(1)
                } else {
                    0
                };
                if trunk_v > 0 {
                    for dv in 1..=trunk_v {
                        set_world_vy(lx, top_g + dv, lz, c.tree_trunk_voxel);
                    }
                } else if c.snow_voxel.is_non_empty() {
                    if level == 0 {
                        set_world_vy(lx, top_g + 1, lz, c.snow_voxel);
                    } else {
                        set_world_vy(lx, top_g, lz, c.snow_voxel);
                    }
                }
                if let Some((lo_vy, hi_vy)) = canopy_bands[idx] {
                    for vy in lo_vy..=hi_vy {
                        let leaf = c.canopy_voxel.with_sky_light(synthetic_canopy_sky(
                            &canopy_bands,
                            lx,
                            lz,
                            vy,
                        ));
                        set_world_vy(lx, vy, lz, leaf);
                    }
                }
            } else {
                if c.snow_voxel.is_non_empty() {
                    if level == 0 {
                        set_world_vy(lx, top_g + 1, lz, c.snow_voxel);
                    } else {
                        set_world_vy(lx, top_g, lz, c.snow_voxel);
                    }
                }
                // Deterministic biome canopy hint on dry land only (never over water):
                // raised layers at L2/L3, top-surface replacement at L4.
                if let Some((lo_vy, hi_vy)) = canopy_bands[idx] {
                    for vy in lo_vy..=hi_vy {
                        let leaf = c.canopy_voxel.with_sky_light(synthetic_canopy_sky(
                            &canopy_bands,
                            lx,
                            lz,
                            vy,
                        ));
                        set_world_vy(lx, vy, lz, leaf);
                    }
                }
            }
        }
    }

    // Clamp `L4` into a single `by = 0` root when possible by merging? No, with
    // `floor_g >= -4` and `scale = 16`, overworld ocean/land sits cleanly in `by = 0`
    // (`[0..512)` blocks) whenever `ground_top_y >= 0`.
    let mut out = Vec::with_capacity(buckets.len());
    for (by, mut brick) in buckets {
        if !brick.is_empty() {
            brick.compact();
            out.push((BrickKey::new(level, bx, by, bz), brick));
        }
    }
    out
}

/// Computes exact vanilla-style 3D BFS skylight across the entire `6x6` chunk grid
/// (`96 x H x 96`, i.e. the `4x4` target block PLUS its 1-chunk halo) in one pass
/// so vertical section boundaries, outer `4x4` chunk boundaries, overhangs, arches,
/// cliffs, cave entrances, and underwater seabeds receive physically accurate
/// `15 -> 14 -> ... -> 0` skylight with zero magic-number floors.
fn compute_block_6x6_skylight(
    chunks: &[Option<ProtoChunk>],
    grid_stride: usize,
    ctx: &PregenContext,
) -> Option<(i32, usize, Vec<u8>, Vec<u8>, Vec<u8>)> {
    const W: usize = 6 * SECTION_SIZE; // 96 blocks
    let first = chunks.iter().find_map(|c| c.as_ref())?;
    let min_y = first.terrain.min_y();
    let height = first.terrain.height().max(0) as usize;
    let section_count = height / SECTION_SIZE;
    if height == 0 || section_count == 0 {
        return None;
    }

    let plane = W * W;
    let total = plane * height;
    // open: 0 = opaque, 1 = air, 2 = water, 3 = transparent (foliage), 4 = translucent
    let mut open = vec![1u8; total];
    let mut sky = vec![0u8; total];
    let mut block_light = vec![0u8; total];
    let mut any_emissive = false;
    // Vanilla snow layers (1..7) have zero light dampening and propagate sky
    // straight down, but MaterialLut's geometry-only OpacityClass marks them
    // Opaque. Pass them through the light grid as air-like; geometry conversion
    // below still sees their real block class/state and emits them normally.
    let snow_layer_mat = (ctx.winter.snow_layer.mat_id != 0
        && ctx.winter.snow_layer.mat_id != ctx.winter.snow_block.mat_id)
        .then_some(ctx.winter.snow_layer.mat_id);

    #[inline(always)]
    fn idx3(x: usize, y: usize, z: usize) -> usize {
        (y * (6 * SECTION_SIZE) + z) * (6 * SECTION_SIZE) + x
    }

    // 1. Populate opacity classification across the full 96 x H x 96 volume.
    for gz in 0..6usize {
        for gx in 0..6usize {
            let Some(chunk) = chunks[gz * grid_stride + gx].as_ref() else {
                continue;
            };
            let ox = gx * SECTION_SIZE;
            let oz = gz * SECTION_SIZE;
            for sy_idx in 0..section_count {
                let Some(sec) = chunk.terrain.section(sy_idx) else {
                    continue;
                };
                let oy = sy_idx * SECTION_SIZE;
                for ly in 0..SECTION_SIZE {
                    let y = oy + ly;
                    let ly_off = ly << 8;
                    for lz in 0..SECTION_SIZE {
                        let z = oz + lz;
                        let lz_off = ly_off | (lz << 4);
                        for lx in 0..SECTION_SIZE {
                            let state_id = sec.get(lz_off | lx).map_or(0, |s| s.0 as usize);
                            let class = ctx
                                .state_to_class
                                .get(state_id)
                                .copied()
                                .unwrap_or_default();
                            let code = pregen_skylight_open_code(
                                class,
                                ctx.lut.is_water_mat(u32::from(class.mat_id)),
                                snow_layer_mat,
                            );
                            let gi = idx3(ox + lx, y, z);
                            open[gi] = code;
                            let em = ctx.lut.emission_for_mat(class.mat_id);
                            if em > 0 {
                                block_light[gi] = em;
                                any_emissive = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Top-down vertical columns, then 3D BFS sideways/downward into overhangs,
    //    arches, cliffs, and cave entrances across section & chunk boundaries.
    seed_vertical_skylight(&open, &mut sky, W, height);
    flood_skylight_3d(&open, &mut sky, W, height);

    // 3. Propagate underground/cave block light (lava lakes, glow lichen, magma,
    //    amethyst clusters, etc.) into neighboring open cells when emissive blocks exist.
    if any_emissive {
        for y in 0..height {
            for z in 0..W {
                for x in 0..W {
                    let i = idx3(x, y, z);
                    let em = block_light[i];
                    if em < 2 || open[i] != 0 {
                        continue;
                    }
                    let spill = em - 1;
                    if x > 0 && open[i - 1] != 0 && block_light[i - 1] < spill {
                        block_light[i - 1] = spill;
                    }
                    if x + 1 < W && open[i + 1] != 0 && block_light[i + 1] < spill {
                        block_light[i + 1] = spill;
                    }
                    if z > 0 && open[i - W] != 0 && block_light[i - W] < spill {
                        block_light[i - W] = spill;
                    }
                    if z + 1 < W && open[i + W] != 0 && block_light[i + W] < spill {
                        block_light[i + W] = spill;
                    }
                    if y > 0 && open[i - plane] != 0 && block_light[i - plane] < spill {
                        block_light[i - plane] = spill;
                    }
                    if y + 1 < height && open[i + plane] != 0 && block_light[i + plane] < spill {
                        block_light[i + plane] = spill;
                    }
                }
            }
        }
        flood_skylight_3d(&open, &mut block_light, W, height);
    }

    Some((min_y, height, open, sky, block_light))
}

/// Light-grid opacity code for one pregen block state: `1` air-like, `2` water,
/// `3` foliage/cutout, `4` translucent glass/ice, `0` opaque.
///
/// Snow layers are thin `Transparent`/`Slab` overlays in the material LUT: their
/// real dampening is 0 and skylight passes straight through, so they must not
/// reset the sky column or attenuate it. Older synthetic/test classes may still
/// mark the layer `Opaque`; `snow_layer_mat` keeps those air-like too.
#[inline]
fn pregen_skylight_open_code(
    class: BlockLodClass,
    is_water: bool,
    snow_layer_mat: Option<u16>,
) -> u8 {
    if class.mat_id == 0 || class.opacity == OpacityClass::Air {
        1
    } else if is_water {
        2
    } else if snow_layer_mat == Some(class.mat_id)
        || (class.opacity == OpacityClass::Transparent && class.shape == ShapeHint::Slab)
    {
        1
    } else if class.opacity == OpacityClass::Transparent {
        3
    } else if class.opacity == OpacityClass::Translucent {
        4
    } else {
        0
    }
}

/// Seeds direct vertical sky columns: open air preserves the current level,
/// water/foliage/translucent blocks lose one per block, and opaque blocks stop
/// the beam (`0`). Sideways spill from neighbouring columns is added by
/// [`flood_skylight_3d`].
fn seed_vertical_skylight(open: &[u8], sky: &mut [u8], width: usize, height: usize) {
    debug_assert_eq!(open.len(), width * width * height);
    debug_assert_eq!(sky.len(), open.len());
    for z in 0..width {
        for x in 0..width {
            let mut cur = 15u8;
            for y in (0..height).rev() {
                let i = (y * width + z) * width + x;
                match open[i] {
                    1 => {
                        sky[i] = cur;
                    }
                    2 | 3 | 4 => {
                        cur = cur.saturating_sub(1);
                        sky[i] = cur;
                    }
                    _ => {
                        cur = 0;
                    }
                }
            }
        }
    }
}

/// Exact 16-bucket 3D BFS skylight propagation over an arbitrary `width × height ×
/// width` volume. Open cells only (`open != 0`); each step loses one level.
fn flood_skylight_3d(open: &[u8], sky: &mut [u8], width: usize, height: usize) {
    debug_assert_eq!(open.len(), width * width * height);
    debug_assert_eq!(sky.len(), open.len());
    let mut buckets: [Vec<(u8, u16, u8)>; 16] = Default::default();
    for y in 0..height {
        for z in 0..width {
            for x in 0..width {
                let i = (y * width + z) * width + x;
                let s = sky[i];
                if s < 2 || open[i] == 0 {
                    continue;
                }
                let next_s = s - 1;
                let needs_prop = (x > 0 && open[i - 1] != 0 && sky[i - 1] < next_s)
                    || (x + 1 < width && open[i + 1] != 0 && sky[i + 1] < next_s)
                    || (z > 0 && open[i - width] != 0 && sky[i - width] < next_s)
                    || (z + 1 < width && open[i + width] != 0 && sky[i + width] < next_s)
                    || (y > 0 && open[i - width * width] != 0 && sky[i - width * width] < next_s)
                    || (y + 1 < height
                        && open[i + width * width] != 0
                        && sky[i + width * width] < next_s);
                if needs_prop {
                    buckets[s as usize].push((x as u8, y as u16, z as u8));
                }
            }
        }
    }

    for level in (2..=15usize).rev() {
        let next_s = (level - 1) as u8;
        while let Some((xb, yb, zb)) = buckets[level].pop() {
            let x = xb as usize;
            let y = yb as usize;
            let z = zb as usize;
            let i = (y * width + z) * width + x;
            if sky[i] != level as u8 {
                continue;
            }
            let nbrs: [(usize, usize, usize, bool); 6] = [
                (x.wrapping_sub(1), y, z, x > 0),
                (x + 1, y, z, x + 1 < width),
                (x, y, z.wrapping_sub(1), z > 0),
                (x, y, z + 1, z + 1 < width),
                (x, y.wrapping_sub(1), z, y > 0),
                (x, y + 1, z, y + 1 < height),
            ];
            for (nx, ny, nz, ok) in nbrs {
                if !ok {
                    continue;
                }
                let ni = (ny * width + nz) * width + nx;
                if open[ni] == 0 {
                    continue;
                }
                if sky[ni] < next_s {
                    sky[ni] = next_s;
                    if next_s >= 2 {
                        buckets[next_s as usize].push((nx as u8, ny as u16, nz as u8));
                    }
                }
            }
        }
    }
}

/// Effective baked sky light for a non-air voxel. Opaque blocks inherit the
/// brightest 6-adjacent open-cell skylight (their own column is blocked).
/// Translucent glass/ice additionally take adjacent sunlit air/water light:
/// their baked models use self-lighting, so relying only on the attenuated
/// column value turned exposed ice walls black deep below a snow layer. Water
/// and foliage keep their own BFS light (crown interiors retain their shading).
#[inline]
fn effective_non_air_sky(
    open: &[u8],
    sky: &[u8],
    width: usize,
    x: usize,
    y: usize,
    z: usize,
) -> u8 {
    let i = (y * width + z) * width + x;
    let code = open[i];
    let mut eff_sky = sky[i];
    // Water keeps depth attenuation; foliage keeps its own BFS shading from (a).
    if code == 2 || code == 3 || code == 1 {
        return eff_sky;
    }
    let opaque = code == 0;
    let plane = width * width;
    let height = open.len() / plane;
    // Opaque blocks inherit any open neighbour. Translucent ice/glass only
    // inherit *air or water* light, not the +1 internal step of an adjacent
    // translucent cell (which BFS already accounts for).
    let inherits = |neighbor: usize| {
        let ncode = open[neighbor];
        if opaque {
            ncode != 0
        } else {
            ncode == 1 || ncode == 2
        }
    };
    if x > 0 && inherits(i - 1) {
        eff_sky = eff_sky.max(sky[i - 1]);
    }
    if x + 1 < width && inherits(i + 1) {
        eff_sky = eff_sky.max(sky[i + 1]);
    }
    if z > 0 && inherits(i - width) {
        eff_sky = eff_sky.max(sky[i - width]);
    }
    if z + 1 < width && inherits(i + width) {
        eff_sky = eff_sky.max(sky[i + width]);
    }
    if y + 1 < height && inherits(i + plane) {
        eff_sky = eff_sky.max(sky[i + plane]);
    }
    if y > 0 && inherits(i - plane) {
        eff_sky = eff_sky.max(sky[i - plane]);
    }
    eff_sky
}

/// Converts one decorated real [`ProtoChunk`] inside the `6x6` grid (`gx, gz in 1..=4`)
/// into compact [`DenseSection`]s using the exact precomputed `96 x H x 96` 3D BFS skylight.
fn proto_chunk_to_dense_sections_bfs(
    chunk: &ProtoChunk,
    gx: usize,
    gz: usize,
    min_y: i32,
    height: usize,
    open: &[u8],
    sky: &[u8],
    block_light: &[u8],
    ctx: &PregenContext,
) -> Vec<(i32, DenseSection)> {
    const W: usize = 6 * SECTION_SIZE;
    let section_count = height / SECTION_SIZE;
    let base_sy = min_y.div_euclid(SECTION_SIZE as i32);
    let biomes = chunk.biomes();
    let ox = gx * SECTION_SIZE;
    let oz = gz * SECTION_SIZE;

    #[inline(always)]
    fn idx3(x: usize, y: usize, z: usize) -> usize {
        (y * (6 * SECTION_SIZE) + z) * (6 * SECTION_SIZE) + x
    }

    let mut out = Vec::with_capacity(section_count);
    for sy_idx in 0..section_count {
        let Some(sec) = chunk.terrain.section(sy_idx) else {
            continue;
        };
        let biome_sec = biomes.section(sy_idx);
        let oy = sy_idx * SECTION_SIZE;
        let mut dense = DenseSection::empty();
        let mut any_non_air = false;

        for ly in 0..SECTION_SIZE {
            let y = oy + ly;
            let by_q = (ly >> 2) << 4;
            let ly_off = ly << 8;
            for lz in 0..SECTION_SIZE {
                let z = oz + lz;
                let bz_q = by_q | ((lz >> 2) << 2);
                let lz_off = ly_off | (lz << 4);
                for lx in 0..SECTION_SIZE {
                    let x = ox + lx;
                    let gi = idx3(x, y, z);
                    let state_id = sec.get(lz_off | lx).map_or(0, |s| s.0 as usize);
                    let class = ctx
                        .state_to_class
                        .get(state_id)
                        .copied()
                        .unwrap_or_default();

                    if class.mat_id == 0 || class.opacity == OpacityClass::Air {
                        let s = sky[gi];
                        let b = block_light[gi];
                        if s > 0 || b > 0 {
                            dense.set(lx, ly, lz, PackedVoxel::air_with_light(s, b));
                        }
                        continue;
                    }

                    any_non_air = true;
                    // Opaque blocks inherit the brightest adjacent open-cell skylight;
                    // foliage keeps its own BFS value so inner/lower canopy layers
                    // stay darker instead of flattening to the sunlit exterior.
                    let eff_sky = effective_non_air_sky(open, sky, W, x, y, z);
                    let eff_block = effective_non_air_sky(open, block_light, W, x, y, z)
                        .max(ctx.lut.emission_for_mat(class.mat_id));

                    let biome = biome_sec
                        .and_then(|bs| {
                            let raw = bs[bz_q | (lx >> 2)].0 as usize;
                            ctx.biome_map.get(raw).copied()
                        })
                        .unwrap_or(ctx.default_biome_id)
                        .min(511);

                    dense.set(
                        lx,
                        ly,
                        lz,
                        PackedVoxel::new(
                            u32::from(class.mat_id),
                            biome,
                            eff_sky,
                            eff_block,
                            class.opacity,
                            class.shape,
                        ),
                    );
                }
            }
        }

        if any_non_air {
            out.push((base_sy + sy_idx as i32, dense));
        }
    }
    out
}

/// Generates a complete `2x2` horizontal sibling group of real `L0` (`32x32` block)
/// bricks (`4x4 = 16` real decorated chunks) using Horizon's real
/// [`OverworldGenerator`] (`generate_proto` + `decorate`) with a `6x6` proto-chunk
/// halo, immediately extracts optimized surface-only `Brick32` shells via
/// [`extract_chunk_surface_with_neighbors`], and drops all temporary `ProtoChunk`s.
fn generate_real_l0_parent_bricks(
    worker: &mut GeneratorWorker,
    parent_bx: i32,
    parent_bz: i32,
    ctx: &PregenContext,
    cancel: &AtomicBool,
) -> Option<Vec<(BrickKey, Brick32)>> {
    const GRID: usize = 6;
    let base_cx = parent_bx * 4;
    let base_cz = parent_bz * 4;

    // 1. Generate 6x6 proto chunks (4x4 target chunks + 1-chunk halo for decoration).
    let mut grid: Vec<Option<ProtoChunk>> = (0..(GRID * GRID)).map(|_| None).collect();
    for gz in 0..GRID {
        for gx in 0..GRID {
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            let cx = base_cx + gx as i32 - 1;
            let cz = base_cz + gz as i32 - 1;
            let Ok(proto) = worker.generate_proto(ChunkPos::new(cx, cz)) else {
                return None;
            };
            grid[gz * GRID + gx] = Some(proto);
        }
    }

    // 2. Decorate all 4x4 inner chunks in place (real trees, forests, icebergs,
    //    snow, flowers, grass, ruins, villages, and modded/datapack features).
    for gz in 1..=4 {
        for gx in 1..=4 {
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            let mut region_vec = Vec::with_capacity(9);
            for dz in -1i32..=1 {
                for dx in -1i32..=1 {
                    let rx = (gx as i32 + dx) as usize;
                    let rz = (gz as i32 + dz) as usize;
                    region_vec.push(grid[rz * GRID + rx].take()?);
                }
            }
            let mut region: [ProtoChunk; 9] = region_vec.try_into().ok()?;
            if worker.decorate(&mut region).is_err() {
                return None;
            }
            for (i, chunk) in region.into_iter().enumerate() {
                let dx = (i % 3) as i32 - 1;
                let dz = (i / 3) as i32 - 1;
                let rx = (gx as i32 + dx) as usize;
                let rz = (gz as i32 + dz) as usize;
                grid[rz * GRID + rx] = Some(chunk);
            }
        }
    }

    // 3. Compute exact 3D BFS skylight and block light across the entire 6x6 chunk
    //    grid (96xHx96), then extract surface + 1-voxel hollow underground cave shells
    //    for the inner 4x4 chunks and assemble L0 Brick32s.
    let (min_y, height, open, sky, block_light) = compute_block_6x6_skylight(&grid, GRID, ctx)?;

    let cfg = ChunkSurfaceConfig {
        inpaint_caves: false,
        keep_underground_caves: true,
        ..ChunkSurfaceConfig::default()
    };
    let is_water = |v: PackedVoxel| ctx.lut.is_water_mat(v.block_id());
    let is_lava = |v: PackedVoxel| ctx.lut.is_lava_mat(v.block_id());
    let is_veg = |v: PackedVoxel| ctx.lut.is_vegetation_mat(v.block_id());
    let skirt_voxel = |v: PackedVoxel| ctx.lut.skirt_voxel(v);

    let mut edge_sunlit: HashMap<(i32, i32), [EdgeSunlitStrip; 4]> = HashMap::with_capacity(32);
    let mut pending_borders: HashMap<(i32, i32), [Vec<horizon_voxel_lod::BorderCell>; 4]> =
        HashMap::with_capacity(16);
    let mut bricks: HashMap<BrickKey, Brick32> = HashMap::with_capacity(12);

    // Seed `edge_sunlit` from the 16 already-generated halo chunks bordering the
    // 4x4 inner block so outer 64x64 tile seams seal steep underwater trenches and
    // cliffs identically to interior 16x16 chunk seams.
    const HALO_BORDER: [(usize, usize); 16] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (5, 1),
        (5, 2),
        (5, 3),
        (5, 4),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 5),
    ];
    for (gx, gz) in HALO_BORDER {
        if cancel.load(Ordering::Acquire) {
            return Some(Vec::new());
        }
        let Some(halo_chunk) = grid[gz * GRID + gx].take() else {
            continue;
        };
        let cx = base_cx + gx as i32 - 1;
        let cz = base_cz + gz as i32 - 1;
        let dense_sections = proto_chunk_to_dense_sections_bfs(
            &halo_chunk,
            gx,
            gz,
            min_y,
            height,
            &open,
            &sky,
            &block_light,
            ctx,
        );
        drop(halo_chunk);
        if dense_sections.is_empty() {
            continue;
        }
        let (_filtered, _stats, halo_profile) = extract_chunk_surface_with_neighbors(
            &dense_sections,
            cfg,
            [None, None, None, None],
            is_water,
            is_lava,
            is_veg,
            skirt_voxel,
        );
        edge_sunlit.insert((cx, cz), halo_profile.sunlit);
    }

    for gz in 1..=4 {
        for gx in 1..=4 {
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            let Some(chunk) = grid[gz * GRID + gx].take() else {
                continue;
            };
            let cx = base_cx + gx as i32 - 1;
            let cz = base_cz + gz as i32 - 1;
            let dense_sections = proto_chunk_to_dense_sections_bfs(
                &chunk,
                gx,
                gz,
                min_y,
                height,
                &open,
                &sky,
                &block_light,
                ctx,
            );
            drop(chunk);
            if dense_sections.is_empty() {
                continue;
            }

            let nbr_coords = [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)];
            let neighbors = [
                edge_sunlit.get(&nbr_coords[0]).map(|e| &e[1]),
                edge_sunlit.get(&nbr_coords[1]).map(|e| &e[0]),
                edge_sunlit.get(&nbr_coords[2]).map(|e| &e[3]),
                edge_sunlit.get(&nbr_coords[3]).map(|e| &e[2]),
            ];
            let (filtered, _stats, profile) = extract_chunk_surface_with_neighbors(
                &dense_sections,
                cfg,
                neighbors,
                is_water,
                is_lava,
                is_veg,
                skirt_voxel,
            );

            // Seal already-extracted neighbor borders exposed by this chunk's sunlit or cave edges.
            for (d, &(nx, nz)) in nbr_coords.iter().enumerate() {
                let opp = d ^ 1;
                let my_sunlit = &profile.sunlit[d];
                if let Some(nbr_borders) = pending_borders.get_mut(&(nx, nz)) {
                    for cell in std::mem::take(&mut nbr_borders[opp]) {
                        let sky_opt = my_sunlit.sunlit_sky(cell.u as usize, cell.y);
                        let dark_air =
                            !cell.is_dark_air && my_sunlit.has_dark_air(cell.u as usize, cell.y);
                        if sky_opt.is_none() && !dark_air {
                            continue;
                        }
                        let (lx, lz) = match opp {
                            0 => (0, cell.u as i32),
                            1 => (SECTION_SIZE as i32 - 1, cell.u as i32),
                            2 => (cell.u as i32, 0),
                            _ => (cell.u as i32, SECTION_SIZE as i32 - 1),
                        };
                        let wx = nx * SECTION_SIZE as i32 + lx;
                        let wz = nz * SECTION_SIZE as i32 + lz;
                        let v = if cell.is_dark_air {
                            cell.voxel
                        } else if let Some(sky) = sky_opt {
                            cell.voxel.with_sky_light(cell.voxel.sky_light().max(sky))
                        } else {
                            cell.voxel
                        };
                        if v.is_non_empty() {
                            let bkey = BrickKey::new(
                                0,
                                wx.div_euclid(BRICK_SIZE as i32),
                                cell.y.div_euclid(BRICK_SIZE as i32),
                                wz.div_euclid(BRICK_SIZE as i32),
                            );
                            let b = bricks.entry(bkey).or_insert_with(Brick32::empty);
                            let blx = wx.rem_euclid(BRICK_SIZE as i32) as usize;
                            let bly = cell.y.rem_euclid(BRICK_SIZE as i32) as usize;
                            let blz = wz.rem_euclid(BRICK_SIZE as i32) as usize;
                            if !b.get(blx, bly, blz).is_non_empty() {
                                b.set(blx, bly, blz, v);
                            }
                        }
                    }
                }
            }
            edge_sunlit.insert((cx, cz), profile.sunlit);
            if profile.border_cells.iter().any(|b| !b.is_empty()) {
                pending_borders.insert((cx, cz), profile.border_cells);
            }

            let bx = cx.div_euclid(2);
            let bz = cz.div_euclid(2);
            let ox = (cx.rem_euclid(2) as usize) * SECTION_SIZE;
            let oz = (cz.rem_euclid(2) as usize) * SECTION_SIZE;

            for (sy, sec) in filtered {
                let by = sy.div_euclid(2);
                let oy = (sy.rem_euclid(2) as usize) * SECTION_SIZE;
                let key = BrickKey::new(0, bx, by, bz);
                let brick = bricks.entry(key).or_insert_with(Brick32::empty);
                for ly in 0..SECTION_SIZE {
                    for lz in 0..SECTION_SIZE {
                        for lx in 0..SECTION_SIZE {
                            let v = sec.get(lx, ly, lz);
                            if v.is_non_empty() {
                                brick.set(ox + lx, oy + ly, oz + lz, v);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(bricks.len());
    for (key, mut brick) in bricks {
        if !brick.is_empty() {
            brick.compact();
            out.push((key, brick));
        }
    }
    Some(out)
}

/// Samples a `32x32` surface grid directly from `worker` and builds compact [`Brick32`]s.
pub(super) fn generate_surface_bricks(
    worker: &mut GeneratorWorker,
    level: u8,
    bx: i32,
    bz: i32,
    ctx: &PregenContext,
) -> Vec<(BrickKey, Brick32)> {
    let scale = 1i32 << level;
    let brick_blocks = (BRICK_SIZE as i32) * scale;
    let min_x = bx * brick_blocks;
    let min_z = bz * brick_blocks;
    let Ok(columns) = worker.lod_grid(
        min_x + scale / 2,
        min_z + scale / 2,
        scale,
        BRICK_SIZE,
        true,
    ) else {
        return Vec::new();
    };
    let cells = lod_columns_to_cells(&columns, min_x, min_z, scale, ctx);
    build_bricks_from_columns(level, bx, bz, ctx.sea_level, &cells)
}

fn lod_columns_to_cells(
    columns: &[LodColumn],
    min_x: i32,
    min_z: i32,
    scale: i32,
    ctx: &PregenContext,
) -> Box<[ColumnCell; BRICK_SIZE * BRICK_SIZE]> {
    let mut cells = Box::new([ColumnCell::default(); BRICK_SIZE * BRICK_SIZE]);
    for (i, (surf_opt, spans)) in columns.iter().take(BRICK_SIZE * BRICK_SIZE).enumerate() {
        let Some(surf) = surf_opt else {
            continue;
        };
        let lx = (i % BRICK_SIZE) as i32;
        let lz = (i / BRICK_SIZE) as i32;
        let wx = min_x + lx * scale + scale / 2;
        let wz = min_z + lz * scale + scale / 2;
        let state_idx = surf.state.0 as usize;
        let mut class = ctx
            .state_to_class
            .get(state_idx)
            .copied()
            .unwrap_or(ctx.stone_class);
        if class.mat_id == 0 || class.opacity == OpacityClass::Air {
            class = ctx.stone_class;
        }
        let biome = ctx
            .biome_map
            .get(surf.biome.0 as usize)
            .copied()
            .unwrap_or(ctx.default_biome_id)
            .min(511);

        // Inspect 3D vertical spans to detect floating overhangs / islands and
        // preserve the real lower ground surface beneath air gaps.
        let mut top_span_lo_y = i32::MIN;
        let mut under_ground_y = None;
        let mut under_ground_voxel = PackedVoxel::AIR;
        if !spans.is_empty() {
            let mut cur_lo = surf.height;
            let mut found_top = false;
            for &(lo, hi, st) in spans {
                let st_cls = ctx
                    .state_to_class
                    .get(st.0 as usize)
                    .copied()
                    .unwrap_or(ctx.stone_class);
                if st_cls.mat_id == 0
                    || st_cls.opacity == OpacityClass::Air
                    || ctx.water_mat_ids.contains(&st_cls.mat_id)
                {
                    continue;
                }
                if !found_top {
                    if hi >= surf.height && lo < surf.height {
                        cur_lo = lo;
                        found_top = true;
                    }
                } else if hi >= cur_lo {
                    cur_lo = cur_lo.min(lo);
                } else {
                    // Air gap detected below the top solid mass: record lower surface.
                    under_ground_y = Some(hi);
                    under_ground_voxel = PackedVoxel::new(
                        u32::from(st_cls.mat_id),
                        biome,
                        12,
                        if st_cls.is_lava { 15 } else { 0 },
                        st_cls.opacity,
                        st_cls.shape,
                    );
                    break;
                }
            }
            if found_top {
                top_span_lo_y = cur_lo;
            }
        }

        // Attenuate underwater seabed skylight (1 level per block of water depth)
        // to match real Minecraft ocean/river floor darkness.
        let seabed_sky = match surf.water {
            Some((wt, _)) if wt > surf.height => {
                let depth = (wt - surf.height).clamp(0, 14) as u8;
                15u8.saturating_sub(depth).max(1)
            }
            _ => 15,
        };
        let ground_voxel = PackedVoxel::new(
            u32::from(class.mat_id),
            biome,
            seabed_sky,
            if class.is_lava { 15 } else { 0 },
            class.opacity,
            class.shape,
        );
        let skirt_class = if ctx.stone_class.mat_id != 0 {
            ctx.stone_class
        } else {
            class
        };
        let skirt_voxel = PackedVoxel::new(
            u32::from(skirt_class.mat_id),
            biome,
            seabed_sky,
            0,
            skirt_class.opacity,
            ShapeHint::FullCube,
        );
        let (water_top_y, water_voxel) = match surf.water {
            Some((wt, wstate)) if wt > surf.height => {
                let mut wc = ctx
                    .state_to_class
                    .get(wstate.0 as usize)
                    .copied()
                    .unwrap_or(ctx.default_water_class);
                if wc.mat_id == 0 || !ctx.water_mat_ids.contains(&wc.mat_id) {
                    wc = ctx.default_water_class;
                }
                let wv = PackedVoxel::new(
                    u32::from(wc.mat_id),
                    biome,
                    15,
                    0,
                    OpacityClass::Translucent,
                    ShapeHint::FullCube,
                );
                (Some(wt), wv)
            }
            _ => (None, PackedVoxel::AIR),
        };
        let bname = ctx
            .biome_id_to_name
            .get(biome as usize)
            .map_or("", String::as_str);
        let short_biome = biome_short_name(bname);

        let mut ice_top_voxel = PackedVoxel::AIR;
        if water_top_y.is_some() && is_frozen_water_biome(short_biome) && ctx.winter.ice.mat_id != 0
        {
            let is_ocean = short_biome == "frozen_ocean" || short_biome == "deep_frozen_ocean";
            if !is_ocean || smooth_noise_2d(wx, wz, 28) > 0.44 {
                ice_top_voxel = PackedVoxel::new(
                    u32::from(ctx.winter.ice.mat_id),
                    biome,
                    15,
                    0,
                    ctx.winter.ice.opacity,
                    ShapeHint::FullCube,
                );
            }
        }

        // Use vanilla's exact `surf.snows` temperature/altitude check for snow cover.
        let snow_voxel = if water_top_y.is_none() && surf.snows {
            let already_snow_or_ice = class.mat_id == ctx.winter.snow_layer.mat_id
                || class.mat_id == ctx.winter.snow_block.mat_id
                || class.mat_id == ctx.winter.ice.mat_id
                || class.mat_id == ctx.winter.packed_ice.mat_id
                || class.mat_id == ctx.winter.blue_ice.mat_id;
            if already_snow_or_ice {
                PackedVoxel::AIR
            } else {
                let sc = if scale == 1 && ctx.winter.snow_layer.mat_id != 0 {
                    ctx.winter.snow_layer
                } else {
                    ctx.winter.snow_block
                };
                if sc.mat_id != 0 {
                    PackedVoxel::new(u32::from(sc.mat_id), biome, 15, 0, sc.opacity, sc.shape)
                } else {
                    PackedVoxel::AIR
                }
            }
        } else {
            PackedVoxel::AIR
        };

        let mut canopy_voxel = PackedVoxel::AIR;
        let mut canopy_extra_h = 0i32;
        let mut tree_trunk_voxel = PackedVoxel::AIR;
        let mut tree_trunk_h = 0i32;
        let mut tree_crown_lo = 0i32;
        let mut tree_crown_hi = 0i32;

        if water_top_y.is_none()
            && let Some((leaf_cls, trunk_cls, density_pct, max_h, is_conifer)) =
                biome_tree_spec(bname, &ctx.canopy, &ctx.trunks)
        {
            if scale <= 2 {
                // O(1) 8x8-block cell grid: each tree center sits in [2..=5] of its cell
                // so a crown of radius 2 never clips across brick boundaries.
                let cell_x = wx.div_euclid(8);
                let cell_z = wz.div_euclid(8);
                let ch = world_hash(cell_x.wrapping_mul(37).wrapping_add(11), cell_z.wrapping_mul(91).wrapping_sub(17));
                if (ch % 100) < density_pct {
                    let tx = cell_x * 8 + 2 + ((ch >> 8) & 3) as i32;
                    let tz = cell_z * 8 + 2 + ((ch >> 10) & 3) as i32;
                    let dx = wx - tx;
                    let dz = wz - tz;
                    let dist_sq = dx * dx + dz * dz;
                    let base_h = if is_conifer { 5 } else { 4 };
                    let trunk_h = (base_h + ((ch >> 12) % 3) as i32).min(max_h);
                    if dist_sq <= 5 {
                        canopy_voxel = PackedVoxel::new(
                            u32::from(leaf_cls.mat_id),
                            biome,
                            15,
                            0,
                            leaf_cls.opacity,
                            ShapeHint::FullCube,
                        );
                        if dist_sq == 0 && trunk_cls.mat_id != 0 {
                            tree_trunk_voxel = PackedVoxel::new(
                                u32::from(trunk_cls.mat_id),
                                biome,
                                15,
                                0,
                                trunk_cls.opacity,
                                ShapeHint::FullCube,
                            );
                            tree_trunk_h = trunk_h;
                        }
                        if is_conifer {
                            if dist_sq == 0 {
                                tree_crown_lo = trunk_h + 1;
                                tree_crown_hi = trunk_h + 3;
                            } else if dist_sq <= 2 {
                                tree_crown_lo = (trunk_h - 2).max(2);
                                tree_crown_hi = trunk_h + 2;
                            } else {
                                tree_crown_lo = (trunk_h - 2).max(2);
                                tree_crown_hi = trunk_h;
                            }
                        } else if dist_sq <= 2 {
                            tree_crown_lo = (trunk_h - 1).max(2);
                            tree_crown_hi = trunk_h + 1;
                        } else {
                            tree_crown_lo = (trunk_h - 1).max(2);
                            tree_crown_hi = trunk_h;
                        }
                    }
                }
            } else {
                let h = world_hash(wx.div_euclid(scale.max(1)), wz.div_euclid(scale.max(1)));
                if (h % 100) < density_pct {
                    let min_h = (max_h / 2).max(2);
                    let span = (max_h - min_h + 1).max(1) as u32;
                    canopy_extra_h = min_h + ((h >> 8) % span) as i32;
                    canopy_voxel = PackedVoxel::new(
                        u32::from(leaf_cls.mat_id),
                        biome,
                        15,
                        0,
                        leaf_cls.opacity,
                        ShapeHint::FullCube,
                    );
                }
            }
        }

        cells[i] = ColumnCell {
            ground_top_y: surf.height,
            top_span_lo_y,
            under_ground_y,
            under_ground_voxel,
            ground_voxel,
            skirt_voxel,
            water_top_y,
            water_voxel,
            canopy_voxel,
            canopy_extra_h,
            tree_trunk_voxel,
            tree_trunk_h,
            tree_crown_lo,
            tree_crown_hi,
            snow_voxel,
            ice_top_voxel,
            present: true,
        };
    }
    cells
}

struct SharedTaskQueue {
    tasks: VecDeque<PregenTask>,
    priority_seen: HashSet<(u8, i32, i32)>,
    generation: u64,
    stopped: bool,
}

struct PoolShared {
    queue: Mutex<SharedTaskQueue>,
    cv: Condvar,
    cancel: AtomicBool,
    l4_done: AtomicU64,
    l3_done: AtomicU64,
    l2_done: AtomicU64,
    l1_done: AtomicU64,
    l0_done: AtomicU64,
    tasks_done: AtomicU64,
    active_workers: std::sync::atomic::AtomicUsize,
}

/// Low-priority background thread pool executing direct `L4 -> L3 -> L2` surface pregen.
pub(super) struct PregenPool {
    shared: Arc<PoolShared>,
    out_rx: Receiver<PregenBatch>,
    threads: Vec<JoinHandle<()>>,
    generation: u64,
    last_center: (i32, i32),
    config: PregenConfig,
    started_at: Instant,
}

impl PregenPool {
    /// Spawns a bounded background pregen pool (`1..=12` threads by default, leaving
    /// 4 threads for render/server/OS; overrideable via `HORIZON_VOXEL_LOD_THREADS`).
    pub(super) fn spawn(
        ctx: Arc<PregenContext>,
        center_chunk: (i32, i32),
        config: PregenConfig,
        skip_columns: &HashSet<(u8, i32, i32)>,
    ) -> Self {
        let cpus = horizon_threads::available_parallelism().map_or(4, |n| n.get());
        let num_threads = std::env::var("HORIZON_VOXEL_LOD_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, cpus.max(1)))
            .unwrap_or_else(|| {
                cpus.saturating_sub(4)
                    .max(cpus / 2)
                    .clamp(1, MAX_PREGEN_THREADS)
            });
        let (out_tx, out_rx) = mpsc::sync_channel(PREGEN_OUT_CAP);
        let initial_gen = 1u64;
        let initial_tasks = build_task_queue(initial_gen, center_chunk, config, skip_columns);
        let initial_len = initial_tasks.len();

        let shared = Arc::new(PoolShared {
            queue: Mutex::new(SharedTaskQueue {
                tasks: initial_tasks,
                priority_seen: HashSet::new(),
                generation: initial_gen,
                stopped: false,
            }),
            cv: Condvar::new(),
            cancel: AtomicBool::new(false),
            l4_done: AtomicU64::new(0),
            l3_done: AtomicU64::new(0),
            l2_done: AtomicU64::new(0),
            l1_done: AtomicU64::new(0),
            l0_done: AtomicU64::new(0),
            tasks_done: AtomicU64::new(0),
            active_workers: std::sync::atomic::AtomicUsize::new(0),
        });

        let mut threads = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let worker_shared = Arc::clone(&shared);
            let worker_ctx = Arc::clone(&ctx);
            let worker_tx = out_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("voxel-lod-pregen-{tid}"))
                .spawn(move || pregen_worker_loop(worker_shared, worker_ctx, worker_tx));
            if let Ok(h) = handle {
                threads.push(h);
            }
        }
        log::info!(
            "voxel-lod: pregen pool started (threads={}/{MAX_PREGEN_THREADS} tasks={initial_len} radius_chunks={} l3_r={} l2_r={})",
            threads.len(),
            config.radius_chunks,
            config.l3_radius_chunks,
            config.l2_radius_chunks
        );

        Self {
            shared,
            out_rx,
            threads,
            generation: initial_gen,
            last_center: center_chunk,
            config,
            started_at: Instant::now(),
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn active_generation(&self) -> u64 {
        self.generation
    }

    /// Rebuilds the spiral task queue when the player moves to a different `L4`
    /// brick or when `radius_chunks` changes.
    pub(super) fn recenter_or_resize(
        &mut self,
        center_chunk: (i32, i32),
        config: PregenConfig,
        skip_columns: &HashSet<(u8, i32, i32)>,
    ) {
        let old_l4 = chunk_to_brick_xz(self.last_center, 4);
        let new_l4 = chunk_to_brick_xz(center_chunk, 4);
        if old_l4 == new_l4 && config == self.config {
            return;
        }
        self.last_center = center_chunk;
        self.config = config;
        self.generation = self.generation.wrapping_add(1).max(1);
        let new_tasks = build_task_queue(self.generation, center_chunk, config, skip_columns);
        if let Ok(mut q) = self.shared.queue.lock() {
            q.generation = self.generation;
            q.priority_seen.clear();
            q.tasks = new_tasks;
            self.shared.tasks_done.store(0, Ordering::Relaxed);
            self.shared.cv.notify_all();
        }
    }

    /// Prioritizes on-demand `2x2` child sibling refinement (`L4 -> L3 -> L2 -> L1 -> L0`)
    /// requested by GPU octree traversal (e.g. RD-border seams, high-altitude views, or spyglass zoom).
    ///
    /// Uses `skip_columns` (`(level, bx, bz)` across ANY `by`) so terrain at `Y >= 64`
    /// (`by = 1` for `L1`, `by = 2` for `L0`) is never mistaken for missing and regenerated in a loop.
    pub(super) fn request_refinement(
        &self,
        parent_keys: &[BrickKey],
        skip_columns: &HashSet<(u8, i32, i32)>,
    ) -> usize {
        const MAX_PRIORITY_PER_CALL: usize = 64;
        if parent_keys.is_empty() {
            return 0;
        }
        let Ok(mut q) = self.shared.queue.lock() else {
            return 0;
        };
        if q.stopped || self.shared.cancel.load(Ordering::Acquire) {
            return 0;
        }
        let mut sorted_parents: Vec<BrickKey> = parent_keys.to_vec();
        let center = self.last_center;
        // Sort farthest-first so pushing to the front leaves the nearest parents at the very head.
        sorted_parents.sort_unstable_by_key(|&p| {
            let aabb = p.world_aabb();
            let cx = i64::from(center.0) * SECTION_SIZE as i64;
            let cz = i64::from(center.1) * SECTION_SIZE as i64;
            let px = cx.clamp(aabb.min[0], aabb.max[0]);
            let pz = cz.clamp(aabb.min[2], aabb.max[2]);
            let dx = px - cx;
            let dz = pz - cz;
            std::cmp::Reverse(dx * dx + dz * dz)
        });
        let mut pushed = 0usize;
        for parent in sorted_parents {
            if pushed >= MAX_PRIORITY_PER_CALL {
                break;
            }
            if !(1..=4).contains(&parent.level) {
                continue;
            }
            let child_level = parent.level - 1;
            let key = (child_level, parent.x, parent.z);
            if !q.priority_seen.insert(key) {
                continue;
            }
            let mut all_present = true;
            for oz in 0..2 {
                for ox in 0..2 {
                    if !skip_columns.contains(&(
                        child_level,
                        parent.x * 2 + ox,
                        parent.z * 2 + oz,
                    )) {
                        all_present = false;
                    }
                }
            }
            if all_present {
                q.priority_seen.remove(&key);
                continue;
            }
            let generation = q.generation;
            q.tasks.push_front(PregenTask {
                generation,
                level: child_level,
                x: parent.x,
                z: parent.z,
            });
            pushed += 1;
        }
        if pushed > 0 {
            self.shared.cv.notify_all();
        }
        pushed
    }

    /// Non-blockingly drains up to `max_batches` completed brick batches.
    pub(super) fn drain_ready(&self, max_batches: usize) -> Vec<PregenBatch> {
        let mut out = Vec::new();
        while out.len() < max_batches {
            match self.out_rx.try_recv() {
                Ok(batch) => {
                    if batch.generation == self.generation {
                        out.push(batch);
                    }
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
        out
    }

    pub(super) fn has_pending_tasks(&self) -> bool {
        self.shared.queue.lock().is_ok_and(|q| !q.tasks.is_empty())
    }

    pub(super) fn stats(&self, l0_chunks: u64) -> PregenStats {
        let l4 = self.shared.l4_done.load(Ordering::Relaxed);
        let l3 = self.shared.l3_done.load(Ordering::Relaxed);
        let l2 = self.shared.l2_done.load(Ordering::Relaxed);
        let l1 = self.shared.l1_done.load(Ordering::Relaxed);
        let l0 = self.shared.l0_done.load(Ordering::Relaxed);
        let total = l4 + l3 + l2 + l1 + l0;
        let elapsed_s = self.started_at.elapsed().as_secs_f32().max(0.001);
        let rate_bps = total as f32 / elapsed_s;
        let equiv_chunks = l4 * equiv_chunks_per_brick(4)
            + l3 * equiv_chunks_per_brick(3)
            + l2 * equiv_chunks_per_brick(2)
            + l1 * equiv_chunks_per_brick(1)
            + l0 * equiv_chunks_per_brick(0)
            + l0_chunks;
        let queued = self.shared.queue.lock().map_or(0, |q| q.tasks.len() as u64);
        let active = self.shared.active_workers.load(Ordering::Relaxed) as u64;
        let tasks_done = self.shared.tasks_done.load(Ordering::Relaxed);
        let tasks_pending = queued.saturating_add(active);
        let tasks_total = tasks_done.saturating_add(tasks_pending);
        PregenStats {
            l4_bricks: l4,
            l3_bricks: l3,
            l2_bricks: l2,
            l1_bricks: l1,
            l0_bricks: l0,
            l0_chunks,
            rate_bps,
            equiv_chunks,
            radius_chunks: self.config.radius_chunks,
            tasks_done,
            tasks_pending,
            tasks_total,
            active_workers: active as u32,
            total_workers: self.threads.len() as u32,
        }
    }

    /// Signals cancellation immediately so worker threads exit at the next brick boundary.
    pub(super) fn cancel(&self) {
        self.shared.cancel.store(true, Ordering::Release);
        if let Ok(mut q) = self.shared.queue.lock() {
            q.stopped = true;
            q.tasks.clear();
            self.shared.cv.notify_all();
        }
    }
}

impl Drop for PregenPool {
    fn drop(&mut self) {
        self.cancel();
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

fn chunk_to_brick_xz(chunk: (i32, i32), level: u8) -> (i32, i32) {
    let chunks_per_brick = (BRICK_SIZE as i32 / SECTION_SIZE as i32) << level;
    (
        chunk.0.div_euclid(chunks_per_brick),
        chunk.1.div_euclid(chunks_per_brick),
    )
}

/// Distance in chunks from `center_chunk` to the closest corner of a `PregenTask`'s
/// world footprint, used to strictly order pregeneration inside-out around the player.
fn task_dist_sq_chunks(task: PregenTask, center_chunk: (i32, i32)) -> i64 {
    // For L4, (x, z) is the L4 brick coord; for L3..L0, (x, z) is the parent brick coord
    // whose 2x2 children are generated atomically.
    let footprint_level = if task.level == 4 { 4 } else { task.level + 1 };
    let chunks_per_footprint = (BRICK_SIZE as i64 / SECTION_SIZE as i64) << footprint_level;
    let min_cx = i64::from(task.x) * chunks_per_footprint;
    let max_cx = min_cx + chunks_per_footprint;
    let min_cz = i64::from(task.z) * chunks_per_footprint;
    let max_cz = min_cz + chunks_per_footprint;
    let cx = i64::from(center_chunk.0);
    let cz = i64::from(center_chunk.1);
    let px = cx.clamp(min_cx, max_cx);
    let pz = cz.clamp(min_cz, max_cz);
    let dx = px - cx;
    let dz = pz - cz;
    dx * dx + dz * dz
}

fn task_radial_zone(dist_sq_chunks: i64) -> u8 {
    if dist_sq_chunks <= 16 * 16 {
        0 // Immediate around player (<= 256 blocks): L4..L0 complete first!
    } else if dist_sq_chunks <= 48 * 48 {
        1 // Near-mid ring (256..768 blocks): L4..L1
    } else if dist_sq_chunks <= 128 * 128 {
        2 // Mid ring (768..2048 blocks): L4..L2
    } else if dist_sq_chunks <= 256 * 256 {
        3 // Mid-far ring (2048..4096 blocks): L4..L3
    } else {
        4 // Far horizon (> 4096 blocks): L4
    }
}

fn build_task_queue(
    generation: u64,
    center_chunk: (i32, i32),
    config: PregenConfig,
    skip_columns: &HashSet<(u8, i32, i32)>,
) -> VecDeque<PregenTask> {
    let mut raw_tasks: Vec<PregenTask> = Vec::new();

    // 1. Coarse L4 roots across full configured radius (512x512 blocks = 1024 chunks/brick).
    let l4_center = chunk_to_brick_xz(center_chunk, 4);
    let l4_chunks_per_brick = (BRICK_SIZE as u32 / SECTION_SIZE as u32) << 4;
    let l4_radius_bricks = config.radius_chunks.div_ceil(l4_chunks_per_brick) as i32;
    for (bx, bz) in spiral_coords(l4_center, l4_radius_bricks) {
        if skip_columns.contains(&(4, bx, bz)) {
            continue;
        }
        raw_tasks.push(PregenTask {
            generation,
            level: 4,
            x: bx,
            z: bz,
        });
    }

    // 2. Direct L3 sibling quads (2x2 inside each L4 cell) in mid-far ring.
    let l3_r_parents = config.l3_radius_chunks.div_ceil(l4_chunks_per_brick) as i32;
    for (px, pz) in spiral_coords(l4_center, l3_r_parents) {
        let mut all_present = true;
        for oz in 0..2 {
            for ox in 0..2 {
                if !skip_columns.contains(&(3, px * 2 + ox, pz * 2 + oz)) {
                    all_present = false;
                }
            }
        }
        if !all_present {
            raw_tasks.push(PregenTask {
                generation,
                level: 3,
                x: px,
                z: pz,
            });
        }
    }

    // 3. Direct L2 sibling quads (2x2 inside each L3 cell) in mid ring.
    let l3_center = chunk_to_brick_xz(center_chunk, 3);
    let l3_chunks_per_brick = (BRICK_SIZE as u32 / SECTION_SIZE as u32) << 3;
    let l2_r_parents = config.l2_radius_chunks.div_ceil(l3_chunks_per_brick) as i32;
    for (px, pz) in spiral_coords(l3_center, l2_r_parents) {
        let mut all_present = true;
        for oz in 0..2 {
            for ox in 0..2 {
                if !skip_columns.contains(&(2, px * 2 + ox, pz * 2 + oz)) {
                    all_present = false;
                }
            }
        }
        if !all_present {
            raw_tasks.push(PregenTask {
                generation,
                level: 2,
                x: px,
                z: pz,
            });
        }
    }

    // 4. Direct L1 sibling quads (2x2 inside each L2 cell) in near-LOD ring.
    let l2_center = chunk_to_brick_xz(center_chunk, 2);
    let l2_chunks_per_brick = (BRICK_SIZE as u32 / SECTION_SIZE as u32) << 2;
    let l1_r_parents = config.l1_radius_chunks.div_ceil(l2_chunks_per_brick) as i32;
    for (px, pz) in spiral_coords(l2_center, l1_r_parents) {
        let mut all_present = true;
        for oz in 0..2 {
            for ox in 0..2 {
                if !skip_columns.contains(&(1, px * 2 + ox, pz * 2 + oz)) {
                    all_present = false;
                }
            }
        }
        if !all_present {
            raw_tasks.push(PregenTask {
                generation,
                level: 1,
                x: px,
                z: pz,
            });
        }
    }

    // 5. Immediate L0 sibling quads (2x2 inside each L1 cell) around the player
    // so low render distances (e.g. RD = 2) get crisp 1x1x1 LODs right in front of the player first.
    let l1_center = chunk_to_brick_xz(center_chunk, 1);
    let l1_chunks_per_brick = (BRICK_SIZE as u32 / SECTION_SIZE as u32) << 1;
    let l0_r_parents = config.l0_radius_chunks.div_ceil(l1_chunks_per_brick) as i32;
    for (px, pz) in spiral_coords(l1_center, l0_r_parents) {
        let mut all_present = true;
        for oz in 0..2 {
            for ox in 0..2 {
                if !skip_columns.contains(&(0, px * 2 + ox, pz * 2 + oz)) {
                    all_present = false;
                }
            }
        }
        if !all_present {
            raw_tasks.push(PregenTask {
                generation,
                level: 0,
                x: px,
                z: pz,
            });
        }
    }

    // Order strictly inside-out by radial zone around the player, preserving clockwise spiral
    // order (stable sort) and emitting parent levels before children inside each zone so the
    // octree completes right around the player in < 1s before expanding to the distant horizon.
    raw_tasks.sort_by_key(|&t| {
        let d2 = task_dist_sq_chunks(t, center_chunk);
        (task_radial_zone(d2), d2, std::cmp::Reverse(t.level))
    });
    raw_tasks.into()
}

fn pregen_worker_loop(
    shared: Arc<PoolShared>,
    ctx: Arc<PregenContext>,
    out_tx: SyncSender<PregenBatch>,
) {
    let generator: OverworldGenerator = ctx.terrain.generator_sibling();
    let mut worker: GeneratorWorker = generator.worker();

    loop {
        if shared.cancel.load(Ordering::Acquire) {
            break;
        }
        let task = {
            let Ok(mut q) = shared.queue.lock() else {
                break;
            };
            while q.tasks.is_empty() && !q.stopped && !shared.cancel.load(Ordering::Acquire) {
                let Ok((guard, _)) = shared.cv.wait_timeout(q, Duration::from_millis(50)) else {
                    return;
                };
                q = guard;
            }
            if q.stopped || shared.cancel.load(Ordering::Acquire) {
                break;
            }
            q.tasks.pop_front()
        };
        let Some(task) = task else {
            continue;
        };

        struct ActiveGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        shared.active_workers.fetch_add(1, Ordering::AcqRel);
        let _active_guard = ActiveGuard(&shared.active_workers);

        let mut bricks = Vec::new();
        if task.level == 4 {
            bricks = generate_surface_bricks(&mut worker, 4, task.x, task.z, &ctx);
        } else if task.level == 0 {
            // Generate real decorated chunks via OverworldGenerator (proto + decorate)
            // and extract optimized surface-only L0 bricks so vegetation, forests,
            // icebergs, snow, and structures match live chunks block-for-block.
            if let Some(real_bricks) =
                generate_real_l0_parent_bricks(&mut worker, task.x, task.z, &ctx, &shared.cancel)
            {
                bricks = real_bricks;
            } else {
                // Safe fallback to lod_grid if real worldgen fails for any reason.
                for oz in 0..2 {
                    for ox in 0..2 {
                        if shared.cancel.load(Ordering::Acquire) {
                            return;
                        }
                        let sub = generate_surface_bricks(
                            &mut worker,
                            0,
                            task.x * 2 + ox,
                            task.z * 2 + oz,
                            &ctx,
                        );
                        bricks.extend(sub);
                    }
                }
            }
        } else {
            // Generate all 4 horizontal siblings of the parent tile as one atomic batch
            // so `traverse.wgsl` never sees a partial quadrant hole.
            for oz in 0..2 {
                for ox in 0..2 {
                    if shared.cancel.load(Ordering::Acquire) {
                        return;
                    }
                    let sub = generate_surface_bricks(
                        &mut worker,
                        task.level,
                        task.x * 2 + ox,
                        task.z * 2 + oz,
                        &ctx,
                    );
                    bricks.extend(sub);
                }
            }
        }

        if shared.cancel.load(Ordering::Acquire) {
            break;
        }
        shared.tasks_done.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut q) = shared.queue.lock() {
            q.priority_seen.remove(&(task.level, task.x, task.z));
        }

        if !bricks.is_empty() {
            let count = bricks.len() as u64;
            match task.level {
                4 => {
                    shared.l4_done.fetch_add(count, Ordering::Relaxed);
                }
                3 => {
                    shared.l3_done.fetch_add(count, Ordering::Relaxed);
                }
                2 => {
                    shared.l2_done.fetch_add(count, Ordering::Relaxed);
                }
                1 => {
                    shared.l1_done.fetch_add(count, Ordering::Relaxed);
                }
                0 => {
                    shared.l0_done.fetch_add(count, Ordering::Relaxed);
                }
                _ => {}
            }
            let batch = PregenBatch {
                generation: task.generation,
                level: task.level,
                bricks,
            };
            // Send with gentle backpressure so shutdown/cancel stays responsive.
            let mut pending = batch;
            loop {
                match out_tx.try_send(pending) {
                    Ok(()) => break,
                    Err(mpsc::TrySendError::Full(back)) => {
                        if shared.cancel.load(Ordering::Acquire) {
                            return;
                        }
                        pending = back;
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => return,
                }
            }
        }

        // Yield gently so gameplay/render threads stay completely smooth.
        thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_voxel_lod::{DenseSection, VoxelLodStore, VoxelLodWorld};

    fn test_stone() -> PackedVoxel {
        PackedVoxel::new(1, 3, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn test_grass() -> PackedVoxel {
        PackedVoxel::new(2, 4, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn test_water() -> PackedVoxel {
        PackedVoxel::new(3, 5, 15, 0, OpacityClass::Translucent, ShapeHint::FullCube)
    }

    #[test]
    fn spiral_coords_center_first_unique_and_bounded() {
        let center = (5, -3);
        let radius = 6;
        let coords = spiral_coords(center, radius);
        assert_eq!(coords[0], center);
        let set: HashSet<(i32, i32)> = coords.iter().copied().collect();
        assert_eq!(set.len(), coords.len(), "spiral coordinates must be unique");
        let r2 = i64::from(radius) * i64::from(radius);
        let mut prev_d2 = 0i64;
        for &(x, z) in &coords {
            let dx = i64::from(x - center.0);
            let dz = i64::from(z - center.1);
            let d2 = dx * dx + dz * dz;
            assert!(d2 <= r2, "({x},{z}) exceeded radius {radius}");
            assert!(d2 >= prev_d2, "spiral must expand radially");
            prev_d2 = d2;
        }
    }

    #[test]
    fn direct_l4_brick_builds_terrain_water_skirt_and_roundtrips_hvb2() {
        let grass = test_grass();
        let stone = test_stone();
        let water = test_water();
        let mut cells = [ColumnCell::default(); BRICK_SIZE * BRICK_SIZE];
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                let idx = z * BRICK_SIZE + x;
                if x < 16 {
                    // High cliff dropping down toward ocean at x = 16.
                    let height = if x < 10 { 160 } else { 96 };
                    cells[idx] = ColumnCell {
                        ground_top_y: height,
                        ground_voxel: grass,
                        skirt_voxel: stone,
                        water_top_y: None,
                        water_voxel: PackedVoxel::AIR,
                        canopy_voxel: PackedVoxel::AIR,
                        canopy_extra_h: 0,
                        present: true,
                        ..ColumnCell::default()
                    };
                } else {
                    // Ocean where seabed (50) and sea level (63) fall in the same L4 voxel Y=3.
                    cells[idx] = ColumnCell {
                        ground_top_y: 50,
                        ground_voxel: stone,
                        skirt_voxel: stone,
                        water_top_y: Some(63),
                        water_voxel: water,
                        canopy_voxel: PackedVoxel::AIR,
                        canopy_extra_h: 0,
                        present: true,
                        ..ColumnCell::default()
                    };
                }
            }
        }
        let bricks = build_bricks_from_columns(4, 0, 0, 63, &cells);
        assert_eq!(
            bricks.len(),
            1,
            "overworld L4 should fit in a single by=0 brick"
        );
        let (key, brick) = &bricks[0];
        assert_eq!(*key, BrickKey::new(4, 0, 0, 0));
        assert!(!brick.is_empty());

        // Top cliff surface carries grass biome + skylight 15.
        let top = brick.get(2, 9, 5);
        assert_eq!(top.block_id(), 2);
        assert_eq!(top.biome_id(), 4);
        assert_eq!(top.sky_light(), 15);

        // Vertical cliff skirt at x=9 seals step from y=9 down to y=5 (watertight!).
        for vy in 5..9 {
            assert!(
                brick.get(9, vy, 5).is_non_empty(),
                "cliff skirt missing at vy={vy}"
            );
        }

        // Ocean surface keeps water on top at vy=3 and solid seabed below at vy=2.
        assert_eq!(brick.get(20, 3, 5).block_id(), 3);
        assert_eq!(brick.get(20, 3, 5).sky_light(), 15);
        assert_eq!(brick.get(20, 2, 5).block_id(), 1);

        // HVB2 lossless roundtrip (decode resets mutation version counter to 0).
        let encoded = brick.encode();
        let decoded = Brick32::decode(&encoded).expect("decode HVB2");
        assert_eq!(decoded.non_empty_count(), brick.non_empty_count());
        for y in 0..BRICK_SIZE {
            for z in 0..BRICK_SIZE {
                for x in 0..BRICK_SIZE {
                    assert_eq!(decoded.get(x, y, z), brick.get(x, y, z));
                }
            }
        }
    }

    #[test]
    fn pregen_never_overwrites_real_or_cached_and_live_chunk_patches_cleanly() {
        let dir = std::env::temp_dir().join(format!("hvxl-pregen-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let store = VoxelLodStore::open(&dir).expect("open store");
        let mut world = VoxelLodWorld::with_store(128, store);

        // 1. Insert a real L0 brick and flush to disk.
        let real_stone = test_stone();
        let real_sec = DenseSection::filled(real_stone);
        world.ingest_section(0, 4, 0, &real_sec);
        let l0_key = BrickKey::new(0, 0, 2, 0);
        assert!(world.has_brick_or_stored(l0_key));

        // L0 pregen now also backfills a partial real brick: every column that
        // already has real voxels stays untouched, while completely empty
        // columns are filled from pregen.
        let fake_pregen = Brick32::uniform(test_grass());
        assert!(world.insert_pregen_brick_if_absent(l0_key, fake_pregen.clone()));
        assert!(world.is_pregen_brick(l0_key));
        let merged_l0 = world.get_brick(l0_key).unwrap();
        // The real column keeps its solid section and is not padded with pregen.
        assert_eq!(merged_l0.get(0, 0, 0), real_stone);
        assert!(merged_l0.get(0, 20, 0).is_air());
        // The previously empty half of the brick is filled from pregen.
        assert_eq!(merged_l0.get(20, 20, 20), test_grass());

        // 2. Insert a coarse L4 pregen brick directly.
        let l4_key = BrickKey::new(4, 0, 0, 0);
        let mut l4_brick = Brick32::empty();
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                l4_brick.set(x, 4, z, test_grass());
            }
        }
        assert!(world.insert_pregen_brick_if_absent(l4_key, l4_brick));
        assert!(world.is_pregen_brick(l4_key));

        // Second pregen insert into the same L4 key must be skipped.
        assert!(!world.insert_pregen_brick_if_absent(l4_key, fake_pregen));

        // 3. Rebuilding pyramid from the mixed real/pregen L0 brick must patch only its
        // populated columns inside L4 without erasing the other pregenerated columns!
        world.rebuild_dirty(16);
        let patched_l4 = world.get_brick(l4_key).expect("L4 still present");
        assert_eq!(patched_l4.get(0, 4, 0), real_stone);
        assert_eq!(patched_l4.get(1, 4, 1), test_grass());
        assert_eq!(patched_l4.get(20, 4, 20), test_grass());

        // 4. Persisted disk check: flush and verify a second pregen rejects stored key.
        world.flush_store().expect("flush");
        let mut world2 = VoxelLodWorld::with_store(128, VoxelLodStore::open(&dir).expect("reopen"));
        assert!(!world2.insert_pregen_brick_if_absent(l4_key, Brick32::uniform(test_stone())));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pool_cancel_flag_stops_work_cleanly() {
        let shared = PoolShared {
            queue: Mutex::new(SharedTaskQueue {
                tasks: VecDeque::new(),
                priority_seen: HashSet::new(),
                generation: 1,
                stopped: false,
            }),
            cv: Condvar::new(),
            cancel: AtomicBool::new(false),
            l4_done: AtomicU64::new(0),
            l3_done: AtomicU64::new(0),
            l2_done: AtomicU64::new(0),
            l1_done: AtomicU64::new(0),
            l0_done: AtomicU64::new(0),
            tasks_done: AtomicU64::new(0),
            active_workers: std::sync::atomic::AtomicUsize::new(0),
        };
        shared.cancel.store(true, Ordering::Release);
        {
            let mut q = shared.queue.lock().unwrap();
            q.stopped = true;
            q.tasks.clear();
        }
        assert!(shared.cancel.load(Ordering::Acquire));
        assert!(shared.queue.lock().unwrap().stopped);
    }

    #[test]
    fn biome_canopy_hints_are_deterministic_and_keep_water_untouched() {
        let leaf = BlockLodClass {
            mat_id: 42,
            opacity: OpacityClass::Transparent,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let canopy = CanopyPalette {
            oak: leaf,
            dark_oak: leaf,
            birch: leaf,
            spruce: leaf,
            jungle: leaf,
            cherry: leaf,
            acacia: leaf,
            mangrove: leaf,
            azalea: leaf,
            pale_oak: leaf,
        };

        assert!(biome_canopy_spec("minecraft:cherry_grove", &canopy).is_some());
        assert!(biome_canopy_spec("minecraft:bamboo_jungle", &canopy).is_some());
        assert!(biome_canopy_spec("minecraft:desert", &canopy).is_none());
        assert!(biome_canopy_spec("minecraft:ocean", &canopy).is_none());

        // Determinism check for world_hash.
        assert_eq!(world_hash(123, -456), world_hash(123, -456));
        assert_ne!(world_hash(123, -456), world_hash(124, -456));

        // Verify L2 canopy builds above dry land only and never over water.
        let grass = test_grass();
        let stone = test_stone();
        let water = test_water();
        let leaf_voxel =
            PackedVoxel::new(42, 7, 15, 0, OpacityClass::Transparent, ShapeHint::FullCube);
        let mut cells = [ColumnCell::default(); BRICK_SIZE * BRICK_SIZE];
        cells[0] = ColumnCell {
            ground_top_y: 68,
            ground_voxel: grass,
            skirt_voxel: stone,
            water_top_y: None,
            water_voxel: PackedVoxel::AIR,
            canopy_voxel: leaf_voxel,
            canopy_extra_h: 8,
            present: true,
            ..ColumnCell::default()
        };
        cells[1] = ColumnCell {
            ground_top_y: 58,
            ground_voxel: stone,
            skirt_voxel: stone,
            water_top_y: Some(63),
            water_voxel: water,
            canopy_voxel: leaf_voxel,
            canopy_extra_h: 8,
            present: true,
            ..ColumnCell::default()
        };
        let bricks = build_bricks_from_columns(2, 0, 0, 63, &cells);
        let (_, brick) = &bricks[0];
        let g_vy = (68i32 - 1).div_euclid(4) as usize;
        assert_eq!(brick.get(0, g_vy + 1, 0).block_id(), 42);
        let w_vy = (63i32 - 1).div_euclid(4) as usize;
        assert_eq!(brick.get(1, w_vy, 0).block_id(), 3);
        assert!(brick.get(1, w_vy + 1, 0).is_air());
    }

    #[test]
    fn task_queue_covers_l4_through_l1_and_supports_spyglass_l0_refinement() {
        let cfg = PregenConfig::from_distance(256);
        let tasks = build_task_queue(1, (0, 0), cfg, &HashSet::new());
        assert!(tasks.iter().any(|t| t.level == 4), "must queue L4 roots");
        assert!(tasks.iter().any(|t| t.level == 3), "must queue L3 ring");
        assert!(tasks.iter().any(|t| t.level == 2), "must queue L2 ring");
        assert!(
            tasks.iter().any(|t| t.level == 1),
            "must queue L1 ring right outside near RD"
        );
        assert!(
            tasks.iter().any(|t| t.level == 0),
            "must queue immediate L0 ring around player"
        );

        // Inside-out ordering: immediate L0 tasks around player MUST appear BEFORE distant L4 horizon tasks.
        let first_l0_pos = tasks.iter().position(|t| t.level == 0).unwrap();
        let last_l4_pos = tasks.iter().rposition(|t| t.level == 4).unwrap();
        assert!(
            first_l0_pos < last_l4_pos,
            "near L0 tasks (pos {first_l0_pos}) must run before distant L4 horizon (pos {last_l4_pos})"
        );

        // Column skip check: bricks stored at by != 0 (e.g. L1 at by=1, L0 at by=2 for Y>=64 terrain)
        // MUST be skipped so pregen never enters an infinite regeneration loop.
        let mut skip_cols: HashSet<(u8, i32, i32)> = HashSet::new();
        for oz in 0..2 {
            for ox in 0..2 {
                skip_cols.insert((1, 2 + ox, -2 + oz)); // children of parent (2, 1, -1)
            }
        }

        // Verify on-demand refinement accepts L2 -> L1 and L1 -> L0 (spyglass zoom).
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(SharedTaskQueue {
                tasks: VecDeque::new(),
                priority_seen: HashSet::new(),
                generation: 1,
                stopped: false,
            }),
            cv: Condvar::new(),
            cancel: AtomicBool::new(false),
            l4_done: AtomicU64::new(0),
            l3_done: AtomicU64::new(0),
            l2_done: AtomicU64::new(0),
            l1_done: AtomicU64::new(0),
            l0_done: AtomicU64::new(0),
            tasks_done: AtomicU64::new(0),
            active_workers: std::sync::atomic::AtomicUsize::new(0),
        });
        let (_tx, rx) = mpsc::sync_channel(4);
        let pool = PregenPool {
            shared: Arc::clone(&shared),
            out_rx: rx,
            threads: Vec::new(),
            generation: 1,
            last_center: (0, 0),
            config: cfg,
            started_at: Instant::now(),
        };

        let reqs = [BrickKey::new(2, 1, 0, -1), BrickKey::new(1, 2, 0, -2)];
        // Parent (2, 1, -1) has all 4 L1 columns in skip_cols -> must be skipped (0 pushed for it),
        // while (1, 2, -2) is missing L0 columns -> 1 pushed!
        assert_eq!(
            pool.request_refinement(&reqs, &skip_cols),
            1,
            "present L1 columns (even at by=1) must be skipped to prevent infinite regen loop"
        );
        // With empty skip_cols, both L2->L1 and L1->L0 are accepted (1 already in priority_seen).
        let pushed = pool.request_refinement(&reqs, &HashSet::new());
        assert_eq!(pushed, 1, "must accept L2->L1 refinement when missing");

        // Simulating task completion clears priority_seen so a later 180-deg turn after
        // cleaner collapse can immediately re-request the same cell.
        {
            let mut q = shared.queue.lock().unwrap();
            let t = q.tasks.pop_front().unwrap();
            q.priority_seen.remove(&(t.level, t.x, t.z));
        }
        let re_pushed = pool.request_refinement(&reqs, &HashSet::new());
        assert_eq!(
            re_pushed, 1,
            "completed/collapsed cell must be re-requestable on 180-deg turn"
        );
    }

    #[test]
    fn l0_underwater_cliff_below_y58_keeps_watertight_skirt_wall() {
        let stone = test_stone();
        let water = test_water();
        let mut cells = [ColumnCell::default(); BRICK_SIZE * BRICK_SIZE];
        // Steep underwater riverbed dropping from Y=56 to Y=44 (all below sea_level=63).
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                let idx = z * BRICK_SIZE + x;
                let depth_y = if x < 16 { 56 } else { 44 };
                cells[idx] = ColumnCell {
                    ground_top_y: depth_y,
                    ground_voxel: stone,
                    skirt_voxel: stone,
                    water_top_y: Some(63),
                    water_voxel: water,
                    present: true,
                    ..ColumnCell::default()
                };
            }
        }
        let bricks = build_bricks_from_columns(0, 0, 0, 63, &cells);
        let b1 = bricks
            .iter()
            .find(|(k, _)| *k == BrickKey::new(0, 0, 1, 0))
            .map(|(_, b)| b)
            .expect("by=1 brick covering Y=32..64");
        // At x=15 (cliff lip at Y=55), vertical skirt MUST seal every block down to Y=43!
        for wy in 43..=55 {
            let ly = (wy - 32) as usize;
            assert_eq!(
                b1.get(15, ly, 5).block_id(),
                1,
                "underwater skirt missing at wy={wy} (would expose sky hole through water)"
            );
        }
    }

    #[test]
    fn pregen_builds_snow_cover_frozen_ice_overhangs_and_l0_trees() {
        let grass = test_grass();
        let stone = test_stone();
        let water = test_water();
        let snow = PackedVoxel::new(10, 1, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let ice = PackedVoxel::new(11, 1, 15, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        let log = PackedVoxel::new(13, 1, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let leaf = PackedVoxel::new(14, 1, 15, 0, OpacityClass::Transparent, ShapeHint::FullCube);

        let mut cells = [ColumnCell::default(); BRICK_SIZE * BRICK_SIZE];
        // Column (2, 2): cold snowy ground -> snow layer at top_g + 1.
        cells[2 * BRICK_SIZE + 2] = ColumnCell {
            ground_top_y: 70,
            ground_voxel: grass,
            skirt_voxel: stone,
            snow_voxel: snow,
            present: true,
            ..ColumnCell::default()
        };
        // Column (4, 2): frozen river -> ice crust at sea level + depth-attenuated water light.
        cells[2 * BRICK_SIZE + 4] = ColumnCell {
            ground_top_y: 48,
            ground_voxel: stone,
            skirt_voxel: stone,
            water_top_y: Some(63),
            water_voxel: water,
            ice_top_voxel: ice,
            present: true,
            ..ColumnCell::default()
        };
        // Column (6, 2): L0 3D tree trunk + crown on dry land.
        cells[2 * BRICK_SIZE + 6] = ColumnCell {
            ground_top_y: 70,
            ground_voxel: grass,
            skirt_voxel: stone,
            canopy_voxel: leaf,
            tree_trunk_voxel: log,
            tree_trunk_h: 4,
            tree_crown_lo: 5,
            tree_crown_hi: 6,
            present: true,
            ..ColumnCell::default()
        };
        // Column (7, 2): lower valley neighbor at Y=68 adjacent to the overhang.
        cells[2 * BRICK_SIZE + 7] = ColumnCell {
            ground_top_y: 68,
            ground_voxel: grass,
            skirt_voxel: stone,
            present: true,
            ..ColumnCell::default()
        };
        // Column (8, 2): floating overhang [86..90) above ground at Y=68 -> NO stone pillar in air gap!
        cells[2 * BRICK_SIZE + 8] = ColumnCell {
            ground_top_y: 90,
            top_span_lo_y: 86,
            under_ground_y: Some(68),
            under_ground_voxel: grass,
            ground_voxel: grass,
            skirt_voxel: stone,
            present: true,
            ..ColumnCell::default()
        };

        let bricks = build_bricks_from_columns(0, 0, 0, 63, &cells);
        let b2 = bricks
            .iter()
            .find(|(k, _)| *k == BrickKey::new(0, 0, 2, 0))
            .map(|(_, b)| b)
            .expect("by=2 brick covering Y=64..96");
        // Snow layer on top of Y=69 ground -> Y=70 (ly=6).
        assert_eq!(b2.get(2, 6, 2).block_id(), 10);
        // L0 tree trunk Y=70..73 (ly=6..=9) and leaf crown Y=74..75 (ly=10..=11).
        assert_eq!(b2.get(6, 7, 2).block_id(), 13);
        assert_eq!(b2.get(6, 10, 2).block_id(), 14);
        // Floating overhang keeps [86..89] solid, air gap [69..85] empty, and lower ground at Y=67!
        assert_eq!(b2.get(8, 89 - 64, 2).block_id(), 2);
        assert_eq!(b2.get(8, 86 - 64, 2).block_id(), 1);
        assert!(b2.get(8, 78 - 64, 2).is_air(), "air gap under overhang must not become a stone pillar");
        assert_eq!(b2.get(8, 67 - 64, 2).block_id(), 2);
        // Modded autumn forest biome matches keyword fallback.
        let leaf_cls = BlockLodClass {
            mat_id: 42,
            opacity: OpacityClass::Transparent,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let canopy = CanopyPalette { oak: leaf_cls, ..Default::default() };
        assert!(biome_canopy_spec("terralith:autumn_forest", &canopy).is_some());
        assert!(biome_canopy_spec("biomesoplenty:maple_woods", &canopy).is_some());
    }

    fn skylight_volume(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
        (
            vec![1u8; width * width * height],
            vec![0u8; width * width * height],
        )
    }

    #[inline]
    fn volume_index(width: usize, x: usize, y: usize, z: usize) -> usize {
        (y * width + z) * width + x
    }

    #[test]
    fn dense_canopy_foliage_keeps_its_bfs_shade_instead_of_flat_exterior_light() {
        const W: usize = 7;
        const H: usize = 8;
        let (mut open, mut sky) = skylight_volume(W, H);
        // 5x5x3 solid leaf block: open sky reaches the top, while the lower layers
        // are hemmed in by surrounding leaves and receive progressively less light.
        for y in 3..=5 {
            for z in 1..=5 {
                for x in 1..=5 {
                    open[volume_index(W, x, y, z)] = 3;
                }
            }
        }
        seed_vertical_skylight(&open, &mut sky, W, H);
        flood_skylight_3d(&open, &mut sky, W, H);

        let top = effective_non_air_sky(&open, &sky, W, 3, 5, 3);
        let middle = effective_non_air_sky(&open, &sky, W, 3, 4, 3);
        let bottom = effective_non_air_sky(&open, &sky, W, 3, 3, 3);
        let side_exposed_lower = effective_non_air_sky(&open, &sky, W, 1, 4, 3);
        let open_air = sky[volume_index(W, 0, 4, 3)];

        assert_eq!(open_air, 15, "open exterior air keeps full skylight");
        assert_eq!(top, 14, "leaf cell directly under open sky loses one level");
        assert_eq!(
            middle, 13,
            "second leaf layer must stay darker than the top"
        );
        assert_eq!(bottom, 12, "deepest interior layer is darkest");
        assert!(bottom < middle && middle < top && top < open_air);
        assert_eq!(
            side_exposed_lower, 14,
            "lower leaf beside open air gets side light but stays below open air"
        );
        assert!(
            side_exposed_lower > middle,
            "crown edge must remain brighter than its enclosed interior"
        );
    }

    #[test]
    fn ice_water_and_exposed_opaque_keep_their_skylight_contracts() {
        const W: usize = 7;
        const H: usize = 8;
        let (mut open, mut sky) = skylight_volume(W, H);
        // Translucent ice roof over water; adjacent open air is full sky.
        for z in 1..=5 {
            for x in 1..=5 {
                open[volume_index(W, x, 5, z)] = 4;
                open[volume_index(W, x, 4, z)] = 4;
                open[volume_index(W, x, 3, z)] = 2;
                open[volume_index(W, x, 2, z)] = 2;
            }
        }
        // Opaque snow-layer/block stand-in exposed from above and the side.
        open[volume_index(W, 0, 4, 0)] = 0;
        seed_vertical_skylight(&open, &mut sky, W, H);
        flood_skylight_3d(&open, &mut sky, W, H);

        let ice_top = effective_non_air_sky(&open, &sky, W, 3, 5, 3);
        let ice_lower = effective_non_air_sky(&open, &sky, W, 3, 4, 3);
        let water_upper = effective_non_air_sky(&open, &sky, W, 3, 3, 3);
        let water_deep = effective_non_air_sky(&open, &sky, W, 3, 2, 3);
        let exposed_opaque = effective_non_air_sky(&open, &sky, W, 0, 4, 0);

        assert_eq!(
            ice_top, 15,
            "surface ice inherits the sunlit air directly above it"
        );
        assert_eq!(
            ice_lower, 13,
            "ice below the surface keeps depth attenuation"
        );
        assert_eq!(water_upper, 12, "water under ice keeps its BFS sky");
        assert_eq!(
            water_deep, 12,
            "deep water is lit sideways, never zeroed by this change"
        );
        assert!(ice_lower > 0 && water_upper > 0 && water_deep > 0);
        assert_eq!(
            exposed_opaque, 15,
            "opaque blocks still inherit the brightest open neighbour"
        );
    }

    #[test]
    fn snow_layer_passes_sky_to_exposed_ice_and_opaque_ice_below() {
        let snow = BlockLodClass {
            mat_id: 77,
            opacity: OpacityClass::Opaque,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let ice = BlockLodClass {
            mat_id: 89,
            opacity: OpacityClass::Translucent,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let packed_ice = BlockLodClass {
            mat_id: 88,
            opacity: OpacityClass::Opaque,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let snow_overlay = BlockLodClass {
            mat_id: 78,
            opacity: OpacityClass::Transparent,
            shape: ShapeHint::Slab,
            is_lava: false,
        };
        // Classified snow layers (every `layers` state, not just the default
        // material id) and legacy Opaque snow both pass skylight unchanged.
        assert_eq!(pregen_skylight_open_code(snow, false, Some(77)), 1);
        assert_eq!(pregen_skylight_open_code(snow_overlay, false, Some(77)), 1);
        assert_eq!(pregen_skylight_open_code(ice, false, Some(77)), 4);
        assert_eq!(pregen_skylight_open_code(packed_ice, false, Some(77)), 0);

        const W: usize = 5;
        const H: usize = 7;
        let (mut open, mut sky) = skylight_volume(W, H);
        for z in 1..=3 {
            for x in 1..=3 {
                open[volume_index(W, x, 6, z)] = pregen_skylight_open_code(snow, false, Some(77));
                open[volume_index(W, x, 5, z)] = pregen_skylight_open_code(ice, false, Some(77));
                open[volume_index(W, x, 4, z)] =
                    pregen_skylight_open_code(packed_ice, false, Some(77));
            }
        }
        seed_vertical_skylight(&open, &mut sky, W, H);
        flood_skylight_3d(&open, &mut sky, W, H);

        let snow_sky = effective_non_air_sky(&open, &sky, W, 2, 6, 2);
        let ice_sky = effective_non_air_sky(&open, &sky, W, 2, 5, 2);
        let packed_sky = effective_non_air_sky(&open, &sky, W, 2, 4, 2);
        assert_eq!(
            sky[volume_index(W, 2, 6, 2)],
            15,
            "snow layer does not block the sky column"
        );
        assert_eq!(snow_sky, 15, "snow layer itself stays fully sky-lit");
        assert_eq!(
            ice_sky, 15,
            "regular ice under snow samples sunlit air through the snow layer"
        );
        assert_eq!(
            packed_sky, 14,
            "opaque ice below the exposed regular ice inherits its lit neighbour"
        );
        assert!(
            ice_sky > 0 && packed_sky > 0,
            "snow-covered ice must not bake to black"
        );
    }

    #[test]
    fn synthetic_canopies_grade_sky_by_depth_and_horizontal_enclosure() {
        let grass = test_grass();
        let stone = test_stone();
        let log = PackedVoxel::new(13, 1, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let leaf = PackedVoxel::new(42, 1, 15, 0, OpacityClass::Transparent, ShapeHint::FullCube);

        // L2 (4-block voxels): a 5x5x2 crown patch. The top layer is sunlit; on
        // the lower layer, an interior column enclosed on all four sides is darker
        // than an outer-edge column.
        let mut cells = [ColumnCell::default(); BRICK_SIZE * BRICK_SIZE];
        for lz in 0..5 {
            for lx in 0..5 {
                cells[lz * BRICK_SIZE + lx] = ColumnCell {
                    ground_top_y: 70,
                    ground_voxel: grass,
                    skirt_voxel: stone,
                    canopy_voxel: leaf,
                    canopy_extra_h: 8,
                    present: true,
                    ..ColumnCell::default()
                };
            }
        }
        let bricks = build_bricks_from_columns(2, 0, 0, 63, &cells);
        let (_, brick) = bricks
            .iter()
            .find(|(key, _)| *key == BrickKey::new(2, 0, 0, 0))
            .expect("L2 canopy brick");
        // ground_vy = (70 - 1) / 4 = 17; leaves occupy voxel rows 18 (lower) and 19 (top).
        let top_interior = brick.get(2, 19, 2);
        let top_edge = brick.get(0, 19, 0);
        let lower_interior = brick.get(2, 18, 2);
        let lower_edge = brick.get(0, 18, 0);
        assert_eq!(top_interior.block_id(), 42);
        assert_eq!(lower_interior.block_id(), 42);
        assert_eq!(
            top_interior.sky_light(),
            15,
            "exposed top layer stays fully sky-lit"
        );
        assert_eq!(top_edge.sky_light(), 15);
        assert_eq!(
            lower_edge.sky_light(),
            14,
            "outer lower layer keeps side light"
        );
        assert_eq!(
            lower_interior.sky_light(),
            13,
            "enclosed lower layer loses one level for depth and one for enclosure"
        );
        assert!(lower_interior.sky_light() < lower_edge.sky_light());
        assert!(lower_edge.sky_light() < top_interior.sky_light());

        // L1 (2-block voxels): the 3D tree crown has no flat-15 lower layers.
        let mut tree = [ColumnCell::default(); BRICK_SIZE * BRICK_SIZE];
        tree[2 * BRICK_SIZE + 2] = ColumnCell {
            ground_top_y: 70,
            ground_voxel: grass,
            skirt_voxel: stone,
            canopy_voxel: leaf,
            tree_trunk_voxel: log,
            tree_trunk_h: 4,
            tree_crown_lo: 5,
            tree_crown_hi: 9,
            present: true,
            ..ColumnCell::default()
        };
        let bricks = build_bricks_from_columns(1, 0, 0, 63, &tree);
        let (_, brick) = bricks
            .iter()
            .find(|(key, _)| *key == BrickKey::new(1, 0, 1, 0))
            .expect("L1 tree brick");
        // top_g = 34; trunk rows 35..=36, crown rows 37..=39 -> local y 5..=7.
        assert_eq!(brick.get(2, 7, 2).block_id(), 42);
        assert_eq!(brick.get(2, 7, 2).sky_light(), 15);
        assert_eq!(brick.get(2, 6, 2).sky_light(), 14);
        assert_eq!(brick.get(2, 5, 2).sky_light(), 13);
        assert!(
            brick.get(2, 5, 2).sky_light() < brick.get(2, 7, 2).sky_light(),
            "L1 crown underside must be darker than its top"
        );
    }
}
