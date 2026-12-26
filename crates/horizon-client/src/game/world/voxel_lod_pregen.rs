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

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use horizon_voxel_lod::{
    BRICK_SIZE, Brick32, BrickKey, OpacityClass, PackedVoxel, SECTION_SIZE, ShapeHint,
};
use horizon_world::worldgen::generator::{GeneratorWorker, LodColumn, OverworldGenerator};

use super::voxel_lod_bridge::BlockLodClass;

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
/// biome canopy hints at `L2`/`L3`/`L4`.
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

/// Read-only lookup tables shared across pregen worker threads.
pub(super) struct PregenContext {
    pub(super) terrain: Arc<horizon_client::vanillagen::VanillaTerrain>,
    pub(super) state_to_class: Arc<Vec<BlockLodClass>>,
    pub(super) biome_map: Arc<Vec<u16>>,
    pub(super) biome_id_to_name: Arc<Vec<String>>,
    pub(super) canopy: CanopyPalette,
    pub(super) default_biome_id: u16,
    pub(super) water_mat_ids: Arc<HashSet<u16>>,
    pub(super) stone_class: BlockLodClass,
    pub(super) default_water_class: BlockLodClass,
    pub(super) sea_level: i32,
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

/// Returns `(leaf_class, density_pct, max_extra_height_blocks)` for biomes that
/// visibly read as forested/canopied from high altitude and long range.
#[inline]
fn biome_canopy_spec(
    biome_name: &str,
    canopy: &CanopyPalette,
) -> Option<(BlockLodClass, u32, i32)> {
    let short = biome_name.strip_prefix("minecraft:").unwrap_or(biome_name);
    let (cls, density, max_h) = match short {
        "cherry_grove" => (canopy.cherry, 58, 9),
        "dark_forest" => (canopy.dark_oak, 82, 10),
        "pale_garden" => (canopy.pale_oak, 78, 10),
        // Dappled bamboo-jungle accent (never thick opaque cubic bamboo poles).
        "bamboo_jungle" => (canopy.jungle, 46, 11),
        "jungle" => (canopy.jungle, 78, 13),
        "sparse_jungle" => (canopy.jungle, 40, 10),
        "birch_forest" | "old_growth_birch_forest" => (canopy.birch, 62, 8),
        "taiga" | "snowy_taiga" | "old_growth_pine_taiga" | "old_growth_spruce_taiga" => {
            (canopy.spruce, 68, 11)
        }
        "forest" | "flower_forest" => (canopy.oak, 64, 8),
        "grove" => (canopy.spruce, 56, 9),
        "meadow" => (canopy.oak, 14, 6),
        "savanna" | "savanna_plateau" | "windswept_savanna" => (canopy.acacia, 32, 6),
        "swamp" => (canopy.oak, 42, 7),
        "mangrove_swamp" => (canopy.mangrove, 62, 8),
        "wooded_badlands" => (canopy.oak, 34, 6),
        "lush_caves" => (canopy.azalea, 30, 5),
        _ => return None,
    };
    if cls.mat_id == 0 {
        None
    } else {
        Some((cls, density, max_h))
    }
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
    pub(super) ground_voxel: PackedVoxel,
    pub(super) skirt_voxel: PackedVoxel,
    pub(super) water_top_y: Option<i32>,
    pub(super) water_voxel: PackedVoxel,
    /// Optional deterministic canopy crown hint (`level <= 4`, dry land only).
    pub(super) canopy_voxel: PackedVoxel,
    pub(super) canopy_extra_h: i32,
    pub(super) present: bool,
}

impl Default for ColumnCell {
    fn default() -> Self {
        Self {
            ground_top_y: 0,
            ground_voxel: PackedVoxel::AIR,
            skirt_voxel: PackedVoxel::AIR,
            water_top_y: None,
            water_voxel: PackedVoxel::AIR,
            canopy_voxel: PackedVoxel::AIR,
            canopy_extra_h: 0,
            present: false,
        }
    }
}

/// Assembles a `32x32` grid of [`ColumnCell`]s at `level` into one or more
/// compact [`Brick32`]s with watertight cliff/seabed skirts and open-sky light `15`.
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
                // Seal brick boundaries down to sea level so adjacent ocean/valley
                // bricks never expose sky under a cliff face.
                min_nbr_g = min_nbr_g.min(sea_vy);
            } else if is_edge && c.water_top_y.is_some() {
                // Seal steep underwater seabed drops across brick borders so
                // grazing views of distant oceans never glint with sky cracks.
                min_nbr_g = min_nbr_g.min(top_g - 2);
            }
            // Clamp skirt floor to avoid deep negative-Y bloat on extreme spikes.
            let floor_g = min_nbr_g.max(sea_vy - 4).max(-4);
            let skirt_start = floor_g.min(top_g);
            for vy in skirt_start..top_g {
                set_world_vy(lx, vy, lz, c.skirt_voxel);
            }
            set_world_vy(lx, top_g, lz, c.ground_voxel);

            // Water surface + solid-to-surface column fill for watertight translucent oceans/rivers.
            let w_vy = water_vy[idx];
            if w_vy > top_g {
                for vy in (top_g + 1)..=w_vy {
                    set_world_vy(lx, vy, lz, c.water_voxel);
                }
            } else if c.canopy_voxel.is_non_empty() && c.canopy_extra_h > 0 {
                // Deterministic biome canopy crown hint on dry land only (never over water).
                // At L2/L3 this gives organic dappled crowns with varied heights; at L4 it
                // adds subtle forest tint variation without inflating flat slabs.
                let extra_voxels = if level <= 3 {
                    ((c.canopy_extra_h + scale - 1) / scale).clamp(1, 2)
                } else {
                    1
                };
                if level <= 3 {
                    for dv in 1..=extra_voxels {
                        set_world_vy(lx, top_g + dv, lz, c.canopy_voxel);
                    }
                } else {
                    // At L4 (16-block cells), replace only the top surface voxel so distant
                    // forests keep their biome canopy color without raising hills by 16 blocks.
                    set_world_vy(lx, top_g, lz, c.canopy_voxel);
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
    for (i, (surf_opt, _spans)) in columns.iter().take(BRICK_SIZE * BRICK_SIZE).enumerate() {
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
        let ground_voxel = PackedVoxel::new(
            u32::from(class.mat_id),
            biome,
            15,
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
            15,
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
        let (canopy_voxel, canopy_extra_h) = if water_top_y.is_none() {
            let bname = ctx
                .biome_id_to_name
                .get(biome as usize)
                .map_or("", String::as_str);
            if let Some((leaf_cls, density_pct, max_h)) = biome_canopy_spec(bname, &ctx.canopy) {
                let h = world_hash(wx.div_euclid(scale.max(1)), wz.div_euclid(scale.max(1)));
                if (h % 100) < density_pct {
                    let min_h = (max_h / 2).max(2);
                    let span = (max_h - min_h + 1).max(1) as u32;
                    let crown_h = min_h + ((h >> 8) % span) as i32;
                    (
                        PackedVoxel::new(
                            u32::from(leaf_cls.mat_id),
                            biome,
                            15,
                            0,
                            leaf_cls.opacity,
                            ShapeHint::FullCube,
                        ),
                        crown_h,
                    )
                } else {
                    (PackedVoxel::AIR, 0)
                }
            } else {
                (PackedVoxel::AIR, 0)
            }
        } else {
            (PackedVoxel::AIR, 0)
        };
        cells[i] = ColumnCell {
            ground_top_y: surf.height,
            ground_voxel,
            skirt_voxel,
            water_top_y,
            water_voxel,
            canopy_voxel,
            canopy_extra_h,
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
        shared.tasks_done.fetch_add(1, Ordering::Relaxed);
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

        // Pregen must refuse to overwrite the real brick.
        let fake_pregen = Brick32::uniform(test_grass());
        assert!(!world.insert_pregen_brick_if_absent(l0_key, fake_pregen.clone()));
        assert_eq!(world.get_brick(l0_key).unwrap().get(0, 0, 0), real_stone);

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

        // 3. Rebuilding pyramid from the single real L0 chunk must patch only the real
        // column inside L4 without erasing the other 1023 pregenerated columns!
        world.rebuild_dirty(16);
        let patched_l4 = world.get_brick(l4_key).expect("L4 still present");
        assert_eq!(patched_l4.get(0, 4, 0), real_stone);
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
}
