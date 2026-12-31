//! Async background worker bridge connecting `horizon-client` worlds to the
//! GPU-driven `horizon-voxel-lod` 3D brick pyramid renderer.
//!
//! All section surface-shell extraction, `L0..=L4` pyramid downsampling, greedy
//! meshing, disk cache I/O, and background Anvil `.mca` scanning run on a
//! dedicated `horizon-voxel-lod` thread over bounded channels so the render
//! thread never stalls (strict `< 0.5 ms/frame` upload & enqueue budget).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::*;
use horizon_client::gfx::voxel_lod::{
    BIOME_LUT_LEN, BiomeTintEntry, MAT_FLAG_CUTOUT, MAT_FLAG_EMISSIVE, MAT_FLAG_TINT_FOLIAGE,
    MAT_FLAG_TINT_GRASS, MAT_FLAG_TINT_WATER, MAT_FLAG_TRANSLUCENT, MaterialEntry,
};
use horizon_core::nbt::Tag;
use horizon_core::position::ChunkPos;
use horizon_voxel_lod::{
    BorderCell, BrickKey, BrickMesh, ChunkSurfaceConfig, DenseSection, EMPTY_MESH, EdgeSunlitStrip,
    LEVEL_COUNT, MAX_LEVEL, MAX_NODE_CAPACITY, ModelMetadataTable, NodeCleaner, NodeManager,
    NodeUpdateBatch, OpacityClass, PackedVoxel, PregenInsertResult, SECTION_SIZE, ShapeHint,
    StoreHydrateResult, VoxelLodStore, VoxelLodWorld,
};
use horizon_world::region::RegionFile;

/// Minimum resident brick cache capacity (double the legacy 4096 cap).
pub(super) const MIN_DYNAMIC_BRICKS: usize = 8_192;
/// Maximum resident brick cache capacity (matches `MAX_DRAW_CMDS` on the GPU pipeline).
pub(super) const MAX_DYNAMIC_BRICKS: usize = 65_536;

/// Computes the resident brick cache budget from the user's configured
/// 3D Voxel LOD distance (in chunks) and detected GPU VRAM (in MiB).
///
/// Always stays within [`MIN_DYNAMIC_BRICKS`]..=[`MAX_DYNAMIC_BRICKS`] so small
/// worlds grow well past `4 096` bricks while keeping `NodeCleaner` VRAM
/// pressure eviction active at `80%` of the GPU geometry arena budget.
pub(super) fn compute_dynamic_brick_budget(
    voxel_lod_distance_chunks: u32,
    detected_vram_mib: Option<u64>,
) -> usize {
    let d = f64::from(voxel_lod_distance_chunks.max(64));
    let desired = (16_000.0 + d * 24.0 + (d / 64.0).powi(2) * 32.0).round() as usize;

    // Allocate up to 35% of detected dedicated VRAM at ~32 KiB/brick
    // (measured ~21.4 KiB quads + metadata/octree/slab headroom).
    let vram_mib = detected_vram_mib.unwrap_or(8_192).max(1_024);
    let vram_budget_kib = (vram_mib * 1_024 * 35) / 100;
    let vram_cap_bricks = (vram_budget_kib / 32) as usize;

    desired
        .min(vram_cap_bricks)
        .clamp(MIN_DYNAMIC_BRICKS, MAX_DYNAMIC_BRICKS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerConfig {
    distance_chunks: u32,
    pregen_enabled: bool,
    max_cached_bricks: usize,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        let distance_chunks = horizon_client::graphics::VOXEL_LOD_DISTANCE_DEFAULT;
        Self {
            distance_chunks,
            pregen_enabled: true,
            max_cached_bricks: compute_dynamic_brick_budget(distance_chunks, None),
        }
    }
}

/// Bounded channel capacities (non-blocking backpressure in both directions).
const CMD_CHANNEL_CAP: usize = 128;
const OUT_CHANNEL_CAP: usize = 256;

/// Strict per-frame render-thread limits.
const MAX_CHUNKS_ENQUEUED_PER_FRAME: usize = 16;
const FRAME_BUDGET: Duration = Duration::from_micros(1000);

/// Worker processing batch sizes per loop tick.
const WORKER_PYRAMID_REBUILDS_PER_TICK: usize = 32;
const WORKER_MESH_BRICKS_PER_TICK: usize = 64;
const WORKER_PREGEN_BATCHES_PER_TICK: usize = 32;

/// Periodic telemetry log interval.
const STATS_LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Periodic disk cache flush interval on the worker thread.
const STORE_FLUSH_INTERVAL: Duration = Duration::from_secs(5);

/// Periodic request lifecycle maintenance interval on the worker thread.
const REQUEST_LIFECYCLE_INTERVAL: Duration = Duration::from_millis(250);

/// Maximum retries for an unservable GPU octree request before parking it until
/// world/center state changes.
const MAX_REQUEST_RETRIES: u8 = 3;

/// Chunk-distance movement threshold from the last preload/hydrate center before
/// incrementally hydrating newly-near persisted bricks from the disk store.
const RECENTER_HYDRATE_THRESHOLD_CHUNKS: i32 = 8;

/// Maximum Anvil region chunks decoded per worker tick before yielding.
const ANVIL_CHUNKS_PER_TICK: usize = 8;

#[derive(Clone, Copy, Debug)]
struct PendingRefinement {
    started_at: Instant,
    retries: u8,
}

#[derive(Clone, Copy, Debug)]
struct BackoffEntry {
    next_retry_at: Instant,
    retries: u8,
}

/// Glass-like translucent materials for the voxel LOD opacity/tint class.
///
/// Only regular ice and the cracking ice variants are `HalfTransparentBlock`s
/// that should render like glass. `packed_ice`, `blue_ice`, the
/// `packed_ice_bricks` family and `ice_crystal` merely contain the substring
/// `ice`; treating them as glass gave ordinary opaque builders (and the
/// `ice_crystal` cross plant) the translucent flag and a 0.55 alpha tint.
/// Keeping opaque ice variants out of this class also matters for settled LOD
/// surface shells: classifying them as translucent blurred their faces into
/// distant terrain ghosting instead of preserving solid sky-lit volumes.
#[inline]
fn is_glass_lod_block(name: &str) -> bool {
    name.contains("glass")
        || matches!(
            name,
            "minecraft:ice" | "minecraft:frosted_ice" | "minecraft:brittle_ice"
        )
}

/// Voxel opacity/shape class for the material LUT.
///
/// Order matters: water/glass are translucent volumes, crosses are thin
/// double-sided cutouts, snow layers are non-solid slab overlays, leaves and
/// other cutout sprites (flat ground cover, petals, torches) are transparent
/// cutouts, everything else is an opaque cube.
/// A diagonal cross such as `lilac` must be classified through
/// [`is_cross_vegetation_block`] before the `any_cutout` fallback; its model has
/// no planar sides, so the particle-derived `any_cutout` is not enough to keep
/// it out of the opaque terrain class.
#[inline]
fn lod_opacity_shape(
    is_cross: bool,
    is_leaves: bool,
    is_snow_layer: bool,
    any_cutout: bool,
    is_water: bool,
    is_glass: bool,
) -> (OpacityClass, ShapeHint) {
    if is_water || is_glass {
        (OpacityClass::Translucent, ShapeHint::FullCube)
    } else if is_cross {
        (OpacityClass::Transparent, ShapeHint::Cross)
    } else if is_snow_layer {
        // A snow layer is a thin walk-through overlay, not opaque terrain.
        // Keeping it `Transparent` stops surface-shell extraction from treating
        // it as ground and dropping/replacing the leaves underneath; `Slab`
        // also keeps it from outvoting real foliage during mip merging.
        (OpacityClass::Transparent, ShapeHint::Slab)
    } else if is_leaves || any_cutout {
        (OpacityClass::Transparent, ShapeHint::FullCube)
    } else {
        (OpacityClass::Opaque, ShapeHint::FullCube)
    }
}

/// Compact per-block-state classification cached once when the material LUT builds.
#[derive(Clone, Copy, Default)]
pub(super) struct BlockLodClass {
    pub(super) mat_id: u16,
    pub(super) opacity: OpacityClass,
    pub(super) shape: ShapeHint,
    pub(super) is_lava: bool,
}

/// Shared lookup tables sent to the background worker for live, Anvil, & pregen ingestion.
pub(super) struct MaterialLut {
    name_to_class: HashMap<String, BlockLodClass>,
    snowy_name_to_class: HashMap<String, BlockLodClass>,
    state_to_class: Arc<Vec<BlockLodClass>>,
    stone_class: BlockLodClass,
    default_water_class: BlockLodClass,
    biome_name_to_id: HashMap<String, u16>,
    biome_id_to_name: Arc<Vec<String>>,
    canopy: super::voxel_lod_pregen::CanopyPalette,
    trunks: super::voxel_lod_pregen::TrunkPalette,
    winter: super::voxel_lod_pregen::WinterPalette,
    default_biome_id: u16,
    water_mat_ids: Arc<HashSet<u16>>,
    lava_mat_ids: HashSet<u16>,
    vegetation_mat_ids: HashSet<u16>,
    grassy_surface_mat_ids: HashSet<u16>,
    dirt_mat_id: Option<u16>,
    /// Block light emission (`1..=15`) by `mat_id` for cave/underground BFS lighting.
    mat_emission: HashMap<u16, u8>,
}

impl MaterialLut {
    #[inline]
    pub(super) fn emission_for_mat(&self, mat_id: u16) -> u8 {
        self.mat_emission.get(&mat_id).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn is_water_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.water_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    pub(super) fn is_lava_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.lava_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    pub(super) fn is_vegetation_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.vegetation_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    pub(super) fn skirt_voxel(&self, v: PackedVoxel) -> PackedVoxel {
        if let Some(dirt_id) = self.dirt_mat_id
            && v.block_id() <= u16::MAX as u32
            && self.grassy_surface_mat_ids.contains(&(v.block_id() as u16))
        {
            PackedVoxel::new(
                u32::from(dirt_id),
                v.biome_id(),
                v.sky_light(),
                v.block_light(),
                OpacityClass::Opaque,
                ShapeHint::FullCube,
            )
        } else {
            v
        }
    }
}

/// Live telemetry snapshot exposed by [`VoxelLodBridge`].
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::game) struct VoxelLodStats {
    pub(in crate::game) bricks_gpu: usize,
    pub(in crate::game) gpu_by_level: [usize; LEVEL_COUNT],
    pub(in crate::game) cached_bricks: usize,
    pub(in crate::game) max_cached_bricks: usize,
    pub(in crate::game) quads_gpu: u32,
    pub(in crate::game) ingested_chunks: u64,
    pub(in crate::game) surface_kept_pct: f32,
    pub(in crate::game) cave_openings_inpainted: u64,
    pub(in crate::game) upload_us_last: u64,
    pub(in crate::game) worker_queue_len: usize,
    pub(in crate::game) live_chunks_pending: usize,
    pub(in crate::game) dirty_mesh_len: usize,
    pub(in crate::game) dirty_pyramid_len: usize,
    pub(in crate::game) pending_gpu_uploads: usize,
    pub(in crate::game) anvil_regions_done: u64,
    pub(in crate::game) anvil_regions_total: u64,
    pub(in crate::game) anvil_active: bool,
    pub(in crate::game) pregen_tasks_per_sec: f32,
    pub(in crate::game) pregen_bricks_per_sec: f32,
    pub(in crate::game) pregen_inserted: u64,
    pub(in crate::game) pregen_duplicates: u64,
    pub(in crate::game) hydrated_bricks: u64,
    pub(in crate::game) req_accepted: u64,
    pub(in crate::game) req_pushed: u64,
    pub(in crate::game) req_hydrated: u64,
    pub(in crate::game) req_already_complete: u64,
    pub(in crate::game) req_pending: usize,
    pub(in crate::game) req_deferred: usize,
    pub(in crate::game) req_backoff: usize,
    pub(in crate::game) req_in_flight: usize,
    pub(in crate::game) pregen: super::voxel_lod_pregen::PregenStats,
}

#[derive(Clone, Copy, Debug, Default)]
struct WorkerTelemetry {
    gpu_by_level: [usize; LEVEL_COUNT],
    cached_bricks: usize,
    max_cached_bricks: usize,
    ingested_chunks: u64,
    surface_kept_pct: f32,
    cave_openings_inpainted: u64,
    anvil_regions_done: u64,
    anvil_regions_total: u64,
    anvil_active: bool,
    dirty_mesh_len: usize,
    dirty_pyramid_len: usize,
    pending_gpu_uploads: usize,
    pregen_inserted: u64,
    pregen_duplicates: u64,
    hydrated_bricks: u64,
    req_accepted: u64,
    req_pushed: u64,
    req_hydrated: u64,
    req_already_complete: u64,
    req_pending: usize,
    req_deferred: usize,
    req_backoff: usize,
    req_in_flight: usize,
    pregen: super::voxel_lod_pregen::PregenStats,
}

/// Minimum cave visibility radius in chunks: when real chunk `render_distance < 8`,
/// underground `L0` cave bricks (`by < 0`) are hydrated from `.hvxl` and uploaded to GPU
/// within this radius so caves never cut off into void at low render distances.
const CAVE_LOD_MIN_RADIUS_CHUNKS: i32 = 8;
/// Hysteresis radius (in chunks) beyond which underground `L0` cave bricks (`by < 0`)
/// are retired from GPU (staying persisted on disk in `.hvxl`).
const CAVE_LOD_RETIRE_RADIUS_CHUNKS: i32 = 10;

enum WorkerCmd {
    OpenStore(PathBuf),
    SetMaterialLut(Arc<MaterialLut>),
    SetModelTable(Arc<ModelMetadataTable>),
    SetPregenTerrain(Option<Arc<horizon_client::vanillagen::VanillaTerrain>>),
    SetCenter {
        chunk_x: i32,
        chunk_z: i32,
    },
    SetRenderDistance(i32),
    SetZoom(bool),
    SetConfig(WorkerConfig),
    IngestChunk {
        chunk_x: i32,
        chunk_z: i32,
        sections: Vec<(i32, DenseSection)>,
    },
    RemoveChunk {
        chunk_x: i32,
        chunk_z: i32,
    },
    ReemitAll,
    ResyncOctree,
    OctreeRequests(Vec<BrickKey>),
    UploadFailed(Vec<(BrickKey, u32)>),
    CleanerCandidates {
        candidates: Vec<(u32, u32)>,
        frame_id: u32,
        used_bytes: u64,
        capacity_bytes: u64,
    },
    Flush,
    Clear,
    Shutdown,
}

enum WorkerOut {
    Upsert {
        epoch: u64,
        key: BrickKey,
        mesh_id: u32,
        mesh: Box<BrickMesh>,
        child_mask: u32,
    },
    ChildMask {
        epoch: u64,
        key: BrickKey,
        mask: u32,
    },
    Remove {
        epoch: u64,
        key: BrickKey,
        mesh_id: Option<u32>,
    },
    OctreeBatch {
        epoch: u64,
        batch: Box<NodeUpdateBatch>,
    },
    Stats(WorkerTelemetry),
}

/// Immediately-flushed diagnostic text log (`<game_dir>/logs/voxel-lod-diag.log`)
/// so fly-through crashes, VRAM pressure collapses, and LOD queue states remain
/// inspectable on disk even after abrupt process termination.
struct DiagLog {
    file: std::fs::File,
    path: PathBuf,
    started_at: Instant,
}

impl DiagLog {
    fn open_for_world(world_dir: &std::path::Path) -> Option<Self> {
        let log_dir = world_dir
            .parent()
            .and_then(|saves| saves.parent())
            .map(|home| home.join("logs"))
            .unwrap_or_else(|| world_dir.join("horizon_voxel_lod"));
        let _ = std::fs::create_dir_all(&log_dir);
        let path = log_dir.join("voxel-lod-diag.log");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .ok()?;
        let mut diag = Self {
            file,
            path,
            started_at: Instant::now(),
        };
        let unix_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        diag.write_line(&format!(
            "=== session start unix={unix_secs} world={} ===",
            world_dir.display()
        ));
        Some(diag)
    }

    fn write_line(&mut self, msg: &str) {
        use std::io::Write as _;
        let secs = self.started_at.elapsed().as_secs_f64();
        let _ = writeln!(self.file, "[+{secs:8.2}s] {msg}");
        let _ = self.file.flush();
    }
}

struct WorkerState {
    world: VoxelLodWorld,
    node_manager: NodeManager,
    node_cleaner: NodeCleaner,
    mesh_ids: HashMap<BrickKey, u32>,
    gpu_by_level: [usize; LEVEL_COUNT],
    mesh_id_free: Vec<u32>,
    next_octree_mesh_id: u32,
    lut: Option<Arc<MaterialLut>>,
    model_table: Option<Arc<ModelMetadataTable>>,
    store_dir: Option<PathBuf>,
    world_dir: Option<PathBuf>,
    ingested_chunks: HashSet<(i32, i32)>,
    ingested_count: u64,
    edge_sunlit: HashMap<(i32, i32), [EdgeSunlitStrip; 4]>,
    pending_borders: HashMap<(i32, i32), [Vec<BorderCell>; 4]>,
    center: (i32, i32),
    center_known: bool,
    render_distance_chunks: i32,
    zoom_active: bool,
    preloaded_center: Option<(i32, i32)>,
    config: WorkerConfig,
    anvil_scanner: Option<AnvilScanner>,
    pregen_terrain: Option<Arc<horizon_client::vanillagen::VanillaTerrain>>,
    pregen_pool: Option<super::voxel_lod_pregen::PregenPool>,
    last_stats_emit: Instant,
    last_diag_emit: Instant,
    last_flush: Instant,
    last_lifecycle_tick: Instant,
    diag_log: Option<DiagLog>,
    pending_out: VecDeque<WorkerOut>,
    pending_refinements: HashMap<BrickKey, PendingRefinement>,
    deferred_requests: HashSet<BrickKey>,
    request_backoff: HashMap<BrickKey, BackoffEntry>,
    unresolvable_requests: HashSet<BrickKey>,
    /// Bricks that were explicitly meshed and produced zero quads (e.g. solid
    /// buried underground stone/water with all faces occluded). Excluded from
    /// parent `required_octants` so parents never deadlock waiting for a
    /// drawable mesh on an empty-meshed child.
    empty_meshed_bricks: HashSet<BrickKey>,
    /// `L1` `(px, pz)` columns already requested for underground `L0` cave generation
    /// when `RD < 8` and `by < 0` was absent from a legacy surface-only `.hvxl` cache.
    cave_pregen_requested: HashSet<(i32, i32)>,
    pregen_inserted: u64,
    pregen_merged: u64,
    pregen_duplicates: u64,
    pregen_empty: u64,
    hydrated_bricks: u64,
    req_accepted: u64,
    req_pushed: u64,
    req_hydrated: u64,
    req_already_complete: u64,
    req_registered_existing: u64,
    req_deferred_total: u64,
    req_backoff_total: u64,
    req_log_count: u64,
}

impl WorkerState {
    fn new() -> Self {
        let config = WorkerConfig::default();
        let now = Instant::now();
        Self {
            world: VoxelLodWorld::new(config.max_cached_bricks),
            node_manager: NodeManager::new(MAX_NODE_CAPACITY),
            node_cleaner: NodeCleaner::default(),
            mesh_ids: HashMap::new(),
            gpu_by_level: [0; LEVEL_COUNT],
            mesh_id_free: Vec::new(),
            next_octree_mesh_id: 0,
            lut: None,
            model_table: None,
            store_dir: None,
            world_dir: None,
            ingested_chunks: HashSet::new(),
            ingested_count: 0,
            edge_sunlit: HashMap::new(),
            pending_borders: HashMap::new(),
            center: (0, 0),
            center_known: false,
            render_distance_chunks: 12,
            zoom_active: false,
            preloaded_center: None,
            config,
            anvil_scanner: None,
            pregen_terrain: None,
            pregen_pool: None,
            last_stats_emit: now,
            last_diag_emit: now,
            last_flush: now,
            last_lifecycle_tick: now,
            diag_log: None,
            pending_out: VecDeque::new(),
            pending_refinements: HashMap::new(),
            deferred_requests: HashSet::new(),
            request_backoff: HashMap::new(),
            unresolvable_requests: HashSet::new(),
            empty_meshed_bricks: HashSet::new(),
            cave_pregen_requested: HashSet::new(),
            pregen_inserted: 0,
            pregen_merged: 0,
            pregen_duplicates: 0,
            pregen_empty: 0,
            hydrated_bricks: 0,
            req_accepted: 0,
            req_pushed: 0,
            req_hydrated: 0,
            req_already_complete: 0,
            req_registered_existing: 0,
            req_deferred_total: 0,
            req_backoff_total: 0,
            req_log_count: 0,
        }
    }

    fn sync_pregen_pool(&mut self) {
        let active = self.config.pregen_enabled
            && self.pregen_terrain.is_some()
            && self.lut.is_some()
            && self.center_known;
        if !active {
            if let Some(pool) = self.pregen_pool.take() {
                pool.cancel();
                log::info!("voxel-lod: pregen pool stopped");
            }
            return;
        }
        let cfg = super::voxel_lod_pregen::PregenConfig::from_distance(self.config.distance_chunks);
        let skip_columns = self.world.skippable_pregen_columns();
        if let Some(pool) = self.pregen_pool.as_mut() {
            pool.recenter_or_resize(self.center, cfg, &skip_columns);
            return;
        }
        let Some(terrain) = self.pregen_terrain.clone() else {
            return;
        };
        let Some(lut) = self.lut.clone() else {
            return;
        };
        let ctx = Arc::new(super::voxel_lod_pregen::PregenContext {
            sea_level: terrain.sea_level(),
            biome_map: Arc::new(terrain.biome_map().to_vec()),
            biome_id_to_name: Arc::clone(&lut.biome_id_to_name),
            canopy: lut.canopy,
            trunks: lut.trunks,
            winter: lut.winter,
            terrain,
            state_to_class: Arc::clone(&lut.state_to_class),
            default_biome_id: lut.default_biome_id,
            water_mat_ids: Arc::clone(&lut.water_mat_ids),
            stone_class: lut.stone_class,
            default_water_class: lut.default_water_class,
            lut,
        });
        self.pregen_pool = Some(super::voxel_lod_pregen::PregenPool::spawn(
            ctx,
            self.center,
            cfg,
            &skip_columns,
        ));
    }

    fn step_pregen(&mut self) -> bool {
        let Some(pool) = self.pregen_pool.as_ref() else {
            return false;
        };
        let batches = pool.drain_ready(WORKER_PREGEN_BATCHES_PER_TICK);
        if batches.is_empty() {
            return false;
        }
        let cx_blocks = i64::from(self.center.0) * SECTION_SIZE as i64;
        let cz_blocks = i64::from(self.center.1) * SECTION_SIZE as i64;
        let mut progressed = 0usize;
        for batch in batches {
            let _ = (batch.generation, batch.level);
            for (key, brick) in batch.bricks {
                match self.world.insert_pregen_brick(key, brick) {
                    PregenInsertResult::InsertedNew => {
                        progressed += 1;
                        self.pregen_inserted = self.pregen_inserted.saturating_add(1);
                    }
                    PregenInsertResult::MergedIntoExisting => {
                        progressed += 1;
                        self.pregen_inserted = self.pregen_inserted.saturating_add(1);
                        self.pregen_merged = self.pregen_merged.saturating_add(1);
                    }
                    PregenInsertResult::HydratedFromStore => {
                        self.hydrated_bricks = self.hydrated_bricks.saturating_add(1);
                        if !self.mesh_ids.contains_key(&key) && self.world.mark_mesh_dirty(key) {
                            progressed += 1;
                        }
                    }
                    PregenInsertResult::AlreadyResident => {
                        // Ensure an unmeshed resident brick is queued rather than orphaned,
                        // counting only genuinely redundant work as a pregen duplicate.
                        if !self.mesh_ids.contains_key(&key)
                            && !self.world.is_dirty_mesh(key)
                            && self.world.get_brick(key).is_some_and(|b| !b.is_empty())
                        {
                            self.world.mark_mesh_dirty(key);
                            self.hydrated_bricks = self.hydrated_bricks.saturating_add(1);
                            progressed += 1;
                        } else {
                            self.pregen_duplicates = self.pregen_duplicates.saturating_add(1);
                            if self.pregen_duplicates <= 20
                                || self.pregen_duplicates.is_multiple_of(100)
                            {
                                let aabb = key.world_aabb();
                                let mx = (aabb.min[0] + aabb.max[0]) / 2;
                                let mz = (aabb.min[2] + aabb.max[2]) / 2;
                                let dist = (((mx - cx_blocks).pow(2) + (mz - cz_blocks).pow(2))
                                    as f64)
                                    .sqrt()
                                    .round() as i64;
                                log::warn!(
                                    "voxel-lod: redundant pregen brick skipped (dup #{}) key=L{}({},{},{}) dist={}b player_chunk=({},{})",
                                    self.pregen_duplicates,
                                    key.level,
                                    key.x,
                                    key.y,
                                    key.z,
                                    dist,
                                    self.center.0,
                                    self.center.1,
                                );
                            }
                        }
                    }
                    PregenInsertResult::Empty => {
                        self.pregen_empty = self.pregen_empty.saturating_add(1);
                    }
                }
            }
        }
        progressed > 0
    }

    fn alloc_mesh_id(&mut self, key: BrickKey) -> u32 {
        if let Some(&existing) = self.mesh_ids.get(&key) {
            return existing;
        }
        let id = self.mesh_id_free.pop().unwrap_or_else(|| {
            let mut id = self.next_octree_mesh_id;
            while id == EMPTY_MESH || id == horizon_voxel_lod::NULL_MESH {
                id = id.wrapping_add(1);
            }
            self.next_octree_mesh_id = id.wrapping_add(1);
            id
        });
        self.mesh_ids.insert(key, id);
        if (key.level as usize) < LEVEL_COUNT {
            self.gpu_by_level[key.level as usize] += 1;
        }
        id
    }

    fn free_mesh_id(&mut self, key: BrickKey) -> Option<u32> {
        let id = self.mesh_ids.remove(&key)?;
        if (key.level as usize) < LEVEL_COUNT {
            self.gpu_by_level[key.level as usize] =
                self.gpu_by_level[key.level as usize].saturating_sub(1);
        }
        self.mesh_id_free.push(id);
        Some(id)
    }

    fn clear_request_tracking(&mut self, key: BrickKey) {
        self.pending_refinements.remove(&key);
        self.deferred_requests.remove(&key);
        self.request_backoff.remove(&key);
        self.unresolvable_requests.remove(&key);
    }

    fn clear_completed_ancestors(&mut self, key: BrickKey) {
        let mut cur = Some(key);
        while let Some(k) = cur {
            if self.node_manager.is_children_complete(k) {
                self.clear_request_tracking(k);
            }
            cur = k.parent();
        }
    }

    /// Synchronizes `parent`'s authoritative 8-bit required octant mask once all
    /// required horizontal child columns exist at `parent.level - 1`.
    ///
    /// - Returns `Some(direct_octants)` when all required child columns are populated:
    ///   - If `direct_octants != 0`, updates `NodeManager::set_required_octants` so
    ///     3-quadrant shorelines complete instead of staying stuck at `L1`, while
    ///     ocean `L1(by = 0)` waits for all `by = 1` water octants too.
    ///   - If `direct_octants == 0` (e.g. `L1(bx, -1, bz)` underwater border skirt
    ///     overshoot where real `L0` sits in `py ± 1`), retires `parent` cleanly.
    /// - Returns `None` while child columns are still missing.
    fn sync_parent_octant_requirements(&mut self, parent: BrickKey, epoch: u64) -> Option<u8> {
        if parent.level == 0 || self.node_manager.node_id(parent).is_none() {
            return None;
        }
        let horiz_req = self.node_manager.required_quad_mask(parent);
        if horiz_req == 0 {
            return Some(0);
        }
        let (populated_cols, mut direct_octants) = self.world.inspect_parent_children(parent);
        if (populated_cols & horiz_req) != horiz_req {
            return None;
        }
        // Exclude direct children that already meshed to 0 quads (e.g. buried
        // underground stone/water with all faces occluded) so the parent does
        // not deadlock waiting for a drawable mesh on an invisible child.
        if direct_octants != 0
            && let Some(children) = parent.children()
        {
            for ck in children {
                if !self.world.is_dirty_mesh(ck) && self.empty_meshed_bricks.contains(&ck) {
                    let oct = ((ck.y.rem_euclid(2) as u8) << 2)
                        | ((ck.z.rem_euclid(2) as u8) << 1)
                        | (ck.x.rem_euclid(2) as u8);
                    direct_octants &= !(1u8 << oct);
                }
            }
        }
        if direct_octants != 0 {
            self.node_manager.set_required_octants(parent, direct_octants);
            Some(direct_octants)
        } else {
            self.empty_meshed_bricks.insert(parent);
            let old_id = self.free_mesh_id(parent);
            if old_id.is_some() {
                self.pending_out.push_back(WorkerOut::Remove {
                    epoch,
                    key: parent,
                    mesh_id: old_id,
                });
            }
            let _ = self.node_manager.set_node_mesh(parent, EMPTY_MESH);
            let _ = self.node_manager.set_children(parent, &[]);
            self.node_manager.fulfill_request(parent);
            self.clear_request_tracking(parent);
            if let Some(grandparent) = parent.parent() {
                let _ = self.sync_parent_octant_requirements(grandparent, epoch);
                if self.node_manager.is_children_complete(grandparent) {
                    self.clear_request_tracking(grandparent);
                    self.node_manager.fulfill_request(grandparent);
                }
            }
            Some(0)
        }
    }

    fn schedule_backoff(&mut self, key: BrickKey, prev_retries: u8) {
        self.pending_refinements.remove(&key);
        self.deferred_requests.remove(&key);
        let next_retries = prev_retries.saturating_add(1);
        self.req_backoff_total = self.req_backoff_total.saturating_add(1);
        if next_retries > MAX_REQUEST_RETRIES {
            self.request_backoff.remove(&key);
            self.unresolvable_requests.insert(key);
        } else {
            let delay_secs = (2u64 << (next_retries - 1).min(4)).min(32);
            self.request_backoff.insert(
                key,
                BackoffEntry {
                    next_retry_at: Instant::now() + Duration::from_secs(delay_secs),
                    retries: next_retries,
                },
            );
        }
    }

    /// Synchronizes `key`'s `mesh_id` into `NodeManager` so `GpuNode::mesh_id`
    /// matches `SectionMeta`'s slot on GPU regardless of arrival order (bottom-up
    /// or top-down) and without clobbering existing nested subtrees.
    fn register_octree_mesh(&mut self, key: BrickKey, mesh_id: u32) {
        // Build top-down ancestor chain [root (L4), ..., parent, key].
        let mut chain = vec![key];
        let mut cur = key;
        while let Some(p) = cur.parent() {
            chain.push(p);
            cur = p;
        }
        chain.reverse();

        let root = chain[0];
        if root.level == MAX_LEVEL && self.node_manager.node_id(root).is_none() {
            let root_mesh = if root == key {
                mesh_id
            } else {
                self.mesh_ids.get(&root).copied().unwrap_or(EMPTY_MESH)
            };
            let _ = self.node_manager.insert_root(root, root_mesh);
        } else if root == key {
            let _ = self.node_manager.set_node_mesh(root, mesh_id);
        }

        for pair in chain.windows(2) {
            let parent = pair[0];
            let child = pair[1];
            let target_mesh = if child == key {
                mesh_id
            } else {
                self.mesh_ids.get(&child).copied().unwrap_or(EMPTY_MESH)
            };

            if self.node_manager.node_id(child).is_some() {
                if child == key {
                    let _ = self.node_manager.set_node_mesh(child, mesh_id);
                }
                continue;
            }

            let _ = self.node_manager.upsert_child(parent, child, target_mesh);
        }
        self.clear_completed_ancestors(key);
    }

    fn run_initial_preload_if_ready(&mut self) {
        if self.store_dir.is_none() || !self.center_known || self.preloaded_center.is_some() {
            return;
        }
        // Leave 20% RAM cache headroom so live chunks, pyramid rebuilds, and on-demand
        // hydration do not immediately trigger eviction churn or disable L0 refinement.
        let preload_cap = ((self.config.max_cached_bricks * 80) / 100).max(1);
        let report = self
            .world
            .preload_from_store_report(self.center, preload_cap);
        self.preloaded_center = Some(self.center);
        self.hydrated_bricks = self.hydrated_bricks.saturating_add(report.total as u64);
        if report.total > 0 {
            log::info!(
                "voxel-lod: preloaded {} cached brick(s) from disk store around chunk {:?} (cap={preload_cap}/{} L0={} L1={} L2={} L3={} L4={})",
                report.total,
                self.center,
                self.config.max_cached_bricks,
                report.by_level[0],
                report.by_level[1],
                report.by_level[2],
                report.by_level[3],
                report.by_level[4],
            );
        }
        if self.anvil_scanner.is_none()
            && let Some(world_dir) = self.world_dir.as_deref()
        {
            self.anvil_scanner = AnvilScanner::discover(world_dir, self.center);
        }
        self.sync_pregen_pool();
    }

    fn flush_store_logged(&mut self, reason: &str) {
        let Some(dir) = self.store_dir.as_ref() else {
            return;
        };
        let dirty = self.world.dirty_store_len();
        if dirty == 0 && reason == "periodic" {
            return;
        }
        match self.world.flush_store() {
            Ok(()) => {
                if dirty > 0 || reason != "periodic" {
                    let (files, bytes) = self.world.store_disk_stats().unwrap_or((0, 0));
                    log::info!(
                        "voxel-lod: flushed store ({reason}) path={} dirty_bricks={dirty} files={files} bytes={bytes}",
                        dir.display()
                    );
                }
            }
            Err(err) => {
                log::warn!(
                    "voxel-lod: failed to flush disk store ({reason}) at {}: {err}",
                    dir.display()
                );
                if let Some(diag) = self.diag_log.as_mut() {
                    diag.write_line(&format!("flush ERROR ({reason}): {err}"));
                }
            }
        }
        self.last_flush = Instant::now();
    }

    fn open_store(&mut self, world_dir: PathBuf) {
        let dir = world_dir.join("horizon_voxel_lod");
        if self.store_dir.as_deref() == Some(dir.as_path()) {
            return;
        }
        let switching = self.store_dir.is_some();
        self.flush_store_logged("switch");
        match VoxelLodStore::open(&world_dir) {
            Ok(store) => {
                let (files, bytes) = store.disk_stats();
                log::info!(
                    "voxel-lod: opened disk store at {} (existing files={files} bytes={bytes})",
                    dir.display()
                );
                if switching {
                    self.node_manager.clear();
                    self.node_cleaner = NodeCleaner::default();
                    self.mesh_ids.clear();
                    self.gpu_by_level = [0; LEVEL_COUNT];
                    self.mesh_id_free.clear();
                    self.next_octree_mesh_id = 0;
                    self.ingested_chunks.clear();
                    self.ingested_count = 0;
                    self.edge_sunlit.clear();
                    self.pending_borders.clear();
                    self.pending_out.clear();
                    self.pending_refinements.clear();
                    self.deferred_requests.clear();
                    self.request_backoff.clear();
                    self.unresolvable_requests.clear();
                    self.empty_meshed_bricks.clear();
                    self.preloaded_center = None;
                }
                self.world = VoxelLodWorld::with_store(self.config.max_cached_bricks, store);
                self.world.set_center_chunk(self.center);
                self.store_dir = Some(dir);
                self.diag_log = DiagLog::open_for_world(&world_dir);
                if let Some(diag) = self.diag_log.as_mut() {
                    log::info!(
                        "voxel-lod: diagnostic log active at {}",
                        diag.path.display()
                    );
                    diag.write_line(&format!(
                        "open_store files={files} bytes={bytes} max_cached={} dist={} pregen={}",
                        self.config.max_cached_bricks,
                        self.config.distance_chunks,
                        self.config.pregen_enabled
                    ));
                }
                self.world_dir = Some(world_dir);
                self.preloaded_center = None;
                self.anvil_scanner = None;
                self.last_flush = Instant::now();
                // Defer preload / Anvil / pregen until the real player chunk center is known
                // so the cache budget is never wasted on world origin (0, 0).
                self.run_initial_preload_if_ready();
            }
            Err(err) => {
                log::warn!(
                    "voxel-lod: failed to open disk store at {}: {err}",
                    dir.display()
                );
            }
        }
    }

    fn clear(&mut self) {
        if let Some(pool) = self.pregen_pool.take() {
            pool.cancel();
        }
        self.pregen_terrain = None;
        self.flush_store_logged("clear");
        self.world = VoxelLodWorld::new(self.config.max_cached_bricks);
        self.center_known = false;
        self.zoom_active = false;
        self.preloaded_center = None;
        self.world.set_center_chunk(self.center);
        self.node_manager.clear();
        self.node_cleaner = NodeCleaner::default();
        self.mesh_ids.clear();
        self.gpu_by_level = [0; LEVEL_COUNT];
        self.mesh_id_free.clear();
        self.next_octree_mesh_id = 0;
        self.store_dir = None;
        self.world_dir = None;
        self.ingested_chunks.clear();
        self.ingested_count = 0;
        self.edge_sunlit.clear();
        self.pending_borders.clear();
        self.anvil_scanner = None;
        self.last_flush = Instant::now();
        self.pending_out.clear();
        self.pending_refinements.clear();
        self.deferred_requests.clear();
        self.request_backoff.clear();
        self.unresolvable_requests.clear();
        self.empty_meshed_bricks.clear();
        self.pregen_inserted = 0;
        self.pregen_merged = 0;
        self.pregen_duplicates = 0;
        self.pregen_empty = 0;
        self.hydrated_bricks = 0;
        self.req_accepted = 0;
        self.req_pushed = 0;
        self.req_hydrated = 0;
        self.req_already_complete = 0;
        self.req_registered_existing = 0;
        self.req_deferred_total = 0;
        self.req_backoff_total = 0;
        self.req_log_count = 0;
    }

    fn ingest_chunk_sections(
        &mut self,
        chunk_x: i32,
        chunk_z: i32,
        sections: &[(i32, DenseSection)],
    ) {
        if sections.is_empty() {
            return;
        }
        let lut = self.lut.clone();
        let is_water =
            |v: PackedVoxel| lut.as_deref().is_some_and(|l| l.is_water_mat(v.block_id()));
        let is_lava = |v: PackedVoxel| lut.as_deref().is_some_and(|l| l.is_lava_mat(v.block_id()));
        let is_vegetation = |v: PackedVoxel| {
            lut.as_deref()
                .is_some_and(|l| l.is_vegetation_mat(v.block_id()))
        };
        let skirt_voxel = |v: PackedVoxel| lut.as_deref().map_or(v, |l| l.skirt_voxel(v));
        let nbr_coords = [
            (chunk_x - 1, chunk_z),
            (chunk_x + 1, chunk_z),
            (chunk_x, chunk_z - 1),
            (chunk_x, chunk_z + 1),
        ];
        let neighbors = [
            self.edge_sunlit.get(&nbr_coords[0]).map(|e| &e[1]),
            self.edge_sunlit.get(&nbr_coords[1]).map(|e| &e[0]),
            self.edge_sunlit.get(&nbr_coords[2]).map(|e| &e[3]),
            self.edge_sunlit.get(&nbr_coords[3]).map(|e| &e[2]),
        ];
        let (_stats, edge_profile) = self.world.ingest_chunk_surface_with_neighbors(
            chunk_x,
            chunk_z,
            sections,
            ChunkSurfaceConfig {
                inpaint_caves: false,
                keep_underground_caves: true,
                ..ChunkSurfaceConfig::default()
            },
            neighbors,
            is_water,
            is_lava,
            is_vegetation,
            skirt_voxel,
        );

        // Seal any already-ingested neighbor borders newly exposed by this chunk's sunlit or cave edges.
        let mut patches = Vec::new();
        for (d, &(nx, nz)) in nbr_coords.iter().enumerate() {
            let opp = d ^ 1;
            let my_sunlit = &edge_profile.sunlit[d];
            if let Some(nbr_borders) = self.pending_borders.get_mut(&(nx, nz)) {
                let cells = std::mem::take(&mut nbr_borders[opp]);
                for cell in cells {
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
                    patches.push((wx, cell.y, wz, v));
                }
                if nbr_borders.iter().all(Vec::is_empty) {
                    self.pending_borders.remove(&(nx, nz));
                }
            }
        }
        if !patches.is_empty() {
            self.world.patch_empty_world_blocks(&patches);
        }

        if edge_profile.border_cells.iter().any(|v| !v.is_empty()) {
            self.pending_borders
                .insert((chunk_x, chunk_z), edge_profile.border_cells);
        } else {
            self.pending_borders.remove(&(chunk_x, chunk_z));
        }
        self.edge_sunlit
            .insert((chunk_x, chunk_z), edge_profile.sunlit);

        if self.ingested_chunks.insert((chunk_x, chunk_z)) {
            self.ingested_count = self.ingested_count.saturating_add(1);
        }
    }

    fn children_mask(&self, key: BrickKey) -> u32 {
        let Some(children) = key.children() else {
            return 0;
        };
        let mut mask = 0u32;
        for (i, ck) in children.iter().enumerate() {
            if self.world.get_brick(*ck).is_some() {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    fn step_work(&mut self, epoch: u64) -> bool {
        let mut did_work = false;

        // Rebuild dirty L1..=L4 pyramid bricks bottom-up.
        let rebuilt = self.world.rebuild_dirty(WORKER_PYRAMID_REBUILDS_PER_TICK);
        if !rebuilt.is_empty() {
            did_work = true;
        }

        // Mesh dirty bricks nearest-first around the player and enqueue GPU uploads.
        let dirty_keys = self
            .world
            .take_dirty_mesh_nearest(WORKER_MESH_BRICKS_PER_TICK, self.center);
        if !dirty_keys.is_empty() {
            did_work = true;
            let cx_b = i64::from(self.center.0) * SECTION_SIZE as i64;
            let cz_b = i64::from(self.center.1) * SECTION_SIZE as i64;
            let near_l0_radius_sq = (44 * SECTION_SIZE as i64).pow(2);
            let mut parents_to_sync = HashSet::new();
            for key in dirty_keys {
                if key.level == 0 && !self.mesh_ids.contains_key(&key) {
                    let aabb = key.world_aabb();
                    let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                    let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                    let dist_sq = (px - cx_b).pow(2) + (pz - cz_b).pow(2);
                    if key.y < 0 {
                        // Underground L0 cave bricks (y < 0) stay persisted on disk (.hvxl)
                        // everywhere, but are only meshed/uploaded to GPU within 8 chunks
                        // when real render_distance < 8.
                        let cave_radius_sq =
                            (CAVE_LOD_MIN_RADIUS_CHUNKS as i64 * SECTION_SIZE as i64).pow(2);
                        if self.render_distance_chunks >= CAVE_LOD_MIN_RADIUS_CHUNKS
                            || dist_sq > cave_radius_sq
                        {
                            continue;
                        }
                    } else {
                        let near_l0_upload = dist_sq <= near_l0_radius_sq;
                        let explicitly_requested = self.zoom_active
                            || self.node_manager.is_request_in_flight(key)
                            || key.parent().is_some_and(|p| {
                                self.pending_refinements.contains_key(&p)
                                    || self.node_manager.is_request_in_flight(p)
                            });
                        if !near_l0_upload && !explicitly_requested {
                            // Keep distant background L0 bricks persisted on disk (.hvxl) and
                            // represented via L1..L4 pyramid without flooding GPU quad VRAM;
                            // they hydrate on-demand via `handle_octree_requests` when viewed.
                            continue;
                        }
                    }
                }
                if key.level >= 1 {
                    parents_to_sync.insert(key);
                }
                if let Some(parent) = key.parent() {
                    parents_to_sync.insert(parent);
                }
                let mut mesh_opt = match self.model_table.as_deref() {
                    Some(models) => self.world.mesh_brick_with_models(key, models),
                    None => self.world.mesh_brick(key),
                };
                // Never delete a GPU brick merely because it was evicted from the
                // bounded CPU RAM cache: hydrate from disk store first if present.
                if mesh_opt.is_none()
                    && self
                        .world
                        .get_or_load_brick(key)
                        .ok()
                        .flatten()
                        .is_some()
                {
                    mesh_opt = match self.model_table.as_deref() {
                        Some(models) => self.world.mesh_brick_with_models(key, models),
                        None => self.world.mesh_brick(key),
                    };
                }
                if let Some(mesh) = mesh_opt {
                    let child_mask = self.children_mask(key);
                    let req_quads = self
                        .world
                        .get_brick(key)
                        .map_or(0x0F, |b| b.occupied_quadrant_mask());
                    let had_drawable = self.mesh_ids.contains_key(&key);
                    let mesh_id = if mesh.is_empty() {
                        self.empty_meshed_bricks.insert(key);
                        if let Some(old_id) = self.free_mesh_id(key) {
                            self.pending_out.push_back(WorkerOut::Remove {
                                epoch,
                                key,
                                mesh_id: Some(old_id),
                            });
                        }
                        if self.node_manager.node_id(key).is_some() {
                            let _ = self.node_manager.set_node_mesh(key, EMPTY_MESH);
                        }
                        if key.level == 0 {
                            self.node_manager.fulfill_request(key);
                            self.clear_request_tracking(key);
                        }
                        EMPTY_MESH
                    } else {
                        self.empty_meshed_bricks.remove(&key);
                        let mesh_id = self.alloc_mesh_id(key);
                        self.register_octree_mesh(key, mesh_id);
                        if key.level >= 1 {
                            self.node_manager.set_required_quads(key, req_quads);
                            self.clear_completed_ancestors(key);
                        }
                        // Only fulfill `key` itself when it was previously unmeshed, is L0,
                        // or has all required children complete вЂ” never cancel an active
                        // child-refinement request on a coarse parent during a neighbor re-mesh.
                        if key.level == 0
                            || !had_drawable
                            || self.node_manager.is_children_complete(key)
                        {
                            self.node_manager.fulfill_request(key);
                            self.clear_request_tracking(key);
                        }
                        self.pending_out.push_back(WorkerOut::Upsert {
                            epoch,
                            key,
                            mesh_id,
                            mesh: Box::new(mesh),
                            child_mask,
                        });
                        mesh_id
                    };
                    let _ = mesh_id;
                } else {
                    self.node_manager.reject_request(key);
                    self.clear_request_tracking(key);
                    if self.node_manager.node_id(key).is_some() {
                        let _ = self.node_manager.set_node_mesh(key, EMPTY_MESH);
                    }
                    let mesh_id = self.free_mesh_id(key);
                    self.pending_out.push_back(WorkerOut::Remove {
                        epoch,
                        key,
                        mesh_id,
                    });
                }
                if let Some(parent) = key.parent() {
                    let mask = self.children_mask(parent);
                    self.pending_out.push_back(WorkerOut::ChildMask {
                        epoch,
                        key: parent,
                        mask,
                    });
                }
            }
            for parent in parents_to_sync {
                let _ = self.sync_parent_octant_requirements(parent, epoch);
                if self.node_manager.is_children_complete(parent) {
                    self.clear_request_tracking(parent);
                    self.node_manager.fulfill_request(parent);
                }
            }
            let batch = self.node_manager.take_update_batch();
            if !batch.is_empty() {
                self.pending_out.push_back(WorkerOut::OctreeBatch {
                    epoch,
                    batch: Box::new(batch),
                });
            }
        }

        did_work
    }

    fn step_anvil(&mut self, stop: &AtomicBool, clear_pending: &AtomicBool) -> bool {
        if stop.load(Ordering::Acquire) || clear_pending.load(Ordering::Acquire) {
            return false;
        }
        // Let live chunk work and queued GPU outputs drain before scanning disk.
        if self.pending_out.len() > OUT_CHANNEL_CAP / 2 {
            return false;
        }
        let Some(lut) = self.lut.clone() else {
            return false;
        };
        let Some(mut scanner) = self.anvil_scanner.take() else {
            return false;
        };
        let mut ingested_any = false;
        for _ in 0..ANVIL_CHUNKS_PER_TICK {
            if stop.load(Ordering::Acquire) || clear_pending.load(Ordering::Acquire) {
                break;
            }
            match scanner.next_chunk(&lut, &self.ingested_chunks, stop, clear_pending) {
                Some((cx, cz, sections)) => {
                    self.ingest_chunk_sections(cx, cz, &sections);
                    ingested_any = true;
                }
                None => break,
            }
        }
        if !scanner.is_finished() {
            self.anvil_scanner = Some(scanner);
        } else {
            log::info!(
                "voxel-lod: background Anvil scan finished ({} regions examined)",
                scanner.regions_done
            );
        }
        ingested_any
    }

    fn flush_pending_out(&mut self, out_tx: &SyncSender<WorkerOut>) -> bool {
        while let Some(msg) = self.pending_out.pop_front() {
            match out_tx.try_send(msg) {
                Ok(()) => {}
                Err(TrySendError::Full(back)) => {
                    self.pending_out.push_front(back);
                    return true;
                }
                Err(TrySendError::Disconnected(_)) => return false,
            }
        }
        true
    }

    fn maybe_emit_stats(&mut self, out_tx: &SyncSender<WorkerOut>) {
        if self.last_stats_emit.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.last_stats_emit = Instant::now();
        let surf = self.world.surface_stats();
        let (anvil_done, anvil_total, anvil_active) = self
            .anvil_scanner
            .as_ref()
            .map_or((0, 0, false), |s| (s.regions_done, s.regions_total, !s.is_finished()));
        let pregen = self.pregen_pool.as_ref().map_or_else(
            || super::voxel_lod_pregen::PregenStats {
                radius_chunks: self.config.distance_chunks,
                ..Default::default()
            },
            |p| p.stats(0),
        );
        let _ = out_tx.try_send(WorkerOut::Stats(WorkerTelemetry {
            gpu_by_level: self.gpu_by_level,
            cached_bricks: self.world.cached_brick_count(),
            max_cached_bricks: self.config.max_cached_bricks,
            ingested_chunks: self.ingested_count,
            surface_kept_pct: surf.kept_pct(),
            cave_openings_inpainted: surf.cave_openings_inpainted,
            anvil_regions_done: anvil_done,
            anvil_regions_total: anvil_total,
            anvil_active,
            dirty_mesh_len: self.world.dirty_mesh_len(),
            dirty_pyramid_len: self.world.dirty_pyramid_len(),
            pending_gpu_uploads: self.pending_out.len(),
            pregen_inserted: self.pregen_inserted,
            pregen_duplicates: self.pregen_duplicates,
            hydrated_bricks: self.hydrated_bricks,
            req_accepted: self.req_accepted,
            req_pushed: self.req_pushed,
            req_hydrated: self.req_hydrated,
            req_already_complete: self.req_already_complete,
            req_pending: self.pending_refinements.len(),
            req_deferred: self.deferred_requests.len(),
            req_backoff: self.request_backoff.len(),
            req_in_flight: self.node_manager.in_flight_request_count(),
            pregen,
        }));
        if self.last_diag_emit.elapsed() >= Duration::from_secs(10) {
            self.last_diag_emit = Instant::now();
            if let Some(diag) = self.diag_log.as_mut() {
                let gpu_total: usize = self.gpu_by_level.iter().sum();
                diag.write_line(&format!(
                    "tick center={:?} gpu={} (L4:{} L3:{} L2:{} L1:{} L0:{}) ram={}/{} nodes={} cleaner_collapsed={} req_pend={} retry={} def={} unr={} empty_m={} dirty_mesh={} out_q={}",
                    self.center,
                    gpu_total,
                    self.gpu_by_level[4],
                    self.gpu_by_level[3],
                    self.gpu_by_level[2],
                    self.gpu_by_level[1],
                    self.gpu_by_level[0],
                    self.world.cached_brick_count(),
                    self.config.max_cached_bricks,
                    self.node_manager.node_count(),
                    self.node_cleaner.total_collapsed_subtrees(),
                    self.pending_refinements.len(),
                    self.request_backoff.len(),
                    self.deferred_requests.len(),
                    self.unresolvable_requests.len(),
                    self.empty_meshed_bricks.len(),
                    self.world.dirty_mesh_len(),
                    self.pending_out.len(),
                ));
                // Log nearest incomplete L1..L3 nodes within 320 blocks so any
                // stuck coarse LOD is immediately traceable in voxel-lod-diag.log.
                let cx_b = i64::from(self.center.0) * SECTION_SIZE as i64;
                let cz_b = i64::from(self.center.1) * SECTION_SIZE as i64;
                let mut near_stuck: Vec<(i64, BrickKey)> = self
                    .mesh_ids
                    .keys()
                    .copied()
                    .filter(|&k| {
                        k.level >= 1
                            && k.level <= 3
                            && k.y >= 0
                            && !self.node_manager.is_children_complete(k)
                    })
                    .filter_map(|k| {
                        let aabb = k.world_aabb();
                        let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                        let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                        let d2 = (px - cx_b).pow(2) + (pz - cz_b).pow(2);
                        (d2 <= 320 * 320).then_some((d2, k))
                    })
                    .collect();
                near_stuck.sort_unstable_by_key(|&(d2, k)| (d2, k.level, k.x, k.y, k.z));
                let l1_sample: Vec<(i64, BrickKey)> = near_stuck
                    .iter()
                    .copied()
                    .filter(|&(_, k)| k.level == 1)
                    .take(4)
                    .collect();
                let coarse_sample: Vec<(i64, BrickKey)> = near_stuck
                    .iter()
                    .copied()
                    .filter(|&(_, k)| k.level >= 2)
                    .take(4)
                    .collect();
                for (d2, k) in l1_sample.into_iter().chain(coarse_sample) {
                    let hreq = self.node_manager.required_quad_mask(k);
                    let roct = self.node_manager.required_octant_mask(k);
                    let coct = self.node_manager.covered_octant_mask(k);
                    let cquad = self.node_manager.covered_quad_mask(k);
                    let (pop, doct) = self.world.inspect_parent_children(k);
                    let inf = self.node_manager.is_request_in_flight(k);
                    let bo = self.request_backoff.contains_key(&k);
                    let unr = self.unresolvable_requests.contains(&k);
                    let def = self.deferred_requests.contains(&k);
                    let pend = self.pending_refinements.contains_key(&k);
                    let mut child_empty = 0u8;
                    let mut child_mesh = 0u8;
                    if let Some(ch) = k.children() {
                        for ck in ch {
                            let oct = ((ck.y.rem_euclid(2) as u8) << 2)
                                | ((ck.z.rem_euclid(2) as u8) << 1)
                                | (ck.x.rem_euclid(2) as u8);
                            if self.empty_meshed_bricks.contains(&ck) {
                                child_empty |= 1u8 << oct;
                            }
                            if self.mesh_ids.contains_key(&ck) {
                                child_mesh |= 1u8 << oct;
                            }
                        }
                    }
                    diag.write_line(&format!(
                        "  stuck L{}({},{},{}) d={}b hreq={:#x} cquad={:#x} roct={:#04x} coct={:#04x} pop={:#x} doct={:#04x} cmesh={:#04x} cempty={:#04x} inf={} pend={} bo={} def={} unr={}",
                        k.level,
                        k.x,
                        k.y,
                        k.z,
                        (d2 as f64).sqrt().round() as i64,
                        hreq,
                        cquad,
                        roct,
                        coct,
                        pop,
                        doct,
                        child_mesh,
                        child_empty,
                        inf as u8,
                        pend as u8,
                        bo as u8,
                        def as u8,
                        unr as u8,
                    ));
                }
            }
        }
    }

    fn has_pending_work(&self) -> bool {
        self.world.dirty_pyramid_len() > 0
            || self.world.dirty_mesh_len() > 0
            || !self.pending_out.is_empty()
            || self.anvil_scanner.is_some()
            || !self.pending_refinements.is_empty()
            || !self.request_backoff.is_empty()
            || self
                .pregen_pool
                .as_ref()
                .is_some_and(|p| p.has_pending_tasks())
    }

    /// Processes a batch of GPU octree subdivision requests:
    /// 1. Fulfills keys whose required children are genuinely complete in `NodeManager`.
    /// 2. Links already-meshed children from `mesh_ids` into `NodeManager`.
    /// 3. Hydrates persisted/RAM children directly into `dirty_mesh_queue` without
    ///    spawning redundant pregen tasks and without prematurely calling `fulfill_request`.
    /// 4. Dispatches `PregenPool::request_refinement` only for truly missing quadrants.
    /// 5. Parks policy-gated or unservable requests with bounded backoff while keeping
    ///    `REQUEST_SUBMITTED = 1` on GPU so steady-state `req_acc` stops growing.
    fn handle_octree_requests(&mut self, keys: &[BrickKey], epoch: u64) {
        let accepted = self.node_manager.submit_gpu_requests(keys);
        if accepted.is_empty() {
            return;
        }
        self.req_accepted = self.req_accepted.saturating_add(accepted.len() as u64);
        let mut missing_parents = Vec::new();
        let allow_l0_global =
            self.world.cached_brick_count() * 100 < self.config.max_cached_bricks * 85;
        let cx_b = i64::from(self.center.0) * SECTION_SIZE as i64;
        let cz_b = i64::from(self.center.1) * SECTION_SIZE as i64;
        let near_radius_sq = (32 * SECTION_SIZE as i64).pow(2);
        let now = Instant::now();

        for key in accepted {
            let prev_retries = self
                .request_backoff
                .remove(&key)
                .map(|b| b.retries)
                .or_else(|| self.pending_refinements.get(&key).map(|p| p.retries))
                .unwrap_or(0);
            self.deferred_requests.remove(&key);
            self.unresolvable_requests.remove(&key);

            if self.node_manager.is_children_complete(key) {
                self.req_already_complete = self.req_already_complete.saturating_add(1);
                self.clear_request_tracking(key);
                self.node_manager.fulfill_request(key);
                continue;
            }

            // Link any children that are already meshed on GPU into NodeManager.
            if let Some(children) = key.children() {
                for ck in children {
                    if let Some(&cid) = self.mesh_ids.get(&ck) {
                        let already_linked = self
                            .node_manager
                            .node_id(ck)
                            .and_then(|id| self.node_manager.node(id))
                            .is_some_and(|n| n.mesh_id() == cid);
                        if !already_linked {
                            self.register_octree_mesh(ck, cid);
                            self.req_registered_existing =
                                self.req_registered_existing.saturating_add(1);
                        }
                    }
                }
            }

            if self.node_manager.is_children_complete(key) {
                self.req_already_complete = self.req_already_complete.saturating_add(1);
                self.clear_request_tracking(key);
                self.node_manager.fulfill_request(key);
                continue;
            }

            // If `key` itself is not meshed on GPU yet, try hydrating/queuing it directly.
            if !self.mesh_ids.contains_key(&key) {
                match self.world.hydrate_brick_from_store(key) {
                    StoreHydrateResult::Hydrated => {
                        self.hydrated_bricks = self.hydrated_bricks.saturating_add(1);
                        self.req_hydrated = self.req_hydrated.saturating_add(1);
                        self.world.mark_mesh_dirty(key);
                        self.pending_refinements.insert(
                            key,
                            PendingRefinement {
                                started_at: now,
                                retries: prev_retries,
                            },
                        );
                        if key.level == 0 {
                            continue;
                        }
                    }
                    StoreHydrateResult::AlreadyResident => {
                        if self.world.mark_mesh_dirty(key) {
                            self.req_hydrated = self.req_hydrated.saturating_add(1);
                        }
                        self.pending_refinements.insert(
                            key,
                            PendingRefinement {
                                started_at: now,
                                retries: prev_retries,
                            },
                        );
                        if key.level == 0 {
                            continue;
                        }
                    }
                    StoreHydrateResult::Empty | StoreHydrateResult::NotFound => {
                        if key.level == 0 {
                            self.schedule_backoff(key, prev_retries);
                            continue;
                        }
                    }
                }
            }

            if key.level == 0 {
                // Already meshed L0 leaf: cannot subdivide further.
                self.clear_request_tracking(key);
                self.node_manager.fulfill_request(key);
                continue;
            }

            let aabb = key.world_aabb();
            let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
            let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
            let dist_sq = (px - cx_b).pow(2) + (pz - cz_b).pow(2);
            let near_player = dist_sq <= near_radius_sq;
            let near_l0_cap_sq = (44 * SECTION_SIZE as i64).pow(2);
            // Allow L1 -> L0 refinement within 32 chunks, up to 44 chunks when cache
            // has headroom (matching `step_work`'s L0 GPU upload radius so requests
            // never hydrate and drop in a loop), or anywhere while zooming.
            let min_parent_level =
                if near_player || (allow_l0_global && dist_sq <= near_l0_cap_sq) || self.zoom_active
                {
                    1
                } else {
                    2
                };
            if key.level < min_parent_level {
                // Policy-deferred far L1 -> L0 refinement: keep `REQUEST_SUBMITTED = 1` on GPU
                // until the player moves within near range or cache headroom opens up.
                self.deferred_requests.insert(key);
                self.req_deferred_total = self.req_deferred_total.saturating_add(1);
                continue;
            }

            let exact_octants = self.sync_parent_octant_requirements(key, epoch);
            if exact_octants == Some(0) || self.node_manager.is_children_complete(key) {
                self.req_already_complete = self.req_already_complete.saturating_add(1);
                self.clear_request_tracking(key);
                self.node_manager.fulfill_request(key);
                continue;
            }

            let mut queued_quads = 0u8;
            let mut queued_octants = 0u8;
            let mut found_empty_child = false;

            if let Some(children) = key.children() {
                for ck in children {
                    let q = ((ck.z.rem_euclid(2) as u8) << 1) | (ck.x.rem_euclid(2) as u8);
                    let oct = ((ck.y.rem_euclid(2) as u8) << 2) | q;
                    if self.mesh_ids.contains_key(&ck)
                        || (!self.world.is_dirty_mesh(ck)
                            && self.empty_meshed_bricks.contains(&ck))
                    {
                        continue;
                    }
                    match self.world.hydrate_brick_from_store(ck) {
                        StoreHydrateResult::Hydrated => {
                            self.hydrated_bricks = self.hydrated_bricks.saturating_add(1);
                            self.req_hydrated = self.req_hydrated.saturating_add(1);
                            self.world.mark_mesh_dirty(ck);
                            queued_quads |= 1u8 << q;
                            queued_octants |= 1u8 << oct;
                        }
                        StoreHydrateResult::AlreadyResident => {
                            if self.world.mark_mesh_dirty(ck) {
                                self.req_hydrated = self.req_hydrated.saturating_add(1);
                            }
                            queued_quads |= 1u8 << q;
                            queued_octants |= 1u8 << oct;
                        }
                        StoreHydrateResult::Empty => {
                            self.empty_meshed_bricks.insert(ck);
                            found_empty_child = true;
                        }
                        StoreHydrateResult::NotFound => {}
                    }
                }
            }

            let exact_octants = if found_empty_child {
                self.sync_parent_octant_requirements(key, epoch)
            } else {
                exact_octants.or_else(|| self.sync_parent_octant_requirements(key, epoch))
            };
            if exact_octants == Some(0) || self.node_manager.is_children_complete(key) {
                self.req_already_complete = self.req_already_complete.saturating_add(1);
                self.clear_request_tracking(key);
                self.node_manager.fulfill_request(key);
                continue;
            }

            let all_queued_or_covered = if let Some(oct_req) = exact_octants {
                let covered_oct = self.node_manager.covered_octant_mask(key);
                (oct_req & !(covered_oct | queued_octants)) == 0
            } else {
                let required_mask = self.node_manager.required_quad_mask(key);
                let covered_mask = self.node_manager.covered_quad_mask(key);
                (required_mask & !(covered_mask | queued_quads)) == 0
            };

            if all_queued_or_covered {
                // All required child octants/quadrants are either on GPU or queued for meshing.
                // Keep `REQUEST_SUBMITTED = 1` until `step_work` finishes registering them.
                self.pending_refinements.insert(
                    key,
                    PendingRefinement {
                        started_at: now,
                        retries: prev_retries,
                    },
                );
            } else if key.y >= -1 && self.pregen_pool.is_some() {
                self.pending_refinements.insert(
                    key,
                    PendingRefinement {
                        started_at: now,
                        retries: prev_retries,
                    },
                );
                missing_parents.push(key);
            } else {
                // Unservable right now (e.g. deep underground or pregen disabled):
                // park with bounded backoff so GPU stops re-requesting every frame.
                self.schedule_backoff(key, prev_retries);
            }
        }

        if !missing_parents.is_empty()
            && let Some(pool) = self.pregen_pool.as_ref()
        {
            let skip_columns = self.world.skippable_pregen_columns();
            let pushed = pool.request_refinement(&missing_parents, &skip_columns);
            if pushed > 0 {
                self.req_pushed = self.req_pushed.saturating_add(pushed as u64);
                self.req_log_count = self.req_log_count.saturating_add(1);
                if self.req_log_count <= 20 || self.req_log_count.is_multiple_of(50) {
                    let first = missing_parents[0];
                    let aabb = first.world_aabb();
                    let mx = (aabb.min[0] + aabb.max[0]) / 2;
                    let mz = (aabb.min[2] + aabb.max[2]) / 2;
                    let dist = (((mx - cx_b).pow(2) + (mz - cz_b).pow(2)) as f64)
                        .sqrt()
                        .round() as i64;
                    log::info!(
                        "voxel-lod: gpu refinement pushed={pushed}/{} sample=L{}({},{},{}) dist={}b cached={}/{} allow_l0={}",
                        missing_parents.len(),
                        first.level,
                        first.x,
                        first.y,
                        first.z,
                        dist,
                        self.world.cached_brick_count(),
                        self.config.max_cached_bricks,
                        allow_l0_global,
                    );
                }
            }
        }

        let batch = self.node_manager.take_update_batch();
        if !batch.is_empty() {
            self.pending_out.push_back(WorkerOut::OctreeBatch {
                epoch,
                batch: Box::new(batch),
            });
        }
    }

    /// Periodic maintenance for deferred, backed-off, and stalled pending requests.
    /// Keeps underground `L0` cave bricks (`by < 0`) hydrated on GPU within
    /// `CAVE_LOD_MIN_RADIUS_CHUNKS` (8 chunks) when `render_distance < 8`, and retires
    /// distant/unneeded underground cave bricks from GPU while leaving them in `.hvxl`.
    fn sync_near_cave_bricks(&mut self, epoch: u64) {
        if !self.center_known {
            return;
        }
        let cx_b = i64::from(self.center.0) * SECTION_SIZE as i64;
        let cz_b = i64::from(self.center.1) * SECTION_SIZE as i64;
        let retire_sq = (CAVE_LOD_RETIRE_RADIUS_CHUNKS as i64 * SECTION_SIZE as i64).pow(2);
        let need_caves = self.render_distance_chunks < CAVE_LOD_MIN_RADIUS_CHUNKS;

        // 1. Retire underground GPU bricks when RD >= 8 or beyond hysteresis radius.
        let to_retire: Vec<BrickKey> = self
            .mesh_ids
            .keys()
            .copied()
            .filter(|&k| {
                if k.level != 0 || k.y >= 0 {
                    return false;
                }
                if !need_caves {
                    return true;
                }
                let aabb = k.world_aabb();
                let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                (px - cx_b).pow(2) + (pz - cz_b).pow(2) > retire_sq
            })
            .collect();
        for key in to_retire {
            if let Some(old_id) = self.free_mesh_id(key) {
                self.pending_out.push_back(WorkerOut::Remove {
                    epoch,
                    key,
                    mesh_id: Some(old_id),
                });
            }
            if self.node_manager.node_id(key).is_some() {
                let _ = self.node_manager.set_node_mesh(key, EMPTY_MESH);
            }
        }

        if !need_caves {
            return;
        }

        // 2. Proactively hydrate persisted underground L0 cave bricks (`by = -2, -1`)
        //    within 8 chunks of the player so they mesh immediately on GPU. If both
        //    `by = -2` and `by = -1` are missing (new area or legacy surface-only `.hvxl`),
        //    enqueue one `L0` pregen pass for that `L1` column so caves populate on disk.
        let center_bx = self.center.0.div_euclid(2);
        let center_bz = self.center.1.div_euclid(2);
        let r_bricks = (CAVE_LOD_MIN_RADIUS_CHUNKS + 1) / 2;
        let min_radius_sq = (CAVE_LOD_MIN_RADIUS_CHUNKS as i64 * SECTION_SIZE as i64).pow(2);
        let mut missing_cave_parents: Vec<BrickKey> = Vec::new();
        for dz in -r_bricks..=r_bricks {
            for dx in -r_bricks..=r_bricks {
                let bx = center_bx + dx;
                let bz = center_bz + dz;
                let mut any_underground_present = false;
                let mut in_radius = false;
                for by in [-2i32, -1i32] {
                    let key = BrickKey::new(0, bx, by, bz);
                    let aabb = key.world_aabb();
                    let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                    let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                    if (px - cx_b).pow(2) + (pz - cz_b).pow(2) > min_radius_sq {
                        continue;
                    }
                    in_radius = true;
                    if self.mesh_ids.contains_key(&key)
                        || self.empty_meshed_bricks.contains(&key)
                        || self.world.is_dirty_mesh(key)
                    {
                        any_underground_present = true;
                        continue;
                    }
                    match self.world.hydrate_brick_from_store(key) {
                        StoreHydrateResult::Hydrated => {
                            self.hydrated_bricks = self.hydrated_bricks.saturating_add(1);
                            self.world.mark_mesh_dirty(key);
                            any_underground_present = true;
                        }
                        StoreHydrateResult::AlreadyResident => {
                            self.world.mark_mesh_dirty(key);
                            any_underground_present = true;
                        }
                        StoreHydrateResult::Empty => {
                            self.empty_meshed_bricks.insert(key);
                            any_underground_present = true;
                        }
                        StoreHydrateResult::NotFound => {}
                    }
                }
                if in_radius && !any_underground_present {
                    let parent_xz = (bx.div_euclid(2), bz.div_euclid(2));
                    if self.cave_pregen_requested.insert(parent_xz) {
                        missing_cave_parents.push(BrickKey::new(1, parent_xz.0, 0, parent_xz.1));
                    }
                }
            }
        }
        if !missing_cave_parents.is_empty()
            && let Some(pool) = self.pregen_pool.as_ref()
        {
            let empty_skip = HashSet::new();
            let _ = pool.request_refinement(&missing_cave_parents, &empty_skip);
        }
    }

    fn tick_request_lifecycle(&mut self, epoch: u64, force: bool) {
        let now = Instant::now();
        if !force && now.duration_since(self.last_lifecycle_tick) < REQUEST_LIFECYCLE_INTERVAL {
            return;
        }
        self.last_lifecycle_tick = now;

        // 1. Wake deferred L1 requests when cache headroom opens, spyglass zoom is active,
        // or the player moves within near range.
        if !self.deferred_requests.is_empty() {
            let allow_l0_global =
                self.world.cached_brick_count() * 100 < self.config.max_cached_bricks * 80;
            let cx_b = i64::from(self.center.0) * SECTION_SIZE as i64;
            let cz_b = i64::from(self.center.1) * SECTION_SIZE as i64;
            let near_radius_sq = (32 * SECTION_SIZE as i64).pow(2);
            let near_l0_cap_sq = (44 * SECTION_SIZE as i64).pow(2);
            let wake: Vec<BrickKey> = self
                .deferred_requests
                .iter()
                .copied()
                .filter(|&k| {
                    if self.zoom_active {
                        return true;
                    }
                    let aabb = k.world_aabb();
                    let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                    let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                    let d2 = (px - cx_b).pow(2) + (pz - cz_b).pow(2);
                    d2 <= near_radius_sq || (allow_l0_global && d2 <= near_l0_cap_sq)
                })
                .collect();
            for key in wake {
                self.deferred_requests.remove(&key);
                self.node_manager.reject_request(key);
            }
        }

        // 2. Release backoff entries whose retry timer expired.
        if !self.request_backoff.is_empty() {
            let ready: Vec<BrickKey> = self
                .request_backoff
                .iter()
                .filter_map(|(&k, entry)| (now >= entry.next_retry_at).then_some(k))
                .collect();
            for key in ready {
                // Keep retry count in `request_backoff` until re-accepted so retries stay bounded.
                self.node_manager.reject_request(key);
            }
        }

        // 3. Settle pending refinements that finished or stalled with no remaining work.
        if !self.pending_refinements.is_empty() {
            let pregen_idle = self.pregen_pool.as_ref().is_none_or(|p| {
                let st = p.stats(0);
                st.tasks_pending == 0 && st.active_workers == 0
            });
            let mut completed = Vec::new();
            let mut timed_out = Vec::new();
            let pending_snapshot: Vec<(BrickKey, PendingRefinement)> = self
                .pending_refinements
                .iter()
                .map(|(&k, &e)| (k, e))
                .collect();
            for (key, entry) in pending_snapshot {
                let _ = self.sync_parent_octant_requirements(key, epoch);
                let retired_empty = !self.mesh_ids.contains_key(&key)
                    && self
                        .node_manager
                        .node_id(key)
                        .and_then(|id| self.node_manager.node(id))
                        .is_some_and(|n| n.child_ptr() == horizon_voxel_lod::EMPTY_CHILDREN);
                if self.node_manager.is_children_complete(key) || retired_empty {
                    completed.push(key);
                    continue;
                }
                let child_queued = key
                    .children()
                    .is_some_and(|ch| ch.iter().any(|ck| self.world.is_dirty_mesh(*ck)))
                    || self.world.is_dirty_mesh(key);
                if child_queued {
                    continue;
                }
                let elapsed = now.duration_since(entry.started_at);
                let stalled = (pregen_idle && elapsed >= Duration::from_millis(500))
                    || elapsed >= Duration::from_secs(20);
                if stalled {
                    timed_out.push((key, entry.retries));
                }
            }
            for key in completed {
                self.clear_request_tracking(key);
                self.node_manager.fulfill_request(key);
            }
            for (key, retries) in timed_out {
                self.schedule_backoff(key, retries);
            }
        }

        // 4. Proactively refine near-player coarse nodes (L1..=L3 within 384 blocks)
        // that are still incomplete and have no active request tracking, so near-camera
        // geometry never stays stuck on L1/L2/L3 even if a GPU request was throttled.
        if self.center_known {
            let cx_b = i64::from(self.center.0) * SECTION_SIZE as i64;
            let cz_b = i64::from(self.center.1) * SECTION_SIZE as i64;
            let near_refine_sq = (24 * SECTION_SIZE as i64).pow(2);
            let mut near_incomplete: Vec<(i64, u8, BrickKey)> = self
                .mesh_ids
                .keys()
                .copied()
                .filter(|&k| {
                    k.level >= 1
                        && k.level <= 3
                        && k.y >= 0
                        && !self.node_manager.is_children_complete(k)
                        && !self.node_manager.is_request_in_flight(k)
                        && !self.pending_refinements.contains_key(&k)
                        && !self.request_backoff.contains_key(&k)
                        && !self.deferred_requests.contains(&k)
                        && !self.unresolvable_requests.contains(&k)
                })
                .filter_map(|k| {
                    let aabb = k.world_aabb();
                    let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                    let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                    let d2 = (px - cx_b).pow(2) + (pz - cz_b).pow(2);
                    (d2 <= near_refine_sq).then_some((d2, std::cmp::Reverse(k.level).0, k))
                })
                .collect();
            if !near_incomplete.is_empty() {
                // Prioritize coarser levels first (L3 -> L2 -> L1), then nearest distance.
                near_incomplete.sort_unstable_by_key(|&(d2, lvl, k)| (std::cmp::Reverse(lvl), d2, k));
                let keys: Vec<BrickKey> = near_incomplete
                    .into_iter()
                    .take(32)
                    .map(|(_, _, k)| k)
                    .collect();
                self.handle_octree_requests(&keys, epoch);
            }
        }

        let batch = self.node_manager.take_update_batch();
        if !batch.is_empty() {
            self.pending_out.push_back(WorkerOut::OctreeBatch {
                epoch,
                batch: Box::new(batch),
            });
        }
    }
}

/// Read-only throttled scanner for existing `region/r.*.mca` files in SP worlds.
struct AnvilScanner {
    pending_files: VecDeque<(i32, i32, PathBuf)>,
    current: Option<OpenRegionCursor>,
    regions_done: u64,
    regions_total: u64,
}

struct OpenRegionCursor {
    rx: i32,
    rz: i32,
    file: RegionFile,
    slot_idx: usize,
}

impl AnvilScanner {
    fn discover(world_dir: &Path, center_chunk: (i32, i32)) -> Option<Self> {
        let candidates = [
            world_dir.join("region"),
            world_dir.join("dimensions/minecraft/overworld/region"),
        ];
        let mut region_dir = None;
        let mut files = Vec::new();
        for candidate in candidates {
            let Ok(entries) = std::fs::read_dir(&candidate) else {
                continue;
            };
            let mut found = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("mca") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some((rx, rz)) = parse_mca_coords(stem) else {
                    continue;
                };
                found.push((rx, rz, path));
            }
            if !found.is_empty() {
                region_dir = Some(candidate);
                files = found;
                break;
            }
        }
        let region_dir = region_dir?;
        if files.is_empty() {
            return None;
        }
        let crx = center_chunk.0.div_euclid(32);
        let crz = center_chunk.1.div_euclid(32);
        files.sort_by_key(|(rx, rz, _)| {
            let dx = (*rx - crx) as i64;
            let dz = (*rz - crz) as i64;
            (dx * dx + dz * dz, *rx, *rz)
        });
        let total = files.len() as u64;
        log::info!(
            "voxel-lod: discovered {total} Anvil region file(s) in {} for background ingest",
            region_dir.display()
        );
        Some(Self {
            pending_files: files.into(),
            current: None,
            regions_done: 0,
            regions_total: total,
        })
    }

    fn recenter(&mut self, center_chunk: (i32, i32)) {
        if self.pending_files.is_empty() {
            return;
        }
        let crx = center_chunk.0.div_euclid(32);
        let crz = center_chunk.1.div_euclid(32);
        let mut files: Vec<_> = self.pending_files.drain(..).collect();
        files.sort_by_key(|(rx, rz, _)| {
            let dx = (*rx - crx) as i64;
            let dz = (*rz - crz) as i64;
            (dx * dx + dz * dz, *rx, *rz)
        });
        self.pending_files = files.into();
    }

    fn is_finished(&self) -> bool {
        self.current.is_none() && self.pending_files.is_empty()
    }

    fn next_chunk(
        &mut self,
        lut: &MaterialLut,
        already_ingested: &HashSet<(i32, i32)>,
        stop: &AtomicBool,
        clear_pending: &AtomicBool,
    ) -> Option<(i32, i32, Vec<(i32, DenseSection)>)> {
        loop {
            if stop.load(Ordering::Acquire) || clear_pending.load(Ordering::Acquire) {
                return None;
            }
            if self.current.is_none() {
                let (rx, rz, path) = self.pending_files.pop_front()?;
                match RegionFile::open(&path) {
                    Ok(file) => {
                        self.current = Some(OpenRegionCursor {
                            rx,
                            rz,
                            file,
                            slot_idx: 0,
                        });
                    }
                    Err(_) => {
                        self.regions_done = self.regions_done.saturating_add(1);
                        continue;
                    }
                }
            }

            let cur = self.current.as_mut()?;
            while cur.slot_idx < 1024 {
                if stop.load(Ordering::Acquire) || clear_pending.load(Ordering::Acquire) {
                    return None;
                }
                let slot = cur.slot_idx;
                cur.slot_idx += 1;
                // Iterate in 2x2 brick-grouped order so all 4 horizontal quadrants of each
                // 32x32 L0 brick are ingested together without checkerboard gaps.
                let brick_idx = slot >> 2;
                let quad = slot & 3;
                let bx = (brick_idx & 15) as i32;
                let bz = (brick_idx >> 4) as i32;
                let lx = (bx << 1) | ((quad & 1) as i32);
                let lz = (bz << 1) | (((quad >> 1) & 1) as i32);
                let cx = cur.rx * 32 + lx;
                let cz = cur.rz * 32 + lz;
                if already_ingested.contains(&(cx, cz)) {
                    continue;
                }
                let Ok(Some(root)) = cur.file.read_nbt(ChunkPos::new(cx, cz)) else {
                    continue;
                };
                let sections = decode_anvil_sections(&root.tag, lut);
                if !sections.is_empty() {
                    return Some((cx, cz, sections));
                }
            }

            // Finished this region file.
            self.current = None;
            self.regions_done = self.regions_done.saturating_add(1);
        }
    }
}

fn parse_mca_coords(stem: &str) -> Option<(i32, i32)> {
    let mut parts = stem.split('.');
    if parts.next()? != "r" {
        return None;
    }
    let rx = parts.next()?.parse::<i32>().ok()?;
    let rz = parts.next()?.parse::<i32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((rx, rz))
}

/// Decodes `sections[*].block_states` from a chunk root NBT compound without
/// allocating a full gameplay `Chunk` or touching world state.
///
/// Traverses sections top-down carrying `above_sky` across `16x16x16` section
/// boundaries (matching [`extract_chunk_sections`]) so underwater seabeds at
/// `Y = 46..47`, single-palette deep-water sections, and sections with omitted
/// `"SkyLight"` stay properly attenuated instead of glowing at sky light `15`.
fn decode_anvil_sections(root: &Tag, lut: &MaterialLut) -> Vec<(i32, DenseSection)> {
    static ZERO_LIGHT: [u8; 2048] = [0u8; 2048];

    #[inline]
    fn read_nibble(bytes: &[u8], idx: usize) -> u8 {
        let raw_b = bytes[idx >> 1];
        if (idx & 1) == 0 {
            raw_b & 0x0F
        } else {
            raw_b >> 4
        }
    }

    struct RawAnvilSection<'a> {
        sy: i32,
        tag: &'a Tag,
        sky_bytes: Option<&'a [u8]>,
        block_bytes: Option<&'a [u8]>,
        has_nonzero_sky: bool,
    }

    // Skip unfinished proto-chunks (`minecraft:terrain`, `minecraft:features`,
    // `minecraft:noise`, etc.) saved by the integrated server at the outer
    // ticket border: they lack final trees/decoration and/or baked skylight.
    if let Some(Tag::String(status)) = root.get("status").or_else(|| root.get("Status")) {
        let s = status.to_string_lossy();
        if !matches!(
            s.as_str(),
            "minecraft:full" | "full" | "postprocessed" | "mobs_spawned"
        ) {
            return Vec::new();
        }
    }

    let Some(Tag::List(sec_list)) = root.get("sections") else {
        return Vec::new();
    };
    let is_light_on = match root.get("isLightOn") {
        Some(Tag::Byte(b)) => *b != 0,
        _ => true,
    };

    let mut raw_sections = Vec::with_capacity(sec_list.len());
    for sec_tag in sec_list {
        let Some(Tag::Byte(sy_b)) = sec_tag.get("Y") else {
            continue;
        };
        let sky_bytes = match sec_tag.get("SkyLight") {
            Some(Tag::ByteArray(b)) if b.len() >= 2048 => Some(b.as_slice()),
            _ => None,
        };
        let block_bytes = match sec_tag.get("BlockLight") {
            Some(Tag::ByteArray(b)) if b.len() >= 2048 => Some(b.as_slice()),
            _ => None,
        };
        let has_nonzero_sky =
            sky_bytes.is_some_and(|b| b[..2048].iter().any(|&byte| byte != 0));
        raw_sections.push(RawAnvilSection {
            sy: i32::from(*sy_b),
            tag: sec_tag,
            sky_bytes,
            block_bytes,
            has_nonzero_sky,
        });
    }
    raw_sections.sort_by_key(|s| s.sy);

    let top_sky_sy = if is_light_on {
        raw_sections
            .iter()
            .rev()
            .find(|s| s.has_nonzero_sky)
            .map(|s| s.sy)
    } else {
        None
    };

    let mut above_sky = [15u8; SECTION_SIZE * SECTION_SIZE];
    let mut above_blk = [0u8; SECTION_SIZE * SECTION_SIZE];
    let mut in_water_col = [false; SECTION_SIZE * SECTION_SIZE];
    let mut out = Vec::with_capacity(raw_sections.len());

    for sec_idx in (0..raw_sections.len()).rev() {
        let sec = &raw_sections[sec_idx];
        let has_lit_sky = top_sky_sy.is_some_and(|top| sec.sy <= top);

        let update_air_or_skipped = |above_sky: &mut [u8; SECTION_SIZE * SECTION_SIZE],
                                     above_blk: &mut [u8; SECTION_SIZE * SECTION_SIZE],
                                     in_water_col: &mut [bool; SECTION_SIZE * SECTION_SIZE]| {
            if has_lit_sky && let Some(bytes) = sec.sky_bytes {
                for (col, slot) in above_sky.iter_mut().enumerate() {
                    *slot = read_nibble(bytes, col);
                }
            }
            if let Some(bbytes) = sec.block_bytes {
                for (col, slot) in above_blk.iter_mut().enumerate() {
                    *slot = read_nibble(bbytes, col);
                }
            } else {
                above_blk.fill(0);
            }
            in_water_col.fill(false);
        };

        let Some(bs) = sec.tag.get("block_states") else {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        };
        let Some(Tag::List(palette_tags)) = bs.get("palette") else {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        };
        if palette_tags.is_empty() {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        }
        let mut palette = Vec::with_capacity(palette_tags.len());
        let mut any_solid = false;
        for entry in palette_tags {
            let class = match entry {
                Tag::String(name) => {
                    let s = name.to_string_lossy();
                    lut.name_to_class.get(&s).copied().unwrap_or_default()
                }
                _ => match entry
                    .get("Name")
                    .or_else(|| entry.get("id"))
                    .or_else(|| entry.get(""))
                {
                    Some(Tag::String(name)) => {
                        let s = name.to_string_lossy();
                        let is_snowy = entry
                            .get("Properties")
                            .and_then(|p| p.get("snowy"))
                            .is_some_and(|v| match v {
                                Tag::String(sv) => sv.to_string_lossy() == "true",
                                _ => false,
                            });
                        if is_snowy && let Some(&sc) = lut.snowy_name_to_class.get(&s) {
                            sc
                        } else {
                            lut.name_to_class.get(&s).copied().unwrap_or_default()
                        }
                    }
                    _ => BlockLodClass::default(),
                },
            };
            if class.mat_id != 0 && class.opacity != OpacityClass::Air {
                any_solid = true;
            }
            palette.push(class);
        }
        if !any_solid {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        }

        // Resolve dominant section biome from `biomes.palette[0]`, falling back to plains
        // (biome ID 0 is sorted alphabetically and can be badlands/desert).
        let section_biome = match sec
            .tag
            .get("biomes")
            .and_then(|b| b.get("palette"))
            .and_then(|p| match p {
                Tag::List(list) => list.first(),
                _ => None,
            }) {
            Some(Tag::String(name)) => {
                let s = name.to_string_lossy();
                lut.biome_name_to_id
                    .get(&s)
                    .copied()
                    .unwrap_or(lut.default_biome_id)
            }
            Some(other) => match other
                .get("Name")
                .or_else(|| other.get("id"))
                .or_else(|| other.get(""))
            {
                Some(Tag::String(name)) => {
                    let s = name.to_string_lossy();
                    lut.biome_name_to_id
                        .get(&s)
                        .copied()
                        .unwrap_or(lut.default_biome_id)
                }
                _ => lut.default_biome_id,
            },
            None => lut.default_biome_id,
        }
        .min(511);

        let (data_slice, bits, per_long, mask): (Option<&[i64]>, usize, usize, u64) =
            if palette.len() == 1 {
                (None, 0, 0, 0)
            } else {
                let Some(Tag::LongArray(data)) = bs.get("data") else {
                    update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
                    continue;
                };
                let bits = (usize::BITS - (palette.len() - 1).leading_zeros()).max(4) as usize;
                let per_long = 64 / bits;
                if per_long == 0 {
                    update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
                    continue;
                }
                let mask = (1u64 << bits) - 1;
                (Some(data.as_slice()), bits, per_long, mask)
            };

        let decode_class = |idx: usize| -> BlockLodClass {
            let Some(data) = data_slice else {
                return palette[0];
            };
            let long_idx = idx / per_long;
            let bit_off = (idx % per_long) * bits;
            let Some(&raw_long) = data.get(long_idx) else {
                return BlockLodClass::default();
            };
            let pal_idx = ((raw_long as u64 >> bit_off) & mask) as usize;
            palette.get(pal_idx).copied().unwrap_or_default()
        };

        let mut dense = DenseSection::empty();
        let mut any_non_air = false;

        if has_lit_sky {
            let bytes = sec.sky_bytes.unwrap_or(&ZERO_LIGHT);
            let below_sky_bytes = if sec_idx > 0 && raw_sections[sec_idx - 1].sy == sec.sy - 1 {
                Some(raw_sections[sec_idx - 1].sky_bytes.unwrap_or(&ZERO_LIGHT))
            } else {
                None
            };
            let below_blk_bytes = if sec_idx > 0 && raw_sections[sec_idx - 1].sy == sec.sy - 1 {
                raw_sections[sec_idx - 1].block_bytes
            } else {
                None
            };
            let mut next_above_sky = [0u8; SECTION_SIZE * SECTION_SIZE];
            let mut next_above_blk = [0u8; SECTION_SIZE * SECTION_SIZE];

            for ly in (0..SECTION_SIZE).rev() {
                for lz in 0..SECTION_SIZE {
                    for lx in 0..SECTION_SIZE {
                        let col = (lz << 4) | lx;
                        let idx = (ly << 8) | col;
                        let c = decode_class(idx);
                        let self_sky = read_nibble(bytes, idx);
                        let self_blk = sec.block_bytes.map_or(0, |bb| read_nibble(bb, idx));
                        if ly == 0 {
                            next_above_sky[col] = self_sky;
                            next_above_blk[col] = self_blk;
                            in_water_col[col] =
                                c.mat_id != 0 && lut.is_water_mat(u32::from(c.mat_id));
                        }
                        if c.mat_id == 0 || c.opacity == OpacityClass::Air {
                            if self_sky != 0 || self_blk != 0 {
                                dense.set(
                                    lx,
                                    ly,
                                    lz,
                                    PackedVoxel::air_with_light(self_sky, self_blk),
                                );
                            }
                            continue;
                        }
                        any_non_air = true;
                        let mut eff_sky = self_sky;
                        let mut eff_blk = if c.is_lava { 15 } else { self_blk };
                        if eff_sky == 0 {
                            let mut nbr_sky = 0u8;
                            if lx > 0 {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx - 1));
                            }
                            if lx + 1 < SECTION_SIZE {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx + 1));
                            }
                            if lz > 0 {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx - SECTION_SIZE));
                            }
                            if lz + 1 < SECTION_SIZE {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx + SECTION_SIZE));
                            }
                            if ly > 0 {
                                nbr_sky = nbr_sky
                                    .max(read_nibble(bytes, idx - SECTION_SIZE * SECTION_SIZE));
                            } else if let Some(bb) = below_sky_bytes {
                                nbr_sky = nbr_sky.max(read_nibble(bb, (15 << 8) | col));
                            }
                            if ly + 1 < SECTION_SIZE {
                                nbr_sky = nbr_sky
                                    .max(read_nibble(bytes, idx + SECTION_SIZE * SECTION_SIZE));
                            } else {
                                nbr_sky = nbr_sky.max(above_sky[col]);
                            }
                            eff_sky = nbr_sky;
                        }
                        if eff_blk == 0
                            && let Some(bbytes) = sec.block_bytes
                        {
                            let mut nbr_blk = 0u8;
                            if lx > 0 {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx - 1));
                            }
                            if lx + 1 < SECTION_SIZE {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx + 1));
                            }
                            if lz > 0 {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx - SECTION_SIZE));
                            }
                            if lz + 1 < SECTION_SIZE {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx + SECTION_SIZE));
                            }
                            if ly > 0 {
                                nbr_blk = nbr_blk
                                    .max(read_nibble(bbytes, idx - SECTION_SIZE * SECTION_SIZE));
                            } else if let Some(bb) = below_blk_bytes {
                                nbr_blk = nbr_blk.max(read_nibble(bb, (15 << 8) | col));
                            }
                            if ly + 1 < SECTION_SIZE {
                                nbr_blk = nbr_blk
                                    .max(read_nibble(bbytes, idx + SECTION_SIZE * SECTION_SIZE));
                            } else {
                                nbr_blk = nbr_blk.max(above_blk[col]);
                            }
                            eff_blk = nbr_blk;
                        }
                        dense.set(
                            lx,
                            ly,
                            lz,
                            PackedVoxel::new(
                                u32::from(c.mat_id),
                                section_biome,
                                eff_sky,
                                eff_blk,
                                c.opacity,
                                c.shape,
                            ),
                        );
                    }
                }
            }
            above_sky = next_above_sky;
            above_blk = next_above_blk;
        } else {
            // Unlit proto-chunk (`isLightOn == 0` / no stored `SkyLight`) or section
            // above `top_sky_sy`: propagate `above_sky` top-down with water/leaf
            // attenuation and opaque occlusion.
            for ly in (0..SECTION_SIZE).rev() {
                for lz in 0..SECTION_SIZE {
                    for lx in 0..SECTION_SIZE {
                        let col = (lz << 4) | lx;
                        let idx = (ly << 8) | col;
                        let c = decode_class(idx);
                        let incoming = above_sky[col];
                        let self_blk = sec.block_bytes.map_or(0, |bb| read_nibble(bb, idx));
                        if c.mat_id == 0 || c.opacity == OpacityClass::Air {
                            in_water_col[col] = false;
                            if incoming != 0 || self_blk != 0 {
                                dense.set(
                                    lx,
                                    ly,
                                    lz,
                                    PackedVoxel::air_with_light(incoming, self_blk),
                                );
                            }
                            continue;
                        }
                        any_non_air = true;
                        let (eff_sky, next_col_sky) = if lut.is_water_mat(u32::from(c.mat_id)) {
                            in_water_col[col] = true;
                            let s = incoming.saturating_sub(1);
                            (s, s)
                        } else if c.opacity == OpacityClass::Translucent {
                            let s = incoming.saturating_sub(1);
                            (s, s)
                        } else if c.opacity == OpacityClass::Transparent {
                            if in_water_col[col] {
                                let s = incoming.saturating_sub(1);
                                (s, s)
                            } else if c.shape == ShapeHint::FullCube {
                                (incoming, incoming.saturating_sub(1))
                            } else {
                                (incoming, incoming)
                            }
                        } else {
                            in_water_col[col] = false;
                            (incoming, 0)
                        };
                        above_sky[col] = next_col_sky;
                        let eff_blk = if c.is_lava { 15 } else { self_blk };
                        dense.set(
                            lx,
                            ly,
                            lz,
                            PackedVoxel::new(
                                u32::from(c.mat_id),
                                section_biome,
                                eff_sky,
                                eff_blk,
                                c.opacity,
                                c.shape,
                            ),
                        );
                    }
                }
            }
            above_blk.fill(0);
        }

        if any_non_air {
            out.push((sec.sy, dense));
        }
    }

    out.reverse();
    out
}

fn handle_cmd(state: &mut WorkerState, cmd: WorkerCmd, epoch: u64) -> bool {
    match cmd {
        WorkerCmd::OpenStore(dir) => state.open_store(dir),
        WorkerCmd::SetMaterialLut(lut) => {
            state.lut = Some(lut);
            state.sync_pregen_pool();
        }
        WorkerCmd::SetModelTable(table) => state.model_table = Some(table),
        WorkerCmd::SetPregenTerrain(terrain) => {
            let changed = match (&state.pregen_terrain, &terrain) {
                (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
                (None, None) => false,
                _ => true,
            };
            if changed {
                if let Some(old) = state.pregen_pool.take() {
                    old.cancel();
                }
                state.pregen_terrain = terrain;
                log::info!(
                    "voxel-lod: pregen terrain updated (active={} has_lut={} pregen_enabled={})",
                    state.pregen_terrain.is_some(),
                    state.lut.is_some(),
                    state.config.pregen_enabled
                );
                state.sync_pregen_pool();
            }
        }
        WorkerCmd::SetCenter { chunk_x, chunk_z } => {
            state.center = (chunk_x, chunk_z);
            state.center_known = true;
            state.world.set_center_chunk(state.center);
            if state.preloaded_center.is_none() && state.store_dir.is_some() {
                state.run_initial_preload_if_ready();
            } else if let Some((px, pz)) = state.preloaded_center
                && (chunk_x - px)
                    .abs()
                    .max((chunk_z - pz).abs())
                    >= RECENTER_HYDRATE_THRESHOLD_CHUNKS
            {
                let max_new = (state.config.max_cached_bricks / 4).max(256);
                let mesh_ids = &state.mesh_ids;
                let report =
                    state
                        .world
                        .hydrate_near_from_store(state.center, max_new, |k| {
                            mesh_ids.contains_key(&k)
                        });
                state.preloaded_center = Some(state.center);
                state.hydrated_bricks = state.hydrated_bricks.saturating_add(report.total as u64);
                if report.total > 0 {
                    log::info!(
                        "voxel-lod: hydrated {} near persisted brick(s) after move to chunk {:?} (L0={} L1={} L2={} L3={} L4={})",
                        report.total,
                        state.center,
                        report.by_level[0],
                        report.by_level[1],
                        report.by_level[2],
                        report.by_level[3],
                        report.by_level[4],
                    );
                }
                // Release previously unresolvable / backed-off requests when the player
                // moves into a new area so coarse nodes that timed out earlier can
                // cleanly refine now that they are near the camera.
                if !state.unresolvable_requests.is_empty() {
                    let wake: Vec<BrickKey> = state.unresolvable_requests.drain().collect();
                    for key in wake {
                        state.node_manager.reject_request(key);
                    }
                }
            }
            if let Some(scanner) = state.anvil_scanner.as_mut() {
                scanner.recenter(state.center);
            }
            state.sync_near_cave_bricks(epoch);
            state.tick_request_lifecycle(epoch, true);
            state.sync_pregen_pool();
        }
        WorkerCmd::SetRenderDistance(rd) => {
            if state.render_distance_chunks != rd {
                state.render_distance_chunks = rd;
                state.sync_near_cave_bricks(epoch);
            }
        }
        WorkerCmd::SetZoom(active) => {
            if state.zoom_active != active {
                state.zoom_active = active;
                if active {
                    state.tick_request_lifecycle(epoch, true);
                }
            }
        }
        WorkerCmd::SetConfig(config) => {
            if config.max_cached_bricks != state.config.max_cached_bricks {
                log::info!(
                    "voxel-lod: dynamic brick budget updated {} -> {} (distance={} chunks, pregen={})",
                    state.config.max_cached_bricks,
                    config.max_cached_bricks,
                    config.distance_chunks,
                    config.pregen_enabled
                );
                state.world.set_max_cached_bricks(config.max_cached_bricks);
            }
            state.config = config;
            state.sync_pregen_pool();
        }
        WorkerCmd::IngestChunk {
            chunk_x,
            chunk_z,
            sections,
        } => {
            state.ingest_chunk_sections(chunk_x, chunk_z, &sections);
        }
        WorkerCmd::RemoveChunk { chunk_x, chunk_z } => {
            // Allow re-ingestion if the chunk is later reloaded.
            state.ingested_chunks.remove(&(chunk_x, chunk_z));
        }
        WorkerCmd::ReemitAll => {
            let count = state.world.requeue_all_meshes();
            if count > 0 {
                log::info!("voxel-lod: re-queued {count} cached bricks after pack reload");
            }
        }
        WorkerCmd::ResyncOctree => {
            let snap = state.node_manager.full_snapshot_batch();
            if !snap.is_empty() {
                state.pending_out.push_back(WorkerOut::OctreeBatch {
                    epoch,
                    batch: Box::new(snap),
                });
            }
        }
        WorkerCmd::OctreeRequests(keys) => {
            state.handle_octree_requests(&keys, epoch);
        }
        WorkerCmd::UploadFailed(failed) => {
            for (key, failed_id) in failed {
                if state.mesh_ids.get(&key) == Some(&failed_id) {
                    let _ = state.free_mesh_id(key);
                    if state.node_manager.node_id(key).is_some() {
                        let _ = state.node_manager.set_node_mesh(key, EMPTY_MESH);
                    }
                    if let Some(parent) = key.parent()
                        && !state.node_manager.is_children_complete(parent)
                    {
                        state.schedule_backoff(parent, 0);
                    }
                }
            }
            let batch = state.node_manager.take_update_batch();
            if !batch.is_empty() {
                state.pending_out.push_back(WorkerOut::OctreeBatch {
                    epoch,
                    batch: Box::new(batch),
                });
            }
        }
        WorkerCmd::CleanerCandidates {
            candidates,
            frame_id,
            used_bytes,
            capacity_bytes,
        } => {
            let avg_mesh_bytes = if state.node_manager.node_count() > 0 {
                used_bytes / state.node_manager.node_count() as u64
            } else {
                0
            };
            let report = state.node_cleaner.process_candidates(
                &mut state.node_manager,
                &candidates,
                frame_id,
                used_bytes,
                capacity_bytes,
                |_| avg_mesh_bytes,
            );
            if report.collapsed_parents > 0 {
                let mut removed_gpu = 0usize;
                if !report.reclaimed_mesh_ids.is_empty() {
                    let reclaimed: HashSet<u32> =
                        report.reclaimed_mesh_ids.iter().copied().collect();
                    let stale_keys: Vec<BrickKey> = state
                        .mesh_ids
                        .iter()
                        .filter_map(|(&k, &id)| reclaimed.contains(&id).then_some(k))
                        .collect();
                    for k in stale_keys {
                        if let Some(id) = state.free_mesh_id(k) {
                            state.pending_out.push_back(WorkerOut::Remove {
                                epoch,
                                key: k,
                                mesh_id: Some(id),
                            });
                            removed_gpu += 1;
                        }
                        state.clear_request_tracking(k);
                    }
                }
                log::info!(
                    "voxel-lod: cleaner collapsed {} parent(s), freed {} child(ren), removed {} GPU brick(s), arena={}/{} MiB, pressure={}",
                    report.collapsed_parents,
                    report.freed_children,
                    removed_gpu,
                    used_bytes / (1024 * 1024),
                    capacity_bytes / (1024 * 1024),
                    report.pressure_active,
                );
                if let Some(diag) = state.diag_log.as_mut() {
                    diag.write_line(&format!(
                        "cleaner collapsed={} freed_children={} removed_gpu={} arena={}/{}MiB pressure={}",
                        report.collapsed_parents,
                        report.freed_children,
                        removed_gpu,
                        used_bytes / (1024 * 1024),
                        capacity_bytes / (1024 * 1024),
                        report.pressure_active,
                    ));
                }
                let batch = state.node_manager.take_update_batch();
                if !batch.is_empty() {
                    state.pending_out.push_back(WorkerOut::OctreeBatch {
                        epoch,
                        batch: Box::new(batch),
                    });
                }
            }
        }
        WorkerCmd::Flush => state.flush_store_logged("explicit"),
        WorkerCmd::Clear => state.clear(),
        WorkerCmd::Shutdown => return true,
    }
    false
}

fn worker_main(
    cmd_rx: Receiver<(u64, WorkerCmd)>,
    out_tx: SyncSender<WorkerOut>,
    queue_len: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    clear_pending: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
) {
    let mut state = WorkerState::new();
    let mut shutting_down = false;

    loop {
        if stop.load(Ordering::Acquire) {
            state.flush_store_logged("shutdown");
            break;
        }
        if clear_pending.swap(false, Ordering::AcqRel) {
            state.clear();
        }

        // Drain all immediately available commands first (live updates take priority).
        loop {
            if stop.load(Ordering::Acquire) {
                shutting_down = true;
                break;
            }
            match cmd_rx.try_recv() {
                Ok((cmd_epoch, cmd)) => {
                    queue_len.fetch_sub(1, Ordering::Relaxed);
                    let current_gen = generation.load(Ordering::Acquire);
                    // Pack- and settings-scoped commands must never be discarded by a
                    // world-entry generation bump, or `state.lut` stays `None` and stalls
                    // both Anvil scanning and direct pregeneration.
                    let epoch_independent = matches!(
                        cmd,
                        WorkerCmd::Shutdown
                            | WorkerCmd::SetMaterialLut(_)
                            | WorkerCmd::SetModelTable(_)
                            | WorkerCmd::SetConfig(_)
                    );
                    if !epoch_independent && cmd_epoch != current_gen {
                        continue;
                    }
                    if handle_cmd(&mut state, cmd, current_gen) {
                        shutting_down = true;
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    shutting_down = true;
                    break;
                }
            }
        }

        if shutting_down {
            state.flush_store_logged("shutdown");
            break;
        }

        let out_alive = state.flush_pending_out(&out_tx);
        if !out_alive {
            state.flush_store_logged("disconnect");
            break;
        }

        // Flush dirty bricks periodically so disk cache stays populated during play.
        if state.store_dir.is_some()
            && state.world.dirty_store_len() > 0
            && state.last_flush.elapsed() >= STORE_FLUSH_INTERVAL
        {
            state.flush_store_logged("periodic");
        }

        // Respect output backpressure: pause meshing and disk scanning while output buffer is full.
        if state.pending_out.len() >= OUT_CHANNEL_CAP {
            thread::sleep(Duration::from_millis(4));
            continue;
        }

        let current_gen = generation.load(Ordering::Acquire);
        let did_pregen = state.step_pregen();
        let did_work = state.step_work(current_gen) || did_pregen;
        state.tick_request_lifecycle(current_gen, false);
        let _ = state.flush_pending_out(&out_tx);

        let did_anvil = if !did_work && state.pending_out.len() < OUT_CHANNEL_CAP {
            state.step_anvil(&stop, &clear_pending)
        } else {
            false
        };

        state.maybe_emit_stats(&out_tx);

        if did_work || did_anvil {
            if did_anvil && !did_work {
                // Yield gently so background disk scanning never starves game/server threads.
                thread::yield_now();
            }
            continue;
        }

        if state.has_pending_work() {
            thread::sleep(Duration::from_millis(4));
            continue;
        }

        // Idle: block cleanly until the next command arrives.
        match cmd_rx.recv_timeout(Duration::from_millis(50)) {
            Ok((cmd_epoch, cmd)) => {
                queue_len.fetch_sub(1, Ordering::Relaxed);
                let current_gen = generation.load(Ordering::Acquire);
                let epoch_independent = matches!(
                    cmd,
                    WorkerCmd::Shutdown
                        | WorkerCmd::SetMaterialLut(_)
                        | WorkerCmd::SetModelTable(_)
                        | WorkerCmd::SetConfig(_)
                );
                if !epoch_independent && cmd_epoch != current_gen {
                    continue;
                }
                if handle_cmd(&mut state, cmd, current_gen) {
                    state.flush_store_logged("shutdown");
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                state.flush_store_logged("disconnect");
                break;
            }
        }
    }
}

struct BakedModelsMsg {
    reload_gen: u64,
    catalog: horizon_client::gfx::voxel_lod_models::BakedModelCatalog,
}

/// Non-blocking render-thread handle to the `horizon-voxel-lod` background worker.
pub(super) struct VoxelLodBridge {
    cmd_tx: Option<SyncSender<(u64, WorkerCmd)>>,
    out_rx: Receiver<WorkerOut>,
    worker: Option<JoinHandle<()>>,
    queue_len: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    clear_pending: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    ingested_chunks: horizon_client::fast_hash::FxHashSet<(i32, i32)>,
    dirty_reingest: VecDeque<(i32, i32)>,
    dirty_reingest_set: horizon_client::fast_hash::FxHashSet<(i32, i32)>,
    /// GPU octree requests whose `try_send_cmd` bounced on a full channel;
    /// buffered so `NODE_FLAG_REQUEST_SUBMITTED` is never orphaned on GPU.
    pending_octree_requests: Vec<BrickKey>,
    classes: Vec<BlockLodClass>,
    materials_uploaded: bool,
    biome_lut_uploaded: bool,
    models_uploaded: bool,
    model_bake_in_flight: bool,
    model_reload_gen: u64,
    pending_lut: Option<Arc<MaterialLut>>,
    pending_model_table: Option<Arc<ModelMetadataTable>>,
    pending_reemit: bool,
    pending_resync: bool,
    bake_rx: Option<Receiver<BakedModelsMsg>>,
    store_dir: Option<PathBuf>,
    last_center: Option<(i32, i32)>,
    last_render_distance: Option<i32>,
    last_zoom: bool,
    last_config: WorkerConfig,
    last_pregen_terrain_key: Option<(usize, u64)>,
    pregen_diag_logged: bool,
    telemetry: WorkerTelemetry,
    last_stats: VoxelLodStats,
    last_stats_log: Instant,
    rate_sample_at: Instant,
    rate_sample_tasks: u64,
    rate_sample_bricks: u64,
    pregen_tasks_per_sec: f32,
    pregen_bricks_per_sec: f32,
}

impl Default for VoxelLodBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for VoxelLodBridge {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.try_send((self.generation.load(Ordering::Acquire), WorkerCmd::Shutdown));
        }
        // Join briefly on exit so pending dirty bricks are flushed cleanly to disk.
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl VoxelLodBridge {
    /// Spawns the dedicated `horizon-voxel-lod` background worker thread.
    pub(super) fn new() -> Self {
        let (cmd_tx, cmd_rx) = mpsc::sync_channel(CMD_CHANNEL_CAP);
        let (out_tx, out_rx) = mpsc::sync_channel(OUT_CHANNEL_CAP);
        let queue_len = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let clear_pending = Arc::new(AtomicBool::new(false));
        let generation = Arc::new(AtomicU64::new(0));
        let worker_queue = Arc::clone(&queue_len);
        let worker_stop = Arc::clone(&stop);
        let worker_clear = Arc::clone(&clear_pending);
        let worker_gen = Arc::clone(&generation);

        let worker = thread::Builder::new()
            .name("horizon-voxel-lod".into())
            .spawn(move || {
                worker_main(
                    cmd_rx,
                    out_tx,
                    worker_queue,
                    worker_stop,
                    worker_clear,
                    worker_gen,
                )
            })
            .ok();

        if worker.is_none() {
            log::warn!("voxel-lod: failed to spawn background worker thread");
        }

        Self {
            cmd_tx: Some(cmd_tx),
            out_rx,
            worker,
            queue_len,
            stop,
            clear_pending,
            generation,
            ingested_chunks: Default::default(),
            dirty_reingest: VecDeque::new(),
            dirty_reingest_set: Default::default(),
            pending_octree_requests: Vec::new(),
            classes: Vec::new(),
            materials_uploaded: false,
            biome_lut_uploaded: false,
            models_uploaded: false,
            model_bake_in_flight: false,
            model_reload_gen: 0,
            pending_lut: None,
            pending_model_table: None,
            pending_reemit: false,
            pending_resync: false,
            bake_rx: None,
            store_dir: None,
            last_center: None,
            last_render_distance: None,
            last_zoom: false,
            last_config: WorkerConfig::default(),
            last_pregen_terrain_key: None,
            pregen_diag_logged: false,
            telemetry: WorkerTelemetry::default(),
            last_stats: VoxelLodStats::default(),
            last_stats_log: Instant::now(),
            rate_sample_at: Instant::now(),
            rate_sample_tasks: 0,
            rate_sample_bricks: 0,
            pregen_tasks_per_sec: 0.0,
            pregen_bricks_per_sec: 0.0,
        }
    }

    #[inline]
    fn try_send_cmd(&self, cmd: WorkerCmd) -> bool {
        let Some(tx) = &self.cmd_tx else {
            return false;
        };
        let epoch = self.generation.load(Ordering::Acquire);
        match tx.try_send((epoch, cmd)) {
            Ok(()) => {
                self.queue_len.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// Returns the most recent live telemetry snapshot.
    #[inline]
    pub(in crate::game) fn stats(&self) -> VoxelLodStats {
        self.last_stats
    }

    /// Updates runtime 3D Voxel LOD distance, pregen toggle, and dynamic brick budget.
    pub(super) fn set_config(
        &mut self,
        distance_chunks: u32,
        pregen_enabled: bool,
        detected_vram_mib: Option<u64>,
    ) {
        let next = WorkerConfig {
            distance_chunks,
            pregen_enabled,
            max_cached_bricks: compute_dynamic_brick_budget(distance_chunks, detected_vram_mib),
        };
        if next != self.last_config && self.try_send_cmd(WorkerCmd::SetConfig(next)) {
            self.last_config = next;
        }
    }

    /// Queues modified chunk columns (e.g. player block break/place) for
    /// immediate `L0` re-ingestion so `HVB2` and distant `L0..L4` stay in sync.
    pub(super) fn mark_chunks_dirty(&mut self, chunks: impl IntoIterator<Item = (i32, i32)>) {
        for (cx, cz) in chunks {
            self.ingested_chunks.remove(&(cx, cz));
            if self.dirty_reingest_set.insert((cx, cz)) {
                self.dirty_reingest.push_back((cx, cz));
            }
        }
    }

    /// Logs once per world why direct pregeneration is waiting/unavailable.
    pub(super) fn note_pregen_unavailable(
        &mut self,
        dim_id: &str,
        has_integrated: bool,
        has_terrain: bool,
        noise_ground: Option<bool>,
    ) {
        if self.pregen_diag_logged {
            return;
        }
        self.pregen_diag_logged = true;
        log::info!(
            "voxel-lod: pregen unavailable yet (dim={dim_id} has_integrated={has_integrated} has_terrain={has_terrain} noise_ground={noise_ground:?})"
        );
    }

    /// Sets or clears the active single-player overworld generator for direct
    /// hierarchical `L4 -> L3 -> L2` surface pregeneration.
    pub(super) fn set_pregen_terrain(
        &mut self,
        terrain: Option<Arc<horizon_client::vanillagen::VanillaTerrain>>,
    ) {
        let epoch = self.generation.load(Ordering::Acquire);
        let next_key = terrain.as_ref().map(|t| (Arc::as_ptr(t) as usize, epoch));
        if next_key == self.last_pregen_terrain_key {
            return;
        }
        if terrain.is_some() {
            self.pregen_diag_logged = false;
        }
        if self.try_send_cmd(WorkerCmd::SetPregenTerrain(terrain)) {
            self.last_pregen_terrain_key = next_key;
        }
    }

    /// Requests the worker to open or switch its backing disk store at `<world_dir>/horizon_voxel_lod`.
    pub(super) fn ensure_store(&mut self, world_dir: &Path) {
        let dir = world_dir.join("horizon_voxel_lod");
        if self.store_dir.as_deref() == Some(dir.as_path()) {
            return;
        }
        let has_region = world_dir.join("region").is_dir()
            || world_dir
                .join("dimensions/minecraft/overworld/region")
                .is_dir();
        if self.try_send_cmd(WorkerCmd::OpenStore(world_dir.to_path_buf())) {
            log::info!(
                "voxel-lod: requesting store open path={} exists={} has_region={has_region}",
                world_dir.display(),
                world_dir.is_dir()
            );
            self.store_dir = Some(dir);
        }
    }

    /// Marks a chunk as eligible for re-ingestion if it is reloaded later.
    #[allow(dead_code)]
    pub(super) fn remove_chunk(&mut self, chunk_x: i32, chunk_z: i32) {
        self.ingested_chunks.remove(&(chunk_x, chunk_z));
        let _ = self.try_send_cmd(WorkerCmd::RemoveChunk { chunk_x, chunk_z });
    }

    /// Requests an asynchronous flush of dirty bricks to disk.
    #[allow(dead_code)]
    pub(super) fn flush(&mut self) {
        let _ = self.try_send_cmd(WorkerCmd::Flush);
    }

    /// Clears all worker state, ingested tracking, and GPU bricks asynchronously.
    pub(super) fn clear(&mut self, renderer: Option<&mut horizon_client::gfx::Renderer>) {
        // Bump generation and set atomic clear flag so clearing succeeds even when
        // the bounded command channel is temporarily full, and stale in-flight outputs
        // from the previous world/dimension are discarded immediately.
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.clear_pending.store(true, Ordering::Release);
        let _ = self.try_send_cmd(WorkerCmd::Clear);
        self.ingested_chunks.clear();
        self.dirty_reingest.clear();
        self.dirty_reingest_set.clear();
        self.pending_octree_requests.clear();
        self.biome_lut_uploaded = false;
        self.models_uploaded = false;
        self.model_bake_in_flight = false;
        self.model_reload_gen = self.model_reload_gen.wrapping_add(1);
        self.pending_model_table = None;
        self.pending_reemit = false;
        self.pending_resync = false;
        self.bake_rx = None;
        self.store_dir = None;
        self.last_center = None;
        self.last_render_distance = None;
        self.last_zoom = false;
        self.last_pregen_terrain_key = None;
        self.pregen_diag_logged = false;
        self.telemetry = WorkerTelemetry::default();
        self.last_stats = VoxelLodStats::default();
        self.rate_sample_at = Instant::now();
        self.rate_sample_tasks = 0;
        self.rate_sample_bricks = 0;
        self.pregen_tasks_per_sec = 0.0;
        self.pregen_bricks_per_sec = 0.0;
        while self.out_rx.try_recv().is_ok() {}
        if let Some(r) = renderer {
            r.clear_voxel_lod();
        }
    }

    /// Invalidates baked models and material LUTs on resource-pack reload
    /// **without** clearing voxel world storage or ingested chunk tracking.
    pub(super) fn invalidate_models(
        &mut self,
        renderer: Option<&mut horizon_client::gfx::Renderer>,
    ) {
        self.materials_uploaded = false;
        self.biome_lut_uploaded = false;
        self.models_uploaded = false;
        self.model_bake_in_flight = false;
        self.model_reload_gen = self.model_reload_gen.wrapping_add(1);
        self.bake_rx = None;
        if let Some(r) = renderer {
            r.invalidate_voxel_lod_models();
        }
        // Pack reload installs a fresh Renderer, so re-emit cached brick meshes
        // and send a full octree snapshot without touching disk storage.
        self.pending_reemit = !self.try_send_cmd(WorkerCmd::ReemitAll);
        self.pending_resync = !self.try_send_cmd(WorkerCmd::ResyncOctree);
    }

    /// Kicks off non-blocking background baking of 6-face model impostors from
    /// CPU-resident pack resources and uploads the result once ready.
    pub(super) fn ensure_models(
        &mut self,
        pack: &PackResources,
        biomes: &horizon_client::biome::Biomes,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        if self.models_uploaded {
            return;
        }
        if let Some(rx) = self.bake_rx.take() {
            match rx.try_recv() {
                Ok(msg) => {
                    self.model_bake_in_flight = false;
                    if msg.reload_gen == self.model_reload_gen {
                        renderer.upload_voxel_lod_models(&msg.catalog.bakery);
                        // Build mat_id -> model_id map so mesh_brick_with_models writes
                        // resolved ModelBakery IDs directly into PackedQuad.
                        let mut max_mat = 0usize;
                        for c in &self.classes {
                            max_mat = max_mat.max(c.mat_id as usize);
                        }
                        let mut mat_to_model = vec![horizon_voxel_lod::AIR_MODEL_ID; max_mat + 1];
                        let mut mat_proxy = vec![horizon_voxel_lod::ProxyParts::EMPTY; max_mat + 1];
                        for (state_idx, c) in self.classes.iter().enumerate() {
                            if c.mat_id == 0 {
                                continue;
                            }
                            if let Some(&model_id) = msg.catalog.state_to_model.get(state_idx)
                                && model_id != horizon_voxel_lod::AIR_MODEL_ID
                                && mat_to_model[c.mat_id as usize]
                                    == horizon_voxel_lod::AIR_MODEL_ID
                            {
                                mat_to_model[c.mat_id as usize] = model_id;
                                if let Some(&parts) = msg.catalog.state_proxy.get(state_idx) {
                                    mat_proxy[c.mat_id as usize] = parts;
                                }
                            }
                        }
                        let table = Arc::new(
                            ModelMetadataTable::from_bakery(&msg.catalog.bakery)
                                .with_block_map(mat_to_model)
                                .with_proxy_parts(mat_proxy),
                        );
                        if !self.try_send_cmd(WorkerCmd::SetModelTable(Arc::clone(&table))) {
                            self.pending_model_table = Some(table);
                        }
                        if !self.try_send_cmd(WorkerCmd::ReemitAll) {
                            self.pending_reemit = true;
                        }
                        self.models_uploaded = true;
                        log::info!(
                            "voxel-lod: uploaded {} deduplicated 6-face models (gen={}) biome_buf_len={}",
                            msg.catalog.bakery.model_count(),
                            renderer.voxel_lod_model_generation(),
                            msg.catalog.bakery.biome_color_buffer().len(),
                        );
                    }
                    return;
                }
                Err(TryRecvError::Empty) => {
                    self.bake_rx = Some(rx);
                    return;
                }
                Err(TryRecvError::Disconnected) => {
                    self.model_bake_in_flight = false;
                }
            }
        }
        if self.model_bake_in_flight {
            return;
        }
        let reload_gen = self.model_reload_gen;
        let assets = Arc::clone(&pack.assets);
        let render = Arc::clone(&pack.render);
        let tables = Arc::clone(&pack.context.tables);
        let biome_table =
            horizon_client::gfx::voxel_lod_models::biome_rgb_table_from_biomes(biomes);
        let (tx, rx) = mpsc::sync_channel(1);
        let spawned = thread::Builder::new()
            .name("voxel-lod-bake".into())
            .spawn(move || {
                let catalog = horizon_client::gfx::voxel_lod_models::bake_models_from_render_assets(
                    &assets.registry,
                    &render,
                    &tables,
                    &biome_table,
                );
                let _ = tx.send(BakedModelsMsg {
                    reload_gen,
                    catalog,
                });
            });
        if spawned.is_ok() {
            self.bake_rx = Some(rx);
            self.model_bake_in_flight = true;
        } else {
            log::warn!("voxel-lod: failed to spawn background model-bake thread");
        }
    }

    /// Lazily constructs and uploads the GPU material LUT from Horizon's sprite lookup,
    /// and forwards the block-name classification map to the background worker.
    pub(super) fn ensure_materials(
        &mut self,
        pack: &PackResources,
        biomes: &horizon_client::biome::Biomes,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        if self.materials_uploaded {
            return;
        }
        let registry = &pack.assets.registry;
        let lookup = horizon_client::block_sprites::Lookup::new(
            &pack.context,
            renderer.sprite_split(),
            &pack.layer_names,
        );
        let state_count = registry.len();
        let mut classes = vec![BlockLodClass::default(); state_count];
        let mut name_to_class: HashMap<String, BlockLodClass> = HashMap::new();
        let mut snowy_name_to_class: HashMap<String, BlockLodClass> = HashMap::new();
        let mut water_mat_ids: HashSet<u16> = HashSet::new();
        let mut lava_mat_ids: HashSet<u16> = HashSet::new();
        let mut vegetation_mat_ids: HashSet<u16> = HashSet::new();
        let mut grassy_surface_mat_ids: HashSet<u16> = HashSet::new();
        let mut mat_emission: HashMap<u16, u8> = HashMap::new();
        // Material index 0 is reserved for air/empty.
        let mut materials = vec![MaterialEntry::default()];
        let mut key_to_mat: HashMap<(String, [u32; 6], u32, [u32; 4], bool, u64), u16> =
            HashMap::new();
        // Geometry fingerprint of the models a state bakes to. The material key
        // below captures textures, flags and tint only, so states that share those
        // but select different geometry (`leaf_litter[segment_amount]`,
        // `pink_petals`/`wildflowers[flower_amount]`, rotated variants with
        // identical sprites) used to collapse into one `mat_id`, and
        // `mat_to_model` kept only the first state's baked model. Folding the
        // fingerprint into the key gives each distinct geometry its own material
        // id (bounded by the block-state count) so every state resolves to its
        // own model in the 3D voxel LOD mesh.
        let geometry_variant = |state_id: horizon_world::registry::BlockStateId| -> u64 {
            let models = pack
                .render
                .model_catalog
                .collect(state_id, horizon_core::position::BlockPos::new(0, 0, 0))
                .unwrap_or_default();
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut mix = |value: u64| {
                hash ^= value;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            };
            mix(models.len() as u64);
            for (_, model) in &models {
                mix(model.faces.len() as u64);
                for face in &model.faces {
                    mix(u64::from(face.layer));
                    mix(u64::from(face.quad.tint_index as u32));
                    for position in face.quad.positions {
                        for coordinate in position {
                            mix(u64::from(coordinate.to_bits()));
                        }
                    }
                }
            }
            hash
        };

        for raw_id in 0..state_count {
            let state_id = horizon_world::registry::BlockStateId(raw_id as u32);
            let Some(state) = registry.state(state_id) else {
                continue;
            };
            let name = state.name.as_str();
            if name == "minecraft:air"
                || name == "minecraft:cave_air"
                || name == "minecraft:void_air"
            {
                continue;
            }
            let sprites = lookup.state(state_id);
            let mut face_layers = [0u32; 6];
            let mut any_sprite = false;
            let mut any_cutout = false;
            for (i, side) in sprites.sides.iter().enumerate() {
                if let Some(first) = side.first() {
                    let global_layer =
                        first.sprite.array * renderer.sprite_split() + first.sprite.layer;
                    face_layers[i] = global_layer;
                    any_sprite = true;
                    any_cutout |= first.sprite.cutout;
                }
            }
            if !any_sprite {
                if let Some(particle) = sprites.particle {
                    // Diagonal/non-planar models (e.g. rotated crosses the name
                    // rules do not know) expose only their particle sprite. A
                    // cutout particle means the model is transparent, not an
                    // opaque full cube.
                    any_cutout |= particle.cutout;
                    let global_layer = particle.array * renderer.sprite_split() + particle.layer;
                    face_layers.fill(global_layer);
                } else {
                    continue;
                }
            }

            let is_water = (name.contains("water") && !name.contains("cauldron"))
                || name == "minecraft:bubble_column";
            let is_lava = name.contains("lava") && !name.contains("cauldron");
            let is_vegetation = name.ends_with("_log")
                || name.ends_with("_wood")
                || name.ends_with("_stem")
                || name.ends_with("_hyphae")
                || name == "minecraft:cactus"
                || name == "minecraft:bamboo"
                || name == "minecraft:bamboo_block"
                || name == "minecraft:stripped_bamboo_block"
                || name == "minecraft:chorus_plant"
                || name == "minecraft:chorus_flower"
                || name == "minecraft:brown_mushroom_block"
                || name == "minecraft:red_mushroom_block"
                || name == "minecraft:mushroom_stem"
                || name == "minecraft:mangrove_roots"
                || name == "minecraft:muddy_mangrove_roots";
            let is_glass = is_glass_lod_block(name);
            let is_leaves = name.contains("leaves");
            let is_snow_layer = name == "minecraft:snow"
                && state
                    .properties
                    .get("layers")
                    .is_none_or(|layers| layers != "8");
            let is_waterlogged = state
                .properties
                .get("waterlogged")
                .is_some_and(|v| v == "true");
            // Single source of truth shared with the model bakery: the voxel's
            // opacity/shape class and `MODEL_FLAG_DOUBLE_SIDED` must agree, or a
            // cross model gets baked as cardinal walls instead of an X.
            let is_cross = horizon_client::gfx::voxel_lod_models::is_cross_vegetation_block(name);
            let is_emissive = name.contains("glowstone")
                || is_lava
                || name.contains("sea_lantern")
                || name.contains("shroomlight")
                || name.contains("torch")
                || name.contains("lantern")
                || name.contains("magma");

            let (opacity, shape) = lod_opacity_shape(
                is_cross,
                is_leaves,
                is_snow_layer,
                any_cutout,
                is_water,
                is_glass,
            );

            let mut flags = 0u32;
            if is_cross || is_leaves || (any_cutout && !is_water && !is_glass) {
                flags |= MAT_FLAG_CUTOUT;
            }
            if is_water || is_glass {
                flags |= MAT_FLAG_TRANSLUCENT;
            }
            if is_emissive {
                flags |= MAT_FLAG_EMISSIVE;
            }

            let is_untinted_leaves =
                name.contains("cherry_leaves") || name.contains("azalea_leaves");
            let tint = if name == "minecraft:grass_block"
                || name.contains("tall_grass")
                || name.contains("short_grass")
                || name.contains("fern")
            {
                flags |= MAT_FLAG_TINT_GRASS;
                [1.0, 1.0, 1.0, 1.0]
            } else if is_leaves && !is_untinted_leaves {
                flags |= MAT_FLAG_TINT_FOLIAGE;
                [1.0, 1.0, 1.0, 1.0]
            } else if is_water {
                flags |= MAT_FLAG_TINT_WATER;
                [1.0, 1.0, 1.0, 0.72]
            } else if is_glass {
                [1.0, 1.0, 1.0, 0.55]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };

            let tint_bits = tint.map(f32::to_bits);
            // Keep waterlogged and dry states distinct so blocks like *_leaves, slabs,
            // and stairs never inherit `fluid_model_id = water` from a waterlogged sibling.
            let mat_key = (
                name.to_owned(),
                face_layers,
                flags,
                tint_bits,
                is_waterlogged,
                geometry_variant(state_id),
            );
            let mut mat_overflow = false;
            let mat_id = if let Some(&existing) = key_to_mat.get(&mat_key) {
                existing
            } else if materials.len() < u16::MAX as usize {
                let id = materials.len() as u16;
                materials.push(MaterialEntry::per_face(
                    face_layers[5], // +X (East)
                    face_layers[4], // -X (West)
                    face_layers[1], // +Y (Up)
                    face_layers[0], // -Y (Down)
                    face_layers[3], // +Z (South)
                    face_layers[2], // -Z (North)
                    flags,
                    tint,
                ));
                key_to_mat.insert(mat_key, id);
                id
            } else {
                mat_overflow = true;
                (materials.len() - 1) as u16
            };

            if !mat_overflow {
                if is_water {
                    water_mat_ids.insert(mat_id);
                }
                if is_lava {
                    lava_mat_ids.insert(mat_id);
                }
                if is_vegetation {
                    vegetation_mat_ids.insert(mat_id);
                }
                if name == "minecraft:grass_block"
                    || name == "minecraft:podzol"
                    || name == "minecraft:mycelium"
                {
                    grassy_surface_mat_ids.insert(mat_id);
                }
            }

            let class = BlockLodClass {
                mat_id,
                opacity,
                shape,
                is_lava,
            };
            let emission: u8 = if is_lava
                || matches!(
                    name,
                    "minecraft:glowstone"
                        | "minecraft:sea_lantern"
                        | "minecraft:shroomlight"
                        | "minecraft:jack_o_lantern"
                        | "minecraft:lantern"
                        | "minecraft:campfire"
                        | "minecraft:ochre_froglight"
                        | "minecraft:pearlescent_froglight"
                        | "minecraft:verdant_froglight"
                        | "minecraft:beacon"
                        | "minecraft:conduit"
                        | "minecraft:end_gateway"
                        | "minecraft:fire"
                ) {
                15
            } else if matches!(
                name,
                "minecraft:torch" | "minecraft:wall_torch" | "minecraft:end_rod"
            ) || (matches!(name, "minecraft:cave_vines" | "minecraft:cave_vines_plant")
                && state
                    .properties
                    .get("berries")
                    .is_some_and(|v| v == "true"))
            {
                14
            } else if matches!(
                name,
                "minecraft:soul_torch"
                    | "minecraft:soul_wall_torch"
                    | "minecraft:soul_lantern"
                    | "minecraft:soul_campfire"
                    | "minecraft:soul_fire"
                    | "minecraft:crying_obsidian"
            ) {
                10
            } else if name == "minecraft:glow_lichen" {
                7
            } else if name == "minecraft:sculk_catalyst" {
                6
            } else if name == "minecraft:amethyst_cluster" {
                5
            } else if name == "minecraft:large_amethyst_bud" {
                4
            } else if name == "minecraft:magma_block" {
                3
            } else {
                0
            };
            if emission > 0 {
                mat_emission
                    .entry(mat_id)
                    .and_modify(|e| *e = (*e).max(emission))
                    .or_insert(emission);
            }
            classes[raw_id] = class;
            if state.properties.get("snowy").is_some_and(|v| v == "true") {
                snowy_name_to_class.entry(name.to_owned()).or_insert(class);
            } else if registry
                .default_state(name)
                .is_some_and(|def| def == state_id)
            {
                // Prefer the registry's default block state (e.g. grass_block[snowy=false])
                // instead of the first enumerated state in registry order.
                name_to_class.insert(name.to_owned(), class);
            } else if !is_waterlogged {
                name_to_class.entry(name.to_owned()).or_insert(class);
            }
        }

        renderer.set_voxel_lod_materials(&materials);
        let mut biome_name_to_id = HashMap::new();
        let mut biome_id_to_name = vec![String::new(); 512];
        for id in 0..512u16 {
            let info = biomes.get(id);
            biome_name_to_id.entry(info.name.clone()).or_insert(id);
            biome_id_to_name[id as usize] = info.name.clone();
        }
        let default_biome_id = biomes.id("minecraft:plains").min(511);
        let lookup_leaf = |key: &str, fallback: BlockLodClass| {
            name_to_class.get(key).copied().unwrap_or(fallback)
        };
        let oak_leaf = lookup_leaf("minecraft:oak_leaves", BlockLodClass::default());
        let dark_oak_leaf = lookup_leaf("minecraft:dark_oak_leaves", oak_leaf);
        let canopy = super::voxel_lod_pregen::CanopyPalette {
            oak: oak_leaf,
            dark_oak: dark_oak_leaf,
            birch: lookup_leaf("minecraft:birch_leaves", oak_leaf),
            spruce: lookup_leaf("minecraft:spruce_leaves", oak_leaf),
            jungle: lookup_leaf("minecraft:jungle_leaves", oak_leaf),
            cherry: lookup_leaf("minecraft:cherry_leaves", oak_leaf),
            acacia: lookup_leaf("minecraft:acacia_leaves", oak_leaf),
            mangrove: lookup_leaf("minecraft:mangrove_leaves", oak_leaf),
            azalea: lookup_leaf("minecraft:azalea_leaves", oak_leaf),
            pale_oak: lookup_leaf("minecraft:pale_oak_leaves", dark_oak_leaf),
        };
        let oak_log = lookup_leaf("minecraft:oak_log", BlockLodClass::default());
        let dark_oak_log = lookup_leaf("minecraft:dark_oak_log", oak_log);
        let trunks = super::voxel_lod_pregen::TrunkPalette {
            oak: oak_log,
            dark_oak: dark_oak_log,
            birch: lookup_leaf("minecraft:birch_log", oak_log),
            spruce: lookup_leaf("minecraft:spruce_log", oak_log),
            jungle: lookup_leaf("minecraft:jungle_log", oak_log),
            cherry: lookup_leaf("minecraft:cherry_log", oak_log),
            acacia: lookup_leaf("minecraft:acacia_log", oak_log),
            mangrove: lookup_leaf("minecraft:mangrove_log", oak_log),
            pale_oak: lookup_leaf("minecraft:pale_oak_log", dark_oak_log),
        };
        let snow_block = lookup_leaf("minecraft:snow_block", BlockLodClass::default());
        let ice = lookup_leaf("minecraft:ice", BlockLodClass::default());
        let packed_ice = lookup_leaf("minecraft:packed_ice", ice);
        let winter = super::voxel_lod_pregen::WinterPalette {
            snow_layer: lookup_leaf("minecraft:snow", snow_block),
            snow_block,
            ice,
            packed_ice,
            blue_ice: lookup_leaf("minecraft:blue_ice", packed_ice),
        };
        let stone_class = name_to_class
            .get("minecraft:stone")
            .copied()
            .or_else(|| {
                classes
                    .iter()
                    .copied()
                    .find(|c| c.mat_id != 0 && c.opacity == OpacityClass::Opaque)
            })
            .unwrap_or_default();
        let default_water_class = name_to_class
            .get("minecraft:water")
            .copied()
            .or_else(|| {
                water_mat_ids.iter().next().map(|&mat_id| BlockLodClass {
                    mat_id,
                    opacity: OpacityClass::Translucent,
                    shape: ShapeHint::FullCube,
                    is_lava: false,
                })
            })
            .unwrap_or_default();
        // Always-submerged plants (seagrass/kelp) keep their real Transparent/Cross
        // class: classifying them as water erased them from every LOD brick. Their
        // baked models link to the water fluid model (is_always_submerged_aquatic_plant
        // in voxel_lod_models), so the mesher still fills water through the plant
        // cell and culls surrounding water faces instead of emitting cyan walls.
        let dirt_mat_id = name_to_class.get("minecraft:dirt").map(|c| c.mat_id);
        let lut = Arc::new(MaterialLut {
            name_to_class,
            snowy_name_to_class,
            state_to_class: Arc::new(classes.clone()),
            stone_class,
            default_water_class,
            biome_name_to_id,
            biome_id_to_name: Arc::new(biome_id_to_name),
            canopy,
            trunks,
            winter,
            default_biome_id,
            water_mat_ids: Arc::new(water_mat_ids),
            lava_mat_ids,
            vegetation_mat_ids,
            grassy_surface_mat_ids,
            dirt_mat_id,
            mat_emission,
        });
        if !self.try_send_cmd(WorkerCmd::SetMaterialLut(Arc::clone(&lut))) {
            self.pending_lut = Some(lut);
        }
        self.classes = classes;
        self.materials_uploaded = true;
        log::info!(
            "voxel-lod: built material LUT with {} unique entries across {} block states",
            materials.len(),
            state_count
        );
    }

    /// Lazily populates and uploads the 256-entry per-`biome_id` GPU tint LUT
    /// from Horizon's actual biome colormap table, falling back to plains for unknown IDs.
    pub(super) fn ensure_biome_lut(
        &mut self,
        biomes: &horizon_client::biome::Biomes,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        if self.biome_lut_uploaded {
            return;
        }
        let plains = biomes.get(biomes.id("minecraft:plains"));
        let fallback = BiomeTintEntry {
            grass: plains.grass & 0x00FF_FFFF,
            foliage: plains.foliage & 0x00FF_FFFF,
            water: plains.water & 0x00FF_FFFF,
            _pad: 0,
        };
        let mut table = [fallback; BIOME_LUT_LEN];
        for (id, slot) in table.iter_mut().enumerate() {
            let info = biomes.get(id as u16);
            *slot = BiomeTintEntry {
                grass: biomes.grass(id as u16, 0.0, 0.0) & 0x00FF_FFFF,
                foliage: info.foliage & 0x00FF_FFFF,
                water: info.water & 0x00FF_FFFF,
                _pad: 0,
            };
        }
        renderer.set_voxel_lod_biome_lut(&table);
        self.biome_lut_uploaded = true;
    }

    /// Enqueues at most 2 newly loaded chunks via non-blocking `try_send` and
    /// drains ready worker outputs within a strict `500 Вµs` (`0.5 ms`) frame budget.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        world: &World,
        center: (i32, i32),
        center_ready: bool,
        zoom_active: bool,
        radius: i32,
        pack: &PackResources,
        biomes: &horizon_client::biome::Biomes,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        self.ensure_materials(pack, biomes, renderer);
        self.ensure_biome_lut(biomes, renderer);
        self.ensure_models(pack, biomes, renderer);

        // Retry any essential one-shot worker commands dropped during channel pressure.
        if let Some(lut) = self.pending_lut.take()
            && !self.try_send_cmd(WorkerCmd::SetMaterialLut(Arc::clone(&lut)))
        {
            self.pending_lut = Some(lut);
        }
        if let Some(table) = self.pending_model_table.take()
            && !self.try_send_cmd(WorkerCmd::SetModelTable(Arc::clone(&table)))
        {
            self.pending_model_table = Some(table);
        }
        if self.pending_reemit && self.try_send_cmd(WorkerCmd::ReemitAll) {
            self.pending_reemit = false;
        }
        if self.pending_resync && self.try_send_cmd(WorkerCmd::ResyncOctree) {
            self.pending_resync = false;
        }

        let frame_start = Instant::now();

        // Update live-chunk cutout box so L0 voxel bricks don't z-fight with live chunks.
        let r_blocks = (radius.max(1) * SECTION_SIZE as i32) as f32;
        let cx = (center.0 * SECTION_SIZE as i32) as f32;
        let cz = (center.1 * SECTION_SIZE as i32) as f32;
        renderer.set_voxel_lod_live_bounds(Some([
            cx - r_blocks,
            cz - r_blocks,
            cx + r_blocks + SECTION_SIZE as f32,
            cz + r_blocks + SECTION_SIZE as f32,
        ]));

        if center_ready
            && self.last_center != Some(center)
            && self.try_send_cmd(WorkerCmd::SetCenter {
                chunk_x: center.0,
                chunk_z: center.1,
            })
        {
            self.last_center = Some(center);
        }
        if self.last_render_distance != Some(radius)
            && self.try_send_cmd(WorkerCmd::SetRenderDistance(radius))
        {
            self.last_render_distance = Some(radius);
        }
        if self.last_zoom != zoom_active && self.try_send_cmd(WorkerCmd::SetZoom(zoom_active)) {
            self.last_zoom = zoom_active;
        }

        // Enqueue player-edited chunks first so block edits immediately resync L0..L4.
        let bottom_section_y = world.bottom_y().div_euclid(SECTION_SIZE as i32);
        let mut enqueued = 0usize;
        if self.queue_len.load(Ordering::Relaxed) < CMD_CHANNEL_CAP {
            while let Some((chunk_x, chunk_z)) = self.dirty_reingest.pop_front() {
                self.dirty_reingest_set.remove(&(chunk_x, chunk_z));
                if let Some(chunk) = world.chunks.get(&(chunk_x, chunk_z)) {
                    let sections = extract_chunk_sections(chunk, bottom_section_y, &self.classes);
                    if self.try_send_cmd(WorkerCmd::IngestChunk {
                        chunk_x,
                        chunk_z,
                        sections,
                    }) {
                        self.ingested_chunks.insert((chunk_x, chunk_z));
                        enqueued += 1;
                    } else {
                        self.dirty_reingest_set.insert((chunk_x, chunk_z));
                        self.dirty_reingest.push_front((chunk_x, chunk_z));
                        break;
                    }
                }
                if enqueued >= MAX_CHUNKS_ENQUEUED_PER_FRAME
                    || frame_start.elapsed() >= FRAME_BUDGET
                    || self.queue_len.load(Ordering::Relaxed) >= CMD_CHANNEL_CAP
                {
                    break;
                }
            }
        }
        // Enqueue up to MAX_CHUNKS_ENQUEUED_PER_FRAME newly loaded chunks via try_send,
        // grouped by nearest 2x2 L0 brick so all 4 horizontal quadrants of a brick fill
        // together without checkerboard holes.
        if self.queue_len.load(Ordering::Relaxed) < CMD_CHANNEL_CAP {
            let center_bx = center.0.div_euclid(2);
            let center_bz = center.1.div_euclid(2);
            let mut candidates: Vec<(i64, i32, i32, i32, i32)> = world
                .chunks
                .keys()
                .filter(|pos| !self.ingested_chunks.contains(*pos))
                .map(|&(cx, cz)| {
                    let bx = cx.div_euclid(2);
                    let bz = cz.div_euclid(2);
                    let dx = (bx - center_bx) as i64;
                    let dz = (bz - center_bz) as i64;
                    (dx * dx + dz * dz, bx, bz, cx, cz)
                })
                .collect();
            candidates.sort_unstable();

            for (_, _, _, chunk_x, chunk_z) in candidates {
                if enqueued >= MAX_CHUNKS_ENQUEUED_PER_FRAME
                    || frame_start.elapsed() >= FRAME_BUDGET
                    || self.queue_len.load(Ordering::Relaxed) >= CMD_CHANNEL_CAP
                {
                    break;
                }
                let Some(chunk) = world.chunks.get(&(chunk_x, chunk_z)) else {
                    continue;
                };
                let sections = extract_chunk_sections(chunk, bottom_section_y, &self.classes);
                if self.try_send_cmd(WorkerCmd::IngestChunk {
                    chunk_x,
                    chunk_z,
                    sections,
                }) {
                    self.ingested_chunks.insert((chunk_x, chunk_z));
                    enqueued += 1;
                } else {
                    // Bounded command channel full: skip immediately, never block render thread.
                    break;
                }
            }
        }

        // Poll non-blocking GPU octree readback ring and forward to the worker thread.
        let (used_bytes, capacity_bytes) = renderer.voxel_lod_geometry_arena_usage_bytes();
        for rb in renderer.poll_voxel_lod_octree_readback() {
            if !rb.requests.is_empty() {
                self.pending_octree_requests.extend(rb.requests);
            }
            if rb.cleaner_ran {
                let _ = self.try_send_cmd(WorkerCmd::CleanerCandidates {
                    candidates: rb.cleaner_candidates,
                    frame_id: rb.frame_id,
                    used_bytes,
                    capacity_bytes,
                });
            }
        }
        if !self.pending_octree_requests.is_empty() {
            let batch = std::mem::take(&mut self.pending_octree_requests);
            if !self.try_send_cmd(WorkerCmd::OctreeRequests(batch.clone())) {
                self.pending_octree_requests = batch;
            }
        }

        // Drain ready GPU uploads within the strict 500 Вµs frame budget.
        let active_epoch = self.generation.load(Ordering::Acquire);
        let upload_start = Instant::now();
        while upload_start.elapsed() < FRAME_BUDGET && frame_start.elapsed() < FRAME_BUDGET {
            match self.out_rx.try_recv() {
                Ok(WorkerOut::Upsert {
                    epoch,
                    key,
                    mesh_id,
                    mesh,
                    child_mask,
                }) => {
                    if epoch == active_epoch {
                        renderer.upsert_voxel_lod_brick_at(key, mesh_id, &mesh, child_mask);
                    }
                }
                Ok(WorkerOut::ChildMask { epoch, key, mask }) => {
                    if epoch == active_epoch {
                        renderer.set_voxel_lod_children_mask(key, mask);
                    }
                }
                Ok(WorkerOut::Remove {
                    epoch,
                    key,
                    mesh_id,
                }) => {
                    if epoch == active_epoch {
                        renderer.remove_voxel_lod_brick_at(key, mesh_id);
                    }
                }
                Ok(WorkerOut::OctreeBatch { epoch, batch }) => {
                    if epoch == active_epoch {
                        renderer.apply_voxel_lod_octree_updates(&batch);
                    }
                }
                Ok(WorkerOut::Stats(t)) => {
                    let now = Instant::now();
                    let dt = now.duration_since(self.rate_sample_at).as_secs_f32();
                    let cur_bricks = t.pregen.l4_bricks
                        + t.pregen.l3_bricks
                        + t.pregen.l2_bricks
                        + t.pregen.l1_bricks
                        + t.pregen.l0_bricks;
                    if t.pregen.tasks_pending == 0 && t.pregen.active_workers == 0 {
                        self.pregen_tasks_per_sec = 0.0;
                        self.pregen_bricks_per_sec = 0.0;
                        self.rate_sample_at = now;
                        self.rate_sample_tasks = t.pregen.tasks_done;
                        self.rate_sample_bricks = cur_bricks;
                    } else if dt >= 0.45 {
                        if t.pregen.tasks_done < self.rate_sample_tasks
                            || cur_bricks < self.rate_sample_bricks
                        {
                            self.rate_sample_tasks = t.pregen.tasks_done;
                            self.rate_sample_bricks = cur_bricks;
                            self.rate_sample_at = now;
                        } else {
                            let inst_tasks =
                                (t.pregen.tasks_done - self.rate_sample_tasks) as f32 / dt;
                            let inst_bricks =
                                (cur_bricks - self.rate_sample_bricks) as f32 / dt;
                            self.pregen_tasks_per_sec = if self.pregen_tasks_per_sec <= 0.01 {
                                inst_tasks
                            } else {
                                self.pregen_tasks_per_sec * 0.4 + inst_tasks * 0.6
                            };
                            self.pregen_bricks_per_sec = if self.pregen_bricks_per_sec <= 0.01 {
                                inst_bricks
                            } else {
                                self.pregen_bricks_per_sec * 0.4 + inst_bricks * 0.6
                            };
                            self.rate_sample_at = now;
                            self.rate_sample_tasks = t.pregen.tasks_done;
                            self.rate_sample_bricks = cur_bricks;
                        }
                    }
                    self.telemetry = t;
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }

        let failed_upserts = renderer.take_voxel_lod_failed_upserts();
        if !failed_upserts.is_empty() {
            let _ = self.try_send_cmd(WorkerCmd::UploadFailed(failed_upserts));
        }

        let live_chunks_pending = world
            .chunks
            .keys()
            .filter(|pos| !self.ingested_chunks.contains(*pos))
            .count();

        let upload_us_last = upload_start.elapsed().as_micros() as u64;
        self.last_stats = VoxelLodStats {
            bricks_gpu: renderer.voxel_lod_brick_count(),
            gpu_by_level: self.telemetry.gpu_by_level,
            cached_bricks: self.telemetry.cached_bricks,
            max_cached_bricks: self.telemetry.max_cached_bricks,
            quads_gpu: renderer.voxel_lod_quad_count(),
            ingested_chunks: self.telemetry.ingested_chunks,
            surface_kept_pct: self.telemetry.surface_kept_pct,
            cave_openings_inpainted: self.telemetry.cave_openings_inpainted,
            upload_us_last,
            worker_queue_len: self.queue_len.load(Ordering::Relaxed),
            live_chunks_pending,
            dirty_mesh_len: self.telemetry.dirty_mesh_len,
            dirty_pyramid_len: self.telemetry.dirty_pyramid_len,
            pending_gpu_uploads: self.telemetry.pending_gpu_uploads,
            anvil_regions_done: self.telemetry.anvil_regions_done,
            anvil_regions_total: self.telemetry.anvil_regions_total,
            anvil_active: self.telemetry.anvil_active,
            pregen_tasks_per_sec: self.pregen_tasks_per_sec,
            pregen_bricks_per_sec: self.pregen_bricks_per_sec,
            pregen_inserted: self.telemetry.pregen_inserted,
            pregen_duplicates: self.telemetry.pregen_duplicates,
            hydrated_bricks: self.telemetry.hydrated_bricks,
            req_accepted: self.telemetry.req_accepted,
            req_pushed: self.telemetry.req_pushed,
            req_hydrated: self.telemetry.req_hydrated,
            req_already_complete: self.telemetry.req_already_complete,
            req_pending: self.telemetry.req_pending,
            req_deferred: self.telemetry.req_deferred,
            req_backoff: self.telemetry.req_backoff,
            req_in_flight: self.telemetry.req_in_flight,
            pregen: self.telemetry.pregen,
        };

        if self.last_stats_log.elapsed() >= STATS_LOG_INTERVAL
            && (self.last_stats.bricks_gpu > 0
                || self.last_stats.ingested_chunks > 0
                || self.last_stats.worker_queue_len > 0
                || self.last_stats.pregen.equiv_chunks > 0)
        {
            self.last_stats_log = Instant::now();
            let p = self.last_stats.pregen;
            let g = self.last_stats.gpu_by_level;
            log::info!(
                "voxel-lod: bricks_gpu={} (L4:{} L3:{} L2:{} L1:{} L0:{}) cached={}/{} quads_gpu={} ingested_chunks={} surface_kept_pct={:.1}% cave_inpainted={} upload_us_last={} worker_queue_len={} anvil={}/{} pregen_attempts=(L4:{} L3:{} L2:{} L1:{} L0:{}) pregen_new={} hydrated={} pregen_dup={} req_acc={} req_pushed={} req_hyd={} req_done={} req_pend={} req_def={} req_bo={} req_inflight={} tasks={}/{} rate_bps={:.1} radius_ch={}",
                self.last_stats.bricks_gpu,
                g[4],
                g[3],
                g[2],
                g[1],
                g[0],
                self.last_stats.cached_bricks,
                self.last_stats.max_cached_bricks,
                self.last_stats.quads_gpu,
                self.last_stats.ingested_chunks,
                self.last_stats.surface_kept_pct,
                self.last_stats.cave_openings_inpainted,
                self.last_stats.upload_us_last,
                self.last_stats.worker_queue_len,
                self.telemetry.anvil_regions_done,
                self.telemetry.anvil_regions_total,
                p.l4_bricks,
                p.l3_bricks,
                p.l2_bricks,
                p.l1_bricks,
                p.l0_bricks,
                self.last_stats.pregen_inserted,
                self.last_stats.hydrated_bricks,
                self.last_stats.pregen_duplicates,
                self.last_stats.req_accepted,
                self.last_stats.req_pushed,
                self.last_stats.req_hydrated,
                self.last_stats.req_already_complete,
                self.last_stats.req_pending,
                self.last_stats.req_deferred,
                self.last_stats.req_backoff,
                self.last_stats.req_in_flight,
                p.tasks_done,
                p.tasks_total,
                self.last_stats.pregen_bricks_per_sec,
                p.radius_chunks,
            );
        }
    }
}

/// Copies non-empty sections of a live chunk into owned `DenseSection` buffers
/// for handoff to the background worker.
///
/// Propagates sky light top-down so sections above the highest stored sky-light
/// layer (or sections with uninitialized `0` sky light) receive open-sky light
/// (`15`) instead of producing pitch-black brick faces.
fn extract_chunk_sections(
    chunk: &horizon_client::chunk::Chunk,
    bottom_section_y: i32,
    classes: &[BlockLodClass],
) -> Vec<(i32, DenseSection)> {
    let mut above_sky = [15u8; SECTION_SIZE * SECTION_SIZE];
    let mut section_has_sky = vec![false; chunk.sections.len()];
    for (sy_idx, section) in chunk.sections.iter().enumerate() {
        let mut any_sky = false;
        for idx in 0..(SECTION_SIZE * SECTION_SIZE * SECTION_SIZE) {
            if (section.light.get(idx) >> 4) != 0 {
                any_sky = true;
                break;
            }
        }
        section_has_sky[sy_idx] = any_sky;
    }

    let top_sky = section_has_sky.iter().rposition(|&has| has);
    let mut out = Vec::with_capacity(chunk.sections.len());

    for (sy_idx, section) in chunk.sections.iter().enumerate().rev() {
        let use_section_sky = section_has_sky[sy_idx] && top_sky.is_some_and(|top| sy_idx <= top);
        let mut dense = DenseSection::empty();
        let mut any_non_air = false;
        let mut next_above = [15u8; SECTION_SIZE * SECTION_SIZE];

        for ly in (0..SECTION_SIZE).rev() {
            for lz in 0..SECTION_SIZE {
                for lx in 0..SECTION_SIZE {
                    let col = (lz << 4) | lx;
                    let idx = (ly << 8) | col;
                    let state = section.blocks.get(idx) as usize;
                    let class = classes.get(state).copied().unwrap_or_default();
                    let raw_light = section.light.get(idx);
                    let block_light = raw_light & 0x0F;
                    let sky_light = if use_section_sky {
                        raw_light >> 4
                    } else {
                        above_sky[col]
                    };
                    if ly == 0 {
                        next_above[col] = sky_light;
                    }
                    if class.mat_id == 0 || class.opacity == OpacityClass::Air {
                        if sky_light != 0 || block_light != 0 {
                            dense.set(
                                lx,
                                ly,
                                lz,
                                PackedVoxel::air_with_light(sky_light, block_light),
                            );
                        }
                        continue;
                    }
                    any_non_air = true;
                    // Opaque blocks in Minecraft store 0 light (light lives in adjacent air).
                    // Propagate the brightest adjacent air/column skylight into non-air voxels
                    // so cliffs, trunks, red mushrooms, mountains, and seabed stay properly lit
                    // after surface-shell stripping removes side/interior air voxels.
                    let (mut eff_sky, mut eff_blk) = (sky_light, block_light);
                    if eff_sky == 0 || eff_blk == 0 {
                        let mut nbr_sky = 0u8;
                        let mut nbr_blk = 0u8;
                        if lx > 0 {
                            let l = section.light.get(idx - 1);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if lx + 1 < SECTION_SIZE {
                            let l = section.light.get(idx + 1);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if lz > 0 {
                            let l = section.light.get(idx - SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if lz + 1 < SECTION_SIZE {
                            let l = section.light.get(idx + SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if ly > 0 {
                            let l = section.light.get(idx - SECTION_SIZE * SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if ly + 1 < SECTION_SIZE {
                            let l = section.light.get(idx + SECTION_SIZE * SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        } else {
                            // Top row of section (`ly == 15`) directly touches `ly == 0`
                            // of the section above, whose skylight is `above_sky[col]`.
                            nbr_sky = nbr_sky.max(above_sky[col]);
                        }
                        if eff_sky == 0 {
                            eff_sky = if use_section_sky {
                                nbr_sky
                            } else {
                                nbr_sky.max(above_sky[col])
                            };
                        }
                        if eff_blk == 0 {
                            eff_blk = nbr_blk;
                        }
                    }
                    let biome = section.biome_at_block(idx).min(511) as u16;
                    dense.set(
                        lx,
                        ly,
                        lz,
                        PackedVoxel::new(
                            u32::from(class.mat_id),
                            biome,
                            eff_sky,
                            eff_blk,
                            class.opacity,
                            class.shape,
                        ),
                    );
                }
            }
        }
        above_sky = next_above;
        if any_non_air {
            out.push((bottom_section_y + sy_idx as i32, dense));
        }
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalidate_models_preserves_world_and_bumps_reload_gen() {
        let mut bridge = VoxelLodBridge::new();
        bridge.ingested_chunks.insert((3, -5));
        bridge.store_dir = Some(PathBuf::from("saves/test/horizon_voxel_lod"));
        bridge.materials_uploaded = true;
        bridge.biome_lut_uploaded = true;
        bridge.models_uploaded = true;
        bridge.model_bake_in_flight = true;
        let gen_before = bridge.model_reload_gen;
        let world_gen_before = bridge.generation.load(Ordering::Acquire);

        bridge.invalidate_models(None);

        assert!(!bridge.materials_uploaded);
        assert!(!bridge.biome_lut_uploaded);
        assert!(!bridge.models_uploaded);
        assert!(!bridge.model_bake_in_flight);
        assert_eq!(bridge.model_reload_gen, gen_before + 1);
        // World epoch and chunk/store tracking must stay untouched.
        assert_eq!(bridge.generation.load(Ordering::Acquire), world_gen_before);
        assert!(bridge.ingested_chunks.contains(&(3, -5)));
        assert_eq!(
            bridge.store_dir.as_deref(),
            Some(Path::new("saves/test/horizon_voxel_lod"))
        );
    }

    #[test]
    fn dynamic_brick_budget_scales_and_clamps() {
        let low_dist = compute_dynamic_brick_budget(64, Some(12_288));
        let default_dist = compute_dynamic_brick_budget(1024, Some(12_288));
        let mid_dist = compute_dynamic_brick_budget(2048, Some(12_288));
        let high_dist = compute_dynamic_brick_budget(4096, Some(12_288));
        assert!(low_dist >= MIN_DYNAMIC_BRICKS);
        assert!(default_dist > low_dist);
        assert!(mid_dist > default_dist);
        assert_eq!(high_dist, MAX_DYNAMIC_BRICKS);

        // Low-VRAM GPUs cap cleanly below MAX_DYNAMIC_BRICKS while staying >= MIN_DYNAMIC_BRICKS.
        let low_vram = compute_dynamic_brick_budget(4096, Some(2_048));
        assert!(low_vram >= MIN_DYNAMIC_BRICKS);
        assert!(low_vram < MAX_DYNAMIC_BRICKS);
    }

    #[test]
    fn worker_defers_preload_until_real_center_arrives_and_hydrates_persisted_children() {
        let dir = std::env::temp_dir().join(format!(
            "hvxl-bridge-hydrate-e2e-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp world dir");

        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let full_brick = horizon_voxel_lod::Brick32::uniform(stone);
        let l2_parent = BrickKey::new(2, 9, 0, 12);
        let l1_children = [
            BrickKey::new(1, 18, 1, 24),
            BrickKey::new(1, 19, 1, 24),
            BrickKey::new(1, 18, 1, 25),
            BrickKey::new(1, 19, 1, 25),
        ];
        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            store.put_brick(l2_parent, &full_brick).unwrap();
            for &ck in &l1_children {
                store.put_brick(ck, &full_brick).unwrap();
            }
            store.flush().expect("flush");
        }

        let mut state = WorkerState::new();
        // Opening store before real center is known must NOT preload around (0, 0).
        handle_cmd(&mut state, WorkerCmd::OpenStore(dir.clone()), 1);
        assert_eq!(state.world.cached_brick_count(), 0);
        assert_eq!(state.preloaded_center, None);

        // Sending real player center triggers preload around (72, 101).
        handle_cmd(
            &mut state,
            WorkerCmd::SetCenter {
                chunk_x: 72,
                chunk_z: 101,
            },
            1,
        );
        assert_eq!(state.preloaded_center, Some((72, 101)));
        assert_eq!(state.world.cached_brick_count(), 5);
        assert_eq!(state.hydrated_bricks, 5);

        // Simulate a tight-budget eviction case: only L2 parent is meshed/registered on GPU,
        // while all 4 L1 children exist only on disk (absent from RAM and mesh_ids).
        let mut evicted_state = WorkerState::new();
        handle_cmd(&mut evicted_state, WorkerCmd::OpenStore(dir.clone()), 1);
        evicted_state.center = (72, 101);
        evicted_state.center_known = true;
        evicted_state.preloaded_center = Some((72, 101));
        assert_eq!(
            evicted_state.world.hydrate_brick_from_store(l2_parent),
            StoreHydrateResult::Hydrated
        );
        evicted_state.world.mark_mesh_dirty(l2_parent);
        assert!(evicted_state.step_work(1));
        assert!(evicted_state.mesh_ids.contains_key(&l2_parent));
        assert_eq!(evicted_state.gpu_by_level[2], 1);
        assert_eq!(evicted_state.gpu_by_level[1], 0);
        assert!(!evicted_state.node_manager.is_children_complete(l2_parent));

        // GPU requests refinement of L2 parent: all 4 L1 children must hydrate from store,
        // NOT be prematurely fulfilled while unmeshed, and repeated frames must NOT spin req_acc.
        evicted_state.handle_octree_requests(&[l2_parent], 1);
        assert_eq!(evicted_state.req_accepted, 1);
        assert_eq!(evicted_state.req_hydrated, 4);
        assert_eq!(evicted_state.req_pushed, 0);
        assert!(!evicted_state.node_manager.is_children_complete(l2_parent));
        assert!(evicted_state.node_manager.is_request_in_flight(l2_parent));
        assert_eq!(evicted_state.pending_refinements.len(), 1);

        // Repeated request while children are queued must be deduplicated cleanly.
        evicted_state.handle_octree_requests(&[l2_parent], 1);
        assert_eq!(evicted_state.req_accepted, 1);

        // Meshing the hydrated L1 children registers them and completes the L2 parent.
        while evicted_state.world.dirty_mesh_len() > 0 {
            evicted_state.step_work(1);
        }
        assert_eq!(evicted_state.gpu_by_level[1], 4);
        assert!(evicted_state.node_manager.is_children_complete(l2_parent));
        assert!(!evicted_state.node_manager.is_request_in_flight(l2_parent));
        assert!(evicted_state.pending_refinements.is_empty());
        assert_eq!(
            evicted_state.world.dirty_store_len(),
            0,
            "hydrating persisted children must never mark store dirty"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unservable_request_parks_in_backoff_without_infinite_req_acc_growth() {
        let mut state = WorkerState::new();
        state.center = (72, 101);
        state.center_known = true;
        // Register a coarse L2 parent with no store and no pregen pool (unservable).
        let parent = BrickKey::new(2, 9, 0, 12);
        let mid = state.alloc_mesh_id(parent);
        state.register_octree_mesh(parent, mid);

        state.handle_octree_requests(&[parent], 1);
        assert_eq!(state.req_accepted, 1);
        assert_eq!(state.request_backoff.len(), 1);
        assert!(state.node_manager.is_request_in_flight(parent));

        // Subsequent frames must NOT increment req_accepted while backed off.
        for _ in 0..10 {
            state.handle_octree_requests(&[parent], 1);
        }
        assert_eq!(state.req_accepted, 1);

        // Exhaust retries -> parked in unresolvable_requests, still suppressing GPU spam.
        for _ in 0..MAX_REQUEST_RETRIES {
            if let Some(entry) = state.request_backoff.get_mut(&parent) {
                entry.next_retry_at = Instant::now() - Duration::from_secs(1);
            }
            state.tick_request_lifecycle(1, true);
            state.handle_octree_requests(&[parent], 1);
        }
        assert!(state.request_backoff.is_empty());
        assert!(state.unresolvable_requests.contains(&parent));
        assert!(state.node_manager.is_request_in_flight(parent));
        let settled_acc = state.req_accepted;
        state.handle_octree_requests(&[parent], 1);
        assert_eq!(state.req_accepted, settled_acc);
    }

    #[test]
    fn spyglass_zoom_wakes_deferred_far_l1_and_allows_l0_refinement() {
        let dir = std::env::temp_dir().join(format!("hvxl-bridge-spyglass-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp world dir");

        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let full_brick = horizon_voxel_lod::Brick32::uniform(stone);
        // Far L1 brick ~50 chunks (> 32 chunks near threshold) away from player at (0, 0).
        let far_l1 = BrickKey::new(1, 13, 1, 0);
        let l0_children = [
            BrickKey::new(0, 26, 2, 0),
            BrickKey::new(0, 27, 2, 0),
            BrickKey::new(0, 26, 2, 1),
            BrickKey::new(0, 27, 2, 1),
        ];
        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            store.put_brick(far_l1, &full_brick).unwrap();
            for &ck in &l0_children {
                store.put_brick(ck, &full_brick).unwrap();
            }
            store.flush().expect("flush");
        }

        let mut state = WorkerState::new();
        // Tiny budget=1 so cached_brick_count() >= 85% -> allow_l0_global == false.
        state.config.max_cached_bricks = 1;
        state.world.set_max_cached_bricks(1);
        handle_cmd(&mut state, WorkerCmd::OpenStore(dir.clone()), 1);
        state.center = (0, 0);
        state.center_known = true;
        state.preloaded_center = Some((0, 0));

        // Load and mesh only the far L1 parent (fills 1/1 -> allow_l0_global == false).
        assert_eq!(
            state.world.hydrate_brick_from_store(far_l1),
            StoreHydrateResult::Hydrated
        );
        state.world.mark_mesh_dirty(far_l1);
        assert!(state.step_work(1));
        assert!(state.mesh_ids.contains_key(&far_l1));

        // Without spyglass zoom, far L1 is policy-deferred (does NOT refine to L0).
        state.handle_octree_requests(&[far_l1], 1);
        assert!(state.deferred_requests.contains(&far_l1));
        assert_eq!(state.req_hydrated, 0);

        // Activating spyglass zoom wakes the deferred L1 and allows L1 -> L0 hydration.
        state.config.max_cached_bricks = 16;
        state.world.set_max_cached_bricks(16);
        handle_cmd(&mut state, WorkerCmd::SetZoom(true), 1);
        assert!(!state.deferred_requests.contains(&far_l1));
        assert!(!state.node_manager.is_request_in_flight(far_l1));

        // Keep cache >= 85% full while zoom is active to verify zoom overrides allow_l0_global.
        state.config.max_cached_bricks = 1;
        state.world.set_max_cached_bricks(16);
        state.handle_octree_requests(&[far_l1], 1);
        assert!(!state.deferred_requests.contains(&far_l1));
        assert_eq!(state.req_hydrated, 4);

        while state.world.dirty_mesh_len() > 0 {
            state.step_work(1);
        }
        assert_eq!(state.gpu_by_level[0], 4);
        assert!(state.node_manager.is_children_complete(far_l1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn glass_lod_class_keeps_regular_ice_but_excludes_opaque_ice_blocks() {
        for name in [
            "minecraft:glass",
            "minecraft:white_stained_glass",
            "minecraft:ice",
            "minecraft:frosted_ice",
            "minecraft:brittle_ice",
        ] {
            assert!(is_glass_lod_block(name), "{name} stays glass-like");
        }
        for name in [
            "minecraft:packed_ice",
            "minecraft:blue_ice",
            "minecraft:packed_ice_bricks",
            "minecraft:packed_ice_brick_slab",
            "minecraft:packed_ice_brick_stairs",
            "minecraft:chiseled_packed_ice",
            "minecraft:ice_crystal",
        ] {
            assert!(!is_glass_lod_block(name), "{name} is not glass-like");
        }
        // Opaque ice builders must take the ordinary opaque-cube class.
        assert_eq!(
            lod_opacity_shape(false, false, false, false, false, false),
            (OpacityClass::Opaque, ShapeHint::FullCube)
        );
    }

    #[test]
    fn leaf_litter_is_a_flat_cutout_while_lilac_is_a_transparent_cross() {
        use horizon_client::gfx::voxel_lod_models::is_cross_vegetation_block;

        for name in [
            "minecraft:leaf_litter",
            "minecraft:pink_petals",
            "minecraft:wildflowers",
        ] {
            let is_cross = is_cross_vegetation_block(name);
            assert!(!is_cross, "{name} must render as ordinary faces");
            // Cutout sprites and no cross hint -> transparent full-cube class.
            assert_eq!(
                lod_opacity_shape(is_cross, false, false, true, false, false),
                (OpacityClass::Transparent, ShapeHint::FullCube)
            );
        }

        for name in ["minecraft:lilac", "minecraft:peony"] {
            let is_cross = is_cross_vegetation_block(name);
            assert!(is_cross, "{name} must render as CrossA/CrossB quads");
            // Even though the diagonal model has no planar sides (any_cutout
            // false), the cross branch wins: transparent + Cross shape.
            assert_eq!(
                lod_opacity_shape(is_cross, false, false, false, false, false),
                (OpacityClass::Transparent, ShapeHint::Cross)
            );
        }
    }

    #[test]
    fn snow_layer_is_a_thin_non_solid_overlay_while_snow_block_stays_opaque() {
        assert_eq!(
            lod_opacity_shape(false, false, true, false, false, false),
            (OpacityClass::Transparent, ShapeHint::Slab)
        );
        // `snow_block` is not a snow layer, so it stays ordinary opaque terrain.
        assert_eq!(
            lod_opacity_shape(false, false, false, false, false, false),
            (OpacityClass::Opaque, ShapeHint::FullCube)
        );
    }

    fn test_anvil_material_lut() -> MaterialLut {
        let mut name_to_class = HashMap::new();
        let air = BlockLodClass::default();
        let water = BlockLodClass {
            mat_id: 52,
            opacity: OpacityClass::Translucent,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let kelp = BlockLodClass {
            mat_id: 440,
            opacity: OpacityClass::Transparent,
            shape: ShapeHint::Cross,
            is_lava: false,
        };
        let gravel = BlockLodClass {
            mat_id: 60,
            opacity: OpacityClass::Opaque,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let stone = BlockLodClass {
            mat_id: 1,
            opacity: OpacityClass::Opaque,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let grass = BlockLodClass {
            mat_id: 2,
            opacity: OpacityClass::Opaque,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        let leaves = BlockLodClass {
            mat_id: 18,
            opacity: OpacityClass::Transparent,
            shape: ShapeHint::FullCube,
            is_lava: false,
        };
        name_to_class.insert("minecraft:air".to_string(), air);
        name_to_class.insert("minecraft:water".to_string(), water);
        name_to_class.insert("minecraft:kelp_plant".to_string(), kelp);
        name_to_class.insert("minecraft:gravel".to_string(), gravel);
        name_to_class.insert("minecraft:stone".to_string(), stone);
        name_to_class.insert("minecraft:grass_block".to_string(), grass);
        name_to_class.insert("minecraft:oak_leaves".to_string(), leaves);

        let mut water_mat_ids = HashSet::new();
        water_mat_ids.insert(water.mat_id);
        let mut vegetation_mat_ids = HashSet::new();
        vegetation_mat_ids.insert(kelp.mat_id);
        vegetation_mat_ids.insert(leaves.mat_id);

        MaterialLut {
            name_to_class,
            snowy_name_to_class: HashMap::new(),
            state_to_class: Arc::new(Vec::new()),
            stone_class: stone,
            default_water_class: water,
            biome_name_to_id: HashMap::new(),
            biome_id_to_name: Arc::new(Vec::new()),
            canopy: super::voxel_lod_pregen::CanopyPalette::default(),
            trunks: super::voxel_lod_pregen::TrunkPalette::default(),
            winter: super::voxel_lod_pregen::WinterPalette::default(),
            default_biome_id: 0,
            water_mat_ids: Arc::new(water_mat_ids),
            lava_mat_ids: HashSet::new(),
            vegetation_mat_ids,
            grassy_surface_mat_ids: HashSet::new(),
            dirt_mat_id: None,
            mat_emission: HashMap::new(),
        }
    }

    fn pack_test_block_states(palette_len: usize, indices: &[usize; 4096]) -> Vec<i64> {
        let bits = (usize::BITS - (palette_len - 1).leading_zeros()).max(4) as usize;
        let per_long = 64 / bits;
        let long_count = 4096usize.div_ceil(per_long);
        let mut longs = vec![0i64; long_count];
        for (idx, &pal) in indices.iter().enumerate() {
            let li = idx / per_long;
            let bo = (idx % per_long) * bits;
            longs[li] |= ((pal as u64) << bo) as i64;
        }
        longs
    }

    fn make_test_sky_bytes(fill_fn: impl Fn(usize, usize, usize) -> u8) -> Vec<u8> {
        let mut bytes = vec![0u8; 2048];
        for ly in 0..SECTION_SIZE {
            for lz in 0..SECTION_SIZE {
                for lx in 0..SECTION_SIZE {
                    let idx = (ly << 8) | (lz << 4) | lx;
                    let v = fill_fn(lx, ly, lz) & 0x0F;
                    if (idx & 1) == 0 {
                        bytes[idx >> 1] |= v;
                    } else {
                        bytes[idx >> 1] |= v << 4;
                    }
                }
            }
        }
        bytes
    }

    fn make_test_section(
        sy: i8,
        palette_names: &[&str],
        indices: Option<&[usize; 4096]>,
        sky_light: Option<Vec<u8>>,
    ) -> Tag {
        use horizon_core::nbt::{Compound, JavaString};
        let mut bs = Compound::new();
        bs.insert(
            JavaString::from("palette"),
            Tag::List(
                palette_names
                    .iter()
                    .map(|&n| Tag::String(JavaString::from(n)))
                    .collect(),
            ),
        );
        if let Some(arr) = indices {
            bs.insert(
                JavaString::from("data"),
                Tag::LongArray(pack_test_block_states(palette_names.len(), arr)),
            );
        }
        let mut sec = Compound::new();
        sec.insert(JavaString::from("Y"), Tag::Byte(sy));
        sec.insert(JavaString::from("block_states"), Tag::Compound(bs));
        if let Some(sl) = sky_light {
            sec.insert(JavaString::from("SkyLight"), Tag::ByteArray(sl));
        }
        Tag::Compound(sec)
    }

    fn make_test_chunk(is_light_on: i8, sections: Vec<Tag>) -> Tag {
        use horizon_core::nbt::{Compound, JavaString};
        let mut root = Compound::new();
        root.insert(JavaString::from("isLightOn"), Tag::Byte(is_light_on));
        root.insert(JavaString::from("sections"), Tag::List(sections));
        Tag::Compound(root)
    }

    #[test]
    fn decode_anvil_sections_attenuates_ocean_across_section_boundary() {
        let lut = test_anvil_material_lut();

        // sy = 4 (Y = 64..79): open air, SkyLight = 15.
        let sec4 = make_test_section(4, &["minecraft:air"], None, Some(vec![0xFF; 2048]));

        // sy = 3 (Y = 48..63): air at ly=15 (Y=63, sky=15), water at ly=14..0 (sky=14..0).
        let mut idx3 = [1usize; 4096];
        for col in 0..256 {
            idx3[(15 << 8) | col] = 0; // air at Y=63
        }
        let sky3 = make_test_sky_bytes(|_, ly, _| ly as u8);
        let sec3 = make_test_section(
            3,
            &["minecraft:air", "minecraft:water"],
            Some(&idx3),
            Some(sky3),
        );

        // sy = 2 (Y = 32..47): water + kelp at ly=15 (Y=47), gravel at ly=14 (Y=46), stone below.
        // SkyLight is all 0 (15 blocks of water above already absorbed all skylight).
        let mut idx2 = [3usize; 4096]; // stone
        for col in 0..256 {
            idx2[(15 << 8) | col] = 0; // water at Y=47
            idx2[(14 << 8) | col] = 2; // gravel seabed at Y=46
        }
        idx2[(15 << 8) | (5 << 4) | 5] = 1; // kelp at (5, Y=47, 5)
        let sec2 = make_test_section(
            2,
            &[
                "minecraft:water",
                "minecraft:kelp_plant",
                "minecraft:gravel",
                "minecraft:stone",
            ],
            Some(&idx2),
            Some(vec![0u8; 2048]),
        );

        // Lit chunk (`isLightOn = 1`)
        let root_lit = make_test_chunk(1, vec![sec2.clone(), sec3.clone(), sec4.clone()]);
        let decoded = decode_anvil_sections(&root_lit, &lut);
        let s3 = &decoded.iter().find(|(sy, _)| *sy == 3).expect("sy=3").1;
        let s2 = &decoded.iter().find(|(sy, _)| *sy == 2).expect("sy=2").1;
        assert_eq!(s3.get(4, 14, 4).sky_light(), 14, "Y=62 water");
        assert_eq!(s3.get(4, 1, 4).sky_light(), 1, "Y=49 water");
        assert_eq!(
            s2.get(4, 15, 4).sky_light(),
            0,
            "Y=47 water must not jump to sky=15"
        );
        assert_eq!(
            s2.get(5, 15, 5).sky_light(),
            0,
            "Y=47 kelp must not jump to sky=15"
        );
        assert_eq!(
            s2.get(4, 14, 4).sky_light(),
            0,
            "Y=46 gravel seabed must stay dark"
        );

        // Unlit fallback (`isLightOn = 0`, no SkyLight): top-down water attenuation also reaches 0 at Y=46..47.
        let sec4_u = make_test_section(4, &["minecraft:air"], None, None);
        let sec3_u = make_test_section(
            3,
            &["minecraft:air", "minecraft:water"],
            Some(&idx3),
            None,
        );
        let sec2_u = make_test_section(
            2,
            &[
                "minecraft:water",
                "minecraft:kelp_plant",
                "minecraft:gravel",
                "minecraft:stone",
            ],
            Some(&idx2),
            None,
        );
        let root_unlit = make_test_chunk(0, vec![sec2_u, sec3_u, sec4_u]);
        let decoded_u = decode_anvil_sections(&root_unlit, &lut);
        let s3_u = &decoded_u.iter().find(|(sy, _)| *sy == 3).expect("sy=3").1;
        let s2_u = &decoded_u.iter().find(|(sy, _)| *sy == 2).expect("sy=2").1;
        assert_eq!(s3_u.get(4, 14, 4).sky_light(), 14);
        assert_eq!(s2_u.get(4, 15, 4).sky_light(), 0);
        assert_eq!(s2_u.get(5, 15, 5).sky_light(), 0);
        assert_eq!(s2_u.get(4, 14, 4).sky_light(), 0);
    }

    #[test]
    fn decode_anvil_sections_uniform_single_palette_deep_water_is_dark() {
        let lut = test_anvil_material_lut();

        let mut idx3 = [1usize; 4096];
        for col in 0..256 {
            idx3[(15 << 8) | col] = 0;
        }
        let sky3 = make_test_sky_bytes(|_, ly, _| ly as u8);
        let sec3 = make_test_section(
            3,
            &["minecraft:air", "minecraft:water"],
            Some(&idx3),
            Some(sky3),
        );
        // Single-entry palette (no `data` LongArray) for deep water at sy=2 (Y=32..47).
        let sec2 = make_test_section(2, &["minecraft:water"], None, Some(vec![0u8; 2048]));

        let root = make_test_chunk(1, vec![sec2, sec3]);
        let decoded = decode_anvil_sections(&root, &lut);
        let s2 = &decoded.iter().find(|(sy, _)| *sy == 2).expect("sy=2").1;
        for ly in 0..SECTION_SIZE {
            assert_eq!(
                s2.get(7, ly, 7).sky_light(),
                0,
                "single-palette deep water at ly={ly} must stay dark"
            );
        }
    }

    #[test]
    fn decode_anvil_sections_lights_y47_land_surface_without_lighting_buried_caves() {
        let lut = test_anvil_material_lut();

        let sec3 = make_test_section(3, &["minecraft:air"], None, Some(vec![0xFF; 2048]));
        let mut idx2 = [2usize; 4096]; // stone
        for col in 0..256 {
            idx2[(15 << 8) | col] = 1; // grass_block at Y=47
        }
        idx2[(5 << 8) | (8 << 4) | 8] = 0; // enclosed dark cave air at Y=37

        for sky2 in [Some(vec![0u8; 2048]), None] {
            let sec2 = make_test_section(
                2,
                &["minecraft:air", "minecraft:grass_block", "minecraft:stone"],
                Some(&idx2),
                sky2,
            );
            let root = make_test_chunk(1, vec![sec2, sec3.clone()]);
            let decoded = decode_anvil_sections(&root, &lut);
            let s2 = &decoded.iter().find(|(sy, _)| *sy == 2).expect("sy=2").1;
            assert_eq!(
                s2.get(8, 15, 8).sky_light(),
                15,
                "Y=47 grass surface under open sky must receive sky=15"
            );
            assert_eq!(
                s2.get(8, 14, 8).sky_light(),
                0,
                "buried stone at Y=46 must stay dark"
            );
            assert_eq!(
                s2.get(8, 5, 8).sky_light(),
                0,
                "enclosed cave air at Y=37 must stay dark"
            );
        }
    }

    #[test]
    fn shoreline_partial_l0_completes_and_overshoot_negative_y_l1_retires() {
        let dir = std::env::temp_dir().join(format!(
            "hvxl-bridge-shoreline-overshoot-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp world dir");

        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let full_brick = horizon_voxel_lod::Brick32::uniform(stone);

        // Shoreline L1(47, 0, 86) (Y=0..63): L1 lod_grid has all 4 quadrants occupied (0x0F),
        // while real L0 only has 3 by=1 water/shore octants and quadrant (1,1) sits inland above Y=64 (by=2).
        let shore_l1 = BrickKey::new(1, 47, 0, 86);
        let overshoot_l1 = BrickKey::new(1, 47, -1, 86);
        let shore_l0_children = [
            BrickKey::new(0, 94, 1, 172),
            BrickKey::new(0, 95, 1, 172),
            BrickKey::new(0, 94, 1, 173),
        ];
        let inland_l0_upper = BrickKey::new(0, 95, 2, 173);

        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            store.put_brick(shore_l1, &full_brick).unwrap();
            store.put_brick(overshoot_l1, &full_brick).unwrap();
            for &ck in &shore_l0_children {
                store.put_brick(ck, &full_brick).unwrap();
            }
            store.put_brick(inland_l0_upper, &full_brick).unwrap();
            store.flush().expect("flush");
        }

        let mut state = WorkerState::new();
        handle_cmd(&mut state, WorkerCmd::OpenStore(dir.clone()), 1);
        // Position player near L1(47, 0, 86) -> chunk (188, 344).
        state.center = (188, 344);
        state.center_known = true;
        state.preloaded_center = Some((188, 344));

        // Load and mesh only the two L1 parents on GPU first.
        for parent in [shore_l1, overshoot_l1] {
            assert_eq!(
                state.world.hydrate_brick_from_store(parent),
                StoreHydrateResult::Hydrated
            );
            state.world.mark_mesh_dirty(parent);
        }
        while state.world.dirty_mesh_len() > 0 {
            state.step_work(1);
        }
        assert!(state.mesh_ids.contains_key(&shore_l1));
        assert!(
            !state.mesh_ids.contains_key(&overshoot_l1),
            "L1(47,-1,86) overshoot should retire as soon as step_work syncs its empty direct octants"
        );
        let ov_node = state
            .node_manager
            .node(state.node_manager.node_id(overshoot_l1).expect("overshoot node"))
            .expect("node");
        assert_eq!(ov_node.child_ptr(), horizon_voxel_lod::EMPTY_CHILDREN);
        assert!(state.request_backoff.is_empty());

        // Request refinement of shore_l1: all 3 existing L0(by=1) octants hydrate and complete shore_l1.
        state.handle_octree_requests(&[shore_l1], 1);
        assert_eq!(state.req_hydrated, 3);
        while state.world.dirty_mesh_len() > 0 {
            state.step_work(1);
        }
        assert!(
            state.node_manager.is_children_complete(shore_l1),
            "shoreline L1(47,0,86) must complete with 3 L0(by=1) octants when quadrant (1,1) is populated at by=2"
        );
        assert_eq!(state.node_manager.required_octant_mask(shore_l1), 0b0111_0000);
        assert!(state.request_backoff.is_empty());
        assert!(state.unresolvable_requests.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_meshed_buried_child_does_not_deadlock_parent_refinement() {
        let dir = std::env::temp_dir().join(format!(
            "horizon_voxel_lod_empty_meshed_child_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp world dir");

        let parent_l1 = BrickKey::new(1, 23, 0, 65);
        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let solid_brick = horizon_voxel_lod::Brick32::uniform(stone);
        let mut surface_brick = horizon_voxel_lod::Brick32::empty();
        for z in 0..32 {
            for x in 0..32 {
                surface_brick.set(x, 0, z, stone);
                surface_brick.set(x, 1, z, stone);
            }
        }

        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            store.put_brick(parent_l1, &surface_brick).unwrap();
            // 4 surface L0(by=1) octants (drawable) + 1 buried solid L0(by=0) octant
            // surrounded on all 6 sides so greedy meshing produces 0 quads (EMPTY_MESH).
            let buried = BrickKey::new(0, 46, 0, 130);
            store.put_brick(buried, &solid_brick).unwrap();
            for (dx, dy, dz) in [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                let nb = BrickKey::new(0, buried.x + dx, buried.y + dy, buried.z + dz);
                store.put_brick(nb, &solid_brick).unwrap();
            }
            for oz in 0..2 {
                for ox in 0..2 {
                    let ck = BrickKey::new(0, 46 + ox, 1, 130 + oz);
                    store.put_brick(ck, &surface_brick).unwrap();
                }
            }
            store.flush().expect("flush");
        }

        let mut state = WorkerState::new();
        handle_cmd(&mut state, WorkerCmd::OpenStore(dir.clone()), 1);
        state.center = (94, 260);
        state.center_known = true;
        state.preloaded_center = Some((94, 260));

        // Hydrate parent L1 and neighbors of buried L0(by=0) so buried meshes to 0 quads.
        assert_eq!(
            state.world.hydrate_brick_from_store(parent_l1),
            StoreHydrateResult::Hydrated
        );
        state.world.mark_mesh_dirty(parent_l1);
        let buried = BrickKey::new(0, 46, 0, 130);
        for (dx, dy, dz) in [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ] {
            let nb = BrickKey::new(0, buried.x + dx, buried.y + dy, buried.z + dz);
            let _ = state.world.hydrate_brick_from_store(nb);
        }
        while state.world.dirty_mesh_len() > 0 {
            state.step_work(1);
        }
        assert!(state.mesh_ids.contains_key(&parent_l1));

        // Request refinement of parent_l1: buried L0(by=0) meshes to 0 quads and must be
        // excluded from required_octants so parent_l1 completes with the 4 L0(by=1) octants.
        state.handle_octree_requests(&[parent_l1], 1);
        while state.world.dirty_mesh_len() > 0 {
            state.step_work(1);
        }
        assert!(
            state.empty_meshed_bricks.contains(&buried),
            "buried solid L0(by=0) brick should be recorded in empty_meshed_bricks"
        );
        assert!(
            state.node_manager.is_children_complete(parent_l1),
            "L1 parent must complete even when a buried L0(by=0) child meshes to 0 quads"
        );
        // Bit 0 (buried L0(46,0,130)) was excluded; its drawable in-parent neighbors
        // (bits 1 and 2) and all 4 by=1 surface octants (bits 4..7) remain required.
        assert_eq!(
            state.node_manager.required_octant_mask(parent_l1),
            0b1111_0110
        );
        assert!(state.request_backoff.is_empty());
        assert!(state.unresolvable_requests.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
