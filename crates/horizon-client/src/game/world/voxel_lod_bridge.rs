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
    MAX_LEVEL, MAX_NODE_CAPACITY, ModelMetadataTable, NodeCleaner, NodeManager, NodeUpdateBatch,
    OpacityClass, PackedVoxel, SECTION_SIZE, ShapeHint, VoxelLodStore, VoxelLodWorld,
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

/// Maximum Anvil region chunks decoded per worker tick before yielding.
const ANVIL_CHUNKS_PER_TICK: usize = 8;

/// Compact per-block-state classification cached once when the material LUT builds.
#[derive(Clone, Copy, Default)]
pub(super) struct BlockLodClass {
    pub(super) mat_id: u16,
    pub(super) opacity: OpacityClass,
    pub(super) shape: ShapeHint,
    pub(super) is_lava: bool,
}

/// Shared lookup tables sent to the background worker for live, Anvil, & pregen ingestion.
struct MaterialLut {
    name_to_class: HashMap<String, BlockLodClass>,
    snowy_name_to_class: HashMap<String, BlockLodClass>,
    state_to_class: Arc<Vec<BlockLodClass>>,
    stone_class: BlockLodClass,
    default_water_class: BlockLodClass,
    biome_name_to_id: HashMap<String, u16>,
    biome_id_to_name: Arc<Vec<String>>,
    canopy: super::voxel_lod_pregen::CanopyPalette,
    default_biome_id: u16,
    water_mat_ids: Arc<HashSet<u16>>,
    lava_mat_ids: HashSet<u16>,
    vegetation_mat_ids: HashSet<u16>,
    grassy_surface_mat_ids: HashSet<u16>,
    dirt_mat_id: Option<u16>,
}

impl MaterialLut {
    #[inline]
    fn is_water_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.water_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    fn is_lava_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.lava_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    fn is_vegetation_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.vegetation_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    fn skirt_voxel(&self, v: PackedVoxel) -> PackedVoxel {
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
    pub(in crate::game) req_accepted: u64,
    pub(in crate::game) req_pushed: u64,
    pub(in crate::game) pregen: super::voxel_lod_pregen::PregenStats,
}

#[derive(Clone, Copy, Debug, Default)]
struct WorkerTelemetry {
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
    req_accepted: u64,
    req_pushed: u64,
    pregen: super::voxel_lod_pregen::PregenStats,
}

enum WorkerCmd {
    OpenStore(PathBuf),
    SetMaterialLut(Arc<MaterialLut>),
    SetModelTable(Arc<ModelMetadataTable>),
    SetPregenTerrain(Option<Arc<horizon_client::vanillagen::VanillaTerrain>>),
    SetCenter {
        chunk_x: i32,
        chunk_z: i32,
    },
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

struct WorkerState {
    world: VoxelLodWorld,
    node_manager: NodeManager,
    node_cleaner: NodeCleaner,
    mesh_ids: HashMap<BrickKey, u32>,
    mesh_id_free: Vec<u32>,
    next_octree_mesh_id: u32,
    lut: Option<Arc<MaterialLut>>,
    model_table: Option<Arc<ModelMetadataTable>>,
    store_dir: Option<PathBuf>,
    ingested_chunks: HashSet<(i32, i32)>,
    ingested_count: u64,
    edge_sunlit: HashMap<(i32, i32), [EdgeSunlitStrip; 4]>,
    pending_borders: HashMap<(i32, i32), [Vec<BorderCell>; 4]>,
    center: (i32, i32),
    config: WorkerConfig,
    anvil_scanner: Option<AnvilScanner>,
    pregen_terrain: Option<Arc<horizon_client::vanillagen::VanillaTerrain>>,
    pregen_pool: Option<super::voxel_lod_pregen::PregenPool>,
    last_stats_emit: Instant,
    last_flush: Instant,
    pending_out: VecDeque<WorkerOut>,
    pregen_inserted: u64,
    pregen_duplicates: u64,
    req_accepted: u64,
    req_pushed: u64,
    req_log_count: u64,
}

impl WorkerState {
    fn new() -> Self {
        let config = WorkerConfig::default();
        Self {
            world: VoxelLodWorld::new(config.max_cached_bricks),
            node_manager: NodeManager::new(MAX_NODE_CAPACITY),
            node_cleaner: NodeCleaner::default(),
            mesh_ids: HashMap::new(),
            mesh_id_free: Vec::new(),
            next_octree_mesh_id: 0,
            lut: None,
            model_table: None,
            store_dir: None,
            ingested_chunks: HashSet::new(),
            ingested_count: 0,
            edge_sunlit: HashMap::new(),
            pending_borders: HashMap::new(),
            center: (0, 0),
            config,
            anvil_scanner: None,
            pregen_terrain: None,
            pregen_pool: None,
            last_stats_emit: Instant::now(),
            last_flush: Instant::now(),
            pending_out: VecDeque::new(),
            pregen_inserted: 0,
            pregen_duplicates: 0,
            req_accepted: 0,
            req_pushed: 0,
            req_log_count: 0,
        }
    }

    fn sync_pregen_pool(&mut self) {
        let active =
            self.config.pregen_enabled && self.pregen_terrain.is_some() && self.lut.is_some();
        if !active {
            if let Some(pool) = self.pregen_pool.take() {
                pool.cancel();
                log::info!("voxel-lod: pregen pool stopped");
            }
            return;
        }
        let cfg = super::voxel_lod_pregen::PregenConfig::from_distance(self.config.distance_chunks);
        let skip_columns: HashSet<(u8, i32, i32)> = self
            .world
            .pregen_keys()
            .map(|k| (k.level, k.x, k.z))
            .collect();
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
            terrain,
            state_to_class: Arc::clone(&lut.state_to_class),
            default_biome_id: lut.default_biome_id,
            water_mat_ids: Arc::clone(&lut.water_mat_ids),
            stone_class: lut.stone_class,
            default_water_class: lut.default_water_class,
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
        let mut inserted = 0usize;
        for batch in batches {
            let _ = (batch.generation, batch.level);
            for (key, brick) in batch.bricks {
                if self.world.insert_pregen_brick_if_absent(key, brick) {
                    inserted += 1;
                    self.pregen_inserted = self.pregen_inserted.saturating_add(1);
                } else {
                    self.pregen_duplicates = self.pregen_duplicates.saturating_add(1);
                    if self.pregen_duplicates <= 20 || self.pregen_duplicates.is_multiple_of(100) {
                        let aabb = key.world_aabb();
                        let mx = (aabb.min[0] + aabb.max[0]) / 2;
                        let mz = (aabb.min[2] + aabb.max[2]) / 2;
                        let dist = (((mx - cx_blocks).pow(2) + (mz - cz_blocks).pow(2)) as f64)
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
        }
        inserted > 0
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
        id
    }

    fn free_mesh_id(&mut self, key: BrickKey) -> Option<u32> {
        let id = self.mesh_ids.remove(&key)?;
        self.mesh_id_free.push(id);
        Some(id)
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
                    self.mesh_id_free.clear();
                    self.next_octree_mesh_id = 0;
                    self.ingested_chunks.clear();
                    self.ingested_count = 0;
                    self.edge_sunlit.clear();
                    self.pending_borders.clear();
                    self.pending_out.clear();
                }
                self.world = VoxelLodWorld::with_store(self.config.max_cached_bricks, store);
                self.world.set_center_chunk(self.center);
                let preloaded = self
                    .world
                    .preload_from_store(self.center, self.config.max_cached_bricks);
                if preloaded > 0 {
                    log::info!(
                        "voxel-lod: preloaded {preloaded} cached brick(s) from disk store around chunk {:?} (budget={})",
                        self.center,
                        self.config.max_cached_bricks
                    );
                }
                self.store_dir = Some(dir);
                self.last_flush = Instant::now();
                self.anvil_scanner = AnvilScanner::discover(&world_dir, self.center);
                self.sync_pregen_pool();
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
        self.world.set_center_chunk(self.center);
        self.node_manager.clear();
        self.node_cleaner = NodeCleaner::default();
        self.mesh_ids.clear();
        self.mesh_id_free.clear();
        self.next_octree_mesh_id = 0;
        self.store_dir = None;
        self.ingested_chunks.clear();
        self.ingested_count = 0;
        self.edge_sunlit.clear();
        self.pending_borders.clear();
        self.anvil_scanner = None;
        self.last_flush = Instant::now();
        self.pending_out.clear();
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
                ..ChunkSurfaceConfig::default()
            },
            neighbors,
            is_water,
            is_lava,
            is_vegetation,
            skirt_voxel,
        );

        // Seal any already-ingested neighbor borders newly exposed by this chunk's sunlit edges.
        let mut patches = Vec::new();
        for (d, &(nx, nz)) in nbr_coords.iter().enumerate() {
            let opp = d ^ 1;
            let my_sunlit = &edge_profile.sunlit[d];
            if let Some(nbr_borders) = self.pending_borders.get_mut(&(nx, nz)) {
                let cells = std::mem::take(&mut nbr_borders[opp]);
                for cell in cells {
                    let Some(sky) = my_sunlit.sunlit_sky(cell.u as usize, cell.y) else {
                        continue;
                    };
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
                    } else {
                        cell.voxel.with_sky_light(cell.voxel.sky_light().max(sky))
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
            for key in dirty_keys {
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
                    self.node_manager.fulfill_request(key);
                    let mesh_id = if mesh.is_empty() {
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
                        EMPTY_MESH
                    } else {
                        let mesh_id = self.alloc_mesh_id(key);
                        self.register_octree_mesh(key, mesh_id);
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
            req_accepted: self.req_accepted,
            req_pushed: self.req_pushed,
            pregen,
        }));
    }

    fn has_pending_work(&self) -> bool {
        self.world.dirty_pyramid_len() > 0
            || self.world.dirty_mesh_len() > 0
            || !self.pending_out.is_empty()
            || self.anvil_scanner.is_some()
            || self
                .pregen_pool
                .as_ref()
                .is_some_and(|p| p.has_pending_tasks())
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
fn decode_anvil_sections(root: &Tag, lut: &MaterialLut) -> Vec<(i32, DenseSection)> {
    let Some(Tag::List(sec_list)) = root.get("sections") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for sec_tag in sec_list {
        let Some(Tag::Byte(sy)) = sec_tag.get("Y") else {
            continue;
        };
        let Some(bs) = sec_tag.get("block_states") else {
            continue;
        };
        let Some(Tag::List(palette_tags)) = bs.get("palette") else {
            continue;
        };
        if palette_tags.is_empty() {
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
            continue;
        }

        // Resolve dominant section biome from `biomes.palette[0]`, falling back to plains
        // (biome ID 0 is sorted alphabetically and can be badlands/desert).
        let section_biome = match sec_tag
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

        // Decode real per-voxel SkyLight when present so open sunlit caves/ravines
        // keep their shells while dark enclosed underground caves remain stripped.
        // Fall back to `PackedVoxel::AIR` (sky 0) when SkyLight is missing so buried
        // pockets are not mistaken for sunlit air; solid blocks still receive sky 15.
        let sky_light_bytes = match sec_tag.get("SkyLight") {
            Some(Tag::ByteArray(b)) if b.len() >= 2048 => Some(b.as_slice()),
            _ => None,
        };
        let mut dense = DenseSection::empty();
        if palette.len() == 1 {
            let c = palette[0];
            let block_light = if c.is_lava { 15 } else { 0 };
            let v = PackedVoxel::new(
                u32::from(c.mat_id),
                section_biome,
                15,
                block_light,
                c.opacity,
                c.shape,
            );
            dense = DenseSection::filled(v);
            out.push((i32::from(*sy), dense));
            continue;
        }

        let Some(Tag::LongArray(data)) = bs.get("data") else {
            continue;
        };
        let bits = (usize::BITS - (palette.len() - 1).leading_zeros()).max(4) as usize;
        let per_long = 64 / bits;
        if per_long == 0 {
            continue;
        }
        let mask = (1u64 << bits) - 1;
        for idx in 0..(SECTION_SIZE * SECTION_SIZE * SECTION_SIZE) {
            let long_idx = idx / per_long;
            let bit_off = (idx % per_long) * bits;
            let Some(&raw_long) = data.get(long_idx) else {
                break;
            };
            let pal_idx = ((raw_long as u64 >> bit_off) & mask) as usize;
            let c = palette.get(pal_idx).copied().unwrap_or_default();
            let x = idx & 15;
            let z = (idx >> 4) & 15;
            let y = idx >> 8;
            if c.mat_id == 0 || c.opacity == OpacityClass::Air {
                if let Some(bytes) = sky_light_bytes {
                    let raw_b = bytes[idx >> 1];
                    let sky = if (idx & 1) == 0 {
                        raw_b & 0x0F
                    } else {
                        raw_b >> 4
                    };
                    if sky > 0 {
                        dense.set(x, y, z, PackedVoxel::air_with_light(sky, 0));
                    }
                }
                continue;
            }
            let block_light = if c.is_lava { 15 } else { 0 };
            dense.set(
                x,
                y,
                z,
                PackedVoxel::new(
                    u32::from(c.mat_id),
                    section_biome,
                    15,
                    block_light,
                    c.opacity,
                    c.shape,
                ),
            );
        }
        out.push((i32::from(*sy), dense));
    }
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
            state.world.set_center_chunk(state.center);
            if let Some(scanner) = state.anvil_scanner.as_mut() {
                scanner.recenter(state.center);
            }
            state.sync_pregen_pool();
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
            let accepted = state.node_manager.submit_gpu_requests(&keys);
            state.req_accepted = state.req_accepted.saturating_add(accepted.len() as u64);
            let mut missing_parents = Vec::new();
            // Avoid infinite L0/L1 eviction churn when the CPU brick cache is nearly full,
            // while ALWAYS allowing L1->L0 refinement within 32 chunks of the player so
            // low-RD borders (e.g. RD = 2) never stay stuck on coarse L1/L2 blocks.
            let allow_l0_global =
                state.world.cached_brick_count() * 100 < state.config.max_cached_bricks * 85;
            let cx_b = i64::from(state.center.0) * SECTION_SIZE as i64;
            let cz_b = i64::from(state.center.1) * SECTION_SIZE as i64;
            let near_radius_sq = (32 * SECTION_SIZE as i64).pow(2);
            for key in accepted {
                let aabb = key.world_aabb();
                let px = cx_b.clamp(aabb.min[0], aabb.max[0]);
                let pz = cz_b.clamp(aabb.min[2], aabb.max[2]);
                let near_player = (px - cx_b).pow(2) + (pz - cz_b).pow(2) <= near_radius_sq;
                let min_parent_level = if allow_l0_global || near_player { 1 } else { 2 };

                let present = state.world.get_brick(key).is_some()
                    || state.mesh_ids.contains_key(&key)
                    || state.world.has_brick_or_stored(key);
                if !present {
                    // Underground/empty nodes (e.g. L4(x, -1, z)) have no surface brick:
                    // keep `request_submitted` set instead of calling `reject_request` so
                    // `traverse.wgsl` stops re-requesting the same node every frame.
                    if (min_parent_level..=MAX_LEVEL).contains(&key.level) && key.y >= 0 {
                        missing_parents.push(key);
                    }
                } else {
                    // Ensure existing children are registered if already meshed,
                    // and prioritize on-demand L3/L2/L1/L0 pregen whenever any of the 4
                    // horizontal child quadrants is absent (RD border, 180-deg turns, spyglass).
                    let mut quad_mask = 0u8;
                    if let Some(children) = key.children() {
                        for ck in children {
                            if let Some(&cid) = state.mesh_ids.get(&ck) {
                                state.register_octree_mesh(ck, cid);
                                let q =
                                    ((ck.z.rem_euclid(2) as u8) << 1) | (ck.x.rem_euclid(2) as u8);
                                quad_mask |= 1u8 << q;
                            } else if state.world.get_brick(ck).is_some() {
                                let q =
                                    ((ck.z.rem_euclid(2) as u8) << 1) | (ck.x.rem_euclid(2) as u8);
                                quad_mask |= 1u8 << q;
                            }
                        }
                    }
                    if quad_mask == 0x0F {
                        state.node_manager.fulfill_request(key);
                    } else if (min_parent_level..=MAX_LEVEL).contains(&key.level) {
                        missing_parents.push(key);
                    }
                }
            }
            if !missing_parents.is_empty()
                && let Some(pool) = state.pregen_pool.as_ref()
            {
                let skip_columns: HashSet<(u8, i32, i32)> = state
                    .world
                    .pregen_keys()
                    .map(|k| (k.level, k.x, k.z))
                    .collect();
                let pushed = pool.request_refinement(&missing_parents, &skip_columns);
                if pushed > 0 {
                    state.req_pushed = state.req_pushed.saturating_add(pushed as u64);
                    state.req_log_count = state.req_log_count.saturating_add(1);
                    if state.req_log_count <= 20 || state.req_log_count.is_multiple_of(50) {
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
                            state.world.cached_brick_count(),
                            state.config.max_cached_bricks,
                            allow_l0_global,
                        );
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
                log::debug!(
                    "voxel-lod: cleaner collapsed {} parent(s), freed {} child(ren), pressure={}",
                    report.collapsed_parents,
                    report.freed_children,
                    report.pressure_active,
                );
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
                            }
                        }
                        let table = Arc::new(
                            ModelMetadataTable::from_bakery(&msg.catalog.bakery)
                                .with_block_map(mat_to_model),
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
        let registry = pack.assets.registry;
        let render = Arc::clone(&pack.render);
        let tables = Arc::clone(&pack.context.tables);
        let biome_table =
            horizon_client::gfx::voxel_lod_models::biome_rgb_table_from_biomes(biomes);
        let (tx, rx) = mpsc::sync_channel(1);
        let spawned = thread::Builder::new()
            .name("voxel-lod-bake".into())
            .spawn(move || {
                let catalog = horizon_client::gfx::voxel_lod_models::bake_models_from_render_assets(
                    registry,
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
        let registry = pack.assets.registry;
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
        // Material index 0 is reserved for air/empty.
        let mut materials = vec![MaterialEntry::default()];
        let mut key_to_mat: HashMap<(String, [u32; 6], u32, [u32; 4], bool), u16> = HashMap::new();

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
            let is_glass = name.contains("glass") || name.contains("ice");
            let is_leaves = name.contains("leaves");
            let is_waterlogged = state
                .properties
                .get("waterlogged")
                .is_some_and(|v| v == "true");
            let is_cross = (name.contains("grass") && !name.contains("grass_block"))
                || name == "minecraft:bamboo"
                || name.contains("dead_bush")
                || name.contains("bush")
                || (name.contains("azalea") && !name.contains("leaves"))
                || name.contains("flower")
                || name.contains("dandelion")
                || name.contains("poppy")
                || name.contains("sapling")
                || name.contains("fern")
                || name.contains("tulip")
                || name.contains("daisy")
                || name.contains("orchid")
                || name.contains("allium")
                || name.contains("mushroom")
                || name.contains("seagrass")
                || name.contains("kelp")
                || name.contains("cobweb")
                || name == "minecraft:sea_pickle"
                || name.contains("sugar_cane")
                || name.contains("vine")
                || (name.contains("roots") && !name.contains("mangrove_roots"))
                || name.contains("sprouts")
                || name.contains("dripleaf")
                || name.contains("spore_blossom")
                || name.contains("pink_petals")
                || name.contains("wildflowers")
                || name.contains("leaf_litter");
            let is_emissive = name.contains("glowstone")
                || is_lava
                || name.contains("sea_lantern")
                || name.contains("shroomlight")
                || name.contains("torch")
                || name.contains("lantern")
                || name.contains("magma");

            let (opacity, shape) = if is_water || is_glass {
                (OpacityClass::Translucent, ShapeHint::FullCube)
            } else if is_cross {
                (OpacityClass::Transparent, ShapeHint::Cross)
            } else if is_leaves || any_cutout {
                (OpacityClass::Transparent, ShapeHint::FullCube)
            } else {
                (OpacityClass::Opaque, ShapeHint::FullCube)
            };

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
            default_biome_id,
            water_mat_ids: Arc::new(water_mat_ids),
            lava_mat_ids,
            vegetation_mat_ids,
            grassy_surface_mat_ids,
            dirt_mat_id,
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
                grass: info.grass & 0x00FF_FFFF,
                foliage: info.foliage & 0x00FF_FFFF,
                water: info.water & 0x00FF_FFFF,
                _pad: 0,
            };
        }
        renderer.set_voxel_lod_biome_lut(&table);
        self.biome_lut_uploaded = true;
    }

    /// Enqueues at most 2 newly loaded chunks via non-blocking `try_send` and
    /// drains ready worker outputs within a strict `500 µs` (`0.5 ms`) frame budget.
    pub(super) fn update(
        &mut self,
        world: &World,
        center: (i32, i32),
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

        if self.last_center != Some(center)
            && self.try_send_cmd(WorkerCmd::SetCenter {
                chunk_x: center.0,
                chunk_z: center.1,
            })
        {
            self.last_center = Some(center);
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
                let _ = self.try_send_cmd(WorkerCmd::OctreeRequests(rb.requests));
            }
            if rb.cleaner_ran && !rb.cleaner_candidates.is_empty() {
                let _ = self.try_send_cmd(WorkerCmd::CleanerCandidates {
                    candidates: rb.cleaner_candidates,
                    frame_id: rb.frame_id,
                    used_bytes,
                    capacity_bytes,
                });
            }
        }

        // Drain ready GPU uploads within the strict 500 µs frame budget.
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

        let live_chunks_pending = world
            .chunks
            .keys()
            .filter(|pos| !self.ingested_chunks.contains(*pos))
            .count();

        let upload_us_last = upload_start.elapsed().as_micros() as u64;
        self.last_stats = VoxelLodStats {
            bricks_gpu: renderer.voxel_lod_brick_count(),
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
            req_accepted: self.telemetry.req_accepted,
            req_pushed: self.telemetry.req_pushed,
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
            log::info!(
                "voxel-lod: bricks_gpu={} quads_gpu={} ingested_chunks={} surface_kept_pct={:.1}% cave_inpainted={} upload_us_last={} worker_queue_len={} anvil={}/{} pregen_l4={} pregen_l3={} pregen_l2={} pregen_l1={} pregen_l0={} pregen_new={} pregen_dup={} req_acc={} req_pushed={} tasks={}/{} rate_bps={:.1} radius_ch={}",
                self.last_stats.bricks_gpu,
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
                self.last_stats.pregen_duplicates,
                self.last_stats.req_accepted,
                self.last_stats.req_pushed,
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
                        }
                        if eff_sky == 0 {
                            eff_sky = if use_section_sky {
                                nbr_sky.max(above_sky[col])
                            } else {
                                nbr_sky.max(above_sky[col]).max(15)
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
}
