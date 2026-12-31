use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::thread;
use std::time::{Duration, Instant};

use horizon_voxel_lod::{
    BorderCell, BrickKey, ChunkSurfaceConfig, DenseSection, EMPTY_MESH, EdgeSunlitStrip,
    LEVEL_COUNT, MAX_LEVEL, MAX_NODE_CAPACITY, ModelMetadataTable, NodeCleaner, NodeManager,
    PackedVoxel, PregenInsertResult, SECTION_SIZE, StoreHydrateResult, VoxelLodStore,
    VoxelLodWorld,
};

use super::anvil::AnvilScanner;
use super::config::{
    ANVIL_CHUNKS_PER_TICK, BackoffEntry, CAVE_LOD_MIN_RADIUS_CHUNKS,
    CAVE_LOD_RETIRE_RADIUS_CHUNKS, DiagLog, MAX_REQUEST_RETRIES, OUT_CHANNEL_CAP,
    PendingRefinement, RECENTER_HYDRATE_THRESHOLD_CHUNKS, REQUEST_LIFECYCLE_INTERVAL,
    STORE_FLUSH_INTERVAL, WORKER_MESH_BRICKS_PER_TICK, WORKER_PREGEN_BATCHES_PER_TICK,
    WORKER_PYRAMID_REBUILDS_PER_TICK, WorkerCmd, WorkerConfig, WorkerOut, WorkerTelemetry,
};
use super::materials::MaterialLut;

pub(super) struct WorkerState {
    pub(super) world: VoxelLodWorld,
    pub(super) node_manager: NodeManager,
    pub(super) node_cleaner: NodeCleaner,
    pub(super) mesh_ids: HashMap<BrickKey, u32>,
    pub(super) gpu_by_level: [usize; LEVEL_COUNT],
    pub(super) mesh_id_free: Vec<u32>,
    pub(super) next_octree_mesh_id: u32,
    pub(super) lut: Option<Arc<MaterialLut>>,
    pub(super) model_table: Option<Arc<ModelMetadataTable>>,
    pub(super) store_dir: Option<PathBuf>,
    pub(super) world_dir: Option<PathBuf>,
    pub(super) ingested_chunks: HashSet<(i32, i32)>,
    pub(super) ingested_count: u64,
    pub(super) edge_sunlit: HashMap<(i32, i32), [EdgeSunlitStrip; 4]>,
    pub(super) pending_borders: HashMap<(i32, i32), [Vec<BorderCell>; 4]>,
    pub(super) center: (i32, i32),
    pub(super) center_known: bool,
    pub(super) render_distance_chunks: i32,
    pub(super) zoom_active: bool,
    pub(super) preloaded_center: Option<(i32, i32)>,
    pub(super) config: WorkerConfig,
    pub(super) anvil_scanner: Option<AnvilScanner>,
    pub(super) pregen_terrain: Option<Arc<horizon_client::vanillagen::VanillaTerrain>>,
    pub(super) pregen_pool: Option<crate::game::voxel_lod_pregen::PregenPool>,
    pub(super) last_stats_emit: Instant,
    pub(super) last_diag_emit: Instant,
    pub(super) last_flush: Instant,
    pub(super) last_lifecycle_tick: Instant,
    pub(super) diag_log: Option<DiagLog>,
    pub(super) pending_out: VecDeque<WorkerOut>,
    pub(super) pending_refinements: HashMap<BrickKey, PendingRefinement>,
    pub(super) deferred_requests: HashSet<BrickKey>,
    pub(super) request_backoff: HashMap<BrickKey, BackoffEntry>,
    pub(super) unresolvable_requests: HashSet<BrickKey>,
    /// Bricks that were explicitly meshed and produced zero quads (e.g. solid
    /// buried underground stone/water with all faces occluded). Excluded from
    /// parent `required_octants` so parents never deadlock waiting for a
    /// drawable mesh on an empty-meshed child.
    pub(super) empty_meshed_bricks: HashSet<BrickKey>,
    /// `L1` `(px, pz)` columns already requested for underground `L0` cave generation
    /// when `RD < 8` and `by < 0` was absent from a legacy surface-only `.hvxl` cache.
    pub(super) cave_pregen_requested: HashSet<(i32, i32)>,
    pub(super) pregen_inserted: u64,
    pub(super) pregen_merged: u64,
    pub(super) pregen_duplicates: u64,
    pub(super) pregen_empty: u64,
    pub(super) hydrated_bricks: u64,
    pub(super) req_accepted: u64,
    pub(super) req_pushed: u64,
    pub(super) req_hydrated: u64,
    pub(super) req_already_complete: u64,
    pub(super) req_registered_existing: u64,
    pub(super) req_deferred_total: u64,
    pub(super) req_backoff_total: u64,
    pub(super) req_log_count: u64,
}

impl WorkerState {
    pub(super) fn new() -> Self {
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

    pub(super) fn sync_pregen_pool(&mut self) {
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
        let cfg = crate::game::voxel_lod_pregen::PregenConfig::from_distance(self.config.distance_chunks);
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
        let ctx = Arc::new(crate::game::voxel_lod_pregen::PregenContext {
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
        self.pregen_pool = Some(crate::game::voxel_lod_pregen::PregenPool::spawn(
            ctx,
            self.center,
            cfg,
            &skip_columns,
        ));
    }

    pub(super) fn step_pregen(&mut self) -> bool {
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

    pub(super) fn alloc_mesh_id(&mut self, key: BrickKey) -> u32 {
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

    pub(super) fn free_mesh_id(&mut self, key: BrickKey) -> Option<u32> {
        let id = self.mesh_ids.remove(&key)?;
        if (key.level as usize) < LEVEL_COUNT {
            self.gpu_by_level[key.level as usize] =
                self.gpu_by_level[key.level as usize].saturating_sub(1);
        }
        self.mesh_id_free.push(id);
        Some(id)
    }

    pub(super) fn clear_request_tracking(&mut self, key: BrickKey) {
        self.pending_refinements.remove(&key);
        self.deferred_requests.remove(&key);
        self.request_backoff.remove(&key);
        self.unresolvable_requests.remove(&key);
    }

    pub(super) fn clear_completed_ancestors(&mut self, key: BrickKey) {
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
    pub(super) fn sync_parent_octant_requirements(&mut self, parent: BrickKey, epoch: u64) -> Option<u8> {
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

    pub(super) fn schedule_backoff(&mut self, key: BrickKey, prev_retries: u8) {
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
    pub(super) fn register_octree_mesh(&mut self, key: BrickKey, mesh_id: u32) {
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

    pub(super) fn run_initial_preload_if_ready(&mut self) {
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

    pub(super) fn flush_store_logged(&mut self, reason: &str) {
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

    pub(super) fn open_store(&mut self, world_dir: PathBuf) {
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
                    self.reset_session_state();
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

    pub(super) fn reset_session_state(&mut self) {
        self.zoom_active = false;
        self.preloaded_center = None;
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
        self.cave_pregen_requested.clear();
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

    pub(super) fn clear(&mut self) {
        if let Some(pool) = self.pregen_pool.take() {
            pool.cancel();
        }
        self.pregen_terrain = None;
        self.flush_store_logged("clear");
        self.diag_log = None;
        self.world = VoxelLodWorld::new(self.config.max_cached_bricks);
        self.center_known = false;
        self.world.set_center_chunk(self.center);
        self.store_dir = None;
        self.world_dir = None;
        self.anvil_scanner = None;
        self.last_flush = Instant::now();
        self.reset_session_state();
    }

    pub(super) fn ingest_chunk_sections(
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

    pub(super) fn step_work(&mut self, epoch: u64) -> bool {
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

    pub(super) fn step_anvil(&mut self, stop: &AtomicBool, clear_pending: &AtomicBool) -> bool {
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

    pub(super) fn flush_pending_out(&mut self, out_tx: &SyncSender<WorkerOut>) -> bool {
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

    pub(super) fn maybe_emit_stats(&mut self, out_tx: &SyncSender<WorkerOut>) {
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
            || crate::game::voxel_lod_pregen::PregenStats {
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

    pub(super) fn has_pending_work(&self) -> bool {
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
    pub(super) fn handle_octree_requests(&mut self, keys: &[BrickKey], epoch: u64) {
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
    pub(super) fn sync_near_cave_bricks(&mut self, epoch: u64) {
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

    pub(super) fn tick_request_lifecycle(&mut self, epoch: u64, force: bool) {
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


pub(super) fn handle_cmd(state: &mut WorkerState, cmd: WorkerCmd, epoch: u64) -> bool {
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
        WorkerCmd::Clear => state.clear(),
        WorkerCmd::Shutdown => return true,
    }
    false
}

pub(super) fn worker_main(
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

