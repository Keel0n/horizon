//! Async background worker bridge connecting `horizon-client` worlds to the
//! GPU-driven `horizon-voxel-lod` 3D brick pyramid renderer.
//!
//! All section surface-shell extraction, `L0..=L4` pyramid downsampling, greedy
//! meshing, disk cache I/O, and background Anvil `.mca` scanning run on a
//! dedicated `horizon-voxel-lod` thread over bounded channels so the render
//! thread never stalls (strict `< 0.5 ms/frame` upload & enqueue budget).

mod anvil;
mod config;
mod extract;
mod materials;
mod worker;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use super::*;
use horizon_voxel_lod::{BrickKey, ModelMetadataTable, SECTION_SIZE};

pub(in crate::game) use config::VoxelLodStats;
pub(super) use config::compute_dynamic_brick_budget;
#[cfg(test)]
pub(super) use config::{MAX_DYNAMIC_BRICKS, MIN_DYNAMIC_BRICKS};
pub(super) use materials::{BlockLodClass, MaterialLut};

use config::{
    CMD_CHANNEL_CAP, FRAME_BUDGET, MAX_CHUNKS_ENQUEUED_PER_FRAME, OUT_CHANNEL_CAP,
    STATS_LOG_INTERVAL, WorkerCmd, WorkerConfig, WorkerOut, WorkerTelemetry,
};
use extract::extract_chunk_sections;
use materials::build_material_lut_off_thread;
use worker::worker_main;

struct BakedAssetsMsg {
    reload_gen: u64,
    classes: Vec<BlockLodClass>,
    lut: Arc<MaterialLut>,
    unique_mat_count: u16,
    state_count: usize,
    bakery: horizon_voxel_lod::ModelBakery,
    model_table: Arc<ModelMetadataTable>,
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
    last_chunks_rev: u64,
    last_live_chunks_pending: usize,
    /// GPU octree requests whose `try_send_cmd` bounced on a full channel;
    /// buffered so `NODE_FLAG_REQUEST_SUBMITTED` is never orphaned on GPU.
    pending_octree_requests: Vec<BrickKey>,
    classes: Vec<BlockLodClass>,
    materials_uploaded: bool,
    models_uploaded: bool,
    model_bake_in_flight: bool,
    model_reload_gen: u64,
    pending_lut: Option<Arc<MaterialLut>>,
    pending_model_table: Option<Arc<ModelMetadataTable>>,
    pending_reemit: bool,
    pending_resync: bool,
    bake_rx: Option<Receiver<BakedAssetsMsg>>,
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
            last_chunks_rev: u64::MAX,
            last_live_chunks_pending: 0,
            pending_octree_requests: Vec::new(),
            classes: Vec::new(),
            materials_uploaded: false,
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
        self.try_send_cmd_returning(cmd).is_ok()
    }

    #[inline]
    fn try_send_cmd_returning(&self, cmd: WorkerCmd) -> std::result::Result<(), WorkerCmd> {
        let Some(tx) = &self.cmd_tx else {
            return Err(cmd);
        };
        let epoch = self.generation.load(Ordering::Acquire);
        match tx.try_send((epoch, cmd)) {
            Ok(()) => {
                self.queue_len.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(TrySendError::Full((_, cmd))) | Err(TrySendError::Disconnected((_, cmd))) => {
                Err(cmd)
            }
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
        self.last_chunks_rev = u64::MAX;
        self.last_live_chunks_pending = 0;
        self.pending_octree_requests.clear();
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

    /// Kicks off non-blocking background construction of the material LUT,
    /// 6-face baked model impostors, and `ModelMetadataTable` on a single
    /// `"voxel-lod-bake"` thread so the main/render thread never stalls on
    /// world entry or resource-pack reload.
    pub(super) fn ensure_assets_async(
        &mut self,
        pack: &PackResources,
        biomes: &horizon_client::biome::Biomes,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        if self.materials_uploaded && self.models_uploaded {
            return;
        }
        if let Some(rx) = self.bake_rx.take() {
            match rx.try_recv() {
                Ok(msg) => {
                    self.model_bake_in_flight = false;
                    if msg.reload_gen == self.model_reload_gen {
                        renderer.upload_voxel_lod_models(&msg.bakery);
                        self.classes = msg.classes;
                        self.materials_uploaded = true;
                        self.models_uploaded = true;
                        self.last_chunks_rev = u64::MAX;
                        if !self.try_send_cmd(WorkerCmd::SetMaterialLut(Arc::clone(&msg.lut))) {
                            self.pending_lut = Some(msg.lut);
                        }
                        if !self.try_send_cmd(WorkerCmd::SetModelTable(Arc::clone(
                            &msg.model_table,
                        ))) {
                            self.pending_model_table = Some(msg.model_table);
                        }
                        if !self.try_send_cmd(WorkerCmd::ReemitAll) {
                            self.pending_reemit = true;
                        }
                        log::info!(
                            "voxel-lod: async baked {} material entries across {} block states + {} deduplicated 6-face models (gen={}) biome_buf_len={}",
                            msg.unique_mat_count,
                            msg.state_count,
                            msg.bakery.model_count(),
                            renderer.voxel_lod_model_generation(),
                            msg.bakery.biome_color_buffer().len(),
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
        let context = Arc::clone(&pack.context);
        let layer_names = Arc::clone(&pack.layer_names);
        let sprite_split = renderer.sprite_split();
        let biome_table =
            horizon_client::gfx::voxel_lod_models::biome_rgb_table_from_biomes(biomes);
        let mut biome_name_to_id = HashMap::new();
        let mut biome_id_to_name = vec![String::new(); 512];
        for id in 0..512u16 {
            let info = biomes.get(id);
            biome_name_to_id.entry(info.name.clone()).or_insert(id);
            biome_id_to_name[id as usize] = info.name.clone();
        }
        let default_biome_id = biomes.id("minecraft:plains").min(511);

        let (tx, rx) = mpsc::sync_channel(1);
        let spawned = thread::Builder::new()
            .name("voxel-lod-bake".into())
            .spawn(move || {
                let (classes, lut, unique_mat_count, state_count) = build_material_lut_off_thread(
                    &assets,
                    &render,
                    &context,
                    &layer_names,
                    sprite_split,
                    biome_name_to_id,
                    biome_id_to_name,
                    default_biome_id,
                );
                let catalog = horizon_client::gfx::voxel_lod_models::bake_models_from_render_assets(
                    &assets.registry,
                    &render,
                    &context.tables,
                    &biome_table,
                );
                let mut max_mat = 0usize;
                for c in &classes {
                    max_mat = max_mat.max(c.mat_id as usize);
                }
                let mut mat_to_model = vec![horizon_voxel_lod::AIR_MODEL_ID; max_mat + 1];
                let mut mat_proxy = vec![horizon_voxel_lod::ProxyParts::EMPTY; max_mat + 1];
                for (state_idx, c) in classes.iter().enumerate() {
                    if c.mat_id == 0 {
                        continue;
                    }
                    if let Some(&model_id) = catalog.state_to_model.get(state_idx)
                        && model_id != horizon_voxel_lod::AIR_MODEL_ID
                        && mat_to_model[c.mat_id as usize] == horizon_voxel_lod::AIR_MODEL_ID
                    {
                        mat_to_model[c.mat_id as usize] = model_id;
                        if let Some(&parts) = catalog.state_proxy.get(state_idx) {
                            mat_proxy[c.mat_id as usize] = parts;
                        }
                    }
                }
                let model_table = Arc::new(
                    ModelMetadataTable::from_bakery(&catalog.bakery)
                        .with_block_map(mat_to_model)
                        .with_proxy_parts(mat_proxy),
                );
                let _ = tx.send(BakedAssetsMsg {
                    reload_gen,
                    classes,
                    lut,
                    unique_mat_count,
                    state_count,
                    bakery: catalog.bakery,
                    model_table,
                });
            });
        if spawned.is_ok() {
            self.bake_rx = Some(rx);
            self.model_bake_in_flight = true;
        } else {
            log::warn!("voxel-lod: failed to spawn background asset-bake thread");
        }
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
        self.ensure_assets_async(pack, biomes, renderer);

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
        if self.materials_uploaded && self.queue_len.load(Ordering::Relaxed) < CMD_CHANNEL_CAP {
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
        // together without checkerboard holes. Skip scanning altogether on steady-state
        // frames where chunk membership hasn't changed and nothing is pending.
        let chunks_rev = world.chunks.membership_revision();
        if self.materials_uploaded
            && self.queue_len.load(Ordering::Relaxed) < CMD_CHANNEL_CAP
            && (chunks_rev != self.last_chunks_rev || self.last_live_chunks_pending > 0)
        {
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
            let pending_before = candidates.len();
            if pending_before > 1 {
                candidates.sort_unstable();
            }

            let mut newly_ingested = 0usize;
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
                    newly_ingested += 1;
                } else {
                    // Bounded command channel full: skip immediately, never block render thread.
                    break;
                }
            }
            self.last_chunks_rev = chunks_rev;
            self.last_live_chunks_pending = pending_before.saturating_sub(newly_ingested);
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
            if let Err(WorkerCmd::OctreeRequests(returned)) =
                self.try_send_cmd_returning(WorkerCmd::OctreeRequests(batch))
            {
                self.pending_octree_requests = returned;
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
                }) => {
                    if epoch == active_epoch {
                        renderer.upsert_voxel_lod_brick_at(key, mesh_id, &mesh);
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

        let live_chunks_pending = self.last_live_chunks_pending;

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
            log::debug!(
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


#[cfg(test)]
mod tests;
