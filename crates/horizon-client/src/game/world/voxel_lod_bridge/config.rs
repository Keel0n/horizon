use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use horizon_voxel_lod::{
    BrickKey, BrickMesh, DenseSection, LEVEL_COUNT, ModelMetadataTable, NodeUpdateBatch,
};

use super::materials::MaterialLut;

/// Minimum resident brick cache capacity (double the legacy 4096 cap).
pub(in crate::game) const MIN_DYNAMIC_BRICKS: usize = 8_192;
/// Maximum resident brick cache capacity (matches `MAX_DRAW_CMDS` on the GPU pipeline).
pub(in crate::game) const MAX_DYNAMIC_BRICKS: usize = 65_536;

/// Computes the resident brick cache budget from the user's configured
/// 3D Voxel LOD distance (in chunks) and detected GPU VRAM (in MiB).
///
/// Always stays within [`MIN_DYNAMIC_BRICKS`]..=[`MAX_DYNAMIC_BRICKS`] so small
/// worlds grow well past `4 096` bricks while keeping `NodeCleaner` VRAM
/// pressure eviction active at `80%` of the GPU geometry arena budget.
pub(in crate::game) fn compute_dynamic_brick_budget(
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
pub(super) struct WorkerConfig {
    pub(super) distance_chunks: u32,
    pub(super) pregen_enabled: bool,
    pub(super) max_cached_bricks: usize,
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
pub(super) const CMD_CHANNEL_CAP: usize = 128;
pub(super) const OUT_CHANNEL_CAP: usize = 256;

/// Strict per-frame render-thread limits.
pub(super) const MAX_CHUNKS_ENQUEUED_PER_FRAME: usize = 16;
pub(super) const FRAME_BUDGET: Duration = Duration::from_micros(1000);

/// Worker processing batch sizes per loop tick.
pub(super) const WORKER_PYRAMID_REBUILDS_PER_TICK: usize = 32;
pub(super) const WORKER_MESH_BRICKS_PER_TICK: usize = 64;
pub(super) const WORKER_PREGEN_BATCHES_PER_TICK: usize = 32;

/// Periodic telemetry log interval.
pub(super) const STATS_LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Periodic disk cache flush interval on the worker thread.
pub(super) const STORE_FLUSH_INTERVAL: Duration = Duration::from_secs(5);

/// Periodic request lifecycle maintenance interval on the worker thread.
pub(super) const REQUEST_LIFECYCLE_INTERVAL: Duration = Duration::from_millis(250);

/// Maximum retries for an unservable GPU octree request before parking it until
/// world/center state changes.
pub(super) const MAX_REQUEST_RETRIES: u8 = 3;

/// Chunk-distance movement threshold from the last preload/hydrate center before
/// incrementally hydrating newly-near persisted bricks from the disk store.
pub(super) const RECENTER_HYDRATE_THRESHOLD_CHUNKS: i32 = 8;

/// Maximum Anvil region chunks decoded per worker tick before yielding.
pub(super) const ANVIL_CHUNKS_PER_TICK: usize = 8;

#[derive(Clone, Copy, Debug)]
pub(super) struct PendingRefinement {
    pub(super) started_at: Instant,
    pub(super) retries: u8,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BackoffEntry {
    pub(super) next_retry_at: Instant,
    pub(super) retries: u8,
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
    pub(in crate::game) pregen: crate::game::voxel_lod_pregen::PregenStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WorkerTelemetry {
    pub(super) gpu_by_level: [usize; LEVEL_COUNT],
    pub(super) cached_bricks: usize,
    pub(super) max_cached_bricks: usize,
    pub(super) ingested_chunks: u64,
    pub(super) surface_kept_pct: f32,
    pub(super) cave_openings_inpainted: u64,
    pub(super) anvil_regions_done: u64,
    pub(super) anvil_regions_total: u64,
    pub(super) anvil_active: bool,
    pub(super) dirty_mesh_len: usize,
    pub(super) dirty_pyramid_len: usize,
    pub(super) pending_gpu_uploads: usize,
    pub(super) pregen_inserted: u64,
    pub(super) pregen_duplicates: u64,
    pub(super) hydrated_bricks: u64,
    pub(super) req_accepted: u64,
    pub(super) req_pushed: u64,
    pub(super) req_hydrated: u64,
    pub(super) req_already_complete: u64,
    pub(super) req_pending: usize,
    pub(super) req_deferred: usize,
    pub(super) req_backoff: usize,
    pub(super) req_in_flight: usize,
    pub(super) pregen: crate::game::voxel_lod_pregen::PregenStats,
}

/// Minimum cave visibility radius in chunks: when real chunk `render_distance < 8`,
/// underground `L0` cave bricks (`by < 0`) are hydrated from `.hvxl` and uploaded to GPU
/// within this radius so caves never cut off into void at low render distances.
pub(super) const CAVE_LOD_MIN_RADIUS_CHUNKS: i32 = 8;
/// Hysteresis radius (in chunks) beyond which underground `L0` cave bricks (`by < 0`)
/// are retired from GPU (staying persisted on disk in `.hvxl`).
pub(super) const CAVE_LOD_RETIRE_RADIUS_CHUNKS: i32 = 10;

pub(super) enum WorkerCmd {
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
    Clear,
    Shutdown,
}

pub(super) enum WorkerOut {
    Upsert {
        epoch: u64,
        key: BrickKey,
        mesh_id: u32,
        mesh: Box<BrickMesh>,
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
pub(super) struct DiagLog {
    pub(super) file: std::fs::File,
    pub(super) path: PathBuf,
    pub(super) started_at: Instant,
}

impl DiagLog {
    pub(super) fn open_for_world(world_dir: &std::path::Path) -> Option<Self> {
        if !std::env::var_os("HORIZON_VOXEL_LOD_DIAG").is_some_and(|v| v == "1") {
            return None;
        }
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

    pub(super) fn write_line(&mut self, msg: &str) {
        use std::io::Write as _;
        let secs = self.started_at.elapsed().as_secs_f64();
        let _ = writeln!(self.file, "[+{secs:8.2}s] {msg}");
        let _ = self.file.flush();
    }
}

