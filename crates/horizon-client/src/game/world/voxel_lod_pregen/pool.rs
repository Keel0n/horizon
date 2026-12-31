use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use horizon_voxel_lod::{BRICK_SIZE, BrickKey, SECTION_SIZE};
use horizon_world::worldgen::generator::{GeneratorWorker, OverworldGenerator};

use super::builder::{generate_real_l0_parent_bricks, generate_surface_bricks};
use super::config::{
    MAX_PREGEN_THREADS, PREGEN_OUT_CAP, PregenBatch, PregenConfig, PregenContext, PregenStats,
    PregenTask, equiv_chunks_per_brick, spiral_coords,
};
use super::light_sim::LightSimScratch;

pub(super) struct SharedTaskQueue {
    pub(super) tasks: VecDeque<PregenTask>,
    pub(super) priority_seen: HashSet<(u8, i32, i32)>,
    pub(super) generation: u64,
    pub(super) stopped: bool,
}

pub(super) struct PoolShared {
    pub(super) queue: Mutex<SharedTaskQueue>,
    pub(super) cv: Condvar,
    pub(super) cancel: AtomicBool,
    pub(super) l4_done: AtomicU64,
    pub(super) l3_done: AtomicU64,
    pub(super) l2_done: AtomicU64,
    pub(super) l1_done: AtomicU64,
    pub(super) l0_done: AtomicU64,
    pub(super) tasks_done: AtomicU64,
    pub(super) active_workers: std::sync::atomic::AtomicUsize,
}

/// Low-priority background thread pool executing direct `L4 -> L3 -> L2` surface pregen.
pub(in crate::game) struct PregenPool {
    pub(super) shared: Arc<PoolShared>,
    pub(super) out_rx: Receiver<PregenBatch>,
    pub(super) threads: Vec<JoinHandle<()>>,
    pub(super) generation: u64,
    pub(super) last_center: (i32, i32),
    pub(super) config: PregenConfig,
    pub(super) started_at: Instant,
}

impl PregenPool {
    /// Spawns a bounded background pregen pool (`1..=12` threads by default, leaving
    /// 4 threads for render/server/OS; overrideable via `HORIZON_VOXEL_LOD_THREADS`).
    pub(in crate::game) fn spawn(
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
    pub(in crate::game) fn active_generation(&self) -> u64 {
        self.generation
    }

    /// Rebuilds the spiral task queue when the player moves to a different `L4`
    /// brick or when `radius_chunks` changes.
    pub(in crate::game) fn recenter_or_resize(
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
    pub(in crate::game) fn request_refinement(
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
    pub(in crate::game) fn drain_ready(&self, max_batches: usize) -> Vec<PregenBatch> {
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

    pub(in crate::game) fn has_pending_tasks(&self) -> bool {
        self.shared.queue.lock().is_ok_and(|q| !q.tasks.is_empty())
    }

    pub(in crate::game) fn stats(&self, l0_chunks: u64) -> PregenStats {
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
    pub(in crate::game) fn cancel(&self) {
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

pub(super) fn chunk_to_brick_xz(chunk: (i32, i32), level: u8) -> (i32, i32) {
    let chunks_per_brick = (BRICK_SIZE as i32 / SECTION_SIZE as i32) << level;
    (
        chunk.0.div_euclid(chunks_per_brick),
        chunk.1.div_euclid(chunks_per_brick),
    )
}

/// Distance in chunks from `center_chunk` to the closest corner of a `PregenTask`'s
/// world footprint, used to strictly order pregeneration inside-out around the player.
pub(super) fn task_dist_sq_chunks(task: PregenTask, center_chunk: (i32, i32)) -> i64 {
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

pub(super) fn task_radial_zone(dist_sq_chunks: i64) -> u8 {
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

pub(super) fn build_task_queue(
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
    let mut light_scratch = LightSimScratch::default();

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
            if let Some(real_bricks) = generate_real_l0_parent_bricks(
                &mut worker,
                task.x,
                task.z,
                &ctx,
                &shared.cancel,
                &mut light_scratch,
            ) {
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

