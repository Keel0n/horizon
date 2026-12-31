//! Real-chunk `16^3` section ingestion, bottom-up pyramid dirty propagation,
//! bounded brick caching, and GPU mesh queue coordination.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;

use crate::brick::Brick32;
use crate::coords::{BRICK_SIZE, BrickKey, LEVEL_COUNT, MAX_LEVEL, REGION_SIDE, RegionKey};
use crate::mesh::{
    BrickMesh, BrickNeighbors, ModelMetadataTable, mesh_brick, mesh_brick_with_models,
};
use crate::pyramid::downsample_2x2x2;
use crate::store::VoxelLodStore;
use crate::surface::{
    ChunkEdgeProfile, ChunkSurfaceConfig, EdgeSunlitStrip, SurfaceFilterStats,
    extract_chunk_surface_with_neighbors, extract_surface_shell, extract_surface_shell_with_lava,
};
use crate::voxel::PackedVoxel;

/// Edge length of a standard Minecraft section in blocks.
pub const SECTION_SIZE: usize = 16;

/// Total voxel count in a single `16^3` section.
pub const SECTION_VOLUME: usize = SECTION_SIZE * SECTION_SIZE * SECTION_SIZE;

/// Decoupled read interface for a `16 x 16 x 16` section being ingested into `L0`.
pub trait SectionInput {
    /// Returns the packed voxel at section-local coordinates `(x, y, z)` in `0..16`.
    fn get_voxel(&self, x: usize, y: usize, z: usize) -> PackedVoxel;
}

/// Owned dense `16^3` section buffer implementing [`SectionInput`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseSection {
    voxels: Box<[PackedVoxel; SECTION_VOLUME]>,
}

impl Default for DenseSection {
    fn default() -> Self {
        Self::empty()
    }
}

impl DenseSection {
    /// Creates an all-air section.
    pub fn empty() -> Self {
        Self {
            voxels: Box::new([PackedVoxel::AIR; SECTION_VOLUME]),
        }
    }

    /// Creates a section filled uniformly with `voxel`.
    pub fn filled(voxel: PackedVoxel) -> Self {
        Self {
            voxels: Box::new([voxel; SECTION_VOLUME]),
        }
    }

    /// Sets the voxel at section-local `(x, y, z)`.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: usize, voxel: PackedVoxel) {
        debug_assert!(x < SECTION_SIZE && y < SECTION_SIZE && z < SECTION_SIZE);
        self.voxels[(y << 8) | (z << 4) | x] = voxel;
    }

    /// Reads the voxel at section-local `(x, y, z)`.
    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> PackedVoxel {
        debug_assert!(x < SECTION_SIZE && y < SECTION_SIZE && z < SECTION_SIZE);
        self.voxels[(y << 8) | (z << 4) | x]
    }
}

impl SectionInput for DenseSection {
    #[inline]
    fn get_voxel(&self, x: usize, y: usize, z: usize) -> PackedVoxel {
        self.get(x, y, z)
    }
}

/// Outcome of inserting a pregenerated brick into [`VoxelLodWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PregenInsertResult {
    /// Brand-new pregen brick was stored in RAM, dirtied for disk, and queued for meshing.
    InsertedNew,
    /// Existing brick (at any level, including a partial real `L0`/`L1` brick)
    /// had its completely empty columns filled by pregen, dirtied for disk,
    /// and queued for re-meshing. Existing non-empty columns are preserved.
    MergedIntoExisting,
    /// Brick was absent from RAM and hydrated unmodified from the persistent disk store
    /// (without dirtying the store); caller should ensure it is meshed/uploaded if needed.
    HydratedFromStore,
    /// Brick is already resident in RAM (real, pregen, or previously hydrated); no voxel change.
    AlreadyResident,
    /// Input pregen brick or persisted entry is empty and unusable for rendering.
    Empty,
}

/// Outcome of on-demand hydration of a brick from the persistent disk store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreHydrateResult {
    /// Non-empty brick was loaded from disk into RAM (`dirty_store` untouched).
    Hydrated,
    /// Non-empty brick was already resident in RAM.
    AlreadyResident,
    /// Brick exists (in RAM or on disk) but contains zero non-air voxels.
    Empty,
    /// Brick does not exist in RAM or on disk.
    NotFound,
}

/// Per-level summary returned by store preload / near-belt hydration calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreloadReport {
    /// Total bricks loaded into RAM from disk during this call.
    pub total: usize,
    /// Loaded bricks broken down by pyramid level (`L0..=L4`).
    pub by_level: [usize; LEVEL_COUNT],
}

/// Near-belt radii (in chunks) prioritized during Phase 1 store preload per level.
const PRELOAD_NEAR_RADIUS_CHUNKS: [i64; LEVEL_COUNT] = [16, 48, 96, 192, 512];

/// Phase 1 per-level budget shares (percent, summing to 100) so fine near-player
/// L0/L1 bricks are always loaded ahead of distant L4/L3 horizon tiles.
const PRELOAD_QUOTA_PCT: [usize; LEVEL_COUNT] = [30, 35, 15, 10, 10];

/// Coordinator managing the `L0..=L4` brick cache, optional persistence,
/// bottom-up dirty pyramid rebuilds, and deduplicated mesh upload queue.
pub struct VoxelLodWorld {
    bricks: HashMap<BrickKey, Brick32>,
    access_order: VecDeque<BrickKey>,
    max_cached_bricks: usize,
    center_chunk: (i32, i32),
    store: Option<VoxelLodStore>,
    dirty_store: HashSet<BrickKey>,
    dirty_pyramid: [HashSet<BrickKey>; LEVEL_COUNT],
    dirty_mesh_queue: VecDeque<BrickKey>,
    dirty_mesh_set: HashSet<BrickKey>,
    pregen_bricks: HashSet<BrickKey>,
    hydrated_bricks: HashSet<BrickKey>,
    surface_stats: SurfaceFilterStats,
}

impl VoxelLodWorld {
    /// Creates an in-memory coordinator bounded to `max_cached_bricks`.
    pub fn new(max_cached_bricks: usize) -> Self {
        Self {
            bricks: HashMap::new(),
            access_order: VecDeque::new(),
            max_cached_bricks: max_cached_bricks.max(1),
            center_chunk: (0, 0),
            store: None,
            dirty_store: HashSet::new(),
            dirty_pyramid: Default::default(),
            dirty_mesh_queue: VecDeque::new(),
            dirty_mesh_set: HashSet::new(),
            pregen_bricks: HashSet::new(),
            hydrated_bricks: HashSet::new(),
            surface_stats: SurfaceFilterStats::default(),
        }
    }

    /// Creates a coordinator backed by a persistent [`VoxelLodStore`].
    pub fn with_store(max_cached_bricks: usize, store: VoxelLodStore) -> Self {
        let mut world = Self::new(max_cached_bricks);
        world.store = Some(store);
        world
    }

    /// Returns the number of bricks currently resident in memory.
    #[inline]
    pub fn cached_brick_count(&self) -> usize {
        self.bricks.len()
    }

    /// Returns the configured maximum number of resident bricks in memory.
    #[inline]
    pub fn max_cached_bricks(&self) -> usize {
        self.max_cached_bricks
    }

    /// Updates the maximum number of resident bricks in memory dynamically.
    #[inline]
    pub fn set_max_cached_bricks(&mut self, max_cached_bricks: usize) {
        self.max_cached_bricks = max_cached_bricks.max(1);
    }

    /// Updates the player's current chunk so eviction prefers distant bricks
    /// instead of evicting newly-pregenerated near-player `L0`/`L1` bricks.
    #[inline]
    pub fn set_center_chunk(&mut self, center_chunk: (i32, i32)) {
        self.center_chunk = center_chunk;
    }

    /// Returns the number of bricks queued for greedy meshing / GPU upload.
    #[inline]
    pub fn dirty_mesh_len(&self) -> usize {
        self.dirty_mesh_set.len()
    }

    /// Returns the total number of dirty ancestor bricks awaiting pyramid rebuild.
    pub fn dirty_pyramid_len(&self) -> usize {
        self.dirty_pyramid.iter().map(HashSet::len).sum()
    }

    /// Returns the number of bricks with unflushed writes pending for the disk store.
    #[inline]
    pub fn dirty_store_len(&self) -> usize {
        self.dirty_store.len()
    }

    /// Returns `(hvxl_file_count, total_bytes)` on disk for the attached store, if any.
    #[inline]
    pub fn store_disk_stats(&self) -> Option<(usize, u64)> {
        self.store.as_ref().map(VoxelLodStore::disk_stats)
    }

    /// Returns accumulated surface-shell compression statistics.
    #[inline]
    pub fn surface_stats(&self) -> SurfaceFilterStats {
        self.surface_stats
    }

    /// Iterates over all brick keys currently resident in memory.
    #[inline]
    pub fn cached_keys(&self) -> impl Iterator<Item = BrickKey> + '_ {
        self.bricks.keys().copied()
    }

    /// Returns `true` if `key` holds data inserted or merged by pregeneration.
    #[inline]
    pub fn is_pregen_brick(&self, key: BrickKey) -> bool {
        self.pregen_bricks.contains(&key)
    }

    /// Returns `true` if `key` was hydrated from the persistent disk store.
    #[inline]
    pub fn is_hydrated_brick(&self, key: BrickKey) -> bool {
        self.hydrated_bricks.contains(&key)
    }

    /// Returns `true` if `key` is currently queued for greedy meshing.
    #[inline]
    pub fn is_dirty_mesh(&self, key: BrickKey) -> bool {
        self.dirty_mesh_set.contains(&key)
    }

    /// Explicitly queues `key` for meshing if not already queued, returning `true`
    /// if newly inserted into the dirty mesh queue.
    #[inline]
    pub fn mark_mesh_dirty(&mut self, key: BrickKey) -> bool {
        if self.dirty_mesh_set.insert(key) {
            self.dirty_mesh_queue.push_back(key);
            true
        } else {
            false
        }
    }

    /// Returns counts of currently cached non-empty bricks per pyramid level (`L0..=L4`).
    pub fn cached_counts_by_level(&self) -> [usize; LEVEL_COUNT] {
        let mut counts = [0usize; LEVEL_COUNT];
        for (&key, brick) in &self.bricks {
            if !brick.is_empty() && (key.level as usize) < LEVEL_COUNT {
                counts[key.level as usize] += 1;
            }
        }
        counts
    }

    /// Iterates over all brick keys already populated or merged by pregeneration.
    #[inline]
    pub fn pregen_keys(&self) -> impl Iterator<Item = BrickKey> + '_ {
        self.pregen_bricks.iter().copied()
    }

    /// Returns `(level, bx, bz)` columns that do not need to be regenerated by pregen:
    /// - all `pregen_bricks`,
    /// - all non-empty resident `L0`/`L1` bricks (they are already populated; a late
    ///   pregen arrival may only fill their completely empty columns via merge),
    /// - all resident hydrated `L2..=L4` bricks whose `32x32` footprint has no empty columns
    ///   (preserving partial real-only coarse tiles so pregen can still fill their empty columns).
    pub fn skippable_pregen_columns(&self) -> HashSet<(u8, i32, i32)> {
        let mut cols = HashSet::with_capacity(self.pregen_bricks.len() + self.bricks.len());
        for &k in &self.pregen_bricks {
            cols.insert((k.level, k.x, k.z));
        }
        for (&k, brick) in &self.bricks {
            if brick.is_empty() {
                continue;
            }
            if k.level < 2
                || (self.hydrated_bricks.contains(&k) && !brick.has_any_empty_column())
            {
                cols.insert((k.level, k.x, k.z));
            }
        }
        cols
    }

    /// Hydrates `key` from the persistent disk store into RAM without marking
    /// the store dirty and without overwriting any existing voxel data.
    pub fn hydrate_brick_from_store(&mut self, key: BrickKey) -> StoreHydrateResult {
        if let Some(existing) = self.bricks.get(&key) {
            return if existing.is_empty() {
                StoreHydrateResult::Empty
            } else {
                StoreHydrateResult::AlreadyResident
            };
        }
        let loaded = self
            .store
            .as_mut()
            .and_then(|s| s.get_brick(key).ok().flatten());
        let Some(existing) = loaded else {
            return StoreHydrateResult::NotFound;
        };
        if existing.is_empty() {
            return StoreHydrateResult::Empty;
        }
        let _ = self.insert_cached(key, existing, false);
        self.hydrated_bricks.insert(key);
        StoreHydrateResult::Hydrated
    }

    /// Returns `true` if `key` exists either in memory or in the attached disk store.
    pub fn has_brick_or_stored(&mut self, key: BrickKey) -> bool {
        if self.bricks.contains_key(&key) {
            return true;
        }
        self.store
            .as_mut()
            .is_some_and(|s| s.contains_brick(key).unwrap_or(false))
    }

    /// Inspects child-level (`parent.level - 1`) coverage under `parent` without
    /// decompressing `.hvxl` payloads.
    ///
    /// Returns `(populated_cols_4bit, direct_octants_8bit)`:
    /// - `populated_cols_4bit`: bit `(oz << 1) | ox` is set if any non-empty brick
    ///   (at any vertical slice `cy in -4..=12`) exists in RAM or disk store for
    ///   that child column.
    /// - `direct_octants_8bit`: bit `(oy << 2) | (oz << 1) | ox` is set if the
    ///   exact direct child octant exists and is non-empty in RAM or disk store.
    pub fn inspect_parent_children(&mut self, parent: BrickKey) -> (u8, u8) {
        if parent.level == 0 {
            return (0, 0);
        }
        let child_level = parent.level - 1;
        let mut populated_cols = 0u8;
        let mut direct_octants = 0u8;

        for oy in 0..2 {
            let cy = parent.y * 2 + oy;
            for oz in 0..2 {
                let cz = parent.z * 2 + oz;
                for ox in 0..2 {
                    let cx = parent.x * 2 + ox;
                    let ck = BrickKey::new(child_level, cx, cy, cz);
                    let exists = match self.bricks.get(&ck) {
                        Some(b) => !b.is_empty(),
                        None => self
                            .store
                            .as_mut()
                            .is_some_and(|s| s.contains_non_empty_brick(ck).unwrap_or(false)),
                    };
                    if exists {
                        let q = ((oz as u8) << 1) | (ox as u8);
                        let oct = ((oy as u8) << 2) | q;
                        populated_cols |= 1u8 << q;
                        direct_octants |= 1u8 << oct;
                    }
                }
            }
        }

        for oz in 0..2 {
            let cz = parent.z * 2 + oz;
            for ox in 0..2 {
                let q = ((oz as u8) << 1) | (ox as u8);
                if (populated_cols & (1u8 << q)) != 0 {
                    continue;
                }
                let cx = parent.x * 2 + ox;
                for cy in -4..=12 {
                    if cy == parent.y * 2 || cy == parent.y * 2 + 1 {
                        continue;
                    }
                    let sk = BrickKey::new(child_level, cx, cy, cz);
                    let exists = match self.bricks.get(&sk) {
                        Some(b) => !b.is_empty(),
                        None => {
                            self.pregen_bricks.contains(&sk)
                                || self
                                    .store
                                    .as_mut()
                                    .is_some_and(|s| {
                                        s.contains_non_empty_brick(sk).unwrap_or(false)
                                    })
                        }
                    };
                    if exists {
                        populated_cols |= 1u8 << q;
                        break;
                    }
                }
            }
        }

        (populated_cols, direct_octants)
    }

    /// Bitmask `[u32; 32]` (`1 << x` in `mask[z]`) of `(x, z)` columns already
    /// populated by real (non-pregen) voxels in any resident vertical sibling brick
    /// `(level, bx, other_by, bz)`. Prevents late pregen arrivals from backfilling
    /// buried ghost terrain/water into `by = 0` underneath a real `by = 1` seabed.
    fn real_column_mask(&self, level: u8, bx: i32, bz: i32) -> [u32; BRICK_SIZE] {
        let mut mask = [0u32; BRICK_SIZE];
        for other_by in -4..=12 {
            let ok = BrickKey::new(level, bx, other_by, bz);
            if self.pregen_bricks.contains(&ok) {
                continue;
            }
            let Some(ob) = self.bricks.get(&ok) else {
                continue;
            };
            if ob.is_empty() {
                continue;
            }
            for (z, row) in mask.iter_mut().enumerate() {
                if *row == u32::MAX {
                    continue;
                }
                for x in 0..BRICK_SIZE {
                    let bit = 1u32 << x;
                    if (*row & bit) == 0 && (0..BRICK_SIZE).any(|y| ob.get(x, y, z).is_non_empty())
                    {
                        *row |= bit;
                    }
                }
            }
        }
        mask
    }

    /// Fills **only** completely empty columns of an existing brick at any level
    /// from `pregen`, strictly preserving every column that already contains a
    /// non-empty voxel (in this brick or any vertical real sibling brick). This lets
    /// accurate `L0`/`L1` pregen backfill partially populated real bricks without
    /// mixing pregen voxels into real columns.
    ///
    /// Returns `true` if at least one voxel was filled and the brick was queued
    /// for re-meshing; filling `L0` columns also marks their pyramid ancestors dirty.
    pub fn merge_pregen_into_empty(&mut self, key: BrickKey, pregen: Brick32) -> bool {
        if pregen.is_empty() {
            return false;
        }
        if !self.bricks.contains_key(&key) {
            let loaded = self
                .store
                .as_mut()
                .and_then(|s| s.get_brick(key).ok().flatten());
            let Some(existing) = loaded else {
                return false;
            };
            let _ = self.insert_cached(key, existing, false);
        }
        let vertical_real = self.real_column_mask(key.level, key.x, key.z);
        let Some(existing) = self.bricks.get_mut(&key) else {
            return false;
        };
        let mut any_filled = false;
        for (z, &vrow) in vertical_real.iter().enumerate() {
            for x in 0..BRICK_SIZE {
                if (vrow & (1u32 << x)) != 0 {
                    continue;
                }
                let col_has_real = (0..BRICK_SIZE).any(|y| existing.get(x, y, z).is_non_empty());
                if col_has_real {
                    continue;
                }
                for y in 0..BRICK_SIZE {
                    let v = pregen.get(x, y, z);
                    if v.is_non_empty() {
                        existing.set(x, y, z, v);
                        any_filled = true;
                    }
                }
            }
        }
        if any_filled {
            existing.compact();
            self.pregen_bricks.insert(key);
            self.dirty_store.insert(key);
            self.touch_access(key);
            self.enqueue_mesh_dirty(key);
            self.enqueue_neighbors_mesh_dirty(key);
            self.mark_ancestors_dirty(key);
            true
        } else {
            false
        }
    }

    /// Inserts a pregeneration brick (`L0`..=`L4`) with explicit outcome
    /// classification so callers can distinguish fresh pregen inserts, partial
    /// merges, disk-store hydrations, already-resident bricks, and empty data.
    ///
    /// Never overwrites real `L0`/`.mca`/live-chunk voxels, never dirties the disk
    /// store when hydrating an unmodified persisted brick, and does **not** mark
    /// persisted bricks as `pregen_bricks` unless `merge_pregen_into_empty` actually
    /// fills empty columns.
    pub fn insert_pregen_brick(&mut self, key: BrickKey, mut brick: Brick32) -> PregenInsertResult {
        if brick.is_empty() {
            return PregenInsertResult::Empty;
        }
        if self.bricks.contains_key(&key) {
            if self.pregen_bricks.contains(&key) {
                return PregenInsertResult::AlreadyResident;
            }
            if self.merge_pregen_into_empty(key, brick) {
                return PregenInsertResult::MergedIntoExisting;
            }
            return PregenInsertResult::AlreadyResident;
        }
        let stored = self
            .store
            .as_mut()
            .and_then(|s| s.get_brick(key).ok().flatten());
        if let Some(existing) = stored {
            if existing.is_empty() {
                let _ = self.insert_cached(key, existing, false);
                if self.merge_pregen_into_empty(key, brick) {
                    return PregenInsertResult::MergedIntoExisting;
                }
                return PregenInsertResult::Empty;
            }
            let _ = self.insert_cached(key, existing, false);
            self.hydrated_bricks.insert(key);
            if !self.pregen_bricks.contains(&key) && self.merge_pregen_into_empty(key, brick) {
                return PregenInsertResult::MergedIntoExisting;
            }
            return PregenInsertResult::HydratedFromStore;
        }

        let vertical_real = self.real_column_mask(key.level, key.x, key.z);
        if vertical_real.iter().any(|&r| r != 0) {
            for (z, &vrow) in vertical_real.iter().enumerate() {
                if vrow == 0 {
                    continue;
                }
                for x in 0..BRICK_SIZE {
                    if (vrow & (1u32 << x)) != 0 {
                        for y in 0..BRICK_SIZE {
                            brick.set(x, y, z, PackedVoxel::AIR);
                        }
                    }
                }
            }
            if brick.is_empty() {
                return PregenInsertResult::AlreadyResident;
            }
        }

        brick.compact();
        let _ = self.insert_cached(key, brick, true);
        self.pregen_bricks.insert(key);
        self.hydrated_bricks.remove(&key);
        self.enqueue_mesh_dirty(key);
        self.enqueue_neighbors_mesh_dirty(key);
        PregenInsertResult::InsertedNew
    }

    /// Inserts a pregeneration brick if `key` is absent from memory and disk,
    /// or merges it into **completely empty columns only** of an existing
    /// partial brick at any level so unvisited octants never leave sky cutouts.
    ///
    /// Returns `true` only when new voxel data was inserted or merged.
    pub fn insert_pregen_brick_if_absent(&mut self, key: BrickKey, brick: Brick32) -> bool {
        matches!(
            self.insert_pregen_brick(key, brick),
            PregenInsertResult::InsertedNew | PregenInsertResult::MergedIntoExisting
        )
    }

    fn enqueue_neighbors_mesh_dirty(&mut self, key: BrickKey) {
        let neighbors = [
            BrickKey::new(key.level, key.x - 1, key.y, key.z),
            BrickKey::new(key.level, key.x + 1, key.y, key.z),
            BrickKey::new(key.level, key.x, key.y - 1, key.z),
            BrickKey::new(key.level, key.x, key.y + 1, key.z),
            BrickKey::new(key.level, key.x, key.y, key.z - 1),
            BrickKey::new(key.level, key.x, key.y, key.z + 1),
        ];
        for n in neighbors {
            if self.bricks.contains_key(&n) {
                self.enqueue_mesh_dirty(n);
            }
        }
    }

    /// Applies [`extract_surface_shell`] to `section`, records compression stats,
    /// and ingests the filtered section into its `L0` brick.
    pub fn ingest_section_surface<S: SectionInput + ?Sized>(
        &mut self,
        chunk_x: i32,
        section_y: i32,
        chunk_z: i32,
        section: &S,
    ) -> SurfaceFilterStats {
        let (shell, stats) = extract_surface_shell(section);
        self.surface_stats.merge(stats);
        self.ingest_section(chunk_x, section_y, chunk_z, &shell);
        stats
    }

    /// Applies [`extract_surface_shell_with_lava`] to `section`, records compression stats,
    /// and ingests the filtered section into its `L0` brick.
    pub fn ingest_section_surface_with_lava<S, F>(
        &mut self,
        chunk_x: i32,
        section_y: i32,
        chunk_z: i32,
        section: &S,
        is_lava: F,
    ) -> SurfaceFilterStats
    where
        S: SectionInput + ?Sized,
        F: Fn(PackedVoxel) -> bool,
    {
        let (shell, stats) = extract_surface_shell_with_lava(section, is_lava);
        self.surface_stats.merge(stats);
        self.ingest_section(chunk_x, section_y, chunk_z, &shell);
        stats
    }

    /// Applies full-chunk top-down surface extraction and cave-opening inpainting
    /// to `sections`, records compression stats, and ingests only non-empty
    /// filtered sections into `L0`.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_chunk_surface<FWater, FLava, FVeg>(
        &mut self,
        chunk_x: i32,
        chunk_z: i32,
        sections: &[(i32, DenseSection)],
        config: ChunkSurfaceConfig,
        is_water: FWater,
        is_lava: FLava,
        is_vegetation: FVeg,
    ) -> SurfaceFilterStats
    where
        FWater: Fn(PackedVoxel) -> bool,
        FLava: Fn(PackedVoxel) -> bool,
        FVeg: Fn(PackedVoxel) -> bool,
    {
        self.ingest_chunk_surface_with_skirt(
            chunk_x,
            chunk_z,
            sections,
            config,
            is_water,
            is_lava,
            is_vegetation,
            |v| v,
        )
    }

    /// Applies full-chunk top-down surface extraction with a subsurface
    /// `skirt_voxel` fallback (preventing stacked grass sides on cliff skirts).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_chunk_surface_with_skirt<FWater, FLava, FVeg, FSkirt>(
        &mut self,
        chunk_x: i32,
        chunk_z: i32,
        sections: &[(i32, DenseSection)],
        config: ChunkSurfaceConfig,
        is_water: FWater,
        is_lava: FLava,
        is_vegetation: FVeg,
        skirt_voxel: FSkirt,
    ) -> SurfaceFilterStats
    where
        FWater: Fn(PackedVoxel) -> bool,
        FLava: Fn(PackedVoxel) -> bool,
        FVeg: Fn(PackedVoxel) -> bool,
        FSkirt: Fn(PackedVoxel) -> PackedVoxel,
    {
        let (stats, _edges) = self.ingest_chunk_surface_with_neighbors(
            chunk_x,
            chunk_z,
            sections,
            config,
            [None, None, None, None],
            is_water,
            is_lava,
            is_vegetation,
            skirt_voxel,
        );
        stats
    }

    /// Applies full-chunk top-down surface extraction using optional adjacent-chunk
    /// sunlit edge profiles (`[NegX, PosX, NegZ, PosZ]`) and returns this chunk's
    /// [`ChunkEdgeProfile`] for order-independent cross-chunk seam sealing.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_chunk_surface_with_neighbors<FWater, FLava, FVeg, FSkirt>(
        &mut self,
        chunk_x: i32,
        chunk_z: i32,
        sections: &[(i32, DenseSection)],
        config: ChunkSurfaceConfig,
        neighbors: [Option<&EdgeSunlitStrip>; 4],
        is_water: FWater,
        is_lava: FLava,
        is_vegetation: FVeg,
        skirt_voxel: FSkirt,
    ) -> (SurfaceFilterStats, ChunkEdgeProfile)
    where
        FWater: Fn(PackedVoxel) -> bool,
        FLava: Fn(PackedVoxel) -> bool,
        FVeg: Fn(PackedVoxel) -> bool,
        FSkirt: Fn(PackedVoxel) -> PackedVoxel,
    {
        let (filtered, stats, edge_profile) = extract_chunk_surface_with_neighbors(
            sections,
            config,
            neighbors,
            is_water,
            is_lava,
            is_vegetation,
            skirt_voxel,
        );
        self.surface_stats.merge(stats);
        let kept_sections: HashSet<i32> = filtered.iter().map(|(sy, _)| *sy).collect();
        for (section_y, sec) in &filtered {
            self.ingest_section(chunk_x, *section_y, chunk_z, sec);
        }
        // Clear any input sections stripped completely to empty so stale cached L0 octants
        // (e.g. from legacy per-section shells or reloads) are removed cleanly.
        for &(section_y, _) in sections {
            if !kept_sections.contains(&section_y) {
                self.clear_section_if_present(chunk_x, section_y, chunk_z);
            }
        }
        (stats, edge_profile)
    }

    /// Patches previously stripped empty `L0` cells (e.g. deferred cross-chunk cliff
    /// walls or dark boundary caps), batching compaction, store dirtying, meshing,
    /// and ancestor pyramid rebuilds per touched brick.
    pub fn patch_empty_world_blocks(&mut self, patches: &[(i32, i32, i32, PackedVoxel)]) -> usize {
        if patches.is_empty() {
            return 0;
        }
        let mut by_brick: HashMap<BrickKey, Vec<(usize, usize, usize, PackedVoxel)>> =
            HashMap::new();
        for &(wx, wy, wz, v) in patches {
            if v.is_air() {
                continue;
            }
            let key = BrickKey::from_world_block(0, wx, wy, wz);
            let local = key.local_voxel_for_block(wx, wy, wz);
            by_brick
                .entry(key)
                .or_default()
                .push((local.0, local.1, local.2, v));
        }

        let last = BRICK_SIZE - 1;
        let mut patched = 0usize;
        for (key, list) in by_brick {
            if !self.bricks.contains_key(&key)
                && let Some(store) = self.store.as_mut()
                && let Ok(Some(loaded)) = store.get_brick(key)
            {
                let _ = self.insert_cached(key, loaded, false);
            }
            let brick = self.bricks.entry(key).or_insert_with(Brick32::empty);
            let mut changed = false;
            let mut t = [false; 6];
            for (lx, ly, lz, v) in list {
                if brick.get(lx, ly, lz).is_air() {
                    brick.set(lx, ly, lz, v);
                    changed = true;
                    patched += 1;
                    if lx == 0 {
                        t[0] = true;
                    } else if lx == last {
                        t[1] = true;
                    }
                    if ly == 0 {
                        t[2] = true;
                    } else if ly == last {
                        t[3] = true;
                    }
                    if lz == 0 {
                        t[4] = true;
                    } else if lz == last {
                        t[5] = true;
                    }
                }
            }
            if changed {
                brick.compact();
                self.pregen_bricks.remove(&key);
                self.hydrated_bricks.remove(&key);
                self.dirty_store.insert(key);
                self.enqueue_mesh_dirty(key);
                let offsets = [
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                ];
                for (i, (dx, dy, dz)) in offsets.into_iter().enumerate() {
                    if t[i] {
                        self.enqueue_mesh_dirty(BrickKey::new(
                            0,
                            key.x + dx,
                            key.y + dy,
                            key.z + dz,
                        ));
                    }
                }
                self.mark_ancestors_dirty(key);
                self.touch_access(key);
            }
        }
        if patched > 0 {
            let _ = self.evict_if_needed();
        }
        patched
    }

    fn clear_section_if_present(&mut self, chunk_x: i32, section_y: i32, chunk_z: i32) {
        let key = BrickKey::new(
            0,
            chunk_x.div_euclid(2),
            section_y.div_euclid(2),
            chunk_z.div_euclid(2),
        );
        if !self.bricks.contains_key(&key) {
            if let Some(store) = self.store.as_mut()
                && let Ok(Some(loaded)) = store.get_brick(key)
            {
                let _ = self.insert_cached(key, loaded, false);
            } else {
                return;
            }
        }
        let empty = DenseSection::empty();
        self.ingest_section(chunk_x, section_y, chunk_z, &empty);
    }

    /// Returns a reference to a brick if it is resident in memory.
    #[inline]
    pub fn get_brick(&self, key: BrickKey) -> Option<&Brick32> {
        self.bricks.get(&key)
    }

    /// Returns a brick from memory or loads it from the attached [`VoxelLodStore`].
    pub fn get_or_load_brick(&mut self, key: BrickKey) -> io::Result<Option<&Brick32>> {
        if self.bricks.contains_key(&key) {
            return Ok(self.bricks.get(&key));
        }
        let Some(store) = self.store.as_mut() else {
            return Ok(None);
        };
        let Some(brick) = store.get_brick(key)? else {
            return Ok(None);
        };
        self.insert_cached(key, brick, false)?;
        Ok(self.bricks.get(&key))
    }

    /// Ingests a `16^3` section at `(chunk_x, section_y, chunk_z)` into its `L0` brick.
    ///
    /// Negative coordinates are mapped cleanly via Euclidean division so each `32^3`
    /// `L0` brick owns exactly `2x2x2` sections.
    pub fn ingest_section<S: SectionInput + ?Sized>(
        &mut self,
        chunk_x: i32,
        section_y: i32,
        chunk_z: i32,
        section: &S,
    ) {
        let key = BrickKey::new(
            0,
            chunk_x.div_euclid(2),
            section_y.div_euclid(2),
            chunk_z.div_euclid(2),
        );
        let ox = chunk_x.rem_euclid(2) as usize * SECTION_SIZE;
        let oy = section_y.rem_euclid(2) as usize * SECTION_SIZE;
        let oz = chunk_z.rem_euclid(2) as usize * SECTION_SIZE;

        // If brick isn't in memory yet, try hydrating from store before patching its octant.
        if !self.bricks.contains_key(&key)
            && let Some(store) = self.store.as_mut()
            && let Ok(Some(loaded)) = store.get_brick(key)
        {
            let _ = self.insert_cached(key, loaded, false);
        }

        let brick = self.bricks.entry(key).or_insert_with(Brick32::empty);
        let mut changed = false;
        let mut touched_neg_x = false;
        let mut touched_pos_x = false;
        let mut touched_neg_y = false;
        let mut touched_pos_y = false;
        let mut touched_neg_z = false;
        let mut touched_pos_z = false;

        let last = BRICK_SIZE - 1;
        for ly in 0..SECTION_SIZE {
            let y = oy + ly;
            for lz in 0..SECTION_SIZE {
                let z = oz + lz;
                for lx in 0..SECTION_SIZE {
                    let x = ox + lx;
                    let v = section.get_voxel(lx, ly, lz);
                    if brick.get(x, y, z) != v {
                        brick.set(x, y, z, v);
                        changed = true;
                        if x == 0 {
                            touched_neg_x = true;
                        } else if x == last {
                            touched_pos_x = true;
                        }
                        if y == 0 {
                            touched_neg_y = true;
                        } else if y == last {
                            touched_pos_y = true;
                        }
                        if z == 0 {
                            touched_neg_z = true;
                        } else if z == last {
                            touched_pos_z = true;
                        }
                    }
                }
            }
        }

        if changed {
            brick.compact();
            self.pregen_bricks.remove(&key);
            self.hydrated_bricks.remove(&key);
            self.dirty_store.insert(key);
            self.enqueue_mesh_dirty(key);
            if touched_neg_x {
                self.enqueue_mesh_dirty(BrickKey::new(0, key.x - 1, key.y, key.z));
            }
            if touched_pos_x {
                self.enqueue_mesh_dirty(BrickKey::new(0, key.x + 1, key.y, key.z));
            }
            if touched_neg_y {
                self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y - 1, key.z));
            }
            if touched_pos_y {
                self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y + 1, key.z));
            }
            if touched_neg_z {
                self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y, key.z - 1));
            }
            if touched_pos_z {
                self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y, key.z + 1));
            }
            self.mark_ancestors_dirty(key);
        }

        self.touch_access(key);
        let _ = self.evict_if_needed();
    }

    /// Updates a single world block in `L0`, marking neighbors dirty if on a brick border.
    pub fn set_world_block(&mut self, wx: i32, wy: i32, wz: i32, voxel: PackedVoxel) {
        let key = BrickKey::from_world_block(0, wx, wy, wz);
        let (lx, ly, lz) = key.local_voxel_for_block(wx, wy, wz);

        if !self.bricks.contains_key(&key)
            && let Some(store) = self.store.as_mut()
            && let Ok(Some(loaded)) = store.get_brick(key)
        {
            let _ = self.insert_cached(key, loaded, false);
        }

        let brick = self.bricks.entry(key).or_insert_with(Brick32::empty);

        if brick.get(lx, ly, lz) == voxel {
            self.touch_access(key);
            let _ = self.evict_if_needed();
            return;
        }
        brick.set(lx, ly, lz, voxel);
        self.touch_access(key);
        self.dirty_store.insert(key);
        self.enqueue_mesh_dirty(key);

        let last = BRICK_SIZE - 1;
        if lx == 0 {
            self.enqueue_mesh_dirty(BrickKey::new(0, key.x - 1, key.y, key.z));
        } else if lx == last {
            self.enqueue_mesh_dirty(BrickKey::new(0, key.x + 1, key.y, key.z));
        }
        if ly == 0 {
            self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y - 1, key.z));
        } else if ly == last {
            self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y + 1, key.z));
        }
        if lz == 0 {
            self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y, key.z - 1));
        } else if lz == last {
            self.enqueue_mesh_dirty(BrickKey::new(0, key.x, key.y, key.z + 1));
        }

        self.mark_ancestors_dirty(key);
        let _ = self.evict_if_needed();
    }

    /// Rebuilds up to `max_bricks` dirty pyramid nodes strictly bottom-up (`L1 -> L4`).
    ///
    /// Returns the list of rebuilt brick keys.
    pub fn rebuild_dirty(&mut self, max_bricks: usize) -> Vec<BrickKey> {
        let mut rebuilt = Vec::new();
        if max_bricks == 0 {
            return rebuilt;
        }

        for level in 1..=MAX_LEVEL as usize {
            while rebuilt.len() < max_bricks {
                let Some(&key) = self.dirty_pyramid[level].iter().next() else {
                    break;
                };
                self.dirty_pyramid[level].remove(&key);

                let Some(child_keys) = key.children() else {
                    continue;
                };
                // Hydrate evicted children transiently from disk without perturbing the cache.
                // When downsampling `L0 -> L1`, skip strictly underground cave bricks
                // (`ck.y < 0`, i.e. `y < 0`) so `L1..L4` stay surface-only and lightweight.
                let mut store_loaded: [Option<Brick32>; 8] = Default::default();
                if let Some(store) = self.store.as_mut() {
                    for (i, &ck) in child_keys.iter().enumerate() {
                        if level == 1 && ck.y < 0 {
                            continue;
                        }
                        if !self.bricks.contains_key(&ck)
                            && let Ok(Some(loaded)) = store.get_brick(ck)
                        {
                            store_loaded[i] = Some(loaded);
                        }
                    }
                }
                let children: [Option<&Brick32>; 8] = std::array::from_fn(|i| {
                    let ck = child_keys[i];
                    if level == 1 && ck.y < 0 {
                        return None;
                    }
                    self.bricks.get(&ck).or(store_loaded[i].as_ref())
                });
                let merged = downsample_2x2x2(children);

                if self.pregen_bricks.contains(&key)
                    && let Some(existing) = self.bricks.get(&key)
                {
                    // Coarse pregen bricks cover full tiles (e.g. 512x512 at L4) even when
                    // only a few real L0 chunks are loaded inside them. Patch only the
                    // populated columns from real children so unvisited octants stay filled.
                    let mut patched = existing.clone();
                    let mut any_change = false;
                    for (oct, child_opt) in children.iter().enumerate() {
                        if child_opt.is_none() {
                            continue;
                        }
                        let ox = (oct & 1) * 16;
                        let oz = ((oct >> 1) & 1) * 16;
                        let oy = ((oct >> 2) & 1) * 16;
                        for lz in 0..16 {
                            let z = oz + lz;
                            for lx in 0..16 {
                                let x = ox + lx;
                                let col_has_real =
                                    (0..16).any(|ly| merged.get(x, oy + ly, z).is_non_empty());
                                if !col_has_real {
                                    continue;
                                }
                                for ly in 0..16 {
                                    let y = oy + ly;
                                    let v = merged.get(x, y, z);
                                    if patched.get(x, y, z) != v {
                                        patched.set(x, y, z, v);
                                        any_change = true;
                                    }
                                }
                            }
                        }
                    }
                    if any_change {
                        patched.compact();
                        let _ = self.insert_cached(key, patched, true);
                        self.enqueue_mesh_dirty(key);
                    }
                } else if merged.is_empty() {
                    if self.bricks.remove(&key).is_some() {
                        self.remove_access(key);
                    }
                    self.pregen_bricks.remove(&key);
                    self.dirty_store.insert(key);
                    self.enqueue_mesh_dirty(key);
                } else {
                    self.pregen_bricks.remove(&key);
                    let _ = self.insert_cached(key, merged, true);
                    self.enqueue_mesh_dirty(key);
                }

                if let Some(parent) = key.parent() {
                    self.dirty_pyramid[parent.level as usize].insert(parent);
                }

                rebuilt.push(key);
            }
            if rebuilt.len() >= max_bricks {
                break;
            }
        }

        rebuilt
    }

    /// Looks up `key` and its 6 face-adjacent neighbors and runs the greedy mesher.
    pub fn mesh_brick(&self, key: BrickKey) -> Option<BrickMesh> {
        let brick = self.bricks.get(&key)?;
        let neighbors = BrickNeighbors {
            pos_x: self
                .bricks
                .get(&BrickKey::new(key.level, key.x + 1, key.y, key.z)),
            neg_x: self
                .bricks
                .get(&BrickKey::new(key.level, key.x - 1, key.y, key.z)),
            pos_y: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y + 1, key.z)),
            neg_y: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y - 1, key.z)),
            pos_z: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y, key.z + 1)),
            neg_z: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y, key.z - 1)),
        };
        Some(mesh_brick(brick, neighbors))
    }

    /// Looks up `key` and its 6 face-adjacent neighbors and runs the greedy mesher
    /// using baked Stage 1 [`ModelMetadataTable`] metadata.
    pub fn mesh_brick_with_models(
        &self,
        key: BrickKey,
        models: &ModelMetadataTable,
    ) -> Option<BrickMesh> {
        let brick = self.bricks.get(&key)?;
        let neighbors = BrickNeighbors {
            pos_x: self
                .bricks
                .get(&BrickKey::new(key.level, key.x + 1, key.y, key.z)),
            neg_x: self
                .bricks
                .get(&BrickKey::new(key.level, key.x - 1, key.y, key.z)),
            pos_y: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y + 1, key.z)),
            neg_y: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y - 1, key.z)),
            pos_z: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y, key.z + 1)),
            neg_z: self
                .bricks
                .get(&BrickKey::new(key.level, key.x, key.y, key.z - 1)),
        };
        Some(mesh_brick_with_models(brick, neighbors, models))
    }

    /// Drains up to `max_count` dirty brick keys queued for meshing / GPU upload.
    pub fn take_dirty_mesh(&mut self, max_count: usize) -> Vec<BrickKey> {
        let mut out = Vec::with_capacity(max_count.min(self.dirty_mesh_set.len()));
        while out.len() < max_count {
            let Some(key) = self.dirty_mesh_queue.pop_front() else {
                break;
            };
            if self.dirty_mesh_set.remove(&key) {
                out.push(key);
            }
        }
        out
    }

    /// Drains up to `max_count` dirty brick keys prioritized **nearest-first**
    /// around `center_chunk` (breaking ties by finer LOD level first) so bricks
    /// right in front of the player are meshed and uploaded ahead of distant horizon tiles.
    pub fn take_dirty_mesh_nearest(
        &mut self,
        max_count: usize,
        center_chunk: (i32, i32),
    ) -> Vec<BrickKey> {
        if self.dirty_mesh_set.len() <= max_count {
            return self.take_dirty_mesh(max_count);
        }
        let cx_blocks = i64::from(center_chunk.0) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);
        let cz_blocks = i64::from(center_chunk.1) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);
        let brick_dist_sq = |key: BrickKey| -> i64 {
            let aabb = key.world_aabb();
            let px = cx_blocks.clamp(aabb.min[0], aabb.max[0]);
            let pz = cz_blocks.clamp(aabb.min[2], aabb.max[2]);
            let dx = px - cx_blocks;
            let dz = pz - cz_blocks;
            dx * dx + dz * dz
        };

        let mut vec: Vec<BrickKey> = self
            .dirty_mesh_queue
            .drain(..)
            .filter(|k| self.dirty_mesh_set.contains(k))
            .collect();
        vec.sort_unstable_by_key(|&k| (brick_dist_sq(k), k.level));
        let take = max_count.min(vec.len());
        let mut out = Vec::with_capacity(take);
        for key in vec.drain(..take) {
            self.dirty_mesh_set.remove(&key);
            out.push(key);
        }
        self.dirty_mesh_queue.extend(vec);
        out
    }

    /// Preloads existing cached bricks from the attached [`VoxelLodStore`]
    /// prioritized by frame utility around `center_chunk`, queuing them for
    /// meshing without marking them dirty on disk. Returns the number of bricks loaded.
    pub fn preload_from_store(&mut self, center_chunk: (i32, i32), max_bricks: usize) -> usize {
        self.preload_from_store_report(center_chunk, max_bricks)
            .total
    }

    /// Two-phase utility-prioritized preload from the attached [`VoxelLodStore`]:
    ///
    /// - **Phase 1 (Near-Belt Fine-First with Per-Level Quotas):** loads `L0 -> L1 -> L2 -> L3 -> L4`
    ///   within each level's near radius around `center_chunk` up to its quota share so near-player
    ///   `L0`/`L1` details right outside the real-chunk border are never starved by global `L4`/`L3`.
    /// - **Phase 2 (Projected Angular Utility Fill):** spends any remaining budget on regions ordered
    ///   by normalized squared distance `dist_sq / brick_world_size^2` (inverse projected screen area,
    ///   tie-breaking fine-first) so closer detailed bricks beat far-away coarse tiles.
    pub fn preload_from_store_report(
        &mut self,
        center_chunk: (i32, i32),
        max_bricks: usize,
    ) -> PreloadReport {
        let mut report = PreloadReport::default();
        if self.store.is_none() {
            return report;
        }
        let cap = max_bricks.min(self.max_cached_bricks);
        if cap == 0 {
            return report;
        }
        self.center_chunk = center_chunk;
        let regions = self
            .store
            .as_ref()
            .map(VoxelLodStore::list_region_keys)
            .unwrap_or_default();
        if regions.is_empty() {
            return report;
        }
        let cx_blocks =
            i64::from(center_chunk.0) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);
        let cz_blocks =
            i64::from(center_chunk.1) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);

        let mut by_level_regions: [Vec<RegionKey>; LEVEL_COUNT] = Default::default();
        for rk in regions {
            if (rk.level as usize) < LEVEL_COUNT {
                by_level_regions[rk.level as usize].push(rk);
            }
        }

        // Phase 1: guaranteed near-belt fine-first loading per level (L0 -> L4).
        for level in 0..LEVEL_COUNT {
            if report.total >= cap {
                break;
            }
            let quota = ((cap * PRELOAD_QUOTA_PCT[level]).div_ceil(100)).min(cap - report.total);
            if quota == 0 {
                continue;
            }
            let radius_blocks = PRELOAD_NEAR_RADIUS_CHUNKS[level] * SECTION_SIZE as i64;
            let radius_sq = radius_blocks * radius_blocks;

            let mut near_regions: Vec<(i64, RegionKey)> = by_level_regions[level]
                .iter()
                .copied()
                .filter_map(|rk| {
                    let d2 = region_dist_sq_blocks(rk, cx_blocks, cz_blocks);
                    (d2 <= radius_sq).then_some((d2, rk))
                })
                .collect();
            near_regions.sort_unstable_by_key(|&(d2, rk)| (d2, rk.x, rk.z));

            let mut level_loaded = 0usize;
            for (_, rk) in near_regions {
                if level_loaded >= quota || report.total >= cap {
                    break;
                }
                let Ok(mut bricks) = self
                    .store
                    .as_mut()
                    .expect("store checked")
                    .load_region_bricks(rk)
                else {
                    continue;
                };
                bricks.retain(|(k, b)| {
                    !b.is_empty()
                        && !self.bricks.contains_key(k)
                        && brick_dist_sq_blocks(*k, cx_blocks, cz_blocks) <= radius_sq
                });
                bricks.sort_unstable_by_key(|(k, _)| {
                    (
                        brick_dist_sq_blocks(*k, cx_blocks, cz_blocks),
                        k.y.abs(),
                        k.y,
                        k.x,
                        k.z,
                    )
                });
                for (key, brick) in bricks {
                    if level_loaded >= quota || report.total >= cap {
                        break;
                    }
                    let _ = self.insert_cached(key, brick, false);
                    self.hydrated_bricks.insert(key);
                    self.enqueue_mesh_dirty(key);
                    level_loaded += 1;
                    report.by_level[level] += 1;
                    report.total += 1;
                }
            }
        }

        // Phase 2: spend remaining budget by inverse projected screen size (dist_sq / size_sq).
        if report.total < cap {
            let mut scored_regions: Vec<(u128, u8, i64, RegionKey)> = Vec::new();
            for level in 0..LEVEL_COUNT {
                let brick_span = (BRICK_SIZE as u128) << level;
                let span_sq = brick_span * brick_span;
                for &rk in &by_level_regions[level] {
                    let d2 = region_dist_sq_blocks(rk, cx_blocks, cz_blocks);
                    let norm_d2 = ((d2 as u128) * 1024) / span_sq;
                    scored_regions.push((norm_d2, rk.level, d2, rk));
                }
            }
            scored_regions.sort_unstable_by_key(|&(norm, lvl, d2, rk)| (norm, lvl, d2, rk.x, rk.z));

            for (_, _, _, rk) in scored_regions {
                if report.total >= cap {
                    break;
                }
                let Ok(mut bricks) = self
                    .store
                    .as_mut()
                    .expect("store checked")
                    .load_region_bricks(rk)
                else {
                    continue;
                };
                bricks.retain(|(k, b)| !b.is_empty() && !self.bricks.contains_key(k));
                if bricks.is_empty() {
                    continue;
                }
                bricks.sort_unstable_by_key(|(k, _)| {
                    (
                        brick_dist_sq_blocks(*k, cx_blocks, cz_blocks),
                        k.y.abs(),
                        k.y,
                        k.x,
                        k.z,
                    )
                });
                for (key, brick) in bricks {
                    if report.total >= cap {
                        break;
                    }
                    let _ = self.insert_cached(key, brick, false);
                    self.hydrated_bricks.insert(key);
                    self.enqueue_mesh_dirty(key);
                    report.by_level[key.level as usize] += 1;
                    report.total += 1;
                }
            }
        }

        report
    }

    /// Incrementally hydrates persisted bricks in the near belt around a new
    /// `center_chunk` without scanning the whole disk directory.
    ///
    /// Probes only the bounded set of `RegionKey`s intersecting each level's near
    /// radius, inserts newly hydrated bricks (evicting distant bricks if over
    /// `max_cached_bricks`), and queues a hydrated brick for meshing only when
    /// `skip_mesh(key)` returns `false` (e.g. not already uploaded on GPU).
    pub fn hydrate_near_from_store<F>(
        &mut self,
        center_chunk: (i32, i32),
        max_new_bricks: usize,
        mut skip_mesh: F,
    ) -> PreloadReport
    where
        F: FnMut(BrickKey) -> bool,
    {
        let mut report = PreloadReport::default();
        if self.store.is_none() || max_new_bricks == 0 {
            return report;
        }
        self.center_chunk = center_chunk;
        let cap = max_new_bricks.min(self.max_cached_bricks);
        let cx_blocks =
            i64::from(center_chunk.0) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);
        let cz_blocks =
            i64::from(center_chunk.1) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);

        // Near-belt incremental radii (chunks): prioritize immediate L0/L1/L2 around the moved player.
        const MOVE_RADIUS_CHUNKS: [i64; LEVEL_COUNT] = [16, 48, 80, 128, 256];

        for level in 0..LEVEL_COUNT {
            if report.total >= cap {
                break;
            }
            let quota = ((cap * PRELOAD_QUOTA_PCT[level]).div_ceil(100)).min(cap - report.total);
            if quota == 0 {
                continue;
            }
            let radius_blocks = MOVE_RADIUS_CHUNKS[level] * SECTION_SIZE as i64;
            let radius_sq = radius_blocks * radius_blocks;
            let brick_span = (BRICK_SIZE as i64) << level;
            let region_span = brick_span * i64::from(REGION_SIDE);
            let min_rx = (cx_blocks - radius_blocks).div_euclid(region_span) as i32;
            let max_rx = (cx_blocks + radius_blocks).div_euclid(region_span) as i32;
            let min_rz = (cz_blocks - radius_blocks).div_euclid(region_span) as i32;
            let max_rz = (cz_blocks + radius_blocks).div_euclid(region_span) as i32;

            let mut candidate_regions = Vec::new();
            for rz in min_rz..=max_rz {
                for rx in min_rx..=max_rx {
                    let rk = RegionKey::new(level as u8, rx, rz);
                    let d2 = region_dist_sq_blocks(rk, cx_blocks, cz_blocks);
                    if d2 <= radius_sq {
                        candidate_regions.push((d2, rk));
                    }
                }
            }
            candidate_regions.sort_unstable_by_key(|&(d2, rk)| (d2, rk.x, rk.z));

            let mut level_loaded = 0usize;
            for (_, rk) in candidate_regions {
                if level_loaded >= quota || report.total >= cap {
                    break;
                }
                let Ok(mut bricks) = self
                    .store
                    .as_mut()
                    .expect("store checked")
                    .load_existing_region_bricks(rk)
                else {
                    continue;
                };
                bricks.retain(|(k, b)| {
                    !b.is_empty()
                        && !self.bricks.contains_key(k)
                        && brick_dist_sq_blocks(*k, cx_blocks, cz_blocks) <= radius_sq
                });
                if bricks.is_empty() {
                    continue;
                }
                bricks.sort_unstable_by_key(|(k, _)| {
                    (
                        brick_dist_sq_blocks(*k, cx_blocks, cz_blocks),
                        k.y.abs(),
                        k.y,
                        k.x,
                        k.z,
                    )
                });
                for (key, brick) in bricks {
                    if level_loaded >= quota || report.total >= cap {
                        break;
                    }
                    let _ = self.insert_cached(key, brick, false);
                    self.hydrated_bricks.insert(key);
                    if !skip_mesh(key) {
                        self.enqueue_mesh_dirty(key);
                    }
                    level_loaded += 1;
                    report.by_level[level] += 1;
                    report.total += 1;
                }
            }
        }
        report
    }

    /// Re-queues all currently cached bricks for mesh emission without altering voxel data.
    pub fn requeue_all_meshes(&mut self) -> usize {
        let mut added = 0usize;
        for &key in self.bricks.keys() {
            if self.dirty_mesh_set.insert(key) {
                self.dirty_mesh_queue.push_back(key);
                added += 1;
            }
        }
        added
    }

    /// Persists all dirty bricks to the attached [`VoxelLodStore`] and flushes to disk.
    pub fn flush_store(&mut self) -> io::Result<()> {
        let Some(store) = self.store.as_mut() else {
            self.dirty_store.clear();
            return Ok(());
        };
        let keys: Vec<BrickKey> = self.dirty_store.drain().collect();
        let mut iter = keys.into_iter();
        while let Some(key) = iter.next() {
            let res = match self.bricks.get(&key) {
                Some(brick) => store.put_brick(key, brick),
                None => store.remove_brick(key).map(|_| ()),
            };
            if let Err(err) = res {
                self.dirty_store.insert(key);
                self.dirty_store.extend(iter);
                return Err(err);
            }
        }
        store.flush()
    }

    fn mark_ancestors_dirty(&mut self, key: BrickKey) {
        if let Some(parent) = key.parent() {
            self.dirty_pyramid[parent.level as usize].insert(parent);
        }
    }

    fn enqueue_mesh_dirty(&mut self, key: BrickKey) {
        if self.dirty_mesh_set.insert(key) {
            self.dirty_mesh_queue.push_back(key);
        }
    }

    fn touch_access(&mut self, key: BrickKey) {
        if let Some(pos) = self.access_order.iter().position(|&k| k == key) {
            self.access_order.remove(pos);
        }
        self.access_order.push_back(key);
    }

    fn remove_access(&mut self, key: BrickKey) {
        if let Some(pos) = self.access_order.iter().position(|&k| k == key) {
            self.access_order.remove(pos);
        }
    }

    fn insert_cached(&mut self, key: BrickKey, brick: Brick32, mark_dirty: bool) -> io::Result<()> {
        self.bricks.insert(key, brick);
        self.touch_access(key);
        if mark_dirty {
            self.dirty_store.insert(key);
        }
        self.evict_if_needed()
    }

    fn evict_if_needed(&mut self) -> io::Result<()> {
        let cx_blocks =
            i64::from(self.center_chunk.0) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);
        let cz_blocks =
            i64::from(self.center_chunk.1) * SECTION_SIZE as i64 + (SECTION_SIZE as i64 / 2);
        let brick_dist_sq = |key: BrickKey| -> i64 {
            let aabb = key.world_aabb();
            let px = cx_blocks.clamp(aabb.min[0], aabb.max[0]);
            let pz = cz_blocks.clamp(aabb.min[2], aabb.max[2]);
            let dx = px - cx_blocks;
            let dz = pz - cz_blocks;
            dx * dx + dz * dz
        };

        while self.bricks.len() > self.max_cached_bricks {
            // Sample up to 32 oldest entries (never evicting the most-recently inserted
            // tail entry) and evict the farthest non-root candidate from `center_chunk`
            // so newly-hydrated or near-player L0/L1 bricks are always protected.
            let eligible = self.access_order.len().saturating_sub(1);
            let sample = eligible.min(32);
            if sample == 0 {
                break;
            }
            let mut best_pos: Option<usize> = None;
            let mut best_score: (bool, i64, bool) = (false, -1, false);
            for idx in 0..sample {
                let k = self.access_order[idx];
                if !self.bricks.contains_key(&k) {
                    best_pos = Some(idx);
                    break;
                }
                let not_root = k.level < MAX_LEVEL;
                let not_dirty_mesh = !self.dirty_mesh_set.contains(&k);
                let score = (not_root, brick_dist_sq(k), not_dirty_mesh);
                if best_pos.is_none() || score > best_score {
                    best_score = score;
                    best_pos = Some(idx);
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let Some(victim) = self.access_order.remove(pos) else {
                break;
            };
            let Some(brick) = self.bricks.remove(&victim) else {
                continue;
            };
            self.hydrated_bricks.remove(&victim);
            self.dirty_mesh_set.remove(&victim);
            if self.dirty_store.remove(&victim)
                && let Some(store) = self.store.as_mut()
            {
                store.put_brick(victim, &brick)?;
            }
        }
        Ok(())
    }
}

#[inline]
fn brick_dist_sq_blocks(key: BrickKey, cx_blocks: i64, cz_blocks: i64) -> i64 {
    let aabb = key.world_aabb();
    let px = cx_blocks.clamp(aabb.min[0], aabb.max[0]);
    let pz = cz_blocks.clamp(aabb.min[2], aabb.max[2]);
    let dx = px - cx_blocks;
    let dz = pz - cz_blocks;
    dx * dx + dz * dz
}

#[inline]
fn region_dist_sq_blocks(rk: RegionKey, cx_blocks: i64, cz_blocks: i64) -> i64 {
    let brick_span = (BRICK_SIZE as i64) << rk.level;
    let region_span = brick_span * i64::from(REGION_SIDE);
    let min_x = i64::from(rk.x) * region_span;
    let max_x = min_x + region_span;
    let min_z = i64::from(rk.z) * region_span;
    let max_z = min_z + region_span;
    let px = cx_blocks.clamp(min_x, max_x);
    let pz = cz_blocks.clamp(min_z, max_z);
    let dx = px - cx_blocks;
    let dz = pz - cz_blocks;
    dx * dx + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshBucket;
    use crate::voxel::{OpacityClass, ShapeHint};

    #[test]
    fn ingest_section_positive_and_negative_coords() {
        let mut world = VoxelLodWorld::new(256);

        let pos_stone = PackedVoxel::new(11, 1, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let neg_stone = PackedVoxel::new(22, 2, 14, 3, OpacityClass::Opaque, ShapeHint::FullCube);

        let s_pos = DenseSection::filled(pos_stone);
        let s_neg = DenseSection::filled(neg_stone);

        world.ingest_section(1, 0, 1, &s_pos);
        world.ingest_section(-1, -1, -2, &s_neg);

        let k_pos = BrickKey::new(0, 0, 0, 0);
        let b_pos = world.get_brick(k_pos).expect("pos brick exists");
        assert_eq!(b_pos.get(16, 0, 16), pos_stone);
        assert!(b_pos.get(0, 0, 0).is_air());

        let k_neg = BrickKey::new(0, -1, -1, -1);
        let b_neg = world.get_brick(k_neg).expect("neg brick exists");
        assert_eq!(b_neg.get(16, 16, 0), neg_stone);
        assert!(b_neg.get(0, 0, 16).is_air());
    }

    #[test]
    fn bottom_up_dirty_propagation_rebuilds_l1_through_l4() {
        let mut world = VoxelLodWorld::new(512);
        let stone = PackedVoxel::new(7, 3, 12, 4, OpacityClass::Opaque, ShapeHint::FullCube);
        let sec = DenseSection::filled(stone);

        world.ingest_section(0, 0, 0, &sec);
        assert!(world.dirty_pyramid_len() > 0);

        let rebuilt = world.rebuild_dirty(16);
        let levels: Vec<u8> = rebuilt.iter().map(|k| k.level).collect();
        assert_eq!(levels, vec![1, 2, 3, 4]);
        assert_eq!(world.dirty_pyramid_len(), 0);

        for level in 1..=MAX_LEVEL {
            let k = BrickKey::new(level, 0, 0, 0);
            let b = world.get_brick(k).expect("ancestor brick built");
            assert_eq!(b.get(0, 0, 0).block_id(), 7);
        }
    }

    #[test]
    fn border_edit_marks_adjacent_neighbor_mesh_dirty() {
        let mut world = VoxelLodWorld::new(64);
        let stone = PackedVoxel::new(3, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        world.set_world_block(31, 5, 5, stone);

        let dirty = world.take_dirty_mesh(16);
        assert!(dirty.contains(&BrickKey::new(0, 0, 0, 0)));
        assert!(dirty.contains(&BrickKey::new(0, 1, 0, 0)));

        // Verify cross-brick meshing via VoxelLodWorld::mesh_brick.
        let mut right = DenseSection::filled(stone);
        right.set(0, 0, 0, stone);
        world.ingest_section(2, 0, 0, &right);
        let left_mesh = world
            .mesh_brick(BrickKey::new(0, 0, 0, 0))
            .expect("left mesh exists");
        assert!(
            left_mesh
                .bucket(MeshBucket::PosX)
                .iter()
                .all(|q| q.decode().y != 5 || q.decode().z != 5),
            "internal border face should be culled against populated neighbor"
        );
    }

    #[test]
    fn store_persistence_roundtrip() {
        let dir = std::env::temp_dir().join(format!("hvxl-ingest-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let stone = PackedVoxel::new(99, 5, 11, 2, OpacityClass::Opaque, ShapeHint::FullCube);
        let k0 = BrickKey::new(0, -1, 0, 0);
        {
            let store = VoxelLodStore::open(&dir).expect("open store");
            let mut world = VoxelLodWorld::with_store(128, store);
            world.set_world_block(-1, 3, 4, stone);
            world.flush_store().expect("flush store");
        }

        {
            let store = VoxelLodStore::open(&dir).expect("reopen store");
            let mut world = VoxelLodWorld::with_store(128, store);
            let loaded = world
                .get_or_load_brick(k0)
                .expect("load brick")
                .expect("brick present");
            assert_eq!(loaded.get(31, 3, 4), stone);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ingest_chunk_surface_clears_stale_underground_octants() {
        let mut world = VoxelLodWorld::new(256);
        let stone = PackedVoxel::new(1, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let grass = PackedVoxel::new(2, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);

        // Pre-populate an underground section (sy = 1) as if loaded from a legacy cache.
        world.ingest_section(0, 1, 0, &DenseSection::filled(stone));
        let k_under = BrickKey::new(0, 0, 0, 0);
        assert!(world.get_brick(k_under).is_some());
        assert!(!world.get_brick(k_under).unwrap().is_empty());

        // Now ingest a full chunk covering sy = 1 (solid stone) and sy = 4 (grass surface).
        let mut surface = DenseSection::empty();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                surface.set(x, 0, z, grass);
            }
        }
        world.ingest_chunk_surface(
            0,
            0,
            &[(1, DenseSection::filled(stone)), (4, surface)],
            ChunkSurfaceConfig::default(),
            |_| false,
            |_| false,
            |_| false,
        );

        // Underground octant (0, 1, 0) must be cleared to air.
        let b = world.get_brick(k_under).expect("brick tracked");
        assert!(b.is_empty(), "stale underground octant was not cleared");
    }

    #[test]
    fn partial_real_l4_brick_merges_pregen_into_empty_columns_only() {
        let mut world = VoxelLodWorld::new(256);
        let real_grass = PackedVoxel::new(2, 1, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let pregen_stone = PackedVoxel::new(1, 3, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);

        // Ingest a single real L0 section and build up to a partial L4 brick.
        let mut sec = DenseSection::empty();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                sec.set(x, 4, z, real_grass);
            }
        }
        world.ingest_section(0, 0, 0, &sec);
        world.rebuild_dirty(16);

        let k4 = BrickKey::new(4, 0, 0, 0);
        let before = world.get_brick(k4).expect("partial L4 exists");
        assert_eq!(before.get(0, 0, 0), real_grass);
        assert!(before.get(20, 4, 20).is_air());
        assert!(!world.is_pregen_brick(k4));

        // Build a full pregen L4 brick with different material everywhere.
        let mut pregen = Brick32::empty();
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                pregen.set(x, 4, z, pregen_stone);
            }
        }

        assert!(world.insert_pregen_brick_if_absent(k4, pregen));
        assert!(world.is_pregen_brick(k4));

        let after = world.get_brick(k4).expect("merged L4 exists");
        // Real column (0, 0) must be strictly preserved (no pregen voxel added at y=4).
        assert_eq!(after.get(0, 0, 0), real_grass);
        assert!(after.get(0, 4, 0).is_air());
        // Previously empty column (20, 20) must now be filled from pregen.
        assert_eq!(after.get(20, 4, 20), pregen_stone);
    }

    #[test]
    fn partial_real_l0_brick_merges_pregen_into_empty_columns_and_invalidates_ancestors() {
        let mut world = VoxelLodWorld::new(256);
        let real_stone = PackedVoxel::new(1, 3, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let pregen_grass = PackedVoxel::new(2, 4, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);

        // One real section fills the -X/-Z quadrant of this L0 brick; the rest
        // of the brick is still empty while the live chunk stream is in flight.
        world.ingest_section(0, 4, 0, &DenseSection::filled(real_stone));
        let l0_key = BrickKey::new(0, 0, 2, 0);
        let l1_key = BrickKey::new(1, 0, 1, 0);
        world.rebuild_dirty(64);
        assert_eq!(world.dirty_pyramid_len(), 0);
        assert!(!world.is_pregen_brick(l0_key));
        let partial_l1 = world.get_brick(l1_key).expect("partial L1 exists");
        assert_eq!(partial_l1.get(0, 0, 0), real_stone);
        assert!(partial_l1.get(8, 8, 8).is_air());

        let result = world.insert_pregen_brick(l0_key, Brick32::uniform(pregen_grass));
        assert_eq!(result, PregenInsertResult::MergedIntoExisting);
        assert!(world.is_pregen_brick(l0_key));

        let merged_l0 = world.get_brick(l0_key).expect("merged L0 exists");
        // Real columns are preserved as a whole, including their empty cells.
        assert_eq!(merged_l0.get(0, 0, 0), real_stone);
        assert!(merged_l0.get(0, 20, 0).is_air());
        // Completely empty columns are backfilled from pregen.
        assert_eq!(merged_l0.get(20, 20, 20), pregen_grass);

        // The new L0 columns must rebuild the already-built coarse ancestors.
        assert!(
            world.dirty_pyramid_len() > 0,
            "filling L0 columns must invalidate their pyramid ancestors"
        );
        world.rebuild_dirty(64);
        let rebuilt_l1 = world.get_brick(l1_key).expect("rebuilt L1 exists");
        assert_eq!(rebuilt_l1.get(0, 0, 0), real_stone);
        assert_eq!(rebuilt_l1.get(8, 8, 8), pregen_grass);
    }

    #[test]
    fn preload_from_store_prioritizes_near_l0_l1_over_distant_l4_l3() {
        let dir = std::env::temp_dir().join(format!(
            "hvxl-preload-priority-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let brick = Brick32::uniform(stone);

        // Player center at chunk (72, 101) -> blocks ~(1152, 1616).
        // L0 brick: (36, 2, 50), L1 brick: (18, 1, 25), L2 brick: (9, 0, 12).
        let near_center = (72, 101);
        let near_l0 = [
            BrickKey::new(0, 36, 2, 50),
            BrickKey::new(0, 37, 2, 50),
            BrickKey::new(0, 36, 2, 51),
            BrickKey::new(0, 37, 2, 51),
        ];
        let near_l1 = [
            BrickKey::new(1, 18, 1, 25),
            BrickKey::new(1, 19, 1, 25),
            BrickKey::new(1, 18, 1, 24),
            BrickKey::new(1, 19, 1, 24),
        ];
        let origin_l0 = [
            BrickKey::new(0, 0, 2, 0),
            BrickKey::new(0, 1, 2, 0),
        ];
        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            // Flood store with 64 distant L4 and 64 distant L3 bricks around origin & far away.
            for x in -4..4 {
                for z in -4..4 {
                    store.put_brick(BrickKey::new(4, x, 0, z), &brick).unwrap();
                    store.put_brick(BrickKey::new(3, x * 2, 0, z * 2), &brick).unwrap();
                }
            }
            for &k in &near_l0 {
                store.put_brick(k, &brick).unwrap();
            }
            for &k in &near_l1 {
                store.put_brick(k, &brick).unwrap();
            }
            for &k in &origin_l0 {
                store.put_brick(k, &brick).unwrap();
            }
            store.flush().expect("flush");
        }

        // With tight budget=12 around (72, 101), near L0 and L1 MUST be loaded instead of
        // letting the 128 distant L4/L3 bricks consume the entire budget.
        {
            let store = VoxelLodStore::open(&dir).expect("reopen store");
            let mut world = VoxelLodWorld::with_store(12, store);
            let report = world.preload_from_store_report(near_center, 12);
            assert_eq!(report.total, 12);
            assert_eq!(
                report.by_level[0], 4,
                "all 4 near L0 bricks around player should preload (report={report:?})"
            );
            assert_eq!(
                report.by_level[1], 4,
                "all 4 near L1 bricks around player should preload (report={report:?})"
            );
            for &k in &near_l0 {
                assert!(world.get_brick(k).is_some(), "missing near L0 {k:?}");
            }
            for &k in &near_l1 {
                assert!(world.get_brick(k).is_some(), "missing near L1 {k:?}");
            }
            assert_eq!(
                world.dirty_store_len(),
                0,
                "preload must never mark persisted bricks dirty on disk"
            );

            // Moving to (0, 0) incrementally hydrates persisted near bricks at origin
            // without queuing already-uploaded bricks.
            let moved = world.hydrate_near_from_store((0, 0), 8, |k| k == origin_l0[0]);
            assert!(moved.by_level[0] >= 2, "origin L0 bricks must hydrate on move");
            assert!(world.get_brick(origin_l0[0]).is_some());
            assert!(world.get_brick(origin_l0[1]).is_some());
            assert!(!world.is_dirty_mesh(origin_l0[0]), "skip_mesh brick should not re-queue");
            assert!(world.is_dirty_mesh(origin_l0[1]), "new hydrated brick must queue for mesh");
            assert_eq!(world.dirty_store_len(), 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persisted_brick_hydrates_cleanly_without_dirtying_store_or_clobbering_real_data() {
        let dir = std::env::temp_dir().join(format!(
            "hvxl-hydrate-semantics-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let real_stone = PackedVoxel::new(11, 2, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let pregen_grass = PackedVoxel::new(22, 4, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let l1_key = BrickKey::new(1, 18, 1, 24);
        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            store.put_brick(l1_key, &Brick32::uniform(real_stone)).unwrap();
            store.flush().expect("flush");
        }

        let store = VoxelLodStore::open(&dir).expect("reopen store");
        let mut world = VoxelLodWorld::with_store(64, store);
        assert!(world.get_brick(l1_key).is_none());

        // Pregen insert on a persisted L1 brick hydrates it without overwriting voxels,
        // without marking it dirty on disk, and without misclassifying it as pregen.
        let res = world.insert_pregen_brick(l1_key, Brick32::uniform(pregen_grass));
        assert_eq!(res, PregenInsertResult::HydratedFromStore);
        assert_eq!(world.get_brick(l1_key).unwrap().get(0, 0, 0), real_stone);
        assert_eq!(world.dirty_store_len(), 0);
        assert!(!world.is_pregen_brick(l1_key));
        assert!(world.is_hydrated_brick(l1_key));

        // Second call reports AlreadyResident and does not duplicate work.
        assert_eq!(
            world.insert_pregen_brick(l1_key, Brick32::uniform(pregen_grass)),
            PregenInsertResult::AlreadyResident
        );
        assert!(world.mark_mesh_dirty(l1_key));
        assert!(!world.mark_mesh_dirty(l1_key), "duplicate queue suppressed");
        assert_eq!(world.take_dirty_mesh_nearest(8, (72, 101)), vec![l1_key]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pregen_does_not_backfill_underneath_higher_real_brick_columns() {
        let mut world = VoxelLodWorld::new(64);
        let real_seabed = PackedVoxel::new(60, 0, 1, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let ghost_water =
            PackedVoxel::new(52, 0, 0, 0, OpacityClass::Translucent, ShapeHint::FullCube);

        // Ingest real seabed in quadrant x=0..16, z=0..16 at section_y=2 (by=1, Y=32..47).
        let mut sec_y2 = DenseSection::empty();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                sec_y2.set(x, 2, z, real_seabed); // Y=34
            }
        }
        world.ingest_section(0, 2, 0, &sec_y2);

        // Late pregen arrives for lower brick by=0 (Y=0..31) with water everywhere:
        // quadrant x=0..16, z=0..16 MUST stay empty (real seabed already exists above at Y=34),
        // while unpopulated quadrant x=16..32, z=16..32 MUST still be filled!
        let lower_key = BrickKey::new(0, 0, 0, 0);
        let res = world.insert_pregen_brick(lower_key, Brick32::uniform(ghost_water));
        assert_eq!(res, PregenInsertResult::InsertedNew);
        let lower = world.get_brick(lower_key).expect("lower brick");
        assert!(
            lower.get(5, 25, 5).is_air(),
            "buried column under real by=1 seabed must not receive ghost pregen voxels"
        );
        assert_eq!(
            lower.get(20, 25, 20),
            ghost_water,
            "unvisited quadrant column must still be populated by pregen"
        );
    }
}
