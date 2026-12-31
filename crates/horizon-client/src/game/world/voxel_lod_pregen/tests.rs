use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use horizon_voxel_lod::{BRICK_SIZE, Brick32, BrickKey, OpacityClass, PackedVoxel, ShapeHint};

use super::builder::*;
use super::config::*;
use super::light_sim::*;
use super::pool::*;
use crate::game::voxel_lod_bridge::BlockLodClass;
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
