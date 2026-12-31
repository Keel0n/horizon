use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use horizon_core::nbt::Tag;
use horizon_voxel_lod::{
    BrickKey, OpacityClass, PackedVoxel, ShapeHint, StoreHydrateResult, VoxelLodStore,
};

use super::*;
use super::anvil::*;
use super::config::*;
use super::materials::*;
use super::worker::*;

    #[test]
    fn invalidate_models_preserves_world_and_bumps_reload_gen() {
        let mut bridge = VoxelLodBridge::new();
        bridge.ingested_chunks.insert((3, -5));
        bridge.store_dir = Some(PathBuf::from("saves/test/horizon_voxel_lod"));
        bridge.materials_uploaded = true;
        bridge.models_uploaded = true;
        bridge.model_bake_in_flight = true;
        let gen_before = bridge.model_reload_gen;
        let world_gen_before = bridge.generation.load(Ordering::Acquire);

        bridge.invalidate_models(None);

        assert!(!bridge.materials_uploaded);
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
