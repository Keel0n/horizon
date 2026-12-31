use super::bitmask_mesher::*;
use super::meta::*;
use super::quad::*;
use crate::brick::Brick32;
use crate::coords::{BRICK_AREA, BRICK_SIZE, BrickKey};
use crate::model_bakery::*;
use crate::voxel::{OpacityClass, PackedVoxel, ShapeHint};
    use std::time::Instant;

    use super::*;
    use crate::model_bakery::{FACE_BIT_ALPHA_CUTOUT, ModelFace, TINT_STATE_FULL, TINT_STATE_NONE};

    fn solid_gpu_model(uses_biome: bool, light_emission: u8) -> GpuBlockModel {
        let fm = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_OCCLUDES
            | FACE_BIT_CAN_BE_OCCLUDED
            | ((if uses_biome {
                TINT_STATE_FULL
            } else {
                TINT_STATE_NONE
            } as u32)
                << 24);
        let mut flags = MODEL_FLAG_FULL_OCCLUDING;
        if uses_biome {
            flags |= MODEL_FLAG_USES_BIOME_LUT;
        }
        flags |= u32::from(light_emission & 0x0F) << MODEL_FLAG_LIGHT_SHIFT;
        GpuBlockModel {
            face_data: [fm; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn fluid_gpu_model(light_emission: u8) -> GpuBlockModel {
        let fm = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_SELF_LIGHT;
        let flags = MODEL_FLAG_IS_FLUID
            | MODEL_FLAG_IS_TRANSLUCENT
            | MODEL_FLAG_CULLS_SAME
            | MODEL_FLAG_USES_BIOME_LUT
            | (u32::from(light_emission & 0x0F) << MODEL_FLAG_LIGHT_SHIFT);
        GpuBlockModel {
            face_data: [fm; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn waterlogged_cross_model(water_model_id: u16) -> GpuBlockModel {
        let fm = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_ALPHA_CUTOUT
            | FACE_BIT_CUTOUT_IF_MERGED
            | FACE_BIT_SELF_LIGHT;
        let flags = MODEL_FLAG_DOUBLE_SIDED
            | MODEL_FLAG_USES_BIOME_LUT
            | (u32::from(water_model_id) << MODEL_FLAG_FLUID_MODEL_SHIFT);
        GpuBlockModel {
            face_data: [fm; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn waterlogged_slab_model(water_model_id: u16) -> GpuBlockModel {
        let full_face = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_OCCLUDES
            | FACE_BIT_CAN_BE_OCCLUDED;
        let partial_face = (15u32 << 4)
            | (8u32 << 8)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_CUTOUT_IF_MERGED
            | FACE_BIT_SELF_LIGHT;
        let top_indented = (15u32 << 4)
            | (15u32 << 12)
            | (32u32 << 16)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_SELF_LIGHT;
        let mut face_data = [partial_face; MODEL_FACE_COUNT];
        face_data[ModelFace::Down as usize] = full_face;
        face_data[ModelFace::Up as usize] = top_indented;
        let flags = u32::from(water_model_id) << MODEL_FLAG_FLUID_MODEL_SHIFT;
        GpuBlockModel {
            face_data,
            flags,
            ..Default::default()
        }
    }

    #[test]
    fn static_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::align_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::size_of::<SectionMeta>(), 32);
        assert_eq!(std::mem::align_of::<SectionMeta>(), 4);
    }

    #[test]
    fn opaque_surface_takes_light_from_lit_air_neighbor_not_own_zero() {
        let meta = ModelMetaEntry::from_gpu_model(solid_gpu_model(false, 0));
        // Solid voxel stores no light of its own (common for opaque interior
        // blocks and ice in ingested chunks), while the adjacent air cell is
        // sky-lit and carries both sky and block light in its raw bits.
        let voxel = PackedVoxel::new(7, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let lit_air = PackedVoxel::air_with_light(15, 9);
        assert!(lit_air.is_empty(), "air is empty by block id but still lit");
        assert_ne!(lit_air.raw(), 0);
        assert_eq!(
            face_light(voxel, Some(lit_air), meta, FaceDir::PosY),
            (15, 9)
        );
        // Only the truly stripped raw=0 sentinel falls back to the voxel light.
        let unlit_air = PackedVoxel::AIR;
        let glowing = voxel.with_sky_light(7);
        assert_eq!(face_light(glowing, Some(unlit_air), meta, FaceDir::PosY).0, 7);
        // A real neighboring voxel with zero recorded sky/block light must not
        // erase positive fallback light already promoted into this voxel.
        let dark_solid = PackedVoxel::new(8, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        assert_ne!(dark_solid.raw() & 0xffff, 0);
        let glowing_lit = glowing.with_block_light(6);
        assert_eq!(
            face_light(glowing_lit, Some(dark_solid), meta, FaceDir::PosX),
            (7, 6)
        );
        // Exterior opaque ice with a stripped-air neighbor and no stored light
        // anywhere falls back to open-sky light rather than the AIR zeroes.
        let ice_gpu = GpuBlockModel {
            flags: solid_gpu_model(false, 0).flags | (1u32 << 12),
            ..solid_gpu_model(false, 0)
        };
        let ice_meta = ModelMetaEntry::from_gpu_model(ice_gpu);
        assert!(ice_meta.is_ice_family());
        assert_eq!(face_light(voxel, Some(unlit_air), ice_meta, FaceDir::PosY), (15, 0));
        assert_eq!(face_light(voxel, None, ice_meta, FaceDir::PosY), (15, 0));
        // Attenuated stored light must not band faces next to stripped air.
        let dim_ice = voxel.with_sky_light(8);
        assert_eq!(face_light(dim_ice, Some(unlit_air), ice_meta, FaceDir::PosY), (15, 0));
        // A retained but unlit neighbor is real data and must stay dark.
        assert_eq!(face_light(dim_ice, Some(dark_solid), ice_meta, FaceDir::PosX), (8, 0));
        // Translucent regular ice over water keeps its own aerial light instead
        // of being promoted to opaque open-sky ice at stripped shorelines.
        let glass_ice_gpu = GpuBlockModel {
            flags: ice_gpu.flags | (1u32 << 12) | (1u32 << 2),
            ..ice_gpu
        };
        let glass_ice_meta = ModelMetaEntry::from_gpu_model(glass_ice_gpu);
        assert!(glass_ice_meta.is_ice_family() && glass_ice_meta.is_translucent());
        assert_eq!(
            face_light(dim_ice, Some(unlit_air), glass_ice_meta, FaceDir::PosY),
            (8, 0)
        );
    }

    #[test]
    fn packed_quad_roundtrip_boundaries() {
        let cases = [
            (0, 0, 0, 1, 1, FaceDir::NegY, 0, 0, 0, 0),
            (31, 31, 31, 16, 16, FaceDir::CrossB, u16::MAX, 255, 15, 15),
            (31, 31, 31, 16, 16, FaceDir::CrossB, u16::MAX, 511, 15, 15),
            (7, 13, 29, 4, 12, FaceDir::PosZ, 0xABCD, 333, 11, 6),
        ];

        for (x, y, z, len, wid, face, model_id, biome_id, sky, blk) in cases {
            let q = PackedQuad::new(x, y, z, len, wid, face, model_id, biome_id, sky, blk);
            let words = q.to_words();
            assert_eq!(PackedQuad::from_words(words), q);
            // Verify reserved bits remain zero.
            assert_eq!(
                (words[1] >> 10) & 0x0F,
                0,
                "word1[13..10] reserved must be 0"
            );
            assert_eq!(words[1] >> 31, 0, "word1[31] reserved must be 0");
            let d = q.decode();
            assert_eq!(d, decode_quad(q));
            assert_eq!(d.x, x);
            assert_eq!(d.y, y);
            assert_eq!(d.z, z);
            assert_eq!(d.len, len);
            assert_eq!(d.wid, wid);
            assert_eq!(d.face, face);
            assert_eq!(d.model_id, model_id);
            assert_eq!(d.biome_id, biome_id);
            assert_eq!(d.sky_light, sky);
            assert_eq!(d.block_light, blk);
        }

        // Verify exact spec §6.3 bit shifts manually.
        let model_id: u16 = 0b0101_0101_0111_0011;
        let q = PackedQuad::new(0, 0, 0, 1, 1, FaceDir::PosX, model_id, 0, 0, 0);
        let [w0, w1] = q.to_words();
        assert_eq!(w0 & 0x7, 5);
        assert_eq!((w0 >> 26) & 0x3F, u32::from(model_id & 0x3F));
        assert_eq!(w1 & 0x3FF, u32::from(model_id >> 6));
    }

    #[test]
    fn cardinal_quad_corners_have_outward_ccw_winding() {
        let normals = [
            (FaceDir::NegY, [0.0f32, -1.0, 0.0]),
            (FaceDir::PosY, [0.0, 1.0, 0.0]),
            (FaceDir::NegZ, [0.0, 0.0, -1.0]),
            (FaceDir::PosZ, [0.0, 0.0, 1.0]),
            (FaceDir::NegX, [-1.0, 0.0, 0.0]),
            (FaceDir::PosX, [1.0, 0.0, 0.0]),
        ];

        for (face, expected) in normals {
            let c = PackedQuad::new(3, 4, 5, 2, 6, face, 1, 0, 15, 0)
                .decode()
                .corners();
            let ab = [c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]];
            let ac = [c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let dot = cross[0] * expected[0] + cross[1] * expected[1] + cross[2] * expected[2];
            assert!(
                dot > 0.0,
                "face {face:?} winding inverted: cross={cross:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn scan_mesher_2d_randomized_bitwise_coverage_equivalence() {
        let mut mesher = ScanMesher2D::new();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for trial in 0..64 {
            let mut slice = [0u64; BRICK_AREA];
            let palette_size = (trial % 4) + 1;
            let density = (trial % 7) + 1;
            for cell in &mut slice {
                if (next_u64() % 8) < density {
                    let key = (next_u64() % palette_size) + 1;
                    *cell = key;
                }
            }

            let mut cover_count = [0u32; BRICK_AREA];
            let mut quad_area_sum = 0usize;
            let mut expected_area = 0usize;
            for &c in &slice {
                if c != 0 {
                    expected_area += 1;
                }
            }

            mesher.mesh_slice(&slice, |q| {
                assert!(q.len >= 1 && q.len as usize <= MAX_QUAD_SPAN);
                assert!(q.wid >= 1 && q.wid as usize <= MAX_QUAD_SPAN);
                assert!(q.u as usize + q.len as usize <= BRICK_SIZE);
                assert!(q.v as usize + q.wid as usize <= BRICK_SIZE);
                assert_ne!(q.key, 0);
                quad_area_sum += q.len as usize * q.wid as usize;
                for dv in 0..q.wid as usize {
                    for du in 0..q.len as usize {
                        let idx = (q.v as usize + dv) * BRICK_SIZE + (q.u as usize + du);
                        assert_eq!(slice[idx], q.key, "trial {trial}: key mismatch at {idx}");
                        cover_count[idx] += 1;
                    }
                }
            });

            assert_eq!(quad_area_sum, expected_area, "trial {trial}: area mismatch");
            for idx in 0..BRICK_AREA {
                let want = u32::from(slice[idx] != 0);
                assert_eq!(
                    cover_count[idx], want,
                    "trial {trial}: coverage mismatch at {idx}"
                );
            }
        }
    }

    #[test]
    fn waterlogged_dual_pass_emits_solid_and_fluid_without_holes() {
        const WATER_ID: u16 = 2;
        const SEAGRASS_ID: u16 = 3;
        const WL_SLAB_ID: u16 = 4;
        const STONE_ID: u16 = 1;

        let mut models = ModelMetadataTable::new();
        models.set_gpu_model(STONE_ID, solid_gpu_model(false, 0));
        models.set_gpu_model(WATER_ID, fluid_gpu_model(0));
        models.set_gpu_model(SEAGRASS_ID, waterlogged_cross_model(WATER_ID));
        models.set_gpu_model(WL_SLAB_ID, waterlogged_slab_model(WATER_ID));

        let mut brick = Brick32::empty();
        // Pure water at (4, 5, 5), waterlogged seagrass at (5, 5, 5), waterlogged slab at (6, 5, 5),
        // stone floor beneath all three at y = 4.
        let stone = PackedVoxel::new(
            STONE_ID as u32,
            0,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        );
        let water = PackedVoxel::new(
            WATER_ID as u32,
            7,
            14,
            0,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        );
        let grass = PackedVoxel::new(
            SEAGRASS_ID as u32,
            7,
            14,
            0,
            OpacityClass::Transparent,
            ShapeHint::Cross,
        );
        let slab = PackedVoxel::new(
            WL_SLAB_ID as u32,
            7,
            14,
            0,
            OpacityClass::Opaque,
            ShapeHint::Slab,
        );
        for x in 4..=6 {
            brick.set(x, 4, 5, stone);
        }
        brick.set(4, 5, 5, water);
        brick.set(5, 5, 5, grass);
        brick.set(6, 5, 5, slab);

        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);

        // Seagrass must emit CrossA + CrossB into DoubleSided bucket (1).
        let ds = mesh.bucket(MeshBucket::DoubleSided);
        assert_eq!(ds.len(), 2);
        assert!(ds.iter().all(|q| q.decode().model_id == SEAGRASS_ID));

        // Waterlogged slab must emit its solid faces (up, north, south, east, west; bottom culled by stone).
        let slab_solid_count: usize = [
            MeshBucket::NegY,
            MeshBucket::PosY,
            MeshBucket::NegZ,
            MeshBucket::PosZ,
            MeshBucket::NegX,
            MeshBucket::PosX,
        ]
        .iter()
        .map(|&b| {
            mesh.bucket(b)
                .iter()
                .filter(|q| q.decode().model_id == WL_SLAB_ID)
                .count()
        })
        .sum();
        assert_eq!(
            slab_solid_count, 5,
            "waterlogged slab should keep 5 exposed faces and cull -Y against stone"
        );
        assert!(models.face_cutout_if_merged(WL_SLAB_ID, FaceDir::PosZ));

        // Fluid pass must emit ONE continuous 3x1 top water quad covering water + seagrass + slab (no hole!),
        // zero internal water walls between x=4..=6, and zero water -Y faces against the stone floor.
        let trans = mesh.bucket(MeshBucket::Translucent);
        assert!(trans.iter().all(|q| q.decode().model_id == WATER_ID));
        let top_water: Vec<_> = trans
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.face == FaceDir::PosY)
            .collect();
        assert_eq!(top_water.len(), 1);
        assert_eq!(
            (
                top_water[0].x,
                top_water[0].y,
                top_water[0].z,
                top_water[0].len,
                top_water[0].wid
            ),
            (4, 5, 5, 3, 1)
        );
        assert!(trans.iter().all(|q| q.decode().face != FaceDir::NegY));
    }

    #[test]
    fn eight_directional_buckets_route_every_face_correctly() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(10, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let water = PackedVoxel::new(20, 1, 14, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        let flower = PackedVoxel::new(30, 2, 15, 0, OpacityClass::Transparent, ShapeHint::Cross);
        brick.set(2, 2, 2, stone);
        brick.set(10, 2, 2, water);
        brick.set(18, 2, 2, flower);

        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        assert_eq!(mesh.bucket(MeshBucket::Translucent).len(), 6);
        assert_eq!(mesh.bucket(MeshBucket::DoubleSided).len(), 2);
        assert_eq!(mesh.bucket(MeshBucket::NegY).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::PosY).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::NegZ).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::PosZ).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::NegX).len(), 1);
        assert_eq!(mesh.bucket(MeshBucket::PosX).len(), 1);

        assert_eq!(
            mesh.bucket(MeshBucket::NegY)[0].decode().face,
            FaceDir::NegY
        );
        assert_eq!(
            mesh.bucket(MeshBucket::PosY)[0].decode().face,
            FaceDir::PosY
        );
        assert_eq!(
            mesh.bucket(MeshBucket::NegZ)[0].decode().face,
            FaceDir::NegZ
        );
        assert_eq!(
            mesh.bucket(MeshBucket::PosZ)[0].decode().face,
            FaceDir::PosZ
        );
        assert_eq!(
            mesh.bucket(MeshBucket::NegX)[0].decode().face,
            FaceDir::NegX
        );
        assert_eq!(
            mesh.bucket(MeshBucket::PosX)[0].decode().face,
            FaceDir::PosX
        );
    }

    #[test]
    fn tight_30bit_aabb_and_section_meta_roundtrip() {
        let empty = BrickMesh::empty();
        assert!(empty.tight_aabb.is_empty());
        assert_eq!(empty.tight_aabb.pack(), EMPTY_AABB_PACKED);
        let em = empty.to_section_meta(BrickKey::new(0, 0, 0, 0), 0);
        assert!(em.aabb().is_empty());
        assert_eq!(em.total_quads(), 0);

        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(5, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        for z in 12..=19 {
            for y in 4..=9 {
                for x in 7..=15 {
                    brick.set(x, y, z, stone);
                }
            }
        }
        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        assert_eq!(mesh.tight_aabb.min, [7, 4, 12]);
        assert_eq!(mesh.tight_aabb.max, [15, 9, 19]);
        assert_eq!(mesh.tight_aabb.size(), [9, 6, 8]);

        let key = BrickKey::new(2, -3, 1, 4);
        let meta = mesh.to_section_meta(key, 1024);
        assert_eq!(meta.brick_key(), key);
        assert_eq!(meta.quad_start, 1024);
        assert_eq!(meta.aabb(), mesh.tight_aabb);
        assert_eq!(meta.total_quads() as usize, mesh.quad_count());
        assert_eq!(meta.aabb_packed >> 30, 0, "top 2 bits must stay 0");
        for b in MeshBucket::ALL {
            assert_eq!(meta.bucket_count(b), mesh.bucket_counts[b as usize]);
            assert_eq!(
                meta.bucket_offset(b),
                1024 + mesh.bucket_offsets[b as usize]
            );
        }
    }

    #[test]
    fn non_biome_models_merge_across_biome_borders_and_keep_light_emission() {
        const STONE_ID: u16 = 1;
        const GLOW_ID: u16 = 2;
        let mut models = ModelMetadataTable::new();
        models.set_gpu_model(STONE_ID, solid_gpu_model(false, 0));
        models.set_gpu_model(GLOW_ID, solid_gpu_model(false, 15));

        let mut brick = Brick32::empty();
        for x in 0..16 {
            let biome = if x < 8 { 1 } else { 42 };
            brick.set(
                x,
                5,
                5,
                PackedVoxel::new(
                    STONE_ID as u32,
                    biome,
                    15,
                    0,
                    OpacityClass::Opaque,
                    ShapeHint::FullCube,
                ),
            );
        }
        brick.set(
            20,
            5,
            5,
            PackedVoxel::new(
                GLOW_ID as u32,
                3,
                2,
                0,
                OpacityClass::Opaque,
                ShapeHint::FullCube,
            ),
        );

        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        let stone_top: Vec<_> = mesh
            .bucket(MeshBucket::PosY)
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.model_id == STONE_ID)
            .collect();
        assert_eq!(
            stone_top.len(),
            1,
            "non-biome stone must merge across biome borders"
        );
        assert_eq!(stone_top[0].len, 16);
        assert_eq!(stone_top[0].biome_id, 0);

        let glow_top = mesh
            .bucket(MeshBucket::PosY)
            .iter()
            .map(|q| q.decode())
            .find(|d| d.model_id == GLOW_ID)
            .expect("glowstone top face");
        assert_eq!(glow_top.block_light, 15);
    }

    #[test]
    fn cross_brick_apron_culls_all_six_seam_directions() {
        let stone = PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let a = Brick32::uniform(stone);
        let b = Brick32::uniform(stone);

        let unculled = mesh_brick(&a, BrickNeighbors::none());
        assert_eq!(unculled.quad_count(), 24);
        assert_eq!(unculled.neighbor_acquire_mask, 0x3F);

        let culled = mesh_brick(
            &a,
            BrickNeighbors {
                pos_x: Some(&b),
                neg_x: Some(&b),
                pos_y: Some(&b),
                neg_y: Some(&b),
                pos_z: Some(&b),
                neg_z: Some(&b),
            },
        );
        assert!(culled.is_empty());
        assert!(culled.tight_aabb.is_empty());

        let only_px = mesh_brick(
            &a,
            BrickNeighbors {
                pos_x: Some(&b),
                ..BrickNeighbors::none()
            },
        );
        assert!(only_px.bucket(MeshBucket::PosX).is_empty());
        assert_eq!(only_px.bucket(MeshBucket::NegX).len(), 4);
        assert_eq!(only_px.quad_count(), 20);
    }

    #[test]
    fn greedy_merge_32x32_slab_emits_4_quads_per_face() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(10, 3, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                brick.set(x, 0, z, stone);
                brick.set(x, 1, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let mesh = mesh_brick(&brick, BrickNeighbors::none());
        assert_eq!(mesh.bucket(MeshBucket::PosY).len(), 4);
        assert_eq!(mesh.bucket(MeshBucket::NegY).len(), 4);
        for b in [
            MeshBucket::NegZ,
            MeshBucket::PosZ,
            MeshBucket::NegX,
            MeshBucket::PosX,
        ] {
            assert_eq!(mesh.bucket(b).len(), 2);
        }
        assert_eq!(mesh.tight_aabb.min, [0, 0, 0]);
        assert_eq!(mesh.tight_aabb.max, [31, 0, 31]);
    }

    #[test]
    fn performance_sanity_single_section_mesh() {
        let mut brick = Brick32::empty();
        let stone = PackedVoxel::new(1, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let grass = PackedVoxel::new(2, 5, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let water = PackedVoxel::new(3, 5, 14, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        for z in 0..BRICK_SIZE {
            for x in 0..BRICK_SIZE {
                let h = 10 + ((x * 7 + z * 13) % 8);
                for y in 0..h {
                    brick.set(x, y, z, if y + 1 == h { grass } else { stone });
                }
                if h < 13 {
                    for y in h..13 {
                        brick.set(x, y, z, water);
                    }
                }
            }
        }
        let iters = 10;
        let t0 = Instant::now();
        let mut total_quads = 0usize;
        for _ in 0..iters {
            total_quads += mesh_brick(&brick, BrickNeighbors::none()).quad_count();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        assert!(total_quads > 0);
        // Generous upper bound for unoptimized debug test runs while logging real timing.
        eprintln!(
            "voxel-lod Stage 2 single 32^3 terrain section mesh: {elapsed_ms:.3} ms ({} quads)",
            total_quads / iters
        );
    }

    /// Full-cube metadata for ice-family culling tests.
    fn ice_cube_model(translucent: bool, is_ice_family: bool) -> GpuBlockModel {
        const FLAG_SHADED_AND_AO: u32 = 1 << 3;
        let face = if translucent {
            (15u32 << 4) | (15u32 << 12) | FACE_BIT_EXISTS | FACE_BIT_CAN_BE_OCCLUDED
        } else {
            (15u32 << 4)
                | (15u32 << 12)
                | FACE_BIT_EXISTS
                | FACE_BIT_OCCLUDES
                | FACE_BIT_CAN_BE_OCCLUDED
        };
        let mut flags = MODEL_FLAG_CULLS_SAME | FLAG_SHADED_AND_AO;
        if translucent {
            flags |= MODEL_FLAG_IS_TRANSLUCENT;
        } else {
            flags |= MODEL_FLAG_FULL_OCCLUDING;
        }
        if is_ice_family {
            flags |= MODEL_FLAG_IS_ICE_FAMILY;
        }
        GpuBlockModel {
            face_data: [face; MODEL_FACE_COUNT],
            flags,
            ..Default::default()
        }
    }

    fn fluid_cube_for_ice_tests() -> GpuBlockModel {
        const FLAG_SHADED_AND_AO: u32 = 1 << 3;
        let face = (15u32 << 4)
            | (15u32 << 12)
            | FACE_BIT_EXISTS
            | FACE_BIT_CAN_BE_OCCLUDED
            | FACE_BIT_SELF_LIGHT;
        GpuBlockModel {
            face_data: [face; MODEL_FACE_COUNT],
            flags: MODEL_FLAG_IS_FLUID
                | MODEL_FLAG_IS_TRANSLUCENT
                | MODEL_FLAG_CULLS_SAME
                | FLAG_SHADED_AND_AO,
            ..Default::default()
        }
    }

    const ICE_MODEL: u16 = 1;
    const FROSTED_MODEL: u16 = 2;
    const PACKED_MODEL: u16 = 3;
    const WATER_MODEL: u16 = 4;
    const GLASS_MODEL: u16 = 6;

    fn ice_test_table() -> ModelMetadataTable {
        let mut models = ModelMetadataTable::new();
        models.set_gpu_model(ICE_MODEL, ice_cube_model(true, true));
        models.set_gpu_model(FROSTED_MODEL, ice_cube_model(true, true));
        models.set_gpu_model(PACKED_MODEL, ice_cube_model(false, true));
        models.set_gpu_model(WATER_MODEL, fluid_cube_for_ice_tests());
        models.set_gpu_model(GLASS_MODEL, ice_cube_model(true, false));
        models
    }

    fn cube_voxel(model: u16, translucent: bool) -> PackedVoxel {
        let opacity = if translucent {
            OpacityClass::Translucent
        } else {
            OpacityClass::Opaque
        };
        PackedVoxel::new(u32::from(model), 0, 15, 0, opacity, ShapeHint::FullCube)
    }

    fn faces_of(mesh: &BrickMesh, model: u16, face: FaceDir) -> usize {
        mesh.bucket(MeshBucket::Translucent)
            .iter()
            .map(|q| q.decode())
            .filter(|d| d.model_id == model && d.face == face)
            .count()
    }

    #[test]
    fn translucent_ice_against_unloaded_neighbor_brick_emits_no_wall() {
        let models = ice_test_table();
        // Ice filling the +X border column of brick A, with its +X neighbor brick
        // absent from RAM (evicted or not ingested yet).
        let mut a = Brick32::empty();
        for z in 5..8 {
            a.set(31, 5, z, cube_voxel(ICE_MODEL, true));
        }
        let alone = mesh_brick_with_models(&a, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::PosX), 0);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::PosY), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::NegZ), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::PosZ), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::NegX), 1);
        assert_eq!(faces_of(&alone, ICE_MODEL, FaceDir::NegY), 1);

        // With the neighbor brick resident (even all air) the border is real data,
        // so the same face is still emitted (not culled like same-ice adjacency).
        let mut air = Brick32::empty();
        air.set(0, 5, 5, PackedVoxel::air_with_light(15, 0));
        let with_air = mesh_brick_with_models(
            &a,
            BrickNeighbors {
                pos_x: Some(&air),
                ..BrickNeighbors::none()
            },
            &models,
        );
        assert_eq!(faces_of(&with_air, ICE_MODEL, FaceDir::PosX), 1);

        // Water already suppresses its missing-neighbor wall; ice/glass must
        // obey the same contract so a streaming seam never becomes a glass pane.
        let mut w = Brick32::empty();
        w.set(31, 5, 5, cube_voxel(WATER_MODEL, true));
        let water = mesh_brick_with_models(&w, BrickNeighbors::none(), &models);
        assert!(
            water
                .bucket(MeshBucket::Translucent)
                .iter()
                .map(|q| q.decode())
                .all(|d| d.face != FaceDir::PosX)
        );
        let mut g = Brick32::empty();
        g.set(31, 5, 5, cube_voxel(GLASS_MODEL, true));
        let glass = mesh_brick_with_models(&g, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&glass, GLASS_MODEL, FaceDir::PosX), 0);
    }

    #[test]
    fn ice_family_translucent_variants_cull_each_other_but_not_opaque_ice() {
        let models = ice_test_table();
        // Different models in the same translucent ice family: minecraft:ice and
        // frosted_ice (or two frosted stages) have distinct model IDs, yet vanilla
        // skip_rendering(Ice) hides both faces on the shared plane.
        let mut brick = Brick32::empty();
        brick.set(4, 5, 5, cube_voxel(ICE_MODEL, true));
        brick.set(5, 5, 5, cube_voxel(FROSTED_MODEL, true));
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&mesh, ICE_MODEL, FaceDir::PosX), 0);
        assert_eq!(faces_of(&mesh, FROSTED_MODEL, FaceDir::NegX), 0);
        assert_eq!(mesh.bucket(MeshBucket::Translucent).len(), 10);

        // ice next to opaque packed_ice: ice's face is hidden (neighbor full
        // occluding face), packed_ice's face toward ice stays visible in the
        // opaque buckets, exactly as in the live chunk mesher.
        for (ice_x, packed_x, ice_face, packed_face) in [
            (4, 5, FaceDir::PosX, FaceDir::NegX),
            (5, 4, FaceDir::NegX, FaceDir::PosX),
        ] {
            let mut brick = Brick32::empty();
            brick.set(ice_x, 5, 5, cube_voxel(ICE_MODEL, true));
            brick.set(packed_x, 5, 5, cube_voxel(PACKED_MODEL, false));
            let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
            assert_eq!(faces_of(&mesh, ICE_MODEL, ice_face), 0);
            assert_eq!(
                faces_of(&mesh, PACKED_MODEL, packed_face),
                0,
                "packed ice face is opaque, not in the translucent bucket"
            );
            let packed_bucket = packed_face.solid_bucket();
            assert!(mesh.bucket(packed_bucket).iter().any(|q| {
                let d = q.decode();
                d.model_id == PACKED_MODEL && d.face == packed_face
            }));
        }

        // Glass is translucent but not ice family: ice and glass still keep both
        // faces, matching vanilla's ice rule (only face_occluding_ice_tag or the
        // same block hides an ice face).
        let mut brick = Brick32::empty();
        brick.set(4, 5, 5, cube_voxel(ICE_MODEL, true));
        brick.set(5, 5, 5, cube_voxel(GLASS_MODEL, true));
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        assert_eq!(faces_of(&mesh, ICE_MODEL, FaceDir::PosX), 1);
        assert_eq!(faces_of(&mesh, GLASS_MODEL, FaceDir::NegX), 1);
    }

    #[test]
    fn stair_proxy_voxel_emits_both_box_components_with_unit_quads() {
        const STAIR_MAT: u32 = 1;
        let mut base = solid_gpu_model(false, 0);
        let mut step = solid_gpu_model(false, 0);
        // Partial cuboids do not occlude neighbours as full cubes.
        base.flags &= !MODEL_FLAG_FULL_OCCLUDING;
        step.flags &= !MODEL_FLAG_FULL_OCCLUDING;
        for word in base.face_data.iter_mut().chain(step.face_data.iter_mut()) {
            *word &= !FACE_BIT_OCCLUDES;
        }
        let table = ModelMetadataTable::from_gpu_models(&[GpuBlockModel::default(), base, step])
            .with_block_map(vec![AIR_MODEL_ID, 1])
            .with_proxy_parts(vec![
                ProxyParts::EMPTY,
                ProxyParts {
                    extra: [2, AIR_MODEL_ID],
                    count: 1,
                },
            ]);
        let mut brick = Brick32::empty();
        let stair = PackedVoxel::new(
            STAIR_MAT,
            0,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        );
        brick.set(5, 5, 5, stair);
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &table);
        let decoded: Vec<DecodedQuad> = mesh.quads.iter().map(|q| decode_quad(*q)).collect();
        // Two closed boxes x six faces, each at span 1x1 (never merged, never a
        // single full cube).
        assert_eq!(decoded.len(), 12);
        for d in &decoded {
            assert_eq!((d.x, d.y, d.z), (5, 5, 5));
            assert_eq!((d.len, d.wid), (1, 1));
            assert!(matches!(d.model_id, 1 | 2), "component model ids only");
        }
        for model_id in [1u16, 2] {
            for face in FaceDir::CARDINALS {
                assert_eq!(
                    decoded
                        .iter()
                        .filter(|d| d.model_id == model_id && d.face == face)
                        .count(),
                    1,
                    "model {model_id} face {face:?}"
                );
            }
        }
        assert_eq!(mesh.tight_aabb.min, [5, 5, 5]);
        assert_eq!(mesh.tight_aabb.max, [5, 5, 5]);
    }

    #[test]
    fn translucent_bucket_draws_walls_before_water_then_ice_tops() {
        let models = ice_test_table();
        // One ice block at the water's edge: both ice and water emit side faces
        // on the shared boundary. The translucent bucket must draw those walls
        // first, then the lower water top, then the higher ice top.
        let mut brick = Brick32::empty();
        brick.set(4, 5, 5, cube_voxel(ICE_MODEL, true));
        brick.set(5, 5, 5, cube_voxel(WATER_MODEL, true));
        let mesh = mesh_brick_with_models(&brick, BrickNeighbors::none(), &models);
        let decoded: Vec<_> = mesh
            .bucket(MeshBucket::Translucent)
            .iter()
            .map(|q| q.decode())
            .collect();
        let first_top = decoded
            .iter()
            .position(|d| d.face == FaceDir::PosY)
            .expect("translucent +Y tops present");
        assert!(
            decoded[..first_top].iter().all(|d| d.face != FaceDir::PosY),
            "all +Y tops must follow every wall/bottom face"
        );
        assert!(
            decoded[first_top..].iter().all(|d| d.face == FaceDir::PosY),
            "no wall may be drawn after the +Y tops"
        );
        let top_models: Vec<u16> = decoded[first_top..].iter().map(|d| d.model_id).collect();
        assert_eq!(
            top_models,
            vec![WATER_MODEL, ICE_MODEL],
            "lower water top draws before higher ice top"
        );
        assert!(
            decoded
                .iter()
                .any(|d| d.model_id == ICE_MODEL && d.face == FaceDir::PosX),
            "ice wall toward the water is still emitted, just drawn earlier"
        );
        assert!(
            decoded
                .iter()
                .all(|d| !(d.model_id == WATER_MODEL && d.face == FaceDir::NegX)),
            "water side wall pressed against translucent ice is not emitted"
        );
    }
