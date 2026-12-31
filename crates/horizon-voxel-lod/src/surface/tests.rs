use std::collections::HashMap;

use super::edge_profile::*;
use super::extract::*;
use super::inpaint::*;
use crate::ingest::{DenseSection, SECTION_SIZE};
use crate::voxel::{OpacityClass, PackedVoxel, ShapeHint};

    const ID_STONE: u32 = 1;
    const ID_GRASS: u32 = 2;
    const ID_DIRT: u32 = 3;
    const ID_ORE: u32 = 4;
    const ID_WATER: u32 = 5;
    const ID_LAVA: u32 = 6;
    const ID_LEAVES: u32 = 7;
    const ID_LOG: u32 = 8;
    const ID_FLOWER: u32 = 9;
    const ID_SAND: u32 = 10;
    const ID_SNOW: u32 = 11;

    fn stone() -> PackedVoxel {
        PackedVoxel::new(ID_STONE, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn grass() -> PackedVoxel {
        PackedVoxel::new(
            ID_GRASS,
            1,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        )
    }

    fn dirt() -> PackedVoxel {
        PackedVoxel::new(ID_DIRT, 1, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn ore() -> PackedVoxel {
        PackedVoxel::new(ID_ORE, 0, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn sand() -> PackedVoxel {
        PackedVoxel::new(ID_SAND, 2, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn water() -> PackedVoxel {
        PackedVoxel::new(
            ID_WATER,
            3,
            12,
            0,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        )
    }

    fn lava() -> PackedVoxel {
        PackedVoxel::new(
            ID_LAVA,
            0,
            15,
            15,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        )
    }

    fn leaves() -> PackedVoxel {
        PackedVoxel::new(
            ID_LEAVES,
            1,
            12,
            0,
            OpacityClass::Transparent,
            ShapeHint::FullCube,
        )
    }

    fn log() -> PackedVoxel {
        PackedVoxel::new(ID_LOG, 1, 14, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn flower() -> PackedVoxel {
        PackedVoxel::new(
            ID_FLOWER,
            1,
            15,
            0,
            OpacityClass::Transparent,
            ShapeHint::Cross,
        )
    }

    fn snow_layer() -> PackedVoxel {
        PackedVoxel::new(
            ID_SNOW,
            1,
            15,
            0,
            OpacityClass::Transparent,
            ShapeHint::Slab,
        )
    }

    fn set_block(
        sections: &mut HashMap<i32, DenseSection>,
        x: usize,
        y: i32,
        z: usize,
        v: PackedVoxel,
    ) {
        let sy = y.div_euclid(16);
        let ly = y.rem_euclid(16) as usize;
        sections
            .entry(sy)
            .or_insert_with(DenseSection::empty)
            .set(x, ly, z, v);
    }

    fn get_block(sections: &[(i32, DenseSection)], x: usize, y: i32, z: usize) -> PackedVoxel {
        let sy = y.div_euclid(16);
        let ly = y.rem_euclid(16) as usize;
        sections
            .iter()
            .find(|(s, _)| *s == sy)
            .map_or(PackedVoxel::AIR, |(_, sec)| sec.get(x, ly, z))
    }

    fn to_vec(map: HashMap<i32, DenseSection>) -> Vec<(i32, DenseSection)> {
        let mut v: Vec<_> = map.into_iter().collect();
        v.sort_by_key(|(sy, _)| *sy);
        v
    }

    #[test]
    fn underground_cave_and_ores_stripped_to_zero() {
        let mut world = HashMap::new();
        // Flat plains chunk from y=-32..=64 with a big underground cave and ore veins.
        for y in -32i32..=64 {
            for z in 0..16 {
                for x in 0..16 {
                    let v = if y == 64 {
                        grass()
                    } else if y >= 61 {
                        dirt()
                    } else if (x + z + y.rem_euclid(7) as usize).is_multiple_of(11) && y < 40 {
                        ore()
                    } else {
                        stone()
                    };
                    set_block(&mut world, x, y, z, v);
                }
            }
        }
        // Carve a large underground cave chamber at y=10..=25.
        for y in 10..=25 {
            for z in 2..14 {
                for x in 2..14 {
                    set_block(&mut world, x, y, z, PackedVoxel::AIR);
                }
            }
        }

        let input = to_vec(world);
        let (out, stats) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        assert_eq!(stats.cave_openings_inpainted, 0);
        // Underground sections (< 3) must be completely dropped!
        assert!(
            out.iter().all(|(sy, _)| *sy >= 3),
            "underground section survived: {:?}",
            out.iter().map(|(sy, _)| sy).collect::<Vec<_>>()
        );
        // Every interior column keeps ONLY the surface grass block at y=64.
        for z in 1..15 {
            for x in 1..15 {
                assert_eq!(get_block(&out, x, 64, z).block_id(), ID_GRASS);
                for y in -32..64 {
                    assert!(
                        get_block(&out, x, y, z).is_air(),
                        "buried voxel leaked at ({x},{y},{z})"
                    );
                }
            }
        }
        assert!(
            stats.kept_pct() < 5.0,
            "expected huge reduction, got {:.2}%",
            stats.kept_pct()
        );
    }

    #[test]
    fn steep_mountain_cliff_keeps_watertight_vertical_skirt() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                // Vertical 20-block cliff along x=8.
                let top_y = if x < 8 { 84 } else { 64 };
                for y in 48..=top_y {
                    let v = if y == top_y { grass() } else { stone() };
                    set_block(&mut world, x, y, z, v);
                }
            }
        }

        let input = to_vec(world);
        let (out, stats) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        assert_eq!(stats.cave_openings_inpainted, 0, "cliff falsely flattened");
        // High edge at x=7 borders low side x=8 (y=64) -> must keep watertight skirt down to y=63.
        for z in 0..16 {
            for y in 63..=84 {
                assert!(
                    get_block(&out, 7, y, z).is_opaque(),
                    "cliff skirt hole at (7,{y},{z})"
                );
            }
            // Lower flat column at x=8 has no lower neighbor -> keeps y=64 only.
            assert_eq!(get_block(&out, 8, 64, z).block_id(), ID_GRASS);
            assert!(
                get_block(&out, 7, 50, z).is_air(),
                "deep cliff interior not stripped"
            );
        }
    }

    #[test]
    fn stripped_shell_wall_retains_neighbor_air_light_as_fallback() {
        let mut world = HashMap::new();
        // Same cliff layout as above: stone() carries sky=0/block=0, like live
        // opaque ice or rock. Explicitly lit air exists beside the high wall.
        for z in 0..16 {
            for x in 0..16 {
                let top_y = if x < 8 { 40 } else { 33 };
                for y in 32..=top_y {
                    set_block(&mut world, x, y, z, stone());
                }
            }
        }
        set_block(&mut world, 8, 36, 8, PackedVoxel::air_with_light(15, 11));

        let (out, stats) = extract_chunk_surface(
            &to_vec(world),
            ChunkSurfaceConfig::default(),
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(stats.cave_openings_inpainted, 0);
        // The side wall's adjacent air cell is stripped from the shell, but the
        // opaque stone must remember its exposure for the missing-neighbor fallback.
        let wall = get_block(&out, 7, 36, 8);
        assert_eq!(wall.block_id(), ID_STONE);
        assert_eq!((wall.sky_light(), wall.block_light()), (15, 11));
    }

    #[test]
    fn ocean_keeps_water_and_seabed_and_strips_below() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                for y in 0..=45 {
                    set_block(&mut world, x, y, z, if y == 45 { sand() } else { stone() });
                }
                for y in 46..=62 {
                    set_block(&mut world, x, y, z, water());
                }
            }
        }

        let input = to_vec(world);
        let cfg = ChunkSurfaceConfig::default();
        let (out, stats) = extract_chunk_surface(
            &input,
            cfg,
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        assert_eq!(stats.cave_openings_inpainted, 0, "ocean falsely flattened");
        for z in 0..16 {
            for x in 0..16 {
                for y in 46..=62 {
                    assert_eq!(get_block(&out, x, y, z).block_id(), ID_WATER);
                }
                assert_eq!(get_block(&out, x, 45, z).block_id(), ID_SAND);
                let on_edge = x == 0 || x == 15 || z == 0 || z == 15;
                let skirt_bottom = if on_edge {
                    45 - cfg.edge_skirt_depth
                } else {
                    45
                };
                for y in skirt_bottom..45 {
                    assert!(
                        get_block(&out, x, y, z).is_opaque(),
                        "missing chunk-edge seabed skirt at ({x},{y},{z})"
                    );
                }
                for y in 0..skirt_bottom {
                    assert!(
                        get_block(&out, x, y, z).is_air(),
                        "below seabed skirt kept at ({x},{y},{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn submerged_cross_plants_kept_in_water_column_while_surface_flowers_kept() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                set_block(&mut world, x, 45, z, sand());
                for y in 46..=62 {
                    set_block(&mut world, x, y, z, water());
                }
            }
        }
        // Submerged kelp/seagrass (cross plant inside water volume).
        set_block(&mut world, 4, 46, 4, flower());
        set_block(&mut world, 4, 47, 4, flower());
        // Above-water flower on a tiny dry island column.
        set_block(&mut world, 10, 64, 10, grass());
        set_block(&mut world, 10, 65, 10, flower());

        let input = to_vec(world);
        let (out, _) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        // The submerged kelp/seagrass voxels must survive as their own cutout
        // material instead of being overwritten with water.
        assert_eq!(get_block(&out, 4, 46, 4).block_id(), ID_FLOWER);
        assert_eq!(get_block(&out, 4, 47, 4).block_id(), ID_FLOWER);
        assert_eq!(
            get_block(&out, 4, 46, 4).shape_hint(),
            ShapeHint::Cross,
            "submerged plants keep their cross model hint"
        );
        // The enclosing water column stays complete around and above them.
        assert_eq!(get_block(&out, 4, 48, 4).block_id(), ID_WATER);
        assert_eq!(get_block(&out, 3, 46, 4).block_id(), ID_WATER);
        assert_eq!(get_block(&out, 4, 46, 5).block_id(), ID_WATER);
        assert_eq!(get_block(&out, 4, 45, 4).block_id(), ID_SAND);
        assert_eq!(get_block(&out, 10, 65, 10).block_id(), flower().block_id());
    }

    #[test]
    fn steep_river_seabed_keeps_watertight_vertical_skirt() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                let bed_y = if x < 8 { 58 } else { 52 };
                for y in 0..=bed_y {
                    set_block(
                        &mut world,
                        x,
                        y,
                        z,
                        if y == bed_y { sand() } else { stone() },
                    );
                }
                for y in (bed_y + 1)..=62 {
                    set_block(&mut world, x, y, z, water());
                }
            }
        }

        let input = to_vec(world);
        let (out, _) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        // Interior drop column (x=7, z=8) must keep solid skirt strata down to y=51.
        for y in 51..=58 {
            assert!(
                get_block(&out, 7, y, 8).is_opaque(),
                "missing seabed drop skirt at (7,{y},8)"
            );
        }
        assert!(
            get_block(&out, 7, 50, 8).is_air(),
            "unexpected block kept below seabed skirt"
        );
        // Flat interior column (x=4, z=8) keeps only seabed y=58.
        assert_eq!(get_block(&out, 4, 58, 8).block_id(), ID_SAND);
        assert!(get_block(&out, 4, 57, 8).is_air());
    }

    #[test]
    fn lava_pool_keeps_surface_only_and_strips_everything_below() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                for y in 0..=40 {
                    set_block(&mut world, x, y, z, stone());
                }
                if (4..12).contains(&x) && (4..12).contains(&z) {
                    // Deep lava pool from y=41..=50.
                    for y in 41..=50 {
                        set_block(&mut world, x, y, z, lava());
                    }
                } else {
                    for y in 41..=51 {
                        set_block(&mut world, x, y, z, stone());
                    }
                }
            }
        }

        let input = to_vec(world);
        let (out, stats) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        assert_eq!(stats.cave_openings_inpainted, 0);
        for z in 5..11 {
            for x in 5..11 {
                assert_eq!(get_block(&out, x, 50, z).block_id(), ID_LAVA);
                // 1-block backing bed at y=49 prevents void holes under lava pools,
                // while everything deeper (y < 49) is stripped.
                assert_eq!(get_block(&out, x, 49, z).block_id(), ID_LAVA);
                for y in 0..49 {
                    assert!(
                        get_block(&out, x, y, z).is_air(),
                        "voxel leaked deep below lava at ({x},{y},{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn trees_and_cross_vegetation_preserved_above_ground() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                for y in 50..=64 {
                    set_block(&mut world, x, y, z, if y == 64 { grass() } else { dirt() });
                }
            }
        }
        // Tree trunk + canopy + flower.
        for y in 65..=70 {
            set_block(&mut world, 8, y, 8, log());
        }
        for y in 69..=72 {
            for z in 6..=10 {
                for x in 6..=10 {
                    if get_block(&to_vec(world.clone()), x, y, z).is_air() {
                        set_block(&mut world, x, y, z, leaves());
                    }
                }
            }
        }
        set_block(&mut world, 3, 65, 3, flower());

        let input = to_vec(world);
        let (out, _) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        for y in 65..=70 {
            assert_eq!(get_block(&out, 8, y, 8).block_id(), ID_LOG);
        }
        assert_eq!(get_block(&out, 8, 64, 8).block_id(), ID_GRASS);
        assert_eq!(get_block(&out, 6, 71, 6).block_id(), ID_LEAVES);
        assert_eq!(get_block(&out, 3, 65, 3).block_id(), ID_FLOWER);
        assert!(get_block(&out, 8, 60, 8).is_air());
    }

    #[test]
    fn snow_layer_over_canopy_is_preserved_without_replacing_leaves() {
        let mut world = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                for y in 50..=64 {
                    set_block(&mut world, x, y, z, if y == 64 { grass() } else { dirt() });
                }
            }
        }
        // Snow-covered spruce crown: leaves occupy Y=69..=72 and snow caps only
        // the top leaf layer at Y=73, as vanilla snowy-taiga decoration emits it.
        for y in 69..=72 {
            for z in 6..=9 {
                for x in 6..=9 {
                    set_block(&mut world, x, y, z, leaves());
                }
            }
        }
        for z in 6..=9 {
            for x in 6..=9 {
                set_block(&mut world, x, 73, z, snow_layer());
            }
        }

        let input = to_vec(world);
        let (out, _) = extract_chunk_surface(
            &input,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        // The thin snow cap and all leaves under it must survive. Before the LUT
        // classified snow layers as overlays, Y=73 was treated as opaque ground:
        // the leaves were replaced by snow voxels and a false snow skirt dropped
        // toward the terrain.
        assert_eq!(get_block(&out, 6, 73, 6).block_id(), ID_SNOW);
        for y in 69..=72 {
            assert_eq!(
                get_block(&out, 6, y, 6).block_id(),
                ID_LEAVES,
                "leaf at Y={y}"
            );
        }
        assert!(get_block(&out, 6, 68, 6).is_air());
        assert_eq!(get_block(&out, 0, 64, 0).block_id(), ID_GRASS);
    }

    #[test]
    fn cave_mouth_in_plains_and_desert_is_inpainted() {
        for (surface_vox, expected_id) in [(grass(), ID_GRASS), (sand(), ID_SAND)] {
            let mut world = HashMap::new();
            for z in 0..16 {
                for x in 0..16 {
                    let in_pit = (6..=9).contains(&x) && (6..=9).contains(&z);
                    let top_y = if in_pit { 48 } else { 64 };
                    for y in 40..=top_y {
                        set_block(
                            &mut world,
                            x,
                            y,
                            z,
                            if y == top_y { surface_vox } else { stone() },
                        );
                    }
                    if in_pit {
                        // Mark dark air above pit floor like a cave shaft.
                        set_block(&mut world, x, 49, z, PackedVoxel::air_with_light(2, 0));
                    } else {
                        set_block(&mut world, x, 65, z, PackedVoxel::air_with_light(15, 0));
                    }
                }
            }

            let input = to_vec(world);
            let (out, stats) = extract_chunk_surface(
                &input,
                ChunkSurfaceConfig::default(),
                |v| v.block_id() == ID_WATER,
                |v| v.block_id() == ID_LAVA,
                |v| v.block_id() == ID_LOG,
            );

            assert_eq!(stats.cave_openings_inpainted, 16);
            for z in 6..=9 {
                for x in 6..=9 {
                    let patched = get_block(&out, x, 64, z);
                    assert_eq!(patched.block_id(), expected_id);
                    assert_eq!(patched.sky_light(), 15);
                    assert!(
                        get_block(&out, x, 48, z).is_air(),
                        "dark cave floor remained at ({x},48,{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn river_and_open_slope_not_falsely_inpainted() {
        // River channel carved through plains filled with water.
        let mut river = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                let in_river = (6..=9).contains(&x);
                let bed_y = if in_river { 54 } else { 64 };
                for y in 48..=bed_y {
                    set_block(
                        &mut river,
                        x,
                        y,
                        z,
                        if y == bed_y { sand() } else { stone() },
                    );
                }
                if in_river {
                    for y in 55..=62 {
                        set_block(&mut river, x, y, z, water());
                    }
                }
            }
        }
        let river_in = to_vec(river);
        let (river_out, river_stats) = extract_chunk_surface(
            &river_in,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );
        assert_eq!(river_stats.cave_openings_inpainted, 0);
        assert_eq!(get_block(&river_out, 7, 62, 7).block_id(), ID_WATER);
        assert_eq!(get_block(&river_out, 7, 54, 7).block_id(), ID_SAND);

        // Open mountain slope descending monotonically across X.
        let mut slope = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                let top_y = 96 - x as i32 * 2;
                for y in 50..=top_y {
                    set_block(
                        &mut slope,
                        x,
                        y,
                        z,
                        if y == top_y { grass() } else { stone() },
                    );
                }
            }
        }
        let slope_in = to_vec(slope);
        let (slope_out, slope_stats) = extract_chunk_surface(
            &slope_in,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );
        assert_eq!(slope_stats.cave_openings_inpainted, 0);
        for x in 0..16 {
            let expected_y = 96 - x as i32 * 2;
            assert_eq!(get_block(&slope_out, x, expected_y, 8).block_id(), ID_GRASS);
        }

        // Dry sunlit 3-sided valley end (walls on -X, -Z, +Z; open toward +X) must not flatten.
        let mut valley = HashMap::new();
        for z in 0..16 {
            for x in 0..16 {
                let in_valley = x >= 4 && (5..=10).contains(&z);
                let top_y = if in_valley { 54 } else { 66 };
                for y in 48..=top_y {
                    set_block(
                        &mut valley,
                        x,
                        y,
                        z,
                        if y == top_y { grass() } else { stone() },
                    );
                }
                set_block(
                    &mut valley,
                    x,
                    top_y + 1,
                    z,
                    PackedVoxel::air_with_light(15, 0),
                );
            }
        }
        let valley_in = to_vec(valley);
        let (valley_out, valley_stats) = extract_chunk_surface(
            &valley_in,
            ChunkSurfaceConfig::default(),
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );
        assert_eq!(valley_stats.cave_openings_inpainted, 0);
        assert_eq!(get_block(&valley_out, 5, 54, 7).block_id(), ID_GRASS);

        // Verify no returned section is air-light-only (every returned section has non-air voxels).
        for (sy, sec) in &valley_out {
            let mut has_non_air = false;
            for y in 0..SECTION_SIZE {
                for z in 0..SECTION_SIZE {
                    for x in 0..SECTION_SIZE {
                        if sec.get(x, y, z).is_non_empty() {
                            has_non_air = true;
                        }
                    }
                }
            }
            assert!(has_non_air, "section {sy} contains only lit air");
        }
    }

    #[test]
    fn grass_cliff_skirt_and_inpaint_emit_dirt_not_stacked_grass() {
        let mut world = HashMap::new();
        // Build a cliff along x=7 (top y=40) dropping sharply to x=8 (top y=33).
        // Leave air immediately underneath x=7 to exercise the non-opaque skirt fallback.
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                let top_y = if x <= 7 { 40 } else { 33 };
                set_block(&mut world, x, top_y, z, grass());
                if x != 7 {
                    for y in 32..top_y {
                        set_block(&mut world, x, y, z, stone());
                    }
                }
            }
        }

        let input = to_vec(world);
        let (out, _stats) = extract_chunk_surface_with_skirt(
            &input,
            ChunkSurfaceConfig::default(),
            |_| false,
            |_| false,
            |_| false,
            |v| {
                if v.block_id() == ID_GRASS {
                    PackedVoxel::new(
                        ID_STONE,
                        v.biome_id(),
                        v.sky_light(),
                        v.block_light(),
                        OpacityClass::Opaque,
                        ShapeHint::FullCube,
                    )
                } else {
                    v
                }
            },
        );

        for z in 0..SECTION_SIZE {
            assert_eq!(get_block(&out, 7, 40, z).block_id(), ID_GRASS);
            for y in 32..40 {
                assert_eq!(
                    get_block(&out, 7, y, z).block_id(),
                    ID_STONE,
                    "cliff skirt at (7,{y},{z}) must emit subsurface block, not stacked grass_block"
                );
            }
        }
    }

    #[test]
    fn open_ravine_and_overhang_keep_floor_and_walls_without_dirt_seal() {
        let mut world = HashMap::new();
        let dirt =
            || PackedVoxel::new(ID_DIRT, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let sky_air = || PackedVoxel::air_with_light(12, 0);

        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                // Solid base below the ravine floor.
                for y in 40..=50 {
                    set_block(&mut world, x, y, z, stone());
                }
                if (4..=11).contains(&x) {
                    // Open sunlit ravine floor at y = 50, sunlit air up to y = 65.
                    for y in 51..=65 {
                        set_block(&mut world, x, y, z, sky_air());
                    }
                    // Overhang arch / roof spanning x = 4..=7 at y = 66..=68.
                    if x <= 7 {
                        for y in 66..=67 {
                            set_block(&mut world, x, y, z, stone());
                        }
                        set_block(&mut world, x, 68, z, grass());
                        set_block(&mut world, x, 69, z, sky_air());
                    }
                } else {
                    // Ravine side walls rising to y = 68.
                    for y in 51..=67 {
                        set_block(&mut world, x, y, z, stone());
                    }
                    set_block(&mut world, x, 68, z, grass());
                    set_block(&mut world, x, 69, z, sky_air());
                }
            }
        }

        let input = to_vec(world);
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            ..ChunkSurfaceConfig::default()
        };
        let (out, stats) = extract_chunk_surface_with_skirt(
            &input,
            cfg,
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
            |v| if v.block_id() == ID_GRASS { dirt() } else { v },
        );

        assert_eq!(stats.cave_openings_inpainted, 0);
        // Overhang roof top and sunlit ravine floor beneath it must both be kept.
        assert_eq!(get_block(&out, 6, 68, 8).block_id(), ID_GRASS);
        assert_eq!(get_block(&out, 6, 50, 8).block_id(), ID_STONE);
        // Overhang underside (y = 66) exposed to sky_air at y = 65 must be kept.
        assert_eq!(get_block(&out, 6, 66, 8).block_id(), ID_STONE);
        // Ravine walls facing sunlit air must be kept.
        assert_eq!(get_block(&out, 3, 55, 8).block_id(), ID_STONE);
        assert_eq!(get_block(&out, 12, 55, 8).block_id(), ID_STONE);
        // Mouth under the overhang (x = 7, y = 55) must remain open air, NOT dirt curtain.
        assert!(
            get_block(&out, 7, 55, 8).is_air(),
            "cave mouth under overhang must stay open, got {:?}",
            get_block(&out, 7, 55, 8)
        );
        // Deep buried stone (y = 45) far from sunlit air must remain stripped.
        assert!(get_block(&out, 6, 45, 8).is_air());
    }

    #[test]
    fn deep_dark_underground_cave_still_stripped() {
        let mut world = HashMap::new();
        let dark_air = || PackedVoxel::air_with_light(0, 0);
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 0..=64 {
                    set_block(&mut world, x, y, z, if y == 64 { grass() } else { stone() });
                }
                set_block(&mut world, x, 65, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        // Carve a completely enclosed dark cave room at y = 10..=18, x/z = 4..=11.
        for z in 4..=11 {
            for x in 4..=11 {
                for y in 10..=18 {
                    set_block(&mut world, x, y, z, dark_air());
                }
            }
        }

        let input = to_vec(world);
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            ..ChunkSurfaceConfig::default()
        };
        let (out, stats) = extract_chunk_surface(
            &input,
            cfg,
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );

        assert_eq!(stats.cave_openings_inpainted, 0);
        // Surface stays intact.
        assert_eq!(get_block(&out, 8, 64, 8).block_id(), ID_GRASS);
        // All walls/floor/ceiling around the dark underground cave must stay stripped.
        assert!(get_block(&out, 8, 9, 8).is_air());
        assert!(get_block(&out, 8, 19, 8).is_air());
        assert!(get_block(&out, 3, 14, 8).is_air());
        assert!(get_block(&out, 12, 14, 8).is_air());
    }

    #[test]
    fn dark_boundary_cap_seals_sunlit_to_dark_cave_transition_watertight() {
        let mut world = HashMap::new();
        let sky_air = || PackedVoxel::air_with_light(6, 0);
        // Include both explicit dark air and raw() == 0 dark air inside loaded sections.
        let explicit_dark_air = || PackedVoxel::air_with_light(0, 1);

        // Build a solid hillside from y = 32..=64 with a horizontal tunnel at y = 40..=44,
        // z = 6..=9 running from x = 0..=15.
        // x = 0..=6: sunlit tunnel air (sky_light = 6).
        // x = 7: transition dark air (sky_light = 0, raw() == 0 on y=42, explicit dark elsewhere).
        // x = 8..=15: deeper dark cave air (sky_light = 0).
        // Also leave a missing unloaded section at sy = 1 (y = 16..=31) to ensure missing
        // sections are never capped.
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 32..=64 {
                    set_block(&mut world, x, y, z, if y == 64 { grass() } else { stone() });
                }
                set_block(&mut world, x, 65, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        for z in 6..=9 {
            for y in 40..=44 {
                for x in 0..=6 {
                    set_block(&mut world, x, y, z, sky_air());
                }
                let dark = if y == 42 {
                    PackedVoxel::AIR
                } else {
                    explicit_dark_air()
                };
                set_block(&mut world, 7, y, z, dark);
                for x in 8..=15 {
                    set_block(&mut world, x, y, z, PackedVoxel::AIR);
                }
            }
        }

        // Also verify above-surface air directly beside sunlit air is never capped.
        set_block(&mut world, 2, 65, 2, PackedVoxel::AIR);

        // Verify a missing section below (sy = 1, y = 16..=31) touching sunlit air at y = 32
        // does NOT receive dark cap voxels because grid.section(1) is None.
        set_block(&mut world, 1, 32, 1, sky_air());

        let input = to_vec(world);
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            ..ChunkSurfaceConfig::default()
        };
        let (out, stats) = extract_chunk_surface_with_skirt(
            &input,
            cfg,
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
            |v| if v.block_id() == ID_GRASS { dirt() } else { v },
        );

        assert_eq!(stats.cave_openings_inpainted, 0);
        // Sunlit tunnel interior remains open air, and sunlit walls around it stay kept.
        for z in 6..=9 {
            for y in 40..=44 {
                assert!(
                    get_block(&out, 5, y, z).is_air(),
                    "sunlit cave air was wrongly capped at (5,{y},{z})"
                );
                // Every x = 7 dark boundary cell (including raw() == 0 at y = 42) must be
                // sealed by a dark opaque stone cap with sky_light == 0 and block_light == 0.
                let cap = get_block(&out, 7, y, z);
                assert!(
                    cap.is_opaque(),
                    "missing dark boundary cap at (7,{y},{z}), got {cap:?}"
                );
                assert_eq!(cap.block_id(), ID_STONE, "cap should borrow cave stone");
                assert_eq!(cap.sky_light(), 0);
                assert_eq!(cap.block_light(), 0);
                assert_eq!(cap.shape_hint(), ShapeHint::FullCube);
                // Deeper dark cave cells remain stripped AIR.
                for x in 8..=15 {
                    assert!(
                        get_block(&out, x, y, z).is_air(),
                        "deep dark cave cell was wrongly capped at ({x},{y},{z})"
                    );
                }
            }
            // Sunlit tunnel floor/ceiling remain intact.
            assert_eq!(get_block(&out, 5, 39, z).block_id(), ID_STONE);
            assert_eq!(get_block(&out, 5, 45, z).block_id(), ID_STONE);
        }
        // Above-surface air untouched.
        assert!(get_block(&out, 2, 65, 2).is_air());
        // Missing unloaded section (sy = 1, y = 31) untouched.
        assert!(get_block(&out, 1, 31, 1).is_air());
    }

    #[test]
    fn sunlit_water_under_overhang_keeps_water_column_and_seabed() {
        let mut world = HashMap::new();
        let sky_air = || PackedVoxel::air_with_light(8, 0);
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 40..=59 {
                    set_block(&mut world, x, y, z, stone());
                }
                for y in 60..=62 {
                    set_block(&mut world, x, y, z, water());
                }
                for y in 63..=74 {
                    set_block(&mut world, x, y, z, sky_air());
                }
                // Stone overhang across the entire chunk so col.kind == Solid.
                set_block(&mut world, x, 75, z, stone());
                set_block(&mut world, x, 76, z, grass());
                set_block(&mut world, x, 77, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let input = to_vec(world);
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            ..ChunkSurfaceConfig::default()
        };
        let (out, _) = extract_chunk_surface(
            &input,
            cfg,
            |v| v.block_id() == ID_WATER,
            |v| v.block_id() == ID_LAVA,
            |v| v.block_id() == ID_LOG,
        );
        for y in 60..=62 {
            assert_eq!(get_block(&out, 8, y, 8).block_id(), ID_WATER);
        }
        assert_eq!(get_block(&out, 8, 59, 8).block_id(), ID_STONE);
        assert!(get_block(&out, 8, 58, 8).is_air());
    }

    #[test]
    fn cross_chunk_neighbor_seals_cliff_wall_and_dark_cave_seam() {
        // Chunk A (cliff facing -Z at z=0): surface y=88, edge_skirt keeps 82..=88,
        // solid cliff wall at y=75..=81, dark cave air at y=70..=72, solid floor below.
        let mut chunk_a = HashMap::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 64..=88 {
                    if z == 0 && (70..=72).contains(&y) && (4..=6).contains(&x) {
                        set_block(&mut chunk_a, x, y, z, PackedVoxel::AIR);
                    } else {
                        set_block(&mut chunk_a, x, y, z, stone());
                    }
                }
                set_block(&mut chunk_a, x, 89, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        // Chunk B (open valley immediately north at z=15, surface y=64 -> open sky from y=65).
        let mut chunk_b = HashMap::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                set_block(&mut chunk_b, x, 64, z, stone());
                set_block(&mut chunk_b, x, 65, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            ..ChunkSurfaceConfig::default()
        };
        let in_b = to_vec(chunk_b);
        let (_, _, edge_b) = extract_chunk_surface_with_neighbors(
            &in_b,
            cfg,
            [None, None, None, None],
            |_| false,
            |_| false,
            |_| false,
            |v| v,
        );
        // Pass Chunk B's +Z edge strip as Chunk A's -Z neighbor (index 2).
        let in_a = to_vec(chunk_a);
        let (out_a, _, _) = extract_chunk_surface_with_neighbors(
            &in_a,
            cfg,
            [None, None, Some(&edge_b.sunlit[3]), None],
            |_| false,
            |_| false,
            |_| false,
            |v| v,
        );
        // Exposed cliff face y=75..=81 at z=0 must be kept with sky_light=15.
        for y in 75..=81 {
            let v = get_block(&out_a, 5, y, 0);
            assert_eq!(v.block_id(), ID_STONE, "missing cross-chunk cliff at y={y}");
            assert_eq!(v.sky_light(), 15);
        }
        // Dark cave mouth y=70..=72 at z=0 must be sealed by a dark cap (sky=0, blk=0).
        for y in 70..=72 {
            let cap = get_block(&out_a, 5, y, 0);
            assert!(cap.is_opaque(), "missing cross-chunk dark cap at y={y}");
            assert_eq!(cap.sky_light(), 0);
            assert_eq!(cap.block_light(), 0);
        }
        // Interior dark cave cell at z=1 (not bordering sunlit air) remains stripped.
        assert!(get_block(&out_a, 5, 76, 1).is_air());
        // Verify order-independent deferral: ingesting Chunk A without neighbor B populates border_cells[2].
        let (_, _, edge_a_deferred) = extract_chunk_surface_with_neighbors(
            &in_a,
            cfg,
            [None, None, None, None],
            |_| false,
            |_| false,
            |_| false,
            |v| v,
        );
        assert!(
            edge_a_deferred.border_cells[2]
                .iter()
                .any(|c| c.u == 5 && c.y == 78 && !c.is_dark_air)
        );
        assert!(
            edge_a_deferred.border_cells[2]
                .iter()
                .any(|c| c.u == 5 && c.y == 71 && c.is_dark_air)
        );
    }

    #[test]
    fn cross_chunk_deep_river_keeps_vertical_underwater_bank_wall() {
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            edge_skirt_depth: 6,
            ..ChunkSurfaceConfig::default()
        };
        // Chunk B (north, z=15 edge): deep river with water Y=51..=62 and seabed at Y=50.
        let mut sec_b3 = DenseSection::empty();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for ly in 0..SECTION_SIZE {
                    let y = 48 + ly as i32;
                    if y <= 50 {
                        sec_b3.set(x, ly, z, stone());
                    } else if y <= 62 {
                        sec_b3.set(x, ly, z, water());
                    } else {
                        sec_b3.set(x, ly, z, PackedVoxel::air_with_light(15, 0));
                    }
                }
            }
        }
        let (_, _, edge_b) = extract_chunk_surface_with_neighbors(
            &[(3, sec_b3)],
            cfg,
            [None, None, None, None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );
        // Chunk A (south, z=0 edge): solid riverbank at Y=63 (13 blocks above B's riverbed!).
        let mut sec_a3 = DenseSection::filled(stone());
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                sec_a3.set(x, 15, z, grass()); // y = 63
            }
        }
        let (out_a, _, _) = extract_chunk_surface_with_neighbors(
            &[(3, sec_a3)],
            cfg,
            [None, None, Some(&edge_b.sunlit[3]), None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );
        // Bank wall at z=0 MUST remain solid all the way down to Y=51 (below edge_skirt_depth=6!).
        for y in 51..=63 {
            let v = get_block(&out_a, 5, y, 0);
            assert!(
                v.is_non_empty(),
                "missing underwater bank wall voxel at y={y} (would expose sky through river)"
            );
        }
    }

    #[test]
    fn cross_chunk_flooded_underwater_cave_seals_seam_watertight() {
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: false,
            edge_skirt_depth: 6,
            ..ChunkSurfaceConfig::default()
        };
        let dark_water = || water().with_sky_light(0);
        let dark_plant = || flower().with_sky_light(0);

        // Chunk B (north, z=15 edge): deep ocean water Y=25..=62 and seabed at Y=24.
        let mut world_b = HashMap::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 16..=24 {
                    set_block(&mut world_b, x, y, z, stone().with_sky_light(0));
                }
                for y in 25..=62 {
                    let sky = (y - 48).clamp(0, 14) as u8;
                    set_block(&mut world_b, x, y, z, water().with_sky_light(sky));
                }
                set_block(&mut world_b, x, 63, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let in_b = to_vec(world_b);
        let (_, _, edge_b) = extract_chunk_surface_with_neighbors(
            &in_b,
            cfg,
            [None, None, None, None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );

        // Chunk A (south, z=0 edge): seabed lip at Y=39..=40, flooded dark underwater
        // cave (water + non-opaque plant) at z=0, Y=26..=38, solid stone behind at z=1..15.
        let mut world_a = HashMap::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 16..=40 {
                    let v = if z == 0 && (26..=38).contains(&y) {
                        if y == 30 && x == 5 {
                            dark_plant()
                        } else {
                            dark_water()
                        }
                    } else {
                        stone().with_sky_light(0)
                    };
                    set_block(&mut world_a, x, y, z, v);
                }
                for y in 41..=62 {
                    let sky = (y - 48).clamp(0, 14) as u8;
                    set_block(&mut world_a, x, y, z, water().with_sky_light(sky));
                }
                set_block(&mut world_a, x, 63, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let in_a = to_vec(world_a);

        // Order 1: Chunk B already present when Chunk A extracts.
        let (out_a_immediate, _, _) = extract_chunk_surface_with_neighbors(
            &in_a,
            cfg,
            [None, None, Some(&edge_b.sunlit[3]), None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );
        for y in 25..=40 {
            let v = get_block(&out_a_immediate, 5, y, 0);
            assert!(
                v.is_opaque(),
                "immediate seam cell (5,{y},0) must be opaque (not translucent water/void), got {v:?}"
            );
        }

        // Order 2: Chunk A extracts first without neighbor B, then Chunk B arrives and
        // patches `edge_a.border_cells[2]` using `edge_b.sunlit[3]`.
        let (out_a_first, _, edge_a_deferred) = extract_chunk_surface_with_neighbors(
            &in_a,
            cfg,
            [None, None, None, None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );
        for y in 25..=40 {
            let existing = get_block(&out_a_first, 5, y, 0);
            if existing.is_non_empty() {
                assert!(
                    existing.is_opaque(),
                    "pre-kept skirt cell (5,{y},0) must be opaque, got {existing:?}"
                );
            } else {
                let cell = edge_a_deferred.border_cells[2]
                    .iter()
                    .find(|c| c.u == 5 && c.y == y)
                    .unwrap_or_else(|| panic!("missing deferred border cell at (5,{y},0)"));
                assert!(
                    edge_b.sunlit[3].sunlit_sky(5, y).is_some(),
                    "neighbor B must expose y={y}"
                );
                assert!(
                    cell.voxel.is_opaque(),
                    "deferred border cell at (5,{y},0) must be opaque seal, got {:?}",
                    cell.voxel
                );
                assert!(
                    cell.is_dark_air || cell.voxel.sky_light() == 0,
                    "dark flooded cave cap at y={y} must stay unlit"
                );
            }
        }
    }

    #[test]
    fn inpaint_caves_enabled_still_populates_edge_profile_for_l0_pregen() {
        let cfg = ChunkSurfaceConfig {
            inpaint_caves: true,
            edge_skirt_depth: 6,
            ..ChunkSurfaceConfig::default()
        };
        let mut world_b = HashMap::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 40..=48 {
                    set_block(&mut world_b, x, y, z, stone());
                }
                for y in 49..=62 {
                    set_block(&mut world_b, x, y, z, water());
                }
                set_block(&mut world_b, x, 63, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let in_b = to_vec(world_b);
        let (_, _, edge_b) = extract_chunk_surface_with_neighbors(
            &in_b,
            cfg,
            [None, None, None, None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );
        assert!(
            edge_b.sunlit[3].sunlit_sky(5, 50).is_some(),
            "inpaint_caves=true must still emit underwater sunlit edge profile"
        );

        let mut world_a = HashMap::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                for y in 40..=63 {
                    set_block(&mut world_a, x, y, z, if y == 63 { grass() } else { stone() });
                }
                set_block(&mut world_a, x, 64, z, PackedVoxel::air_with_light(15, 0));
            }
        }
        let in_a = to_vec(world_a);
        let (_, _, edge_a) = extract_chunk_surface_with_neighbors(
            &in_a,
            cfg,
            [None, None, None, None],
            |v| v.block_id() == ID_WATER,
            |_| false,
            |_| false,
            |v| v,
        );
        assert!(
            edge_a.border_cells[2]
                .iter()
                .any(|c| c.u == 5 && c.y == 50 && c.voxel.is_opaque()),
            "inpaint_caves=true must still emit deferred cliff border cells below edge_skirt_depth"
        );
    }

    #[test]
    fn legacy_solid_cube_strips_all_14_cubed_interior_voxels() {
        let full = DenseSection::filled(stone());
        let (shell, stats) = extract_surface_shell(&full);

        assert_eq!(stats.total_non_air, 16 * 16 * 16);
        assert_eq!(stats.stripped(), 14 * 14 * 14);
        assert_eq!(stats.kept_surface, 1352);

        let expected_pct = 1352.0_f32 / 4096.0_f32 * 100.0_f32;
        assert!((stats.kept_pct() - expected_pct).abs() < 0.01);

        for y in 0..SECTION_SIZE {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    let is_border = x == 0 || x == 15 || y == 0 || y == 15 || z == 0 || z == 15;
                    if is_border {
                        assert_eq!(shell.get(x, y, z), stone());
                    } else {
                        assert!(shell.get(x, y, z).is_air());
                    }
                }
            }
        }
    }
