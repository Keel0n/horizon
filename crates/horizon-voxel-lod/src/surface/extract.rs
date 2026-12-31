use std::collections::HashMap;

use super::edge_profile::{
    BorderCell, CHUNK_AREA, ChunkEdgeProfile, ChunkGrid, ChunkSurfaceConfig, ColumnKind,
    EdgeSunlitStrip, SurfaceColumn, SurfaceFilterStats,
};
use super::inpaint::{
    compute_skirt_bottom, detect_dark_overhang, inpaint_cave_openings,
    promote_opaque_fallback_light,
};
use crate::ingest::{DenseSection, SECTION_SIZE};
use crate::voxel::{PackedVoxel, ShapeHint};

/// Performs full-chunk top-down surface-only extraction and optional
/// cave-opening inpainting across all `(x, z)` columns of a `16 x 16` chunk.
///
/// Returns only sections that contain at least one non-air voxel alongside
/// compression and inpainting statistics.
pub fn extract_chunk_surface<FWater, FLava, FVeg>(
    sections: &[(i32, DenseSection)],
    config: ChunkSurfaceConfig,
    is_water: FWater,
    is_lava: FLava,
    is_vegetation: FVeg,
) -> (Vec<(i32, DenseSection)>, SurfaceFilterStats)
where
    FWater: Fn(PackedVoxel) -> bool,
    FLava: Fn(PackedVoxel) -> bool,
    FVeg: Fn(PackedVoxel) -> bool,
{
    extract_chunk_surface_with_skirt(sections, config, is_water, is_lava, is_vegetation, |v| v)
}


/// Performs full-chunk top-down surface-only extraction with a caller-supplied
/// subsurface `skirt_voxel` fallback (e.g. mapping `grass_block` -> `dirt` so
/// cliff skirts and inpainted columns never stack grass sides vertically).
#[allow(clippy::too_many_arguments)]
pub fn extract_chunk_surface_with_skirt<FWater, FLava, FVeg, FSkirt>(
    sections: &[(i32, DenseSection)],
    config: ChunkSurfaceConfig,
    is_water: FWater,
    is_lava: FLava,
    is_vegetation: FVeg,
    skirt_voxel: FSkirt,
) -> (Vec<(i32, DenseSection)>, SurfaceFilterStats)
where
    FWater: Fn(PackedVoxel) -> bool,
    FLava: Fn(PackedVoxel) -> bool,
    FVeg: Fn(PackedVoxel) -> bool,
    FSkirt: Fn(PackedVoxel) -> PackedVoxel,
{
    let (ordered, stats, _edges) = extract_chunk_surface_with_neighbors(
        sections,
        config,
        [None, None, None, None],
        is_water,
        is_lava,
        is_vegetation,
        skirt_voxel,
    );
    (ordered, stats)
}

/// Like [`extract_chunk_surface_with_skirt`], additionally accepting optional
/// adjacent-chunk sunlit-air strips indexed `[NegX, PosX, NegZ, PosZ]` and
/// returning this chunk's [`ChunkEdgeProfile`] so cross-chunk cliff walls,
/// overhangs, and sunlit-to-dark cave boundaries stay watertight in any
/// ingestion order.
#[allow(clippy::too_many_arguments)]
pub fn extract_chunk_surface_with_neighbors<FWater, FLava, FVeg, FSkirt>(
    sections: &[(i32, DenseSection)],
    config: ChunkSurfaceConfig,
    neighbors: [Option<&EdgeSunlitStrip>; 4],
    is_water: FWater,
    is_lava: FLava,
    is_vegetation: FVeg,
    skirt_voxel: FSkirt,
) -> (
    Vec<(i32, DenseSection)>,
    SurfaceFilterStats,
    ChunkEdgeProfile,
)
where
    FWater: Fn(PackedVoxel) -> bool,
    FLava: Fn(PackedVoxel) -> bool,
    FVeg: Fn(PackedVoxel) -> bool,
    FSkirt: Fn(PackedVoxel) -> PackedVoxel,
{
    let Some(grid) = ChunkGrid::new(sections) else {
        return (
            Vec::new(),
            SurfaceFilterStats::default(),
            ChunkEdgeProfile::default(),
        );
    };

    let mut stats = SurfaceFilterStats::default();
    let mut has_explicit_air_light = false;
    for (_, sec) in sections {
        for y in 0..SECTION_SIZE {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    let v = sec.get(x, y, z);
                    if v.is_air() {
                        if v.raw() != 0 {
                            has_explicit_air_light = true;
                        }
                    } else {
                        stats.total_non_air += 1;
                    }
                }
            }
        }
    }

    if stats.total_non_air == 0 {
        return (Vec::new(), stats, ChunkEdgeProfile::default());
    }

    let min_y = grid.min_y();
    let mut columns = [SurfaceColumn::default(); CHUNK_AREA];
    let mut above_veg: Vec<Vec<(i32, PackedVoxel)>> = vec![Vec::new(); CHUNK_AREA];
    let mut water_spans: Vec<Vec<(i32, PackedVoxel)>> = vec![Vec::new(); CHUNK_AREA];
    // Cross plants rooted inside the water volume (seagrass, kelp). They are
    // real cutout voxels, not water: keep them and fill the enclosing water
    // from the neighbouring water cells + their own water-linked model.
    let mut aquatic_veg: Vec<Vec<(i32, PackedVoxel)>> = vec![Vec::new(); CHUNK_AREA];

    for z in 0..SECTION_SIZE {
        for x in 0..SECTION_SIZE {
            let idx = (z << 4) | x;
            let mut in_water = false;
            let mut water_top_y: Option<i32> = None;
            let mut last_air_raw: Option<PackedVoxel> = None;
            let mut found_ground = false;

            for sy in (grid.min_sec_y..=grid.max_sec_y).rev() {
                let Some(sec) = grid.section(sy) else {
                    last_air_raw = None;
                    continue;
                };
                let base_y = sy * SECTION_SIZE as i32;
                for ly in (0..SECTION_SIZE).rev() {
                    let y = base_y + ly as i32;
                    let v = sec.get(x, ly, z);
                    if v.is_air() {
                        last_air_raw = Some(v);
                        continue;
                    }

                    // Lava pool: keep only the surface lava block and STOP immediately.
                    if is_lava(v) && !in_water {
                        columns[idx] = SurfaceColumn {
                            kind: ColumnKind::Lava,
                            surface_y: y,
                            surface_voxel: v,
                            water_top_y: None,
                            sky_above: last_air_raw
                                .filter(|a| a.raw() != 0)
                                .map(PackedVoxel::sky_light),
                            has_dark_overhang: false,
                            inpainted: false,
                        };
                        found_ground = true;
                        break;
                    }

                    // Water volume: record surface and continue down to top solid seabed.
                    if is_water(v) {
                        if !in_water {
                            in_water = true;
                            water_top_y = Some(y);
                        }
                        water_spans[idx].push((y, v));
                        last_air_raw = None;
                        continue;
                    }

                    // Trees (opaque trunks/stems via callback) and transparent/cross vegetation.
                    if !in_water && (!v.is_opaque() || is_vegetation(v)) {
                        above_veg[idx].push((y, v));
                        last_air_raw = None;
                        continue;
                    }

                    // Keep submerged aquatic cross-plants (seagrass, kelp, sea_pickle)
                    // as their real cutout voxels. Their baked model carries the water
                    // fluid model, so the mesher fills the cell with water and culls the
                    // surrounding water faces; the cross renders from the double-sided
                    // pass. Replacing them with water made every underwater plant vanish
                    // from L0 bricks.
                    if in_water && !v.is_opaque() {
                        if v.shape_hint() == ShapeHint::Cross {
                            aquatic_veg[idx].push((y, v));
                        } else {
                            water_spans[idx].push((y, v));
                        }
                        last_air_raw = None;
                        continue;
                    }

                    // First opaque terrain block (solid ground or seabed beneath water).
                    let sky_above = last_air_raw
                        .filter(|a| a.raw() != 0)
                        .map(PackedVoxel::sky_light);
                    let has_dark_overhang = if !in_water {
                        detect_dark_overhang(&grid, x, y, z, min_y, config.cave_dark_sky_light)
                    } else {
                        false
                    };
                    columns[idx] = SurfaceColumn {
                        kind: if in_water {
                            ColumnKind::Water
                        } else {
                            ColumnKind::Solid
                        },
                        surface_y: y,
                        surface_voxel: v,
                        water_top_y,
                        sky_above,
                        has_dark_overhang,
                        inpainted: false,
                    };
                    found_ground = true;
                    break;
                }
                if found_ground {
                    break;
                }
            }

            // Edge case: water column reaching bottom of loaded sections with no solid seabed.
            if !found_ground && in_water {
                let bottom_y = water_spans[idx].last().map_or(min_y, |(y, _)| *y);
                columns[idx] = SurfaceColumn {
                    kind: ColumnKind::Water,
                    surface_y: bottom_y,
                    surface_voxel: PackedVoxel::AIR,
                    water_top_y,
                    sky_above: None,
                    has_dark_overhang: false,
                    inpainted: false,
                };
            }
        }
    }

    if config.inpaint_caves {
        stats.cave_openings_inpainted = inpaint_cave_openings(&mut columns, config);
    }

    let mut out_sections: HashMap<i32, DenseSection> = HashMap::new();
    let mut kept_non_air = 0u64;

    let set_out = |map: &mut HashMap<i32, DenseSection>,
                   kept: &mut u64,
                   x: usize,
                   y: i32,
                   z: usize,
                   v: PackedVoxel| {
        let sy = y.div_euclid(SECTION_SIZE as i32);
        let ly = y.rem_euclid(SECTION_SIZE as i32) as usize;
        let sec = map.entry(sy).or_insert_with(DenseSection::empty);
        let prev = sec.get(x, ly, z);
        if prev.is_air() && v.is_non_empty() {
            *kept += 1;
        } else if prev.is_non_empty() && v.is_air() {
            *kept = kept.saturating_sub(1);
        }
        sec.set(x, ly, z, v);
    };

    for z in 0..SECTION_SIZE {
        for x in 0..SECTION_SIZE {
            let idx = (z << 4) | x;
            let col = columns[idx];
            if col.kind == ColumnKind::Empty {
                continue;
            }

            // Always keep above-ground trees and cross vegetation above the final surface.
            for &(vy, vv) in &above_veg[idx] {
                if !col.inpainted || vy > col.surface_y {
                    set_out(&mut out_sections, &mut kept_non_air, x, vy, z, vv);
                }
            }

            match col.kind {
                ColumnKind::Empty => {}
                ColumnKind::Lava => {
                    // Keep the lava surface block plus a 1-block solid bed and cliff skirt
                    // underneath so lava lakes never expose void holes when adjacent columns drop.
                    let gy = col.surface_y;
                    let mut min_neighbor_y = gy;
                    for (dx, dz) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                        let nx = x as isize + dx;
                        let nz = z as isize + dz;
                        if !(0..SECTION_SIZE as isize).contains(&nx)
                            || !(0..SECTION_SIZE as isize).contains(&nz)
                        {
                            continue;
                        }
                        let n = columns[(nz as usize) << 4 | (nx as usize)];
                        match n.kind {
                            ColumnKind::Solid | ColumnKind::Water | ColumnKind::Lava => {
                                min_neighbor_y = min_neighbor_y.min(n.surface_y);
                            }
                            ColumnKind::Empty => {}
                        }
                    }

                    let mut bed_bottom = (gy - 1).min(min_neighbor_y - 1).max(min_y);
                    let on_edge =
                        x == 0 || x == SECTION_SIZE - 1 || z == 0 || z == SECTION_SIZE - 1;
                    if on_edge && config.edge_skirt_depth > 0 {
                        bed_bottom = bed_bottom.min((gy - config.edge_skirt_depth).max(min_y));
                    }

                    set_out(
                        &mut out_sections,
                        &mut kept_non_air,
                        x,
                        gy,
                        z,
                        col.surface_voxel,
                    );
                    for sy in bed_bottom..gy {
                        let orig = grid.get(x, sy, z);
                        let v = if orig.is_non_empty() && !is_water(orig) {
                            orig
                        } else {
                            col.surface_voxel
                        };
                        set_out(&mut out_sections, &mut kept_non_air, x, sy, z, v);
                    }
                }
                ColumnKind::Water => {
                    // Keep the full water column down to the seabed block, plus
                    // cliff-wall skirt strata beneath the seabed so steep underwater
                    // height steps and chunk edges never expose void slits.
                    for &(wy, wv) in &water_spans[idx] {
                        set_out(&mut out_sections, &mut kept_non_air, x, wy, z, wv);
                    }
                    for &(vy, vv) in &aquatic_veg[idx] {
                        set_out(&mut out_sections, &mut kept_non_air, x, vy, z, vv);
                    }
                    if col.surface_voxel.is_non_empty() {
                        let gy = col.surface_y;
                        let skirt_bottom = compute_skirt_bottom(
                            &columns,
                            x,
                            z,
                            gy,
                            min_y,
                            config.edge_skirt_depth,
                        );
                        set_out(
                            &mut out_sections,
                            &mut kept_non_air,
                            x,
                            gy,
                            z,
                            col.surface_voxel,
                        );
                        for sy in skirt_bottom..gy {
                            let orig = grid.get(x, sy, z);
                            if !col.inpainted && orig.is_air() && orig.sky_light() > 0 {
                                continue;
                            }
                            let v = if !col.inpainted
                                && orig.is_opaque()
                                && !is_water(orig)
                                && !is_lava(orig)
                            {
                                orig
                            } else {
                                let sv = skirt_voxel(col.surface_voxel);
                                if orig.sky_light() == 0 && orig.block_light() == 0 {
                                    sv.with_sky_light(0).with_block_light(0)
                                } else {
                                    sv
                                }
                            };
                            set_out(&mut out_sections, &mut kept_non_air, x, sy, z, v);
                        }
                    }
                }
                ColumnKind::Solid => {
                    let gy = col.surface_y;
                    let skirt_bottom =
                        compute_skirt_bottom(&columns, x, z, gy, min_y, config.edge_skirt_depth);

                    // Keep top solid block (and skirt strata down to skirt_bottom).
                    set_out(
                        &mut out_sections,
                        &mut kept_non_air,
                        x,
                        gy,
                        z,
                        col.surface_voxel,
                    );
                    for sy in skirt_bottom..gy {
                        let orig = grid.get(x, sy, z);
                        if !col.inpainted && orig.is_air() && orig.sky_light() > 0 {
                            continue;
                        }
                        let v = if !col.inpainted
                            && orig.is_opaque()
                            && !is_water(orig)
                            && !is_lava(orig)
                        {
                            orig
                        } else {
                            skirt_voxel(col.surface_voxel)
                        };
                        set_out(&mut out_sections, &mut kept_non_air, x, sy, z, v);
                    }
                }
            }
        }
    }

    // Preserve real 3D sunlit/open cave & ravine shells beneath overhangs:
    // keep any non-air voxel below `col.surface_y` (including adjacent water/lava)
    // when at least one of its 6 neighbors (in-chunk or known adjacent chunk edge)
    // is air with `sky_light > 0`. Deep enclosed underground caves (`sky_light == 0`)
    // remain 100% stripped.
    let max_y = grid.max_y();
    let is_sunlit_air = |v: PackedVoxel| v.is_air() && v.sky_light() > 0;
    let is_sunlit_air_at = |nx: usize, ny: i32, nz: usize| -> bool {
        !columns[(nz << 4) | nx].inpainted && is_sunlit_air(grid.get(nx, ny, nz))
    };
    let is_cave_air_at = |nx: usize, ny: i32, nz: usize| -> bool {
        if !config.keep_underground_caves || columns[(nz << 4) | nx].inpainted {
            return false;
        }
        let v = grid.get(nx, ny, nz);
        v.is_air() && v.sky_light() == 0
    };
    let cross_dark_air = |x: usize, y: i32, z: usize| -> bool {
        if !config.keep_underground_caves {
            return false;
        }
        (x == 0 && neighbors[0].is_some_and(|e| e.has_dark_air(z, y)))
            || (x + 1 == SECTION_SIZE && neighbors[1].is_some_and(|e| e.has_dark_air(z, y)))
            || (z == 0 && neighbors[2].is_some_and(|e| e.has_dark_air(x, y)))
            || (z + 1 == SECTION_SIZE && neighbors[3].is_some_and(|e| e.has_dark_air(x, y)))
    };
    let cross_sunlit_sky = |x: usize, y: i32, z: usize| -> Option<u8> {
        let mut best: Option<u8> = None;
        if x == 0
            && let Some(s) = neighbors[0].and_then(|e| e.sunlit_sky(z, y))
        {
            best = Some(best.map_or(s, |b| b.max(s)));
        }
        if x + 1 == SECTION_SIZE
            && let Some(s) = neighbors[1].and_then(|e| e.sunlit_sky(z, y))
        {
            best = Some(best.map_or(s, |b| b.max(s)));
        }
        if z == 0
            && let Some(s) = neighbors[2].and_then(|e| e.sunlit_sky(x, y))
        {
            best = Some(best.map_or(s, |b| b.max(s)));
        }
        if z + 1 == SECTION_SIZE
            && let Some(s) = neighbors[3].and_then(|e| e.sunlit_sky(x, y))
        {
            best = Some(best.map_or(s, |b| b.max(s)));
        }
        best
    };

    let pick_dark_cap = |x: usize, y: i32, z: usize, col: SurfaceColumn| -> Option<PackedVoxel> {
        let mut mat = [
            (y < max_y).then(|| grid.get(x, y + 1, z)),
            (y > min_y).then(|| grid.get(x, y - 1, z)),
            (x > 0).then(|| grid.get(x - 1, y, z)),
            (x + 1 < SECTION_SIZE).then(|| grid.get(x + 1, y, z)),
            (z > 0).then(|| grid.get(x, y, z - 1)),
            (z + 1 < SECTION_SIZE).then(|| grid.get(x, y, z + 1)),
        ]
        .into_iter()
        .flatten()
        .find(|n| n.is_opaque() && !is_water(*n) && !is_lava(*n) && !is_vegetation(*n));

        if mat.is_none() {
            for ry in (y + 1)..col.surface_y {
                let rv = grid.get(x, ry, z);
                if rv.is_opaque() && !is_water(rv) && !is_lava(rv) && !is_vegetation(rv) {
                    mat = Some(rv);
                    break;
                }
            }
        }

        let chosen = mat.unwrap_or_else(|| skirt_voxel(col.surface_voxel));
        if chosen.is_air() {
            return None;
        }
        Some(
            chosen
                .with_sky_light(0)
                .with_block_light(0)
                .with_opacity_class(crate::voxel::OpacityClass::Opaque)
                .with_shape_hint(ShapeHint::FullCube),
        )
    };

    // Seals a subsurface cell (`y < col.surface_y`) exposed across a chunk seam or
    // bordering a subterranean pool so translucent water or non-opaque cave blocks
    // never open a window into the stripped underground interior.
    let opaque_subsurface_seal = |x: usize,
                                  y: i32,
                                  z: usize,
                                  col: SurfaceColumn,
                                  v: PackedVoxel,
                                  sky_boost: Option<u8>|
     -> Option<PackedVoxel> {
        if v.is_opaque() && !is_water(v) && !is_lava(v) {
            Some(match sky_boost {
                Some(s) => v.with_sky_light(v.sky_light().max(s)),
                None => v,
            })
        } else if !v.is_air() && v.sky_light() > 0 {
            let s = sky_boost.map_or(v.sky_light(), |b| v.sky_light().max(b));
            let sv = skirt_voxel(col.surface_voxel);
            (!sv.is_air()).then(|| {
                sv.with_sky_light(s)
                    .with_block_light(v.block_light())
                    .with_opacity_class(crate::voxel::OpacityClass::Opaque)
                    .with_shape_hint(ShapeHint::FullCube)
            })
        } else {
            pick_dark_cap(x, y, z, col)
        }
    };

    let mut exposed_water: Vec<(usize, i32, usize)> = Vec::new();
    for (sy, sec) in sections {
        let base_y = *sy * SECTION_SIZE as i32;
        for ly in 0..SECTION_SIZE {
            let y = base_y + ly as i32;
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    let idx = (z << 4) | x;
                    let col = columns[idx];
                    if col.kind == ColumnKind::Empty || col.inpainted || y >= col.surface_y {
                        continue;
                    }
                    let v = sec.get(x, ly, z);
                    if v.is_air() {
                        continue;
                    }
                    let in_chunk_exposed = (y < max_y && is_sunlit_air_at(x, y + 1, z))
                        || (y > min_y && is_sunlit_air_at(x, y - 1, z))
                        || (x > 0 && is_sunlit_air_at(x - 1, y, z))
                        || (x + 1 < SECTION_SIZE && is_sunlit_air_at(x + 1, y, z))
                        || (z > 0 && is_sunlit_air_at(x, y, z - 1))
                        || (z + 1 < SECTION_SIZE && is_sunlit_air_at(x, y, z + 1));
                    let in_chunk_cave_exposed = config.keep_underground_caves
                        && ((y < max_y && is_cave_air_at(x, y + 1, z))
                            || (y > min_y && is_cave_air_at(x, y - 1, z))
                            || (x > 0 && is_cave_air_at(x - 1, y, z))
                            || (x + 1 < SECTION_SIZE && is_cave_air_at(x + 1, y, z))
                            || (z > 0 && is_cave_air_at(x, y, z - 1))
                            || (z + 1 < SECTION_SIZE && is_cave_air_at(x, y, z + 1)));
                    if in_chunk_exposed || in_chunk_cave_exposed {
                        set_out(&mut out_sections, &mut kept_non_air, x, y, z, v);
                        if is_water(v) {
                            exposed_water.push((x, y, z));
                        }
                    } else if let Some(s) = cross_sunlit_sky(x, y, z) {
                        let existing = out_sections
                            .get(sy)
                            .map(|sec_out| sec_out.get(x, ly, z))
                            .unwrap_or(PackedVoxel::AIR);
                        if v.is_opaque() && !is_water(v) && !is_lava(v) {
                            set_out(
                                &mut out_sections,
                                &mut kept_non_air,
                                x,
                                y,
                                z,
                                v.with_sky_light(v.sky_light().max(s)),
                            );
                        } else if !existing.is_opaque()
                            && let Some(sealed) =
                                opaque_subsurface_seal(x, y, z, col, v, Some(s))
                        {
                            set_out(&mut out_sections, &mut kept_non_air, x, y, z, sealed);
                        }
                    } else if cross_dark_air(x, y, z) {
                        set_out(&mut out_sections, &mut kept_non_air, x, y, z, v);
                        if is_water(v) {
                            exposed_water.push((x, y, z));
                        }
                    }
                }
            }
        }
    }

    // Keep water column + first opaque seabed beneath any sunlit overhang water,
    // and seal unkept horizontal walls around kept subterranean water cells so
    // translucent pools never expose stripped interior void underneath or sideways.
    let mut kept_subsurface_water: Vec<(usize, i32, usize)> = Vec::new();
    for (x, wy_top, z) in exposed_water {
        kept_subsurface_water.push((x, wy_top, z));
        let mut wy = wy_top - 1;
        while wy >= min_y {
            let sy = wy.div_euclid(SECTION_SIZE as i32);
            if grid.section(sy).is_none() {
                break;
            }
            let wv = grid.get(x, wy, z);
            if wv.is_air() {
                break;
            }
            set_out(&mut out_sections, &mut kept_non_air, x, wy, z, wv);
            if wv.is_opaque() && !is_water(wv) && !is_lava(wv) {
                break;
            }
            if is_water(wv) {
                kept_subsurface_water.push((x, wy, z));
            }
            wy -= 1;
        }
    }
    for (x, wy, z) in kept_subsurface_water {
        let sy = wy.div_euclid(SECTION_SIZE as i32);
        let ly = wy.rem_euclid(SECTION_SIZE as i32) as usize;
        for (dx, dz) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let nz = z as isize + dz;
            if !(0..SECTION_SIZE as isize).contains(&nx) || !(0..SECTION_SIZE as isize).contains(&nz)
            {
                continue;
            }
            let (nx, nz) = (nx as usize, nz as usize);
            let n_col = columns[(nz << 4) | nx];
            if n_col.kind == ColumnKind::Empty || n_col.inpainted || wy >= n_col.surface_y {
                continue;
            }
            let already_out = out_sections
                .get(&sy)
                .is_some_and(|s| s.get(nx, ly, nz).is_non_empty());
            if already_out || is_sunlit_air_at(nx, wy, nz) {
                continue;
            }
            let nb = grid.get(nx, wy, nz);
            let nb_exposed_water = is_water(nb)
                && (nb.sky_light() > 0 || (wy < max_y && is_sunlit_air_at(nx, wy + 1, nz)));
            if !nb_exposed_water
                && let Some(sealed) = opaque_subsurface_seal(nx, wy, nz, n_col, nb, None)
            {
                set_out(&mut out_sections, &mut kept_non_air, nx, wy, nz, sealed);
            }
        }
    }

    // Watertight dark boundary cap for non-inpainted columns (surface-only mode):
    // when underground caves are stripped, cap sunlit-to-dark transitions so
    // looking into a cave mouth does not expose stripped void. When
    // `keep_underground_caves` is true, real cave shells sit behind the entrance.
    if !config.keep_underground_caves {
        let mut dark_caps: Vec<(usize, i32, usize, PackedVoxel)> = Vec::new();
        for (sy, sec) in sections {
            let base_y = *sy * SECTION_SIZE as i32;
            for ly in 0..SECTION_SIZE {
                let y = base_y + ly as i32;
                for z in 0..SECTION_SIZE {
                    for x in 0..SECTION_SIZE {
                        let idx = (z << 4) | x;
                        let col = columns[idx];
                        if col.kind == ColumnKind::Empty || col.inpainted || y >= col.surface_y {
                            continue;
                        }
                        let v = sec.get(x, ly, z);
                        if !v.is_air() || v.sky_light() > 0 {
                            continue;
                        }
                        let already_opaque = out_sections
                            .get(sy)
                            .is_some_and(|s| s.get(x, ly, z).is_opaque());
                        if already_opaque {
                            continue;
                        }
                        let borders_sunlit = (y < max_y && is_sunlit_air_at(x, y + 1, z))
                            || (y > min_y && is_sunlit_air_at(x, y - 1, z))
                            || (x > 0 && is_sunlit_air_at(x - 1, y, z))
                            || (x + 1 < SECTION_SIZE && is_sunlit_air_at(x + 1, y, z))
                            || (z > 0 && is_sunlit_air_at(x, y, z - 1))
                            || (z + 1 < SECTION_SIZE && is_sunlit_air_at(x, y, z + 1))
                            || cross_sunlit_sky(x, y, z).is_some();
                        if !borders_sunlit {
                            continue;
                        }
                        if let Some(cap) = pick_dark_cap(x, y, z, col) {
                            dark_caps.push((x, y, z, cap));
                        }
                    }
                }
            }
        }
        for (x, y, z, cap) in dark_caps {
            set_out(&mut out_sections, &mut kept_non_air, x, y, z, cap);
        }
    }

    // Build this chunk's 4-edge sunlit profile and defer unkept border cells for
    // whichever adjacent chunks have not arrived yet (enabled for both live/Anvil
    // chunks and L0 pregen so steep cliffs and underwater trenches stay watertight).
    let mut edge_profile = ChunkEdgeProfile::default();
    for d in 0..4usize {
        let need_border = neighbors[d].is_none();
        for u in 0..SECTION_SIZE {
            let (x, z) = match d {
                0 => (0, u),
                1 => (SECTION_SIZE - 1, u),
                2 => (u, 0),
                _ => (u, SECTION_SIZE - 1),
            };
            let idx = (z << 4) | x;
            let col = columns[idx];
            if col.kind == ColumnKind::Empty {
                edge_profile.sunlit[d].open_sky_from_y[u] = min_y;
                continue;
            }
            let top_base = col.water_top_y.unwrap_or(col.surface_y);
            let top_non_air = above_veg[idx]
                .iter()
                .map(|&(vy, _)| vy)
                .fold(top_base, i32::max);
            edge_profile.sunlit[d].open_sky_from_y[u] = top_non_air + 1;

            for (sy, sec) in sections {
                let base_y = *sy * SECTION_SIZE as i32;
                for ly in 0..SECTION_SIZE {
                    let y = base_y + ly as i32;
                    let v = sec.get(x, ly, z);
                    // Treat both sunlit air and open translucent water / submerged
                    // aquatic plants as exposing so adjacent chunks keep their
                    // vertical underwater bank/cliff walls.
                    if (!col.inpainted && v.is_air() && v.sky_light() > 0 && y <= top_non_air)
                        || (col.kind == ColumnKind::Water
                            && y > col.surface_y
                            && y <= top_base
                            && (is_water(v) || (!v.is_opaque() && !v.is_air())))
                    {
                        edge_profile.sunlit[d]
                            .subsurface_sunlit[u]
                            .push((y, v.sky_light().max(1)));
                    } else if config.keep_underground_caves
                        && !col.inpainted
                        && v.is_air()
                        && v.sky_light() == 0
                        && y <= top_non_air
                    {
                        edge_profile.sunlit[d].subsurface_dark_air[u].push(y);
                    }
                    if !need_border || col.inpainted || y >= col.surface_y {
                        continue;
                    }
                    let already_kept = out_sections
                        .get(sy)
                        .is_some_and(|s| s.get(x, ly, z).is_non_empty());
                    if already_kept {
                        continue;
                    }
                    if v.is_opaque() && !is_water(v) && !is_lava(v) {
                        edge_profile.border_cells[d].push(BorderCell {
                            u: u as u8,
                            y,
                            voxel: v,
                            is_dark_air: false,
                        });
                    } else if !v.is_air() && v.sky_light() > 0 {
                        if let Some(sealed) = opaque_subsurface_seal(x, y, z, col, v, None) {
                            edge_profile.border_cells[d].push(BorderCell {
                                u: u as u8,
                                y,
                                voxel: sealed,
                                is_dark_air: false,
                            });
                        }
                    } else if !config.keep_underground_caves
                        && v.sky_light() == 0
                        && let Some(cap) = pick_dark_cap(x, y, z, col)
                    {
                        edge_profile.border_cells[d].push(BorderCell {
                            u: u as u8,
                            y,
                            voxel: cap,
                            is_dark_air: true,
                        });
                    }
                }
            }
            edge_profile.sunlit[d].subsurface_sunlit[u].sort_unstable_by_key(|&(y, _)| y);
            edge_profile.sunlit[d].subsurface_dark_air[u].sort_unstable();
        }
    }

    // Preserve baked air light immediately adjacent to kept non-air voxels when
    // the input chunk carries explicit light data (live chunks).
    if has_explicit_air_light {
        let mut lit_air: Vec<(usize, i32, usize, PackedVoxel)> = Vec::new();
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                let idx = (z << 4) | x;
                let col = columns[idx];
                if col.kind == ColumnKind::Empty {
                    continue;
                }
                let top_y = col.water_top_y.unwrap_or(col.surface_y);
                let above_y = top_y + 1;
                if above_y <= grid.max_y() {
                    let sy = above_y.div_euclid(SECTION_SIZE as i32);
                    let ly = above_y.rem_euclid(SECTION_SIZE as i32) as usize;
                    let occupied = out_sections
                        .get(&sy)
                        .is_some_and(|s| s.get(x, ly, z).is_non_empty());
                    if !occupied {
                        let v = if col.inpainted {
                            PackedVoxel::air_with_light(15, 0)
                        } else {
                            let orig = grid.get(x, above_y, z);
                            if orig.is_air() && orig.raw() != 0 {
                                orig
                            } else {
                                PackedVoxel::air_with_light(15, 0)
                            }
                        };
                        lit_air.push((x, above_y, z, v));
                    }
                }
            }
        }
        for (x, y, z, v) in lit_air {
            let sy = y.div_euclid(SECTION_SIZE as i32);
            let ly = y.rem_euclid(SECTION_SIZE as i32) as usize;
            // Only preserve lit air inside sections that already hold kept surface geometry,
            // preventing empty air-light-only L0 bricks from being emitted.
            if let Some(sec) = out_sections.get_mut(&sy)
                && sec.get(x, ly, z).is_air()
            {
                sec.set(x, ly, z, v);
            }
        }
    }

    promote_opaque_fallback_light(&mut out_sections, &grid);

    stats.kept_surface = kept_non_air;
    let mut ordered: Vec<(i32, DenseSection)> = out_sections.into_iter().collect();
    ordered.sort_by_key(|(sy, _)| *sy);
    (ordered, stats, edge_profile)
}

