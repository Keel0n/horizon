use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use horizon_core::position::ChunkPos;
use horizon_voxel_lod::{
    BRICK_SIZE, Brick32, BrickKey, ChunkSurfaceConfig, EdgeSunlitStrip, OpacityClass, PackedVoxel,
    SECTION_SIZE, ShapeHint, extract_chunk_surface_with_neighbors,
};
use horizon_world::worldgen::generator::{GeneratorWorker, LodColumn, ProtoChunk};

use super::config::{
    PregenContext, biome_short_name, biome_tree_spec, is_frozen_water_biome, smooth_noise_2d,
    world_hash,
};
use super::light_sim::{
    LightSimScratch, compute_block_6x6_skylight, proto_chunk_to_dense_sections_bfs,
};

/// Converts a single `LodColumn` into a simplified column record for brick assembly.
#[derive(Clone, Copy)]
pub(in crate::game) struct ColumnCell {
    pub(in crate::game) ground_top_y: i32,
    /// Bottom world Y of the contiguous solid rock span containing `ground_top_y`
    /// (`i32::MIN` when unknown/unbounded). Prevents floating overhangs from
    /// stretching down into solid rectangular stone pillars.
    pub(in crate::game) top_span_lo_y: i32,
    /// Optional lower solid ground surface beneath an overhang/floating island air gap.
    pub(in crate::game) under_ground_y: Option<i32>,
    pub(in crate::game) under_ground_voxel: PackedVoxel,
    pub(in crate::game) ground_voxel: PackedVoxel,
    pub(in crate::game) skirt_voxel: PackedVoxel,
    pub(in crate::game) water_top_y: Option<i32>,
    pub(in crate::game) water_voxel: PackedVoxel,
    /// Optional deterministic canopy crown hint (`L2..=L4`, dry land only) or L0/L1 leaf voxel.
    pub(in crate::game) canopy_voxel: PackedVoxel,
    pub(in crate::game) canopy_extra_h: i32,
    /// Optional deterministic 3D tree trunk & crown bounds for `L0`/`L1` (dry land only).
    pub(in crate::game) tree_trunk_voxel: PackedVoxel,
    pub(in crate::game) tree_trunk_h: i32,
    pub(in crate::game) tree_crown_lo: i32,
    pub(in crate::game) tree_crown_hi: i32,
    /// Optional snow cover placed above dry land (`L0` snow layer, `L1..=L4` snow cap).
    pub(in crate::game) snow_voxel: PackedVoxel,
    /// Optional frozen surface ice replacing the top water voxel on frozen rivers/oceans.
    pub(in crate::game) ice_top_voxel: PackedVoxel,
    pub(in crate::game) present: bool,
}

impl Default for ColumnCell {
    fn default() -> Self {
        Self {
            ground_top_y: 0,
            top_span_lo_y: i32::MIN,
            under_ground_y: None,
            under_ground_voxel: PackedVoxel::AIR,
            ground_voxel: PackedVoxel::AIR,
            skirt_voxel: PackedVoxel::AIR,
            water_top_y: None,
            water_voxel: PackedVoxel::AIR,
            canopy_voxel: PackedVoxel::AIR,
            canopy_extra_h: 0,
            tree_trunk_voxel: PackedVoxel::AIR,
            tree_trunk_h: 0,
            tree_crown_lo: 0,
            tree_crown_hi: 0,
            snow_voxel: PackedVoxel::AIR,
            ice_top_voxel: PackedVoxel::AIR,
            present: false,
        }
    }
}

/// Vertical voxel band (`lo..=hi`, inclusive) occupied by synthetic canopy leaves
/// in one column, or `None` when this column places no canopy. Shared by placement
/// and sky grading so both always agree on the crown shape.
#[inline]
pub(super) fn synthetic_canopy_band(level: u8, top_g: i32, c: &ColumnCell) -> Option<(i32, i32)> {
    if c.canopy_voxel.is_empty() {
        return None;
    }
    let scale = 1i32 << level;
    if level <= 1 && (c.tree_trunk_h > 0 || c.tree_crown_hi > 0) {
        if c.tree_crown_hi <= 0 {
            return None;
        }
        let lo = ((c.tree_crown_lo + scale - 1) / scale).max(1);
        let hi = ((c.tree_crown_hi + scale - 1) / scale).max(lo);
        Some((top_g + lo, top_g + hi))
    } else if c.canopy_extra_h > 0 {
        if level <= 3 {
            let extra = ((c.canopy_extra_h + scale - 1) / scale).clamp(1, 2);
            Some((top_g + 1, top_g + extra))
        } else {
            // L4 has a single-layer surface cap: replace only the top surface voxel.
            Some((top_g, top_g))
        }
    } else {
        None
    }
}

/// Sky light for one synthetic canopy voxel. A leaf on top of its column is fully
/// exposed (`15`); every voxel below it loses one level, and a layer enclosed by
/// canopy on all four horizontal sides loses one more. Thus crown tops and outer
/// edges stay bright while inner/lower layers darken without any ambient floor.
#[inline]
pub(super) fn synthetic_canopy_sky(
    bands: &[Option<(i32, i32)>; BRICK_SIZE * BRICK_SIZE],
    lx: usize,
    lz: usize,
    vy: i32,
) -> u8 {
    let idx = lz * BRICK_SIZE + lx;
    let Some((_, hi)) = bands[idx] else {
        return 15;
    };
    let mut covered_sides = 0u8;
    for (dx, dz) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
        let nx = lx as isize + dx;
        let nz = lz as isize + dz;
        if !(0..BRICK_SIZE as isize).contains(&nx) || !(0..BRICK_SIZE as isize).contains(&nz) {
            continue;
        }
        let nidx = nz as usize * BRICK_SIZE + nx as usize;
        if bands[nidx].is_some_and(|(lo, nhi)| vy >= lo && vy <= nhi) {
            covered_sides += 1;
        }
    }
    let depth_from_top = hi.saturating_sub(vy).max(0) as u8;
    // The top layer is exposed to the sky even when surrounded horizontally;
    // enclosure only shades leaves that already sit below a covering layer.
    let enclosed = u8::from(depth_from_top > 0 && covered_sides == 4);
    15u8.saturating_sub(depth_from_top).saturating_sub(enclosed)
}

/// Assembles a `32x32` grid of [`ColumnCell`]s at `level` into one or more
/// compact [`Brick32`]s with watertight cliff/seabed skirts. Ground, water and
/// ice use depth-graded sky; synthetic canopies grade sky from their top/edges.
pub(in crate::game) fn build_bricks_from_columns(
    level: u8,
    bx: i32,
    bz: i32,
    sea_level: i32,
    cells: &[ColumnCell; BRICK_SIZE * BRICK_SIZE],
) -> Vec<(BrickKey, Brick32)> {
    let scale = 1i32 << level;
    let brick_h = (BRICK_SIZE as i32) * scale;
    let sea_vy = (sea_level - 1).div_euclid(scale);

    // Precompute ground and water voxel Y bounds for each column.
    let mut ground_vy = [0i32; BRICK_SIZE * BRICK_SIZE];
    let mut water_vy = [i32::MIN; BRICK_SIZE * BRICK_SIZE];
    for i in 0..(BRICK_SIZE * BRICK_SIZE) {
        let c = cells[i];
        if !c.present {
            continue;
        }
        let g = (c.ground_top_y - 1).div_euclid(scale);
        if let Some(wt) = c.water_top_y
            && wt > c.ground_top_y
        {
            let w = (wt - 1).div_euclid(scale);
            // At coarse scales (e.g. L4 where 1 voxel = 16 blocks), seabed and sea
            // surface often land in the same voxel Y; keep water on top and push the
            // opaque seabed one voxel down so oceans stay blue with a solid floor.
            water_vy[i] = w;
            ground_vy[i] = g.min(w - 1);
        } else {
            ground_vy[i] = g;
        }
    }
    let mut canopy_bands: [Option<(i32, i32)>; BRICK_SIZE * BRICK_SIZE] =
        [None; BRICK_SIZE * BRICK_SIZE];
    for i in 0..(BRICK_SIZE * BRICK_SIZE) {
        if cells[i].present && water_vy[i] <= ground_vy[i] {
            canopy_bands[i] = synthetic_canopy_band(level, ground_vy[i], &cells[i]);
        }
    }

    let mut buckets: Vec<(i32, Brick32)> = Vec::with_capacity(2);
    let mut set_world_vy = |lx: usize, global_vy: i32, lz: usize, voxel: PackedVoxel| {
        if !voxel.is_non_empty() {
            return;
        }
        let world_y = global_vy * scale;
        let by = world_y.div_euclid(brick_h);
        let ly = global_vy.rem_euclid(BRICK_SIZE as i32) as usize;
        let entry = match buckets.iter_mut().find(|(ey, _)| *ey == by) {
            Some((_, b)) => b,
            None => {
                buckets.push((by, Brick32::empty()));
                &mut buckets.last_mut().expect("pushed").1
            }
        };
        entry.set(lx, ly, lz, voxel);
    };

    for lz in 0..BRICK_SIZE {
        for lx in 0..BRICK_SIZE {
            let idx = lz * BRICK_SIZE + lx;
            let c = cells[idx];
            if !c.present {
                continue;
            }
            let top_g = ground_vy[idx];
            let is_edge = lx == 0 || lx + 1 == BRICK_SIZE || lz == 0 || lz + 1 == BRICK_SIZE;

            // Compute minimum adjacent solid height for watertight vertical cliff/seabed skirts.
            let mut min_nbr_g = top_g;
            if lx > 0 && cells[idx - 1].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx - 1]);
            }
            if lx + 1 < BRICK_SIZE && cells[idx + 1].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx + 1]);
            }
            if lz > 0 && cells[idx - BRICK_SIZE].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx - BRICK_SIZE]);
            }
            if lz + 1 < BRICK_SIZE && cells[idx + BRICK_SIZE].present {
                min_nbr_g = min_nbr_g.min(ground_vy[idx + BRICK_SIZE]);
            }
            if is_edge && top_g > sea_vy {
                // Seal brick boundaries below sea level so adjacent river/ocean
                // bricks never expose sky under a cliff or riverbank face.
                let edge_sea_floor = (sea_level - 16).div_euclid(scale);
                min_nbr_g = min_nbr_g.min(edge_sea_floor);
            } else if is_edge && c.water_top_y.is_some() {
                // Seal steep underwater seabed drops across brick borders so
                // grazing views of rivers/oceans never expose vertical sky cracks.
                let drop_voxels = (24 / scale).max(2);
                min_nbr_g = min_nbr_g.min(top_g - drop_voxels);
            }
            // Clamp skirt floor in world blocks (64 blocks below sea level). On dry
            // land, also never extend below `top_span_lo_y` (the bottom of a floating
            // overhang/island span) so overhangs never turn into vertical stone pillars.
            // Underwater columns have no floating islands and may sit above submerged
            // caves, so keep their seabed skirts watertight all the way to `min_nbr_g`.
            let min_skirt_vy = (sea_level - 64).div_euclid(scale);
            let span_lo_vy = if c.top_span_lo_y > i32::MIN + 1024 {
                c.top_span_lo_y.div_euclid(scale)
            } else {
                min_skirt_vy
            };
            let floor_g = if c.water_top_y.is_some() {
                min_nbr_g.max(min_skirt_vy)
            } else {
                min_nbr_g.max(min_skirt_vy).max(span_lo_vy)
            };
            let skirt_start = floor_g.min(top_g);
            for vy in skirt_start..top_g {
                set_world_vy(lx, vy, lz, c.skirt_voxel);
            }
            set_world_vy(lx, top_g, lz, c.ground_voxel);

            // If this column is a floating overhang/island with real solid terrain
            // below an air gap, emit the lower ground surface + shallow local skirt.
            if let Some(ug_y) = c.under_ground_y
                && c.under_ground_voxel.is_non_empty()
            {
                let ug_vy = (ug_y - 1).div_euclid(scale);
                if ug_vy + 1 < skirt_start {
                    let ug_floor = (ug_vy - (4 / scale).max(1)).max(min_skirt_vy);
                    for vy in ug_floor..ug_vy {
                        set_world_vy(lx, vy, lz, c.skirt_voxel);
                    }
                    set_world_vy(lx, ug_vy, lz, c.under_ground_voxel);
                }
            }

            // Water surface + solid-to-surface column fill with vanilla-like skylight
            // attenuation with depth (1 skylight level per block of water).
            let w_vy = water_vy[idx];
            if w_vy > top_g {
                for vy in (top_g + 1)..=w_vy {
                    let v = if vy == w_vy && c.ice_top_voxel.is_non_empty() {
                        c.ice_top_voxel
                    } else {
                        let depth_blocks = ((w_vy - vy) * scale).clamp(0, 14) as u8;
                        c.water_voxel
                            .with_sky_light(15u8.saturating_sub(depth_blocks).max(1))
                    };
                    set_world_vy(lx, vy, lz, v);
                }
            } else if level <= 1 && (c.tree_trunk_h > 0 || c.tree_crown_hi > 0) {
                // Deterministic 3D tree trunks & rounded/conical crowns on L0/L1 dry land.
                let trunk_v = if c.tree_trunk_h > 0 && c.tree_trunk_voxel.is_non_empty() {
                    ((c.tree_trunk_h + scale - 1) / scale).max(1)
                } else {
                    0
                };
                if trunk_v > 0 {
                    for dv in 1..=trunk_v {
                        set_world_vy(lx, top_g + dv, lz, c.tree_trunk_voxel);
                    }
                } else if c.snow_voxel.is_non_empty() {
                    if level == 0 {
                        set_world_vy(lx, top_g + 1, lz, c.snow_voxel);
                    } else {
                        set_world_vy(lx, top_g, lz, c.snow_voxel);
                    }
                }
                if let Some((lo_vy, hi_vy)) = canopy_bands[idx] {
                    for vy in lo_vy..=hi_vy {
                        let leaf = c.canopy_voxel.with_sky_light(synthetic_canopy_sky(
                            &canopy_bands,
                            lx,
                            lz,
                            vy,
                        ));
                        set_world_vy(lx, vy, lz, leaf);
                    }
                }
            } else {
                if c.snow_voxel.is_non_empty() {
                    if level == 0 {
                        set_world_vy(lx, top_g + 1, lz, c.snow_voxel);
                    } else {
                        set_world_vy(lx, top_g, lz, c.snow_voxel);
                    }
                }
                // Deterministic biome canopy hint on dry land only (never over water):
                // raised layers at L2/L3, top-surface replacement at L4.
                if let Some((lo_vy, hi_vy)) = canopy_bands[idx] {
                    for vy in lo_vy..=hi_vy {
                        let leaf = c.canopy_voxel.with_sky_light(synthetic_canopy_sky(
                            &canopy_bands,
                            lx,
                            lz,
                            vy,
                        ));
                        set_world_vy(lx, vy, lz, leaf);
                    }
                }
            }
        }
    }

    // Clamp `L4` into a single `by = 0` root when possible by merging? No, with
    // `floor_g >= -4` and `scale = 16`, overworld ocean/land sits cleanly in `by = 0`
    // (`[0..512)` blocks) whenever `ground_top_y >= 0`.
    let mut out = Vec::with_capacity(buckets.len());
    for (by, mut brick) in buckets {
        if !brick.is_empty() {
            brick.compact();
            out.push((BrickKey::new(level, bx, by, bz), brick));
        }
    }
    out
}


/// Generates a complete `2x2` horizontal sibling group of real `L0` (`32x32` block)
/// bricks (`4x4 = 16` real decorated chunks) using Horizon's real
/// [`OverworldGenerator`] (`generate_proto` + `decorate`) with a `6x6` proto-chunk
/// halo, immediately extracts optimized surface-only `Brick32` shells via
/// [`extract_chunk_surface_with_neighbors`], and drops all temporary `ProtoChunk`s.
pub(super) fn generate_real_l0_parent_bricks(
    worker: &mut GeneratorWorker,
    parent_bx: i32,
    parent_bz: i32,
    ctx: &PregenContext,
    cancel: &AtomicBool,
    scratch: &mut LightSimScratch,
) -> Option<Vec<(BrickKey, Brick32)>> {
    const GRID: usize = 6;
    let base_cx = parent_bx * 4;
    let base_cz = parent_bz * 4;

    // 1. Generate 6x6 proto chunks (4x4 target chunks + 1-chunk halo for decoration).
    let mut grid: Vec<Option<ProtoChunk>> = (0..(GRID * GRID)).map(|_| None).collect();
    for gz in 0..GRID {
        for gx in 0..GRID {
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            let cx = base_cx + gx as i32 - 1;
            let cz = base_cz + gz as i32 - 1;
            let Ok(proto) = worker.generate_proto(ChunkPos::new(cx, cz)) else {
                return None;
            };
            grid[gz * GRID + gx] = Some(proto);
        }
    }

    // 2. Decorate all 4x4 inner chunks in place (real trees, forests, icebergs,
    //    snow, flowers, grass, ruins, villages, and modded/datapack features).
    for gz in 1..=4 {
        for gx in 1..=4 {
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            let mut region_vec = Vec::with_capacity(9);
            for dz in -1i32..=1 {
                for dx in -1i32..=1 {
                    let rx = (gx as i32 + dx) as usize;
                    let rz = (gz as i32 + dz) as usize;
                    region_vec.push(grid[rz * GRID + rx].take()?);
                }
            }
            let mut region: [ProtoChunk; 9] = region_vec.try_into().ok()?;
            if worker.decorate(&mut region).is_err() {
                return None;
            }
            for (i, chunk) in region.into_iter().enumerate() {
                let dx = (i % 3) as i32 - 1;
                let dz = (i / 3) as i32 - 1;
                let rx = (gx as i32 + dx) as usize;
                let rz = (gz as i32 + dz) as usize;
                grid[rz * GRID + rx] = Some(chunk);
            }
        }
    }

    // 3. Compute exact 3D BFS skylight and block light across the entire 6x6 chunk
    //    grid (96xHx96), then extract surface + 1-voxel hollow underground cave shells
    //    for the inner 4x4 chunks and assemble L0 Brick32s.
    let (min_y, height) = compute_block_6x6_skylight(&grid, GRID, ctx, scratch)?;
    let open = scratch.open.as_slice();
    let sky = scratch.sky.as_slice();
    let block_light = scratch.block_light.as_slice();

    let cfg = ChunkSurfaceConfig {
        inpaint_caves: false,
        keep_underground_caves: true,
        ..ChunkSurfaceConfig::default()
    };
    let is_water = |v: PackedVoxel| ctx.lut.is_water_mat(v.block_id());
    let is_lava = |v: PackedVoxel| ctx.lut.is_lava_mat(v.block_id());
    let is_veg = |v: PackedVoxel| ctx.lut.is_vegetation_mat(v.block_id());
    let skirt_voxel = |v: PackedVoxel| ctx.lut.skirt_voxel(v);

    let mut edge_sunlit: HashMap<(i32, i32), [EdgeSunlitStrip; 4]> = HashMap::with_capacity(32);
    let mut pending_borders: HashMap<(i32, i32), [Vec<horizon_voxel_lod::BorderCell>; 4]> =
        HashMap::with_capacity(16);
    let mut bricks: HashMap<BrickKey, Brick32> = HashMap::with_capacity(12);

    // Seed `edge_sunlit` from the 16 already-generated halo chunks bordering the
    // 4x4 inner block so outer 64x64 tile seams seal steep underwater trenches and
    // cliffs identically to interior 16x16 chunk seams.
    const HALO_BORDER: [(usize, usize); 16] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (5, 1),
        (5, 2),
        (5, 3),
        (5, 4),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 5),
    ];
    for (gx, gz) in HALO_BORDER {
        if cancel.load(Ordering::Acquire) {
            return Some(Vec::new());
        }
        let Some(halo_chunk) = grid[gz * GRID + gx].take() else {
            continue;
        };
        let cx = base_cx + gx as i32 - 1;
        let cz = base_cz + gz as i32 - 1;
        let dense_sections = proto_chunk_to_dense_sections_bfs(
            &halo_chunk,
            gx,
            gz,
            min_y,
            height,
            open,
            sky,
            block_light,
            ctx,
        );
        drop(halo_chunk);
        if dense_sections.is_empty() {
            continue;
        }
        let (_filtered, _stats, halo_profile) = extract_chunk_surface_with_neighbors(
            &dense_sections,
            cfg,
            [None, None, None, None],
            is_water,
            is_lava,
            is_veg,
            skirt_voxel,
        );
        edge_sunlit.insert((cx, cz), halo_profile.sunlit);
    }

    for gz in 1..=4 {
        for gx in 1..=4 {
            if cancel.load(Ordering::Acquire) {
                return Some(Vec::new());
            }
            let Some(chunk) = grid[gz * GRID + gx].take() else {
                continue;
            };
            let cx = base_cx + gx as i32 - 1;
            let cz = base_cz + gz as i32 - 1;
            let dense_sections = proto_chunk_to_dense_sections_bfs(
                &chunk,
                gx,
                gz,
                min_y,
                height,
                open,
                sky,
                block_light,
                ctx,
            );
            drop(chunk);
            if dense_sections.is_empty() {
                continue;
            }

            let nbr_coords = [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)];
            let neighbors = [
                edge_sunlit.get(&nbr_coords[0]).map(|e| &e[1]),
                edge_sunlit.get(&nbr_coords[1]).map(|e| &e[0]),
                edge_sunlit.get(&nbr_coords[2]).map(|e| &e[3]),
                edge_sunlit.get(&nbr_coords[3]).map(|e| &e[2]),
            ];
            let (filtered, _stats, profile) = extract_chunk_surface_with_neighbors(
                &dense_sections,
                cfg,
                neighbors,
                is_water,
                is_lava,
                is_veg,
                skirt_voxel,
            );

            // Seal already-extracted neighbor borders exposed by this chunk's sunlit or cave edges.
            for (d, &(nx, nz)) in nbr_coords.iter().enumerate() {
                let opp = d ^ 1;
                let my_sunlit = &profile.sunlit[d];
                if let Some(nbr_borders) = pending_borders.get_mut(&(nx, nz)) {
                    for cell in std::mem::take(&mut nbr_borders[opp]) {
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
                        if v.is_non_empty() {
                            let bkey = BrickKey::new(
                                0,
                                wx.div_euclid(BRICK_SIZE as i32),
                                cell.y.div_euclid(BRICK_SIZE as i32),
                                wz.div_euclid(BRICK_SIZE as i32),
                            );
                            let b = bricks.entry(bkey).or_insert_with(Brick32::empty);
                            let blx = wx.rem_euclid(BRICK_SIZE as i32) as usize;
                            let bly = cell.y.rem_euclid(BRICK_SIZE as i32) as usize;
                            let blz = wz.rem_euclid(BRICK_SIZE as i32) as usize;
                            if !b.get(blx, bly, blz).is_non_empty() {
                                b.set(blx, bly, blz, v);
                            }
                        }
                    }
                }
            }
            edge_sunlit.insert((cx, cz), profile.sunlit);
            if profile.border_cells.iter().any(|b| !b.is_empty()) {
                pending_borders.insert((cx, cz), profile.border_cells);
            }

            let bx = cx.div_euclid(2);
            let bz = cz.div_euclid(2);
            let ox = (cx.rem_euclid(2) as usize) * SECTION_SIZE;
            let oz = (cz.rem_euclid(2) as usize) * SECTION_SIZE;

            for (sy, sec) in filtered {
                let by = sy.div_euclid(2);
                let oy = (sy.rem_euclid(2) as usize) * SECTION_SIZE;
                let key = BrickKey::new(0, bx, by, bz);
                let brick = bricks.entry(key).or_insert_with(Brick32::empty);
                for ly in 0..SECTION_SIZE {
                    for lz in 0..SECTION_SIZE {
                        for lx in 0..SECTION_SIZE {
                            let v = sec.get(lx, ly, lz);
                            if v.is_non_empty() {
                                brick.set(ox + lx, oy + ly, oz + lz, v);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(bricks.len());
    for (key, mut brick) in bricks {
        if !brick.is_empty() {
            brick.compact();
            out.push((key, brick));
        }
    }
    Some(out)
}

/// Samples a `32x32` surface grid directly from `worker` and builds compact [`Brick32`]s.
pub(in crate::game) fn generate_surface_bricks(
    worker: &mut GeneratorWorker,
    level: u8,
    bx: i32,
    bz: i32,
    ctx: &PregenContext,
) -> Vec<(BrickKey, Brick32)> {
    let scale = 1i32 << level;
    let brick_blocks = (BRICK_SIZE as i32) * scale;
    let min_x = bx * brick_blocks;
    let min_z = bz * brick_blocks;
    let Ok(columns) = worker.lod_grid(
        min_x + scale / 2,
        min_z + scale / 2,
        scale,
        BRICK_SIZE,
        true,
    ) else {
        return Vec::new();
    };
    let cells = lod_columns_to_cells(&columns, min_x, min_z, scale, ctx);
    build_bricks_from_columns(level, bx, bz, ctx.sea_level, &cells)
}

pub(super) fn lod_columns_to_cells(
    columns: &[LodColumn],
    min_x: i32,
    min_z: i32,
    scale: i32,
    ctx: &PregenContext,
) -> Box<[ColumnCell; BRICK_SIZE * BRICK_SIZE]> {
    let mut cells = Box::new([ColumnCell::default(); BRICK_SIZE * BRICK_SIZE]);
    for (i, (surf_opt, spans)) in columns.iter().take(BRICK_SIZE * BRICK_SIZE).enumerate() {
        let Some(surf) = surf_opt else {
            continue;
        };
        let lx = (i % BRICK_SIZE) as i32;
        let lz = (i / BRICK_SIZE) as i32;
        let wx = min_x + lx * scale + scale / 2;
        let wz = min_z + lz * scale + scale / 2;
        let state_idx = surf.state.0 as usize;
        let mut class = ctx
            .state_to_class
            .get(state_idx)
            .copied()
            .unwrap_or(ctx.stone_class);
        if class.mat_id == 0 || class.opacity == OpacityClass::Air {
            class = ctx.stone_class;
        }
        let biome = ctx
            .biome_map
            .get(surf.biome.0 as usize)
            .copied()
            .unwrap_or(ctx.default_biome_id)
            .min(511);

        // Inspect 3D vertical spans to detect floating overhangs / islands and
        // preserve the real lower ground surface beneath air gaps.
        let mut top_span_lo_y = i32::MIN;
        let mut under_ground_y = None;
        let mut under_ground_voxel = PackedVoxel::AIR;
        if !spans.is_empty() {
            let mut cur_lo = surf.height;
            let mut found_top = false;
            for &(lo, hi, st) in spans {
                let st_cls = ctx
                    .state_to_class
                    .get(st.0 as usize)
                    .copied()
                    .unwrap_or(ctx.stone_class);
                if st_cls.mat_id == 0
                    || st_cls.opacity == OpacityClass::Air
                    || ctx.water_mat_ids.contains(&st_cls.mat_id)
                {
                    continue;
                }
                if !found_top {
                    if hi >= surf.height && lo < surf.height {
                        cur_lo = lo;
                        found_top = true;
                    }
                } else if hi >= cur_lo {
                    cur_lo = cur_lo.min(lo);
                } else {
                    // Air gap detected below the top solid mass: record lower surface.
                    under_ground_y = Some(hi);
                    under_ground_voxel = PackedVoxel::new(
                        u32::from(st_cls.mat_id),
                        biome,
                        12,
                        if st_cls.is_lava { 15 } else { 0 },
                        st_cls.opacity,
                        st_cls.shape,
                    );
                    break;
                }
            }
            if found_top {
                top_span_lo_y = cur_lo;
            }
        }

        // Attenuate underwater seabed skylight (1 level per block of water depth)
        // to match real Minecraft ocean/river floor darkness.
        let seabed_sky = match surf.water {
            Some((wt, _)) if wt > surf.height => {
                let depth = (wt - surf.height).clamp(0, 14) as u8;
                15u8.saturating_sub(depth).max(1)
            }
            _ => 15,
        };
        let ground_voxel = PackedVoxel::new(
            u32::from(class.mat_id),
            biome,
            seabed_sky,
            if class.is_lava { 15 } else { 0 },
            class.opacity,
            class.shape,
        );
        let skirt_class = if ctx.stone_class.mat_id != 0 {
            ctx.stone_class
        } else {
            class
        };
        let skirt_voxel = PackedVoxel::new(
            u32::from(skirt_class.mat_id),
            biome,
            seabed_sky,
            0,
            skirt_class.opacity,
            ShapeHint::FullCube,
        );
        let (water_top_y, water_voxel) = match surf.water {
            Some((wt, wstate)) if wt > surf.height => {
                let mut wc = ctx
                    .state_to_class
                    .get(wstate.0 as usize)
                    .copied()
                    .unwrap_or(ctx.default_water_class);
                if wc.mat_id == 0 || !ctx.water_mat_ids.contains(&wc.mat_id) {
                    wc = ctx.default_water_class;
                }
                let wv = PackedVoxel::new(
                    u32::from(wc.mat_id),
                    biome,
                    15,
                    0,
                    OpacityClass::Translucent,
                    ShapeHint::FullCube,
                );
                (Some(wt), wv)
            }
            _ => (None, PackedVoxel::AIR),
        };
        let bname = ctx
            .biome_id_to_name
            .get(biome as usize)
            .map_or("", String::as_str);
        let short_biome = biome_short_name(bname);

        let mut ice_top_voxel = PackedVoxel::AIR;
        if water_top_y.is_some() && is_frozen_water_biome(short_biome) && ctx.winter.ice.mat_id != 0
        {
            let is_ocean = short_biome == "frozen_ocean" || short_biome == "deep_frozen_ocean";
            if !is_ocean || smooth_noise_2d(wx, wz, 28) > 0.44 {
                ice_top_voxel = PackedVoxel::new(
                    u32::from(ctx.winter.ice.mat_id),
                    biome,
                    15,
                    0,
                    ctx.winter.ice.opacity,
                    ShapeHint::FullCube,
                );
            }
        }

        // Use vanilla's exact `surf.snows` temperature/altitude check for snow cover.
        let snow_voxel = if water_top_y.is_none() && surf.snows {
            let already_snow_or_ice = class.mat_id == ctx.winter.snow_layer.mat_id
                || class.mat_id == ctx.winter.snow_block.mat_id
                || class.mat_id == ctx.winter.ice.mat_id
                || class.mat_id == ctx.winter.packed_ice.mat_id
                || class.mat_id == ctx.winter.blue_ice.mat_id;
            if already_snow_or_ice {
                PackedVoxel::AIR
            } else {
                let sc = if scale == 1 && ctx.winter.snow_layer.mat_id != 0 {
                    ctx.winter.snow_layer
                } else {
                    ctx.winter.snow_block
                };
                if sc.mat_id != 0 {
                    PackedVoxel::new(u32::from(sc.mat_id), biome, 15, 0, sc.opacity, sc.shape)
                } else {
                    PackedVoxel::AIR
                }
            }
        } else {
            PackedVoxel::AIR
        };

        let mut canopy_voxel = PackedVoxel::AIR;
        let mut canopy_extra_h = 0i32;
        let mut tree_trunk_voxel = PackedVoxel::AIR;
        let mut tree_trunk_h = 0i32;
        let mut tree_crown_lo = 0i32;
        let mut tree_crown_hi = 0i32;

        if water_top_y.is_none()
            && let Some((leaf_cls, trunk_cls, density_pct, max_h, is_conifer)) =
                biome_tree_spec(bname, &ctx.canopy, &ctx.trunks)
        {
            if scale <= 2 {
                // O(1) 8x8-block cell grid: each tree center sits in [2..=5] of its cell
                // so a crown of radius 2 never clips across brick boundaries.
                let cell_x = wx.div_euclid(8);
                let cell_z = wz.div_euclid(8);
                let ch = world_hash(cell_x.wrapping_mul(37).wrapping_add(11), cell_z.wrapping_mul(91).wrapping_sub(17));
                if (ch % 100) < density_pct {
                    let tx = cell_x * 8 + 2 + ((ch >> 8) & 3) as i32;
                    let tz = cell_z * 8 + 2 + ((ch >> 10) & 3) as i32;
                    let dx = wx - tx;
                    let dz = wz - tz;
                    let dist_sq = dx * dx + dz * dz;
                    let base_h = if is_conifer { 5 } else { 4 };
                    let trunk_h = (base_h + ((ch >> 12) % 3) as i32).min(max_h);
                    if dist_sq <= 5 {
                        canopy_voxel = PackedVoxel::new(
                            u32::from(leaf_cls.mat_id),
                            biome,
                            15,
                            0,
                            leaf_cls.opacity,
                            ShapeHint::FullCube,
                        );
                        if dist_sq == 0 && trunk_cls.mat_id != 0 {
                            tree_trunk_voxel = PackedVoxel::new(
                                u32::from(trunk_cls.mat_id),
                                biome,
                                15,
                                0,
                                trunk_cls.opacity,
                                ShapeHint::FullCube,
                            );
                            tree_trunk_h = trunk_h;
                        }
                        if is_conifer {
                            if dist_sq == 0 {
                                tree_crown_lo = trunk_h + 1;
                                tree_crown_hi = trunk_h + 3;
                            } else if dist_sq <= 2 {
                                tree_crown_lo = (trunk_h - 2).max(2);
                                tree_crown_hi = trunk_h + 2;
                            } else {
                                tree_crown_lo = (trunk_h - 2).max(2);
                                tree_crown_hi = trunk_h;
                            }
                        } else if dist_sq <= 2 {
                            tree_crown_lo = (trunk_h - 1).max(2);
                            tree_crown_hi = trunk_h + 1;
                        } else {
                            tree_crown_lo = (trunk_h - 1).max(2);
                            tree_crown_hi = trunk_h;
                        }
                    }
                }
            } else {
                let h = world_hash(wx.div_euclid(scale.max(1)), wz.div_euclid(scale.max(1)));
                if (h % 100) < density_pct {
                    let min_h = (max_h / 2).max(2);
                    let span = (max_h - min_h + 1).max(1) as u32;
                    canopy_extra_h = min_h + ((h >> 8) % span) as i32;
                    canopy_voxel = PackedVoxel::new(
                        u32::from(leaf_cls.mat_id),
                        biome,
                        15,
                        0,
                        leaf_cls.opacity,
                        ShapeHint::FullCube,
                    );
                }
            }
        }

        cells[i] = ColumnCell {
            ground_top_y: surf.height,
            top_span_lo_y,
            under_ground_y,
            under_ground_voxel,
            ground_voxel,
            skirt_voxel,
            water_top_y,
            water_voxel,
            canopy_voxel,
            canopy_extra_h,
            tree_trunk_voxel,
            tree_trunk_h,
            tree_crown_lo,
            tree_crown_hi,
            snow_voxel,
            ice_top_voxel,
            present: true,
        };
    }
    cells
}

