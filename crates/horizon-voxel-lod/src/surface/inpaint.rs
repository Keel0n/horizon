use std::collections::HashMap;

use super::edge_profile::{
    CHUNK_AREA, ChunkGrid, ChunkSurfaceConfig, ColumnKind, MAX_CAVE_RAY, MAX_INPAINT_ITERS,
    SurfaceColumn, SurfaceFilterStats,
};
use crate::ingest::{DenseSection, SECTION_SIZE, SectionInput};
use crate::voxel::PackedVoxel;

/// Opaque surface voxels normally receive light from their air/translucent
/// neighbors, but a face whose neighbor cell was stripped from the shell has
/// to fall back to `face_light`'s own-voxel values. Live chunks store zero
/// light inside opaque blocks, so an exposed ice/stone wall would otherwise
/// fall back to `sky=0, block=0` and render almost black. Before the shell is
/// finalized, copy the strongest neighboring non-opaque light into each kept
/// opaque voxel. This is only a fallback: faces whose lit neighbor is retained
/// continue to sample that neighbor directly (and in shadow take its dimmer
/// value), matching the effective-light rule used by dense pre-generation.
pub(super) fn promote_opaque_fallback_light(
    out_sections: &mut HashMap<i32, DenseSection>,
    grid: &ChunkGrid<'_>,
) {
    for (sy, sec) in out_sections.iter_mut() {
        let base_y = *sy * SECTION_SIZE as i32;
        for ly in 0..SECTION_SIZE {
            let y = base_y + ly as i32;
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    let v = sec.get(x, ly, z);
                    if !v.is_opaque() {
                        continue;
                    }
                    // Synthetic dark cave caps replace a dark-air cell; they are
                    // deliberately unlit sentinels, not visible opaque surfaces.
                    if !grid.get(x, y, z).is_opaque() {
                        continue;
                    }
                    let mut sky = v.sky_light();
                    let mut blk = v.block_light();
                    for (dx, dy, dz) in [
                        (0i32, -1i32, 0i32),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                        (-1, 0, 0),
                        (1, 0, 0),
                    ] {
                        let nx = x as i32 + dx;
                        let nz = z as i32 + dz;
                        if !(0..SECTION_SIZE as i32).contains(&nx)
                            || !(0..SECTION_SIZE as i32).contains(&nz)
                        {
                            continue;
                        }
                        let n = grid.get(nx as usize, y + dy, nz as usize);
                        if n.raw() != 0 && !n.is_opaque() {
                            sky = sky.max(n.sky_light());
                            blk = blk.max(n.block_light());
                        }
                    }
                    if sky != v.sky_light() || blk != v.block_light() {
                        sec.set(x, ly, z, v.with_sky_light(sky).with_block_light(blk));
                    }
                }
            }
        }
    }
}

/// Computes the lowest Y stratum to keep beneath a solid or seabed surface block
/// so steep neighbor height drops and chunk-seam cliffs remain watertight.
pub(super) fn compute_skirt_bottom(
    columns: &[SurfaceColumn; CHUNK_AREA],
    x: usize,
    z: usize,
    gy: i32,
    min_y: i32,
    edge_skirt_depth: i32,
) -> i32 {
    let mut min_neighbor_y = gy;
    for (dx, dz) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
        let nx = x as isize + dx;
        let nz = z as isize + dz;
        if !(0..SECTION_SIZE as isize).contains(&nx) || !(0..SECTION_SIZE as isize).contains(&nz) {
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

    let mut skirt_bottom = if min_neighbor_y < gy {
        (min_neighbor_y - 1).max(min_y)
    } else {
        gy
    };

    // Conservative skirt on chunk edges prevents cracks at chunk-seam cliffs.
    let on_edge = x == 0 || x == SECTION_SIZE - 1 || z == 0 || z == SECTION_SIZE - 1;
    if on_edge && edge_skirt_depth > 0 {
        let edge_bottom = (gy - edge_skirt_depth).max(min_y);
        skirt_bottom = skirt_bottom.min(edge_bottom);
    }
    skirt_bottom
}

/// Checks whether a solid surface block forms a thin roof (`1..=6` opaque blocks)
/// directly above a dark air cavity (`>= 2` blocks tall).
pub(super) fn detect_dark_overhang(
    grid: &ChunkGrid<'_>,
    x: usize,
    top_y: i32,
    z: usize,
    min_y: i32,
    dark_sky_light: u8,
) -> bool {
    let mut roof_thickness = 0i32;
    let mut y = top_y;
    while y >= min_y && roof_thickness < 6 {
        let v = grid.get(x, y, z);
        if v.is_opaque() {
            roof_thickness += 1;
            y -= 1;
        } else {
            break;
        }
    }
    if roof_thickness == 0 || y < min_y {
        return false;
    }
    let first_below = grid.get(x, y, z);
    if !first_below.is_air() {
        return false;
    }
    // If explicit light is present, require dark sky light (<= dark_sky_light).
    if first_below.raw() != 0 && first_below.sky_light() > dark_sky_light {
        return false;
    }
    // Confirm the cavity is at least 2 blocks tall.
    if y - 1 < min_y {
        return false;
    }
    let second_below = grid.get(x, y - 1, z);
    second_below.is_air() && (second_below.raw() == 0 || second_below.sky_light() <= dark_sky_light)
}

/// Detects surface cave mouths / sinkholes in `columns` and patches them
/// iteratively from surrounding non-cave rim columns using smoothed height and
/// mode surface block with sunlit `sky_light = 15`.
///
/// Ocean basins, rivers, lava pools, and open mountain slopes/cliffs are
/// preserved untouched.
pub fn inpaint_cave_openings(
    columns: &mut [SurfaceColumn; CHUNK_AREA],
    config: ChunkSurfaceConfig,
) -> u64 {
    let mut flagged = [false; CHUNK_AREA];

    for z in 0..SECTION_SIZE {
        for x in 0..SECTION_SIZE {
            let idx = (z << 4) | x;
            let col = columns[idx];
            if col.kind != ColumnKind::Solid {
                continue;
            }
            if is_sinkhole_candidate(columns, x, z, col, config)
                || is_dark_overhang_mouth(columns, x, z, col, config)
            {
                flagged[idx] = true;
            }
        }
    }

    // Connected-component safety guard: do not flatten huge valleys or canyons.
    // (Fluid-adjacent cells are already excluded by the individual detectors.)
    let mut visited = [false; CHUNK_AREA];
    let mut queue = Vec::with_capacity(64);
    let mut comp = Vec::with_capacity(64);
    for start in 0..CHUNK_AREA {
        if !flagged[start] || visited[start] {
            continue;
        }
        queue.clear();
        comp.clear();
        queue.push(start);
        visited[start] = true;

        while let Some(cur) = queue.pop() {
            comp.push(cur);
            let cx = cur & 15;
            let cz = cur >> 4;
            for (dx, dz) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let nz = cz as isize + dz;
                if !(0..SECTION_SIZE as isize).contains(&nx)
                    || !(0..SECTION_SIZE as isize).contains(&nz)
                {
                    continue;
                }
                let nidx = (nz as usize) << 4 | (nx as usize);
                if flagged[nidx] && !visited[nidx] {
                    visited[nidx] = true;
                    queue.push(nidx);
                }
            }
        }

        if comp.len() > config.max_cave_component_area {
            for &cidx in &comp {
                flagged[cidx] = false;
            }
        }
    }

    if !flagged.iter().any(|&f| f) {
        return 0;
    }

    // Track resolved source columns (non-flagged Solid columns).
    let mut resolved = [false; CHUNK_AREA];
    for (idx, col) in columns.iter().enumerate() {
        if col.kind == ColumnKind::Solid && !flagged[idx] {
            resolved[idx] = true;
        }
    }

    let mut patched_count = 0u64;
    let mut next_updates: Vec<(usize, i32, PackedVoxel)> = Vec::new();

    for _ in 0..MAX_INPAINT_ITERS {
        next_updates.clear();

        // First wave: fill from 4-connected resolved neighbors.
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                let idx = (z << 4) | x;
                if !flagged[idx] {
                    continue;
                }
                if let Some((y, v)) = sample_inpaint_target(columns, &resolved, x, z, false) {
                    next_updates.push((idx, y, v));
                }
            }
        }

        // Fallback wave: allow 8-connected neighbors if no 4-connected frontier exists.
        if next_updates.is_empty() {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    let idx = (z << 4) | x;
                    if !flagged[idx] {
                        continue;
                    }
                    if let Some((y, v)) = sample_inpaint_target(columns, &resolved, x, z, true) {
                        next_updates.push((idx, y, v));
                    }
                }
            }
        }

        if next_updates.is_empty() {
            break;
        }

        for &(idx, y, v) in &next_updates {
            columns[idx].surface_y = y;
            columns[idx].surface_voxel = v.with_sky_light(15).with_block_light(0);
            columns[idx].sky_above = Some(15);
            columns[idx].has_dark_overhang = false;
            columns[idx].inpainted = true;
            flagged[idx] = false;
            resolved[idx] = true;
            patched_count += 1;
        }
    }

    patched_count
}

pub(super) fn is_sinkhole_candidate(
    columns: &[SurfaceColumn; CHUNK_AREA],
    x: usize,
    z: usize,
    col: SurfaceColumn,
    config: ChunkSurfaceConfig,
) -> bool {
    let mut rim_heights = [0i32; 4];
    let mut rim_count = 0usize;
    let mut raised_sides = 0usize;
    let dirs = [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)];

    for (dx, dz) in dirs {
        for dist in 1..=MAX_CAVE_RAY as isize {
            let nx = x as isize + dx * dist;
            let nz = z as isize + dz * dist;
            if !(0..SECTION_SIZE as isize).contains(&nx)
                || !(0..SECTION_SIZE as isize).contains(&nz)
            {
                break;
            }
            let n = columns[(nz as usize) << 4 | (nx as usize)];
            match n.kind {
                ColumnKind::Water | ColumnKind::Lava => {
                    // Never treat shoreline/basin edges as cave sinkholes.
                    return false;
                }
                ColumnKind::Solid => {
                    let drop = n.surface_y - col.surface_y;
                    if drop >= config.cave_drop_threshold {
                        rim_heights[rim_count] = n.surface_y;
                        rim_count += 1;
                        raised_sides += 1;
                        break;
                    }
                    // Continue scanning past fellow deep-pit floor columns, stop if
                    // we hit a column of similar height when no drop exists yet.
                    if drop <= -2 {
                        break;
                    }
                }
                ColumnKind::Empty => break,
            }
        }
    }

    if raised_sides == 4 {
        let slice = &mut rim_heights[..rim_count];
        slice.sort_unstable();
        let median = slice[rim_count / 2];
        return median - col.surface_y >= config.cave_drop_threshold;
    }

    // For 3-sided depressions (e.g. a sinkhole touching a chunk edge), require
    // explicit dark sky light so sunlit open three-sided dry valley ends are never
    // falsely flattened.
    if raised_sides == 3
        && let Some(sky) = col.sky_above
        && sky <= config.cave_dark_sky_light
    {
        let slice = &mut rim_heights[..rim_count];
        slice.sort_unstable();
        let median = slice[rim_count / 2];
        return median - col.surface_y >= config.cave_drop_threshold;
    }

    // Secondary dark pit check: explicitly dark sky light at floor sitting >= 3 blocks
    // below at least 3 nearby solid rim columns.
    if let Some(sky) = col.sky_above
        && sky <= config.cave_dark_sky_light
    {
        let mut dark_raised = 0usize;
        for (dx, dz) in dirs {
            for dist in 1..=3isize {
                let nx = x as isize + dx * dist;
                let nz = z as isize + dz * dist;
                if !(0..SECTION_SIZE as isize).contains(&nx)
                    || !(0..SECTION_SIZE as isize).contains(&nz)
                {
                    break;
                }
                let n = columns[(nz as usize) << 4 | (nx as usize)];
                if matches!(n.kind, ColumnKind::Water | ColumnKind::Lava) {
                    return false;
                }
                if n.kind == ColumnKind::Solid && n.surface_y - col.surface_y >= 3 {
                    dark_raised += 1;
                    break;
                }
            }
        }
        return dark_raised >= 3;
    }

    false
}

/// Flags a non-fluid column directly in front of a solid roof overhang when it
/// sits dark and sharply lower than the surrounding roofed columns.
pub(super) fn is_dark_overhang_mouth(
    columns: &[SurfaceColumn; CHUNK_AREA],
    x: usize,
    z: usize,
    col: SurfaceColumn,
    config: ChunkSurfaceConfig,
) -> bool {
    let mut overhang_sides = 0usize;
    let mut max_roof_y = col.surface_y;
    for (dx, dz) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
        let nx = x as isize + dx;
        let nz = z as isize + dz;
        if !(0..SECTION_SIZE as isize).contains(&nx) || !(0..SECTION_SIZE as isize).contains(&nz) {
            continue;
        }
        let n = columns[(nz as usize) << 4 | (nx as usize)];
        if n.kind == ColumnKind::Water || n.kind == ColumnKind::Lava {
            return false;
        }
        if n.kind == ColumnKind::Solid && n.has_dark_overhang && n.surface_y - col.surface_y >= 2 {
            overhang_sides += 1;
            max_roof_y = max_roof_y.max(n.surface_y);
        }
    }
    if overhang_sides == 0 {
        return false;
    }
    let is_dark = col
        .sky_above
        .is_some_and(|s| s <= config.cave_dark_sky_light);
    let sharp_drop = max_roof_y - col.surface_y >= config.cave_drop_threshold;
    sharp_drop && (overhang_sides >= 2 || is_dark)
}

pub(super) fn sample_inpaint_target(
    columns: &[SurfaceColumn; CHUNK_AREA],
    resolved: &[bool; CHUNK_AREA],
    x: usize,
    z: usize,
    include_diagonals: bool,
) -> Option<(i32, PackedVoxel)> {
    let offsets: &[(isize, isize)] = if include_diagonals {
        &[
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ]
    } else {
        &[(-1, 0), (1, 0), (0, -1), (0, 1)]
    };

    let mut y_sum = 0i64;
    let mut count = 0i64;
    let mut votes: Vec<(u32, usize, PackedVoxel)> = Vec::with_capacity(8);

    for &(dx, dz) in offsets {
        let nx = x as isize + dx;
        let nz = z as isize + dz;
        if !(0..SECTION_SIZE as isize).contains(&nx) || !(0..SECTION_SIZE as isize).contains(&nz) {
            continue;
        }
        let nidx = (nz as usize) << 4 | (nx as usize);
        if !resolved[nidx] {
            continue;
        }
        let ncol = columns[nidx];
        y_sum += ncol.surface_y as i64;
        count += 1;

        let bid = ncol.surface_voxel.block_id();
        if let Some(entry) = votes.iter_mut().find(|(id, _, _)| *id == bid) {
            entry.1 += 1;
        } else {
            votes.push((bid, 1, ncol.surface_voxel));
        }
    }

    if count == 0 {
        return None;
    }

    // Round mean symmetrically for both positive and negative world Y coordinates.
    let target_y = if y_sum >= 0 {
        ((y_sum + count / 2) / count) as i32
    } else {
        ((y_sum - count / 2) / count) as i32
    };

    // Deterministic mode selection (tie-break by smallest block_id).
    votes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let target_voxel = votes[0].2;
    Some((target_y, target_voxel))
}

/// Filters a single `16^3` section down to its visible surface shell (legacy helper).
pub fn extract_surface_shell<S: SectionInput + ?Sized>(
    section: &S,
) -> (DenseSection, SurfaceFilterStats) {
    extract_surface_shell_with_lava(section, |_| false)
}

/// Like [`extract_surface_shell`], additionally treating voxels matched by `is_lava`
/// as both preserved themselves and shielding solid blocks directly beneath them.
pub fn extract_surface_shell_with_lava<S, F>(
    section: &S,
    is_lava: F,
) -> (DenseSection, SurfaceFilterStats)
where
    S: SectionInput + ?Sized,
    F: Fn(PackedVoxel) -> bool,
{
    let mut raw = DenseSection::empty();
    let mut out = DenseSection::empty();
    let mut stats = SurfaceFilterStats::default();

    for y in 0..SECTION_SIZE {
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                raw.set(x, y, z, section.get_voxel(x, y, z));
            }
        }
    }

    let last = SECTION_SIZE - 1;
    for y in 0..SECTION_SIZE {
        let on_y_border = y == 0 || y == last;
        for z in 0..SECTION_SIZE {
            let on_yz_border = on_y_border || z == 0 || z == last;
            for x in 0..SECTION_SIZE {
                let v = raw.get(x, y, z);
                if v.is_air() {
                    out.set(x, y, z, v);
                    continue;
                }

                stats.total_non_air += 1;

                if on_yz_border || x == 0 || x == last {
                    out.set(x, y, z, v);
                    stats.kept_surface += 1;
                    continue;
                }

                if !v.is_opaque() || is_lava(v) {
                    out.set(x, y, z, v);
                    stats.kept_surface += 1;
                    continue;
                }

                let buried = shields_opaque(raw.get(x - 1, y, z), &is_lava)
                    && shields_opaque(raw.get(x + 1, y, z), &is_lava)
                    && shields_opaque(raw.get(x, y - 1, z), &is_lava)
                    && shields_opaque(raw.get(x, y + 1, z), &is_lava)
                    && shields_opaque(raw.get(x, y, z - 1), &is_lava)
                    && shields_opaque(raw.get(x, y, z + 1), &is_lava);

                if buried {
                    out.set(x, y, z, PackedVoxel::AIR);
                } else {
                    out.set(x, y, z, v);
                    stats.kept_surface += 1;
                }
            }
        }
    }

    (out, stats)
}

#[inline]
pub(super) fn shields_opaque<F: Fn(PackedVoxel) -> bool>(neighbor: PackedVoxel, is_lava: &F) -> bool {
    neighbor.is_opaque() || is_lava(neighbor)
}

