//! Full-chunk top-down surface extraction and cave-opening inpainting, plus
//! legacy per-section surface-shell extraction helpers.
//!
//! [`extract_chunk_surface`] scans every `(x, z)` column in a `16 x 16` chunk
//! from the highest non-air block downward:
//! - Preserves above-ground trees (trunks, leaves) and cross vegetation.
//! - Ocean/river water: keeps water volume down to the top solid seabed block,
//!   then stops (stripping everything below the seabed).
//! - Lava pools: keeps the lava surface block, then stops immediately.
//! - Solid ground: keeps the top solid block plus vertical cliff-wall skirt
//!   blocks down to `min_neighbor_ground_y - 1` (with a conservative skirt on
//!   chunk edges), stripping all underground caves, buried ores, and stone.
//! - Detects surface cave mouths / sinkholes and inpaints them iteratively from
//!   surrounding non-cave rim columns using smoothed height and mode block.

use std::collections::HashMap;

use crate::ingest::{DenseSection, SECTION_SIZE, SectionInput};
use crate::voxel::{PackedVoxel, ShapeHint};

const CHUNK_AREA: usize = SECTION_SIZE * SECTION_SIZE;
const MAX_CAVE_RAY: usize = 5;
const MAX_INPAINT_ITERS: usize = CHUNK_AREA;

/// Compression and inpainting telemetry accumulated by surface extraction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceFilterStats {
    /// Total non-air voxels examined before filtering.
    pub total_non_air: u64,
    /// Non-air voxels retained after stripping underground interiors.
    pub kept_surface: u64,
    /// Number of surface cave-mouth / sinkhole columns patched via inpainting.
    pub cave_openings_inpainted: u64,
}

impl SurfaceFilterStats {
    /// Number of buried/underground voxels stripped.
    #[inline]
    pub const fn stripped(&self) -> u64 {
        self.total_non_air.saturating_sub(self.kept_surface)
    }

    /// Percentage of non-air voxels retained (`0.0..=100.0`).
    #[inline]
    pub fn kept_pct(&self) -> f32 {
        if self.total_non_air == 0 {
            return 0.0;
        }
        (self.kept_surface as f64 / self.total_non_air as f64 * 100.0) as f32
    }

    /// Adds counts from `other` into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.total_non_air = self.total_non_air.saturating_add(other.total_non_air);
        self.kept_surface = self.kept_surface.saturating_add(other.kept_surface);
        self.cave_openings_inpainted = self
            .cave_openings_inpainted
            .saturating_add(other.cave_openings_inpainted);
    }
}

/// Configuration controlling full-chunk surface extraction and cave-opening inpainting.
#[derive(Clone, Copy, Debug)]
pub struct ChunkSurfaceConfig {
    /// Minimum drop (in blocks) below the non-cave rim median on `>= 3` cardinal
    /// sides required to flag a dry column as a cave mouth / sinkhole.
    pub cave_drop_threshold: i32,
    /// Maximum sky light (`0..=15`) qualifying a roofed/deep pit as a dark cave cavity.
    pub cave_dark_sky_light: u8,
    /// Conservative vertical skirt depth kept on chunk-edge solid columns so cliffs
    /// crossing chunk seams do not expose vertical cracks.
    pub edge_skirt_depth: i32,
    /// Maximum connected component area (columns) allowed for pit inpainting.
    /// Prevents accidentally flattening wide valleys, canyons, or basins.
    pub max_cave_component_area: usize,
    /// Enables iterative rim-based inpainting of detected cave openings.
    pub inpaint_caves: bool,
    /// Preserves 1-voxel hollow shells of enclosed underground caves (`sky_light == 0`)
    /// in `L0` bricks while still stripping buried solid stone and ores.
    pub keep_underground_caves: bool,
}

impl Default for ChunkSurfaceConfig {
    fn default() -> Self {
        Self {
            cave_drop_threshold: 5,
            cave_dark_sky_light: 8,
            edge_skirt_depth: 6,
            max_cave_component_area: 80,
            inpaint_caves: true,
            keep_underground_caves: false,
        }
    }
}

/// Surface classification for a single `(x, z)` chunk column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColumnKind {
    /// No non-air blocks found in the column.
    #[default]
    Empty,
    /// Top surface is a solid terrain block (or inpainted patch).
    Solid,
    /// Top fluid surface is water extending down to a solid seabed.
    Water,
    /// Top surface is a lava pool (everything below lava is stripped).
    Lava,
}

/// Per-column metadata produced during top-down surface scanning and inpainting.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceColumn {
    /// Dominant surface kind.
    pub kind: ColumnKind,
    /// World Y of solid ground, top seabed (for `Water`), or lava surface (for `Lava`).
    pub surface_y: i32,
    /// Surface voxel at `surface_y`.
    pub surface_voxel: PackedVoxel,
    /// World Y of the highest water block in a `Water` column.
    pub water_top_y: Option<i32>,
    /// Baked sky light immediately above `surface_y` when explicit light data is present.
    pub sky_above: Option<u8>,
    /// `true` if a thin solid roof sits directly above a dark air cavity.
    pub has_dark_overhang: bool,
    /// `true` if this column was patched by [`inpaint_cave_openings`].
    pub inpainted: bool,
}

struct ChunkGrid<'a> {
    min_sec_y: i32,
    max_sec_y: i32,
    dense_slots: Option<Vec<Option<&'a DenseSection>>>,
    map_slots: Option<HashMap<i32, &'a DenseSection>>,
}

impl<'a> ChunkGrid<'a> {
    fn new(sections: &'a [(i32, DenseSection)]) -> Option<Self> {
        let (min_sy, max_sy) =
            sections
                .iter()
                .map(|(sy, _)| *sy)
                .fold(None::<(i32, i32)>, |acc, sy| match acc {
                    None => Some((sy, sy)),
                    Some((lo, hi)) => Some((lo.min(sy), hi.max(sy))),
                })?;
        let span = (max_sy as i64 - min_sy as i64 + 1) as usize;
        if span <= 256 {
            let mut slots = vec![None; span];
            for (sy, sec) in sections {
                slots[(*sy - min_sy) as usize] = Some(sec);
            }
            Some(Self {
                min_sec_y: min_sy,
                max_sec_y: max_sy,
                dense_slots: Some(slots),
                map_slots: None,
            })
        } else {
            let mut map = HashMap::with_capacity(sections.len());
            for (sy, sec) in sections {
                map.insert(*sy, sec);
            }
            Some(Self {
                min_sec_y: min_sy,
                max_sec_y: max_sy,
                dense_slots: None,
                map_slots: Some(map),
            })
        }
    }

    #[inline]
    fn section(&self, sy: i32) -> Option<&'a DenseSection> {
        if let Some(slots) = &self.dense_slots {
            if sy < self.min_sec_y || sy > self.max_sec_y {
                return None;
            }
            slots[(sy - self.min_sec_y) as usize]
        } else {
            self.map_slots.as_ref().and_then(|m| m.get(&sy).copied())
        }
    }

    #[inline]
    fn get(&self, x: usize, y: i32, z: usize) -> PackedVoxel {
        let sy = y.div_euclid(SECTION_SIZE as i32);
        let ly = y.rem_euclid(SECTION_SIZE as i32) as usize;
        match self.section(sy) {
            Some(sec) => sec.get(x, ly, z),
            None => PackedVoxel::AIR,
        }
    }

    #[inline]
    fn min_y(&self) -> i32 {
        self.min_sec_y * SECTION_SIZE as i32
    }

    #[inline]
    fn max_y(&self) -> i32 {
        self.max_sec_y * SECTION_SIZE as i32 + (SECTION_SIZE as i32 - 1)
    }
}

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

/// Exposed sunlit-air profile along one `16`-column edge of a chunk.
///
/// Edge indices follow `[NegX, PosX, NegZ, PosZ]` (`u = z` for `X` edges,
/// `u = x` for `Z` edges).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EdgeSunlitStrip {
    /// Lowest `Y` above the column's highest non-air voxel (always open sky `15`).
    pub open_sky_from_y: [i32; SECTION_SIZE],
    /// Sorted `(y, sky_light)` air cells with `sky_light > 0` strictly below `open_sky_from_y[u]`.
    pub subsurface_sunlit: [Vec<(i32, u8)>; SECTION_SIZE],
    /// Sorted `y` coordinates of dark cave air cells (`sky_light == 0`) strictly below
    /// `open_sky_from_y[u]` when `keep_underground_caves` is enabled.
    pub subsurface_dark_air: [Vec<i32>; SECTION_SIZE],
}

impl EdgeSunlitStrip {
    /// Returns `Some(sky_light)` if `(u, y)` on this edge is real sunlit air (`sky_light > 0`).
    #[inline]
    pub fn sunlit_sky(&self, u: usize, y: i32) -> Option<u8> {
        if y >= self.open_sky_from_y[u] {
            return Some(15);
        }
        let col = &self.subsurface_sunlit[u];
        col.binary_search_by_key(&y, |&(cy, _)| cy)
            .ok()
            .map(|i| col[i].1)
    }

    /// Returns `true` if `(u, y)` on this edge is dark underground cave air (`sky_light == 0`).
    #[inline]
    pub fn has_dark_air(&self, u: usize, y: i32) -> bool {
        self.subsurface_dark_air[u].binary_search(&y).is_ok()
    }
}

/// Stripped chunk-edge cell deferred until the adjacent chunk's sunlit profile arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorderCell {
    /// Column index along the edge (`z` for `±X`, `x` for `±Z`).
    pub u: u8,
    /// World `Y` coordinate.
    pub y: i32,
    /// Original solid/fluid voxel or precomputed dark boundary cap voxel.
    pub voxel: PackedVoxel,
    /// `true` when this cell is a dark-air boundary cap (`sky_light = 0, block_light = 0`).
    pub is_dark_air: bool,
}

/// Four-edge sunlit air summary and deferred unkept border cells for a single chunk.
///
/// Indexed `[0 = -X (x=0), 1 = +X (x=15), 2 = -Z (z=0), 3 = +Z (z=15)]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkEdgeProfile {
    pub sunlit: [EdgeSunlitStrip; 4],
    pub border_cells: [Vec<BorderCell>; 4],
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

/// Opaque surface voxels normally receive light from their air/translucent
/// neighbors, but a face whose neighbor cell was stripped from the shell has
/// to fall back to `face_light`'s own-voxel values. Live chunks store zero
/// light inside opaque blocks, so an exposed ice/stone wall would otherwise
/// fall back to `sky=0, block=0` and render almost black. Before the shell is
/// finalized, copy the strongest neighboring non-opaque light into each kept
/// opaque voxel. This is only a fallback: faces whose lit neighbor is retained
/// continue to sample that neighbor directly (and in shadow take its dimmer
/// value), matching the effective-light rule used by dense pre-generation.
fn promote_opaque_fallback_light(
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
fn compute_skirt_bottom(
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
fn detect_dark_overhang(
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

fn is_sinkhole_candidate(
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
fn is_dark_overhang_mouth(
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

fn sample_inpaint_target(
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
fn shields_opaque<F: Fn(PackedVoxel) -> bool>(neighbor: PackedVoxel, is_lava: &F) -> bool {
    neighbor.is_opaque() || is_lava(neighbor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::{OpacityClass, ShapeHint};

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
}
