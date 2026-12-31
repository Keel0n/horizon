use std::collections::HashMap;

use crate::ingest::{DenseSection, SECTION_SIZE};
use crate::voxel::PackedVoxel;

pub(super) const CHUNK_AREA: usize = SECTION_SIZE * SECTION_SIZE;
pub(super) const MAX_CAVE_RAY: usize = 5;
pub(super) const MAX_INPAINT_ITERS: usize = CHUNK_AREA;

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

pub(super) struct ChunkGrid<'a> {
    pub(super) min_sec_y: i32,
    pub(super) max_sec_y: i32,
    dense_slots: Option<Vec<Option<&'a DenseSection>>>,
    map_slots: Option<HashMap<i32, &'a DenseSection>>,
}

impl<'a> ChunkGrid<'a> {
    pub(super) fn new(sections: &'a [(i32, DenseSection)]) -> Option<Self> {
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
    pub(super) fn section(&self, sy: i32) -> Option<&'a DenseSection> {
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
    pub(super) fn get(&self, x: usize, y: i32, z: usize) -> PackedVoxel {
        let sy = y.div_euclid(SECTION_SIZE as i32);
        let ly = y.rem_euclid(SECTION_SIZE as i32) as usize;
        match self.section(sy) {
            Some(sec) => sec.get(x, ly, z),
            None => PackedVoxel::AIR,
        }
    }

    #[inline]
    pub(super) fn min_y(&self) -> i32 {
        self.min_sec_y * SECTION_SIZE as i32
    }

    #[inline]
    pub(super) fn max_y(&self) -> i32 {
        self.max_sec_y * SECTION_SIZE as i32 + (SECTION_SIZE as i32 - 1)
    }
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

