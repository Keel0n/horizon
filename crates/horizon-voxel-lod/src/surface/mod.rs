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

mod edge_profile;
mod extract;
mod inpaint;

pub use edge_profile::{
    BorderCell, ChunkEdgeProfile, ChunkSurfaceConfig, ColumnKind, EdgeSunlitStrip, SurfaceColumn,
    SurfaceFilterStats,
};
pub use extract::{
    extract_chunk_surface, extract_chunk_surface_with_neighbors, extract_chunk_surface_with_skirt,
};
pub use inpaint::{
    extract_surface_shell, extract_surface_shell_with_lava, inpaint_cave_openings,
};

#[cfg(test)]
mod tests;
