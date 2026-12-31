//! Direct hierarchical surface-only pregenerator (`L4 -> L3 -> L2`) for
//! `horizon-voxel-lod`.
//!
//! Samples `(x, z)` surface height, water, block state, and biome directly from
//! Horizon's world seed via `GeneratorWorker::lod_grid(..., approximate = true)`
//! without allocating chunks, carvers, or writing `.mca` files.
//!
//! Bricks are emitted strictly coarse-first in an outward spiral from the
//! player's current chunk:
//! - `L4`: 1 voxel = `16x16` blocks (`512x512` blocks = `1024` chunks per brick)
//! - `L3`: 1 voxel = `8x8` blocks (`256x256` blocks = `256` chunks per brick)
//! - `L2`: 1 voxel = `4x4` blocks (`128x128` blocks = `64` chunks per brick)
//!
//! `L3` and `L2` bricks are generated in complete `2x2` horizontal sibling
//! groups matching their parent tile so GPU octree traversal never exposes a
//! missing-quadrant hole during refinement.

mod builder;
mod config;
mod light_sim;
mod pool;

pub(super) use config::{
    CanopyPalette, PregenConfig, PregenContext, TrunkPalette, WinterPalette,
};
pub(in crate::game) use config::PregenStats;
pub(super) use pool::PregenPool;

#[cfg(test)]
mod tests;
