//! 3-layer bitmask mesher with `ScanMesher2D` greedy merging, 8-byte quads,
//! 8 directional buckets, and 32-byte `SectionMeta` with tight 30-bit AABB.
//!
//! No `SHADER_INT64` support is required: each quad packs into `[u32; 2]`
//! (`vec2<u32>` in WGSL) matching specification §6.3 verbatim, sorted into
//! 8 contiguous buckets per specification §6.4:
//! `[0: Translucent, 1: DoubleSided, 2: -Y, 3: +Y, 4: -Z, 5: +Z, 6: -X, 7: +X]`.

mod bitmask_mesher;
mod meta;
mod quad;
mod scanline;

pub use bitmask_mesher::{mesh_brick, mesh_brick_with_models};
pub use meta::{ModelMetaEntry, ModelMetadataTable, ProxyParts};
pub use quad::{
    BUCKET_COUNT, BrickMesh, BrickNeighbors, DecodedQuad, EMPTY_AABB_PACKED, FaceDir,
    MAX_QUAD_SPAN, MeshBucket, PackedAabb, PackedQuad, QUAD_BIOME_SHIFT, QUAD_BLOCK_LIGHT_SHIFT,
    QUAD_FACE_SHIFT, QUAD_LEN_SHIFT, QUAD_MODEL_HI_SHIFT, QUAD_MODEL_LO_SHIFT,
    QUAD_SKY_LIGHT_SHIFT, QUAD_WID_SHIFT, QUAD_X_SHIFT, QUAD_Y_SHIFT, QUAD_Z_SHIFT, SectionMeta,
    decode_quad, quad_voxel_bounds,
};
pub use scanline::{ScanMesher2D, ScanQuad};

#[cfg(test)]
mod tests;
