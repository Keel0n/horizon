//! Clean-room 3D voxel LOD core crate.
//!
//! Provides coordinate addressing for a 5-level (`L0..=L4`) brick pyramid,
//! 64-bit packed voxel representation, adaptive palette `32^3` brick storage
//! with sparse `HVB2` Deflate (and legacy `HVB1` LZ4) framing and xxHash32
//! integrity checks, 3D opacity-weighted `2x2x2` mip downsampling, a
//! region-bucketed atomic disk store, an 8-byte greedy mesher, and a decoupled
//! real-chunk top-down surface extraction and cave-opening inpainting pipeline.

pub mod brick;
pub mod coords;
pub mod ingest;
pub mod mesh;
pub mod pyramid;
pub mod store;
pub mod surface;
pub mod voxel;

pub use brick::{BRICK_MAGIC, BRICK_MAGIC_V2, Brick32, BrickError, StorageKind};
pub use coords::{
    BRICK_AREA, BRICK_SIZE, BRICK_VOLUME, BrickKey, LEVEL_COUNT, MAX_LEVEL, REGION_SIDE, RegionKey,
    WorldAabb, voxel_coords, voxel_index,
};
pub use ingest::{DenseSection, SECTION_SIZE, SECTION_VOLUME, SectionInput, VoxelLodWorld};
pub use mesh::{
    BUCKET_COUNT, BrickMesh, BrickNeighbors, DecodedQuad, FaceDir, MAX_QUAD_SPAN, MeshBucket,
    PackedQuad, decode_quad, mesh_brick,
};
pub use pyramid::downsample_2x2x2;
pub use store::VoxelLodStore;
pub use surface::{
    ChunkSurfaceConfig, SurfaceFilterStats, extract_chunk_surface, extract_surface_shell,
    extract_surface_shell_with_lava, inpaint_cave_openings,
};
pub use voxel::{OpacityClass, PackedVoxel, ShapeHint};
