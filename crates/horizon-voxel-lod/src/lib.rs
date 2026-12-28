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
pub mod model_bakery;
pub mod octree;
pub mod pyramid;
pub mod store;
pub mod surface;
pub mod voxel;

pub use brick::{BRICK_MAGIC, BRICK_MAGIC_V2, Brick32, BrickError, StorageKind};
pub use coords::{
    BRICK_AREA, BRICK_SIZE, BRICK_VOLUME, BrickKey, LEVEL_COUNT, MAX_LEVEL, REGION_SIDE, RegionKey,
    WorldAabb, voxel_coords, voxel_index,
};
pub use ingest::{
    DenseSection, PregenInsertResult, PreloadReport, SECTION_SIZE, SECTION_VOLUME, SectionInput,
    StoreHydrateResult, VoxelLodWorld,
};
pub use mesh::{
    BUCKET_COUNT, BrickMesh, BrickNeighbors, DecodedQuad, EMPTY_AABB_PACKED, FaceDir,
    MAX_QUAD_SPAN, MeshBucket, ModelMetaEntry, ModelMetadataTable, PackedAabb, PackedQuad,
    ProxyParts, QUAD_BIOME_SHIFT, QUAD_BLOCK_LIGHT_SHIFT, QUAD_FACE_SHIFT, QUAD_LEN_SHIFT,
    QUAD_MODEL_HI_SHIFT, QUAD_MODEL_LO_SHIFT, QUAD_SKY_LIGHT_SHIFT, QUAD_WID_SHIFT, QUAD_X_SHIFT,
    QUAD_Y_SHIFT, QUAD_Z_SHIFT, ScanMesher2D, ScanQuad, SectionMeta, decode_quad, mesh_brick,
    mesh_brick_with_models, quad_voxel_bounds,
};
pub use model_bakery::{
    AIR_MODEL_ID, AtlasPacking, BakedFaceMips, BakedImpostorModel, BiomeTintChannel,
    FACE_BIT_ALPHA_CUTOUT, FACE_BIT_CAN_BE_OCCLUDED, FACE_BIT_CUTOUT_IF_MERGED, FACE_BIT_EXISTS,
    FACE_BIT_OCCLUDES, FACE_BIT_SELF_LIGHT, FaceMetadata, GRID_LAYER_HEIGHT, GRID_LAYER_WIDTH,
    GRID_MODELS_PER_LAYER, GRID_MODELS_X, GRID_MODELS_Y, GpuBlockModel, MAX_MODEL_COUNT,
    MODEL_FACE_COUNT, MODEL_FACE_PIXELS, MODEL_FLAG_CULLS_SAME, MODEL_FLAG_DOUBLE_SIDED,
    MODEL_FLAG_FLUID_MODEL_SHIFT, MODEL_FLAG_FULL_OCCLUDING, MODEL_FLAG_HAS_TINT,
    MODEL_FLAG_IS_FLUID, MODEL_FLAG_IS_TRANSLUCENT, MODEL_FLAG_LIGHT_SHIFT,
    MODEL_FLAG_SHADED_AND_AO, MODEL_FLAG_USES_BIOME_LUT, MODEL_MIP_COUNT, MODEL_TEX_SIZE,
    MODEL_TILE_HEIGHT, MODEL_TILE_WIDTH, ModelBakeInput, ModelBakery, ModelFace, ModelQuadInput,
    QuadLayer, QuadTint, SpriteSource, TINT_STATE_FULL, TINT_STATE_NONE, TINT_STATE_PARTIAL,
    VecSpriteSource, decode_indent_64, solidify_face,
};
pub use octree::{
    ChildBlockArena, CleanerReport, CollapseOutcome, DEFAULT_CLEANER_CANDIDATE_CAP, EMPTY_CHILDREN,
    EMPTY_MESH, GpuNode, MAX_CHILDREN_PER_NODE, MAX_NODE_CAPACITY, NO_CHILDREN, NO_PARENT,
    NODE_CHILD_COUNT_MASK, NODE_FLAG_CHILDREN_COMPLETE, NODE_FLAG_IS_ROOT,
    NODE_FLAG_REQUEST_SUBMITTED, NODE_PTR_MASK, NULL_MESH, NodeCleaner, NodeCleanerConfig,
    NodeManager, NodeUpdateBatch,
};
pub use pyramid::downsample_2x2x2;
pub use store::VoxelLodStore;
pub use surface::{
    BorderCell, ChunkEdgeProfile, ChunkSurfaceConfig, EdgeSunlitStrip, SurfaceFilterStats,
    extract_chunk_surface, extract_chunk_surface_with_neighbors, extract_chunk_surface_with_skirt,
    extract_surface_shell, extract_surface_shell_with_lava, inpaint_cave_openings,
};
pub use voxel::{OpacityClass, PackedVoxel, ShapeHint};
