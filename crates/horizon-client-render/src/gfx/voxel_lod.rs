//! 100% GPU-driven `wgpu` renderer for the `horizon-voxel-lod` 3D brick pyramid.
//!
//! Stores compact 8-byte [`PackedQuad`]s directly in a GPU storage buffer (zero
//! CPU vertex expansion) managed by a coalescing [`QuadSlabAllocator`]. Each frame,
//! `voxel_lod_cull.wgsl` performs frustum culling, screen-space voxel-size LOD
//! selection, optional reversed-Z Hi-Z occlusion culling, live-chunk cutout, and
//! back-face direction-bucket culling into per-bucket indirect draw buffers.
//!
//! When [`wgpu::Features::MULTI_DRAW_INDIRECT_COUNT`] is supported (Vulkan 1.2,
//! DX12), each visible bucket renders in a single `multi_draw_indirect_count` call.
//! Otherwise, the fallback clears the indirect buffer and issues `draw_indirect`
//! calls directly from GPU-written args with zero CPU readback.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use horizon_voxel_lod::{
    BUCKET_COUNT, BrickKey, BrickMesh, DEFAULT_CLEANER_CANDIDATE_CAP, GpuNode, MeshBucket,
    NodeUpdateBatch,
};

/// WGSL compute shader for traversal, culling, and indirect draw generation.
pub const CULL_WGSL: &str = include_str!("voxel_lod_cull.wgsl");

/// WGSL vertex/fragment shader for decoding 8-byte quads and rendering bricks.
pub const DRAW_WGSL: &str = include_str!("voxel_lod_draw.wgsl");

/// WGSL compute shader for 5-pass ping-pong octree traversal (`L4 -> L0`).
pub const TRAVERSE_WGSL: &str = include_str!("voxel_lod_traverse.wgsl");

/// WGSL compute shader for GPU LRU VRAM-pressure node candidate collection.
pub const CLEANER_WGSL: &str = include_str!("voxel_lod_cleaner.wgsl");

/// Initial quad capacity inside the GPU storage buffer (1M quads = 8 MiB).
const INITIAL_QUAD_CAPACITY: u32 = 1 << 20;

/// Initial brick metadata slot capacity.
const INITIAL_BRICK_CAPACITY: u32 = 4096;

/// Initial indirect draw slot capacity per bucket.
const INITIAL_MAX_INDIRECT_PER_BUCKET: u32 = 4096;

/// Initial material LUT capacity.
const INITIAL_MATERIAL_CAPACITY: u32 = 1024;

/// Fixed entry count of the per-`biome_id` GPU tint LUT (`0..=255`).
pub const BIOME_LUT_LEN: usize = 256;

/// Plains fallback RGB colors (`0x00RRGGBB`) for unknown biome IDs.
pub const DEFAULT_GRASS_RGB: u32 = 0x91_BD_59;
pub const DEFAULT_FOLIAGE_RGB: u32 = 0x77_AB_2F;
pub const DEFAULT_WATER_RGB: u32 = 0x3F_76_E4;

/// Size in bytes of a single `DrawIndirectArgs` record (4 x `u32`).
const INDIRECT_ARGS_BYTES: u64 = 16;

/// Material flag: alpha-cutout discard (leaves, tall grass, flowers).
pub const MAT_FLAG_CUTOUT: u32 = 1 << 0;
/// Material flag: translucent alpha blending (water, ice, stained glass).
pub const MAT_FLAG_TRANSLUCENT: u32 = 1 << 1;
/// Material flag: grass biome tint.
pub const MAT_FLAG_TINT_GRASS: u32 = 1 << 2;
/// Material flag: foliage biome tint.
pub const MAT_FLAG_TINT_FOLIAGE: u32 = 1 << 3;
/// Material flag: water biome tint.
pub const MAT_FLAG_TINT_WATER: u32 = 1 << 4;
/// Material flag: emissive (fullbright, skips lightmap attenuation).
pub const MAT_FLAG_EMISSIVE: u32 = 1 << 5;

/// Initial octree GPU node capacity (65k nodes = 1 MiB, grows up to 2^21 = 32 MiB).
const OCTREE_INITIAL_NODE_CAPACITY: u32 = 65_536;
/// Initial ping-pong traversal queue capacity (node indices per queue).
const OCTREE_INITIAL_QUEUE_CAPACITY: u32 = 65_536;
/// Initial top-level `L4` root ID buffer capacity.
const OCTREE_INITIAL_ROOT_CAPACITY: u32 = 4096;
/// Candidate render-queue capacity (`mesh_id` values emitted by traversal).
const OCTREE_RENDER_QUEUE_CAPACITY: u32 = 131_072;
/// GPU `request_queue` capacity (`vec2<u32>` `SectionKey` entries per frame).
const OCTREE_REQUEST_QUEUE_CAPACITY: u32 = 1024;
/// Number of `QueueMeta` indirect-dispatch slots (one per LOD level `0..=4`).
const OCTREE_QUEUE_META_SLOTS: usize = 5;
/// Maximum LRU cleaner candidates read back per pass (spec §7.3).
const OCTREE_CLEANER_CANDIDATE_CAP: u32 = DEFAULT_CLEANER_CANDIDATE_CAP as u32;
/// Non-blocking staging readback ring size (matches `gfx/cull.rs`).
const OCTREE_READBACK_SLOTS: usize = 3;
/// Uniform dynamic-offset alignment required by WebGPU (`256` bytes).
const TRAVERSE_UNIFORM_STRIDE: u64 = 256;

const READBACK_FREE: u8 = 0;
const READBACK_PENDING: u8 = 1;
const READBACK_MAPPED: u8 = 2;

/// Uniform parameters consumed by `voxel_lod_traverse.wgsl` (240 B, stride 256 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TraverseUniforms {
    /// Camera-relative reversed-Z view-projection matrix (pre-translated by `-cam_sub`).
    pub view_proj: [[f32; 4]; 4],
    /// 6 inward-facing camera-relative frustum planes (`dot(n, p) + d >= 0` is inside).
    pub frustum_planes: [[f32; 4]; 6],
    /// `xyz`: integer `L0` section coord `floor(cam_world) >> 5`; `w`: pass index (`0..=4`).
    pub cam_sec: [i32; 4],
    /// `xyz`: fractional camera offset inside `L0` section `[0..32)`; `w`: render distance (blocks).
    pub cam_sub: [f32; 4],
    /// `x`: viewport width, `y`: viewport height, `z`: `min_sss`, `w`: `hiz_mip_count`.
    pub viewport: [f32; 4],
    /// `x`: `frame_id`, `y`: `src_is_roots` (`1`/`0`), `z`: `request_queue_limit`, `w`: `render_queue_cap`.
    pub frame_params: [u32; 4],
    /// `x`: `hiz_enabled`, `y`: `root_count`, `z`: `request_queue_cap`, `w`: `ping_pong_queue_cap`.
    pub misc_params: [u32; 4],
}

/// Uniform parameters consumed by `voxel_lod_cleaner.wgsl` (32 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CleanerUniforms {
    pub node_count: u32,
    pub current_frame: u32,
    pub min_idle_frames: u32,
    pub max_candidates: u32,
    pub age_threshold: u32,
    pub _pad: [u32; 3],
}

/// Non-blocking GPU readback payload produced by [`VoxelLodOctreeGpu::poll_readback`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OctreeReadbackData {
    /// Deduplicated `SectionKey` requests pushed by GPU traversal.
    pub requests: Vec<BrickKey>,
    /// `(node_id, last_render_frame)` candidates collected by `voxel_lod_cleaner.wgsl`.
    pub cleaner_candidates: Vec<(u32, u32)>,
    /// Oldest `last_render_frame` observed across eligible nodes during cleaner scan.
    pub oldest_frame: u32,
    /// Frame ID associated with this readback.
    pub frame_id: u32,
    /// `true` if `voxel_lod_cleaner.wgsl` ran on this frame.
    pub cleaner_ran: bool,
}

/// Splits an exact world camera coordinate into integer `L0` section coords
/// (`floor(world / 32)`) and sub-section fractional offset `[0, 32)` (spec §8.2).
#[inline]
pub fn split_camera_position(cam_world: [f64; 3]) -> ([i32; 3], [f32; 3]) {
    let sx = (cam_world[0] / 32.0).floor();
    let sy = (cam_world[1] / 32.0).floor();
    let sz = (cam_world[2] / 32.0).floor();
    (
        [sx as i32, sy as i32, sz as i32],
        [
            (cam_world[0] - sx * 32.0) as f32,
            (cam_world[1] - sy * 32.0) as f32,
            (cam_world[2] - sz * 32.0) as f32,
        ],
    )
}

/// Extracts 6 normalized inward-facing frustum planes from a column-major
/// reversed-Z `[0, 1]` view-projection matrix (`dot(n, p) + d >= 0` is inside).
pub fn extract_frustum_planes(vp: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let row = |r: usize| [vp[0][r], vp[1][r], vp[2][r], vp[3][r]];
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let normalize = |p: [f32; 4]| {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 1e-8 {
            let inv = 1.0 / len;
            [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
        } else {
            p
        }
    };
    [
        normalize(add(r3, r0)), // Left:   x + w >= 0
        normalize(sub(r3, r0)), // Right:  w - x >= 0
        normalize(add(r3, r1)), // Bottom: y + w >= 0
        normalize(sub(r3, r1)), // Top:    w - y >= 0
        normalize(r2),          // Far (Reverse-Z 0):  z >= 0
        normalize(sub(r3, r2)), // Near (Reverse-Z 1): w - z >= 0
    ]
}

struct OctreeReadbackSlot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame_id: u32,
    cleaner_ran: bool,
}

/// GPU-side 16-byte `GpuNode` octree buffers, 5-pass ping-pong traversal pipelines,
/// LRU cleaner scanner, and non-blocking 3-slot staging readback ring (spec §7).
pub struct VoxelLodOctreeGpu {
    traverse_pipeline: wgpu::ComputePipeline,
    traverse_layout: wgpu::BindGroupLayout,
    cleaner_pipeline: wgpu::ComputePipeline,
    cleaner_layout: wgpu::BindGroupLayout,

    node_buffer: wgpu::Buffer,
    node_capacity: u32,
    last_render_frame_buffer: wgpu::Buffer,
    root_ids_buffer: wgpu::Buffer,
    root_capacity: u32,
    root_count: u32,

    queue_a_buffer: wgpu::Buffer,
    queue_b_buffer: wgpu::Buffer,
    queue_capacity: u32,
    queue_meta_buffer: wgpu::Buffer,
    queue_meta_init_buffer: wgpu::Buffer,

    render_queue_buffer: wgpu::Buffer,
    request_queue_buffer: wgpu::Buffer,
    counters_buffer: wgpu::Buffer,

    cleaner_header_buffer: wgpu::Buffer,
    cleaner_header_init_buffer: wgpu::Buffer,
    cleaner_candidates_buffer: wgpu::Buffer,

    traverse_uniform_buffer: wgpu::Buffer,
    cleaner_uniform_buffer: wgpu::Buffer,

    group_pass0: wgpu::BindGroup,
    group_a_to_b: wgpu::BindGroup,
    group_b_to_a: wgpu::BindGroup,
    cleaner_group: wgpu::BindGroup,
    bound_dummy_hiz: bool,

    readback_slots: Vec<OctreeReadbackSlot>,
    readback_cleaner_hdr_off: u64,
    readback_cleaner_cand_off: u64,
    high_water: u32,
}

impl VoxelLodOctreeGpu {
    /// Allocates initial octree SSBOs, ping-pong traversal queues, indirect args,
    /// cleaner buffers, and the 3-slot non-blocking staging readback ring.
    pub fn new(device: &wgpu::Device, dummy_hiz_view: &wgpu::TextureView) -> Self {
        let traverse_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_traverse_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<TraverseUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let cleaner_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_cleaner_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CleanerUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let traverse_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_traverse_wgsl"),
            source: wgpu::ShaderSource::Wgsl(TRAVERSE_WGSL.into()),
        });
        let traverse_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_traverse_pipeline_layout"),
                bind_group_layouts: &[Some(&traverse_layout)],
                immediate_size: 0,
            });
        let traverse_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("voxel_lod_traverse_pipeline"),
            layout: Some(&traverse_pipeline_layout),
            module: &traverse_module,
            entry_point: Some("cs_traverse"),
            compilation_options: Default::default(),
            cache: None,
        });

        let cleaner_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_cleaner_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CLEANER_WGSL.into()),
        });
        let cleaner_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_cleaner_pipeline_layout"),
                bind_group_layouts: &[Some(&cleaner_layout)],
                immediate_size: 0,
            });
        let cleaner_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("voxel_lod_cleaner_pipeline"),
            layout: Some(&cleaner_pipeline_layout),
            module: &cleaner_module,
            entry_point: Some("cs_collect_lru"),
            compilation_options: Default::default(),
            cache: None,
        });

        let node_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_octree_nodes"),
            size: u64::from(OCTREE_INITIAL_NODE_CAPACITY) * std::mem::size_of::<GpuNode>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let last_render_frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_last_render_frame"),
            size: u64::from(OCTREE_INITIAL_NODE_CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let root_ids_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_root_ids"),
            size: u64::from(OCTREE_INITIAL_ROOT_CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let queue_a_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_queue_a"),
            size: u64::from(OCTREE_INITIAL_QUEUE_CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let queue_b_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_queue_b"),
            size: u64::from(OCTREE_INITIAL_QUEUE_CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let queue_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_queue_meta"),
            size: (OCTREE_QUEUE_META_SLOTS as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let queue_meta_init_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_queue_meta_init"),
            size: (OCTREE_QUEUE_META_SLOTS as u64) * 16,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let init: [[u32; 4]; OCTREE_QUEUE_META_SLOTS] = [[0, 1, 1, 0]; OCTREE_QUEUE_META_SLOTS];
            queue_meta_init_buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped queue_meta_init")
                .copy_from_slice(bytemuck::cast_slice(&init));
        }
        queue_meta_init_buffer.unmap();

        let render_queue_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_render_queue"),
            size: u64::from(OCTREE_RENDER_QUEUE_CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let request_queue_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_request_queue"),
            size: u64::from(OCTREE_REQUEST_QUEUE_CAPACITY) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counters_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_traverse_counters"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cleaner_header_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cleaner_header"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cleaner_header_init_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cleaner_header_init"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let init = [0u32, u32::MAX, 0u32, 0u32];
            cleaner_header_init_buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped cleaner_header_init")
                .copy_from_slice(bytemuck::cast_slice(&init));
        }
        cleaner_header_init_buffer.unmap();

        let cleaner_candidates_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cleaner_candidates"),
            size: u64::from(OCTREE_CLEANER_CANDIDATE_CAP) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let traverse_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_traverse_uniforms"),
            size: (OCTREE_QUEUE_META_SLOTS as u64) * TRAVERSE_UNIFORM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cleaner_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cleaner_uniforms"),
            size: std::mem::size_of::<CleanerUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let readback_cleaner_hdr_off = 16 + u64::from(OCTREE_REQUEST_QUEUE_CAPACITY) * 8;
        let readback_cleaner_cand_off = readback_cleaner_hdr_off + 16;
        let readback_bytes =
            readback_cleaner_cand_off + u64::from(OCTREE_CLEANER_CANDIDATE_CAP) * 8;
        let readback_slots = (0..OCTREE_READBACK_SLOTS)
            .map(|i| OctreeReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("voxel_lod_octree_readback_{i}")),
                    size: readback_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(READBACK_FREE)),
                frame_id: 0,
                cleaner_ran: false,
            })
            .collect();

        let group_pass0 = Self::make_traverse_group(
            device,
            &traverse_layout,
            "voxel_lod_traverse_pass0",
            &traverse_uniform_buffer,
            &node_buffer,
            &last_render_frame_buffer,
            &root_ids_buffer,
            &queue_b_buffer,
            &queue_meta_buffer,
            &render_queue_buffer,
            &request_queue_buffer,
            &counters_buffer,
            dummy_hiz_view,
        );
        let group_a_to_b = Self::make_traverse_group(
            device,
            &traverse_layout,
            "voxel_lod_traverse_a_to_b",
            &traverse_uniform_buffer,
            &node_buffer,
            &last_render_frame_buffer,
            &queue_a_buffer,
            &queue_b_buffer,
            &queue_meta_buffer,
            &render_queue_buffer,
            &request_queue_buffer,
            &counters_buffer,
            dummy_hiz_view,
        );
        let group_b_to_a = Self::make_traverse_group(
            device,
            &traverse_layout,
            "voxel_lod_traverse_b_to_a",
            &traverse_uniform_buffer,
            &node_buffer,
            &last_render_frame_buffer,
            &queue_b_buffer,
            &queue_a_buffer,
            &queue_meta_buffer,
            &render_queue_buffer,
            &request_queue_buffer,
            &counters_buffer,
            dummy_hiz_view,
        );
        let cleaner_group = Self::make_cleaner_group(
            device,
            &cleaner_layout,
            &cleaner_uniform_buffer,
            &node_buffer,
            &last_render_frame_buffer,
            &cleaner_header_buffer,
            &cleaner_candidates_buffer,
        );

        Self {
            traverse_pipeline,
            traverse_layout,
            cleaner_pipeline,
            cleaner_layout,
            node_buffer,
            node_capacity: OCTREE_INITIAL_NODE_CAPACITY,
            last_render_frame_buffer,
            root_ids_buffer,
            root_capacity: OCTREE_INITIAL_ROOT_CAPACITY,
            root_count: 0,
            queue_a_buffer,
            queue_b_buffer,
            queue_capacity: OCTREE_INITIAL_QUEUE_CAPACITY,
            queue_meta_buffer,
            queue_meta_init_buffer,
            render_queue_buffer,
            request_queue_buffer,
            counters_buffer,
            cleaner_header_buffer,
            cleaner_header_init_buffer,
            cleaner_candidates_buffer,
            traverse_uniform_buffer,
            cleaner_uniform_buffer,
            group_pass0,
            group_a_to_b,
            group_b_to_a,
            cleaner_group,
            bound_dummy_hiz: true,
            readback_slots,
            readback_cleaner_hdr_off,
            readback_cleaner_cand_off,
            high_water: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_traverse_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        uniforms: &wgpu::Buffer,
        nodes: &wgpu::Buffer,
        last_render_frame: &wgpu::Buffer,
        src_queue: &wgpu::Buffer,
        dst_queue: &wgpu::Buffer,
        queue_meta: &wgpu::Buffer,
        render_queue: &wgpu::Buffer,
        request_queue: &wgpu::Buffer,
        counters: &wgpu::Buffer,
        hiz_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: uniforms,
                        offset: 0,
                        size: NonZeroU64::new(std::mem::size_of::<TraverseUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: last_render_frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: src_queue.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst_queue.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: queue_meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: render_queue.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: request_queue.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: counters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(hiz_view),
                },
            ],
        })
    }

    fn make_cleaner_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        nodes: &wgpu::Buffer,
        last_render_frame: &wgpu::Buffer,
        header: &wgpu::Buffer,
        candidates: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_cleaner_group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: last_render_frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: header.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: candidates.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_groups(&mut self, device: &wgpu::Device, hiz_view: &wgpu::TextureView) {
        self.group_pass0 = Self::make_traverse_group(
            device,
            &self.traverse_layout,
            "voxel_lod_traverse_pass0",
            &self.traverse_uniform_buffer,
            &self.node_buffer,
            &self.last_render_frame_buffer,
            &self.root_ids_buffer,
            &self.queue_b_buffer,
            &self.queue_meta_buffer,
            &self.render_queue_buffer,
            &self.request_queue_buffer,
            &self.counters_buffer,
            hiz_view,
        );
        self.group_a_to_b = Self::make_traverse_group(
            device,
            &self.traverse_layout,
            "voxel_lod_traverse_a_to_b",
            &self.traverse_uniform_buffer,
            &self.node_buffer,
            &self.last_render_frame_buffer,
            &self.queue_a_buffer,
            &self.queue_b_buffer,
            &self.queue_meta_buffer,
            &self.render_queue_buffer,
            &self.request_queue_buffer,
            &self.counters_buffer,
            hiz_view,
        );
        self.group_b_to_a = Self::make_traverse_group(
            device,
            &self.traverse_layout,
            "voxel_lod_traverse_b_to_a",
            &self.traverse_uniform_buffer,
            &self.node_buffer,
            &self.last_render_frame_buffer,
            &self.queue_b_buffer,
            &self.queue_a_buffer,
            &self.queue_meta_buffer,
            &self.render_queue_buffer,
            &self.request_queue_buffer,
            &self.counters_buffer,
            hiz_view,
        );
        self.cleaner_group = Self::make_cleaner_group(
            device,
            &self.cleaner_layout,
            &self.cleaner_uniform_buffer,
            &self.node_buffer,
            &self.last_render_frame_buffer,
            &self.cleaner_header_buffer,
            &self.cleaner_candidates_buffer,
        );
    }

    /// Uploads a minimal [`NodeUpdateBatch`] emitted by `NodeManager`.
    pub fn apply_update_batch(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        batch: &NodeUpdateBatch,
        dummy_hiz_view: &wgpu::TextureView,
    ) {
        let mut grew = false;
        if batch.high_water > self.node_capacity {
            let new_cap = batch
                .high_water
                .next_power_of_two()
                .min(horizon_voxel_lod::MAX_NODE_CAPACITY as u32);
            let old_nodes = self.node_buffer.size();
            let new_nodes = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel_lod_octree_nodes"),
                size: u64::from(new_cap) * std::mem::size_of::<GpuNode>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&self.node_buffer, 0, &new_nodes, 0, old_nodes);
            self.node_buffer = new_nodes;

            let old_frames = self.last_render_frame_buffer.size();
            let new_frames = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel_lod_last_render_frame"),
                size: u64::from(new_cap) * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(
                &self.last_render_frame_buffer,
                0,
                &new_frames,
                0,
                old_frames,
            );
            self.last_render_frame_buffer = new_frames;
            self.node_capacity = new_cap;
            grew = true;
        }

        if let Some(roots) = batch.top_level_roots.as_deref() {
            let needed = roots.len() as u32;
            if needed > self.root_capacity {
                let new_cap = needed.next_power_of_two();
                self.root_ids_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("voxel_lod_root_ids"),
                    size: u64::from(new_cap) * 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.root_capacity = new_cap;
                grew = true;
            }
            if !roots.is_empty() {
                queue.write_buffer(&self.root_ids_buffer, 0, bytemuck::cast_slice(roots));
            }
            self.root_count = needed;
        }

        if grew {
            self.rebuild_groups(device, dummy_hiz_view);
            self.bound_dummy_hiz = true;
        }

        let node_bytes = std::mem::size_of::<GpuNode>() as u64;
        for (start, nodes) in &batch.arena_ranges {
            if !nodes.is_empty() {
                queue.write_buffer(
                    &self.node_buffer,
                    u64::from(*start) * node_bytes,
                    bytemuck::cast_slice(nodes),
                );
            }
        }
        self.high_water = batch.high_water;
    }

    /// Dispatches the 5-pass ping-pong compute traversal (`L4 -> L0`), optional
    /// LRU cleaner scan, and schedules a **non-blocking** staging readback.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_traversal(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        base_uniforms: TraverseUniforms,
        hiz_view: Option<&wgpu::TextureView>,
        dummy_hiz_view: &wgpu::TextureView,
        cleaner: Option<CleanerUniforms>,
    ) {
        if self.root_count == 0 || self.high_water == 0 {
            return;
        }

        match hiz_view {
            Some(view) => {
                self.rebuild_groups(device, view);
                self.bound_dummy_hiz = false;
            }
            None if !self.bound_dummy_hiz => {
                self.rebuild_groups(device, dummy_hiz_view);
                self.bound_dummy_hiz = true;
            }
            None => {}
        }

        // Write 5 dynamic-offset uniform slices (`pass_idx = 0..=4`).
        let mut uniform_slab = [0u8; OCTREE_QUEUE_META_SLOTS * TRAVERSE_UNIFORM_STRIDE as usize];
        for pass in 0..OCTREE_QUEUE_META_SLOTS {
            let mut u = base_uniforms;
            u.cam_sec[3] = pass as i32;
            u.frame_params[1] = u32::from(pass == 0);
            u.frame_params[3] = OCTREE_RENDER_QUEUE_CAPACITY;
            u.misc_params[0] = u32::from(hiz_view.is_some());
            u.misc_params[1] = self.root_count;
            u.misc_params[2] = OCTREE_REQUEST_QUEUE_CAPACITY;
            u.misc_params[3] = self.queue_capacity;
            let off = pass * TRAVERSE_UNIFORM_STRIDE as usize;
            let bytes = bytemuck::bytes_of(&u);
            uniform_slab[off..off + bytes.len()].copy_from_slice(bytes);
        }
        queue.write_buffer(&self.traverse_uniform_buffer, 0, &uniform_slab);

        encoder.copy_buffer_to_buffer(
            &self.queue_meta_init_buffer,
            0,
            &self.queue_meta_buffer,
            0,
            (OCTREE_QUEUE_META_SLOTS as u64) * 16,
        );
        encoder.clear_buffer(&self.counters_buffer, 0, None);

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_lod_traverse_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.traverse_pipeline);

            // Pass 0 (L4): roots -> queue_b.
            cpass.set_bind_group(0, &self.group_pass0, &[0]);
            cpass.dispatch_workgroups(self.root_count.div_ceil(64), 1, 1);

            // Passes 1..=4 (L3 -> L0): indirect ping-pong between queue_a and queue_b.
            for pass in 1..OCTREE_QUEUE_META_SLOTS {
                let dyn_off = (pass as u32) * TRAVERSE_UNIFORM_STRIDE as u32;
                let group = if (pass & 1) == 1 {
                    &self.group_b_to_a
                } else {
                    &self.group_a_to_b
                };
                let indirect_off = ((pass - 1) as u64) * 16;
                cpass.set_bind_group(0, group, &[dyn_off]);
                cpass.dispatch_workgroups_indirect(&self.queue_meta_buffer, indirect_off);
            }
        }

        let cleaner_ran = if let Some(cu) = cleaner {
            queue.write_buffer(&self.cleaner_uniform_buffer, 0, bytemuck::bytes_of(&cu));
            encoder.copy_buffer_to_buffer(
                &self.cleaner_header_init_buffer,
                0,
                &self.cleaner_header_buffer,
                0,
                16,
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_lod_cleaner_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cleaner_pipeline);
            cpass.set_bind_group(0, &self.cleaner_group, &[]);
            cpass.dispatch_workgroups(self.high_water.div_ceil(64), 1, 1);
            true
        } else {
            false
        };

        // Schedule non-blocking staging readback on the first FREE slot.
        if let Some(slot) = self
            .readback_slots
            .iter_mut()
            .find(|s| s.state.load(Ordering::Acquire) == READBACK_FREE)
        {
            encoder.copy_buffer_to_buffer(&self.counters_buffer, 0, &slot.buffer, 0, 16);
            encoder.copy_buffer_to_buffer(
                &self.request_queue_buffer,
                0,
                &slot.buffer,
                16,
                u64::from(OCTREE_REQUEST_QUEUE_CAPACITY) * 8,
            );
            if cleaner_ran {
                encoder.copy_buffer_to_buffer(
                    &self.cleaner_header_buffer,
                    0,
                    &slot.buffer,
                    self.readback_cleaner_hdr_off,
                    16,
                );
                encoder.copy_buffer_to_buffer(
                    &self.cleaner_candidates_buffer,
                    0,
                    &slot.buffer,
                    self.readback_cleaner_cand_off,
                    u64::from(OCTREE_CLEANER_CANDIDATE_CAP) * 8,
                );
            }
            slot.frame_id = base_uniforms.frame_params[0];
            slot.cleaner_ran = cleaner_ran;
            slot.state.store(READBACK_PENDING, Ordering::Release);
            let state = Arc::clone(&slot.state);
            slot.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    state.store(
                        if res.is_ok() {
                            READBACK_MAPPED
                        } else {
                            READBACK_FREE
                        },
                        Ordering::Release,
                    );
                });
        }
    }

    /// Harvests completed readback slots **without blocking** (zero `device.poll(Wait)`).
    pub fn poll_readback(&mut self) -> Vec<OctreeReadbackData> {
        let mut out = Vec::new();
        for slot in &mut self.readback_slots {
            if slot.state.load(Ordering::Acquire) != READBACK_MAPPED {
                continue;
            }
            let data = {
                let view = slot.buffer.slice(..).get_mapped_range();
                let Ok(view) = view else {
                    slot.buffer.unmap();
                    slot.state.store(READBACK_FREE, Ordering::Release);
                    continue;
                };
                let bytes: &[u8] = &view;
                let counters: &[u32] = bytemuck::cast_slice(&bytes[0..16]);
                let req_count = (counters[1]).min(OCTREE_REQUEST_QUEUE_CAPACITY) as usize;
                let mut requests = Vec::with_capacity(req_count);
                if req_count > 0 {
                    let req_end = 16 + req_count * 8;
                    let raw_reqs: &[[u32; 2]] = bytemuck::cast_slice(&bytes[16..req_end]);
                    for &[w0, w1] in raw_reqs {
                        let key64 = u64::from(w0) | (u64::from(w1) << 32);
                        requests.push(BrickKey::from_section_key(key64));
                    }
                }

                let mut cleaner_candidates = Vec::new();
                let mut oldest_frame = u32::MAX;
                if slot.cleaner_ran {
                    let h_off = self.readback_cleaner_hdr_off as usize;
                    let hdr: &[u32] = bytemuck::cast_slice(&bytes[h_off..h_off + 16]);
                    let c_count = (hdr[0]).min(OCTREE_CLEANER_CANDIDATE_CAP) as usize;
                    oldest_frame = hdr[1];
                    if c_count > 0 {
                        let c_off = self.readback_cleaner_cand_off as usize;
                        let raw: &[[u32; 2]] =
                            bytemuck::cast_slice(&bytes[c_off..c_off + c_count * 8]);
                        cleaner_candidates.extend(raw.iter().map(|&[nid, f]| (nid, f)));
                    }
                }

                OctreeReadbackData {
                    requests,
                    cleaner_candidates,
                    oldest_frame,
                    frame_id: slot.frame_id,
                    cleaner_ran: slot.cleaner_ran,
                }
            };
            slot.buffer.unmap();
            slot.state.store(READBACK_FREE, Ordering::Release);
            out.push(data);
        }
        out
    }

    /// Stage 4 contract: SSBO of 16-byte `GpuNode` records.
    #[inline]
    pub fn node_buffer(&self) -> &wgpu::Buffer {
        &self.node_buffer
    }

    /// Stage 4 contract: dense `render_queue` (`candidate_sections`) SSBO of `u32` `mesh_id`s.
    #[inline]
    pub fn render_queue_buffer(&self) -> &wgpu::Buffer {
        &self.render_queue_buffer
    }

    /// Stage 4 contract: atomic counters buffer `[render_count, request_count, 0, 0]`.
    #[inline]
    pub fn counters_buffer(&self) -> &wgpu::Buffer {
        &self.counters_buffer
    }

    /// Stage 4 contract: `request_queue` SSBO of `[u32; 2]` `SectionKey` entries.
    #[inline]
    pub fn request_queue_buffer(&self) -> &wgpu::Buffer {
        &self.request_queue_buffer
    }

    /// Stage 4 contract: per-node `last_render_frame` SSBO.
    #[inline]
    pub fn last_render_frame_buffer(&self) -> &wgpu::Buffer {
        &self.last_render_frame_buffer
    }

    /// Stage 4 contract: `queue_meta` indirect dispatch buffer (`5 × 16 B`).
    #[inline]
    pub fn queue_meta_buffer(&self) -> &wgpu::Buffer {
        &self.queue_meta_buffer
    }

    /// Number of top-level `L4` root nodes currently uploaded.
    #[inline]
    pub fn root_count(&self) -> u32 {
        self.root_count
    }

    /// Resets root count and high-water marker without reallocating buffers.
    pub fn clear(&mut self) {
        self.root_count = 0;
        self.high_water = 0;
    }
}

/// Uniform parameters consumed by `voxel_lod_cull.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CullParams {
    /// Live camera-relative view-projection matrix (reversed-Z).
    pub view_proj: [[f32; 4]; 4],
    /// Camera world position in `xyz` (`w` unused).
    pub cam_pos: [f32; 4],
    /// `[width, height, 1.0 / width, 1.0 / height]`.
    pub viewport: [f32; 4],
    /// `[brick_count, max_indirect_per_bucket, flags, hiz_enabled]`.
    pub counts: [u32; 4],
    /// Live-chunk cutout box in world blocks: `[min_x, min_z, max_x, max_z]`.
    pub live_bounds: [f32; 4],
    /// `[sse_pixel_threshold, hiz_mip_count, 0.0, 0.0]`.
    pub lod_params: [f32; 4],
}

/// GPU-side metadata record for a single resident `32^3` brick.
///
/// Matches `struct BrickGpuMeta` in both `voxel_lod_cull.wgsl` and `voxel_lod_draw.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BrickGpuMeta {
    /// World block origin of brick corner `(0, 0, 0)` in `xyz`, LOD level `0..=4` in `w`.
    pub origin_level: [i32; 4],
    /// `x`: `has_children_mask`, `y`: active (`1` / `0`), `z/w`: reserved.
    pub flags: [u32; 4],
    /// Starting `PackedQuad` indices for buckets `0..4`.
    pub quad_offsets_lo: [u32; 4],
    /// Starting `PackedQuad` indices for buckets `4..8`.
    pub quad_offsets_hi: [u32; 4],
    /// Quad counts for buckets `0..4`.
    pub quad_counts_lo: [u32; 4],
    /// Quad counts for buckets `4..8`.
    pub quad_counts_hi: [u32; 4],
}

impl BrickGpuMeta {
    /// Builds a GPU metadata record from a brick key, quad base offset, mesh counts, and flags.
    pub fn from_mesh(
        key: BrickKey,
        quad_base: u32,
        mesh: &BrickMesh,
        has_children_mask: u32,
    ) -> Self {
        let origin = key.world_aabb().min;
        let offsets = std::array::from_fn::<u32, BUCKET_COUNT, _>(|i| {
            quad_base.saturating_add(mesh.bucket_offsets[i])
        });
        let counts = mesh.bucket_counts;
        Self {
            origin_level: [
                origin[0] as i32,
                origin[1] as i32,
                origin[2] as i32,
                key.level as i32,
            ],
            flags: [has_children_mask, 1, 0, 0],
            quad_offsets_lo: [offsets[0], offsets[1], offsets[2], offsets[3]],
            quad_offsets_hi: [offsets[4], offsets[5], offsets[6], offsets[7]],
            quad_counts_lo: [counts[0], counts[1], counts[2], counts[3]],
            quad_counts_hi: [counts[4], counts[5], counts[6], counts[7]],
        }
    }
}

/// GPU material lookup entry mapping compact `block_id` -> sprite layers, flags, and tint.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MaterialEntry {
    /// Packed face sprite layers:
    /// - `x`: `pos_x | (neg_x << 16)`
    /// - `y`: `pos_y | (neg_y << 16)`
    /// - `z`: `pos_z | (neg_z << 16)`
    /// - `w`: `MAT_FLAG_*` bitmask
    pub faces_flags: [u32; 4],
    /// Base tint color `[r, g, b, a]` in `0..=1`.
    pub tint: [f32; 4],
}

impl MaterialEntry {
    /// Creates a material entry with a single sprite layer across all 6 faces.
    pub fn uniform_sprite(layer: u32, flags: u32, tint: [f32; 4]) -> Self {
        let pair = (layer & 0xFFFF) | ((layer & 0xFFFF) << 16);
        Self {
            faces_flags: [pair, pair, pair, flags],
            tint,
        }
    }

    /// Creates a material entry with distinct sprite layers per cardinal face.
    #[allow(clippy::too_many_arguments)]
    pub fn per_face(
        pos_x: u32,
        neg_x: u32,
        pos_y: u32,
        neg_y: u32,
        pos_z: u32,
        neg_z: u32,
        flags: u32,
        tint: [f32; 4],
    ) -> Self {
        Self {
            faces_flags: [
                (pos_x & 0xFFFF) | ((neg_x & 0xFFFF) << 16),
                (pos_y & 0xFFFF) | ((neg_y & 0xFFFF) << 16),
                (pos_z & 0xFFFF) | ((neg_z & 0xFFFF) << 16),
                flags,
            ],
            tint,
        }
    }
}

/// Per-`biome_id` GPU tint lookup entry matching `vec4<u32>` in `voxel_lod_draw.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BiomeTintEntry {
    /// Packed `0x00RRGGBB` grass tint.
    pub grass: u32,
    /// Packed `0x00RRGGBB` foliage tint.
    pub foliage: u32,
    /// Packed `0x00RRGGBB` water tint.
    pub water: u32,
    /// Reserved padding for 16-byte `vec4<u32>` alignment.
    pub _pad: u32,
}

impl Default for BiomeTintEntry {
    fn default() -> Self {
        Self {
            grass: DEFAULT_GRASS_RGB,
            foliage: DEFAULT_FOLIAGE_RGB,
            water: DEFAULT_WATER_RGB,
            _pad: 0,
        }
    }
}

/// Uniforms read by `voxel_lod_draw.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VoxelLodDrawUniforms {
    /// Camera world position in `xyz`; reversed-Z depth bias in `w`.
    pub cam_pos: [f32; 4],
    /// `[sprite_split, sprite_arrays, tex_size, log2(tex_size)]`.
    pub sprite_params: [f32; 4],
    /// `[material_count, fog_enabled, cutout_alpha_ref, 0.0]`.
    pub render_params: [f32; 4],
}

/// Returns `true` if a brick at `key` (any level `L0..=L4`) overlaps `[min_x, max_x] x [min_z, max_z]`.
#[inline]
pub fn brick_overlaps_live_bounds(key: BrickKey, live_bounds: [f32; 4]) -> bool {
    let aabb = key.world_aabb();
    let bx0 = aabb.min[0] as f32;
    let bz0 = aabb.min[2] as f32;
    let bx1 = aabb.max[0] as f32;
    let bz1 = aabb.max[2] as f32;
    bx1 > live_bounds[0] && bx0 < live_bounds[2] && bz1 > live_bounds[1] && bz0 < live_bounds[3]
}

/// Allocation handle returned by [`QuadSlabAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadAlloc {
    /// First quad slot index in the GPU buffer.
    pub offset: u32,
    /// Number of reserved quad slots.
    pub len: u32,
}

/// Free-list slab allocator for contiguous [`PackedQuad`] slices with coalescing.
///
/// Reuses freed ranges immediately when bricks are re-meshed or evicted so VRAM
/// does not leak over long sessions.
#[derive(Debug)]
pub struct QuadSlabAllocator {
    capacity: u32,
    allocated: u32,
    /// Sorted, non-overlapping free spans `(offset, len)`.
    free: Vec<(u32, u32)>,
}

impl QuadSlabAllocator {
    /// Creates a new allocator managing `0..capacity` quad slots.
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            allocated: 0,
            free: if capacity > 0 {
                vec![(0, capacity)]
            } else {
                Vec::new()
            },
        }
    }

    /// Total capacity in quad slots.
    #[inline]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Currently allocated quad slots.
    #[inline]
    pub fn allocated(&self) -> u32 {
        self.allocated
    }

    /// Attempts to allocate `len` contiguous quad slots using first-fit.
    pub fn alloc(&mut self, len: u32) -> Option<QuadAlloc> {
        if len == 0 {
            return Some(QuadAlloc { offset: 0, len: 0 });
        }
        let idx = self
            .free
            .iter()
            .position(|&(_, free_len)| free_len >= len)?;
        let (offset, free_len) = self.free[idx];
        if free_len == len {
            self.free.remove(idx);
        } else {
            self.free[idx] = (offset + len, free_len - len);
        }
        self.allocated += len;
        Some(QuadAlloc { offset, len })
    }

    /// Frees a previously allocated span and coalesces adjacent free spans.
    pub fn free(&mut self, alloc: QuadAlloc) {
        if alloc.len == 0 {
            return;
        }
        self.allocated = self.allocated.saturating_sub(alloc.len);
        let start = alloc.offset;
        let end = alloc.offset + alloc.len;

        let insert_at = self
            .free
            .binary_search_by_key(&start, |&(off, _)| off)
            .unwrap_or_else(|i| i);
        self.free.insert(insert_at, (start, alloc.len));

        // Merge with next span if contiguous.
        if insert_at + 1 < self.free.len() {
            let (next_off, next_len) = self.free[insert_at + 1];
            if end == next_off {
                self.free[insert_at].1 += next_len;
                self.free.remove(insert_at + 1);
            }
        }
        // Merge with previous span if contiguous.
        if insert_at > 0 {
            let (prev_off, prev_len) = self.free[insert_at - 1];
            let (cur_off, cur_len) = self.free[insert_at];
            if prev_off + prev_len == cur_off {
                self.free[insert_at - 1].1 += cur_len;
                self.free.remove(insert_at);
            }
        }
    }

    /// Grows capacity to `new_capacity` (must be `>= self.capacity`).
    pub fn grow(&mut self, new_capacity: u32) {
        if new_capacity <= self.capacity {
            return;
        }
        let old_cap = self.capacity;
        let extra = new_capacity - old_cap;
        self.capacity = new_capacity;
        if let Some(last) = self.free.last_mut()
            && last.0 + last.1 == old_cap
        {
            last.1 += extra;
            return;
        }
        self.free.push((old_cap, extra));
    }

    /// Number of fragmented free spans (useful for diagnostics/tests).
    #[cfg(test)]
    fn free_span_count(&self) -> usize {
        self.free.len()
    }
}

struct ResidentBrick {
    slot: u32,
    quads: QuadAlloc,
    bucket_counts: [u32; BUCKET_COUNT],
    meta: BrickGpuMeta,
}

/// GPU-driven 3D voxel LOD renderer integrated into Horizon's world pass.
pub struct VoxelLodRenderer {
    cull_pipeline: wgpu::ComputePipeline,
    cull_layout: wgpu::BindGroupLayout,
    draw_solid_pipeline: wgpu::RenderPipeline,
    draw_cross_pipeline: wgpu::RenderPipeline,
    draw_translucent_pipeline: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,

    quad_buffer: wgpu::Buffer,
    quad_alloc: QuadSlabAllocator,

    brick_buffer: wgpu::Buffer,
    brick_capacity: u32,
    brick_free_slots: Vec<u32>,
    brick_next_slot: u32,
    resident: HashMap<BrickKey, ResidentBrick>,
    active_bucket_counts: [u32; BUCKET_COUNT],

    indirect_buffer: wgpu::Buffer,
    draw_meta_buffer: wgpu::Buffer,
    draw_counts_buffer: wgpu::Buffer,
    max_indirect_per_bucket: u32,

    material_buffer: wgpu::Buffer,
    material_count: u32,
    biome_lut_buffer: wgpu::Buffer,
    model_store: super::voxel_lod_models::VoxelLodModelStore,

    cull_params_buffer: wgpu::Buffer,
    draw_uniform_buffer: wgpu::Buffer,

    _dummy_hiz_texture: wgpu::Texture,
    dummy_hiz_view: wgpu::TextureView,

    cull_group: wgpu::BindGroup,
    cull_group_uses_dummy_hiz: bool,
    draw_group: wgpu::BindGroup,

    octree_gpu: VoxelLodOctreeGpu,

    multi_draw_indirect_count: bool,
}

impl VoxelLodRenderer {
    /// Creates pipelines and initial GPU buffers for the 3D voxel LOD renderer.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_group_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
        multi_draw_indirect_count: bool,
    ) -> Self {
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_cull_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<CullParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_draw_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<VoxelLodDrawUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CULL_WGSL.into()),
        });
        let cull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_cull_pipeline_layout"),
            bind_group_layouts: &[Some(&cull_layout)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("voxel_lod_cull_pipeline"),
            layout: Some(&cull_pipeline_layout),
            module: &cull_module,
            entry_point: Some("cs_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_draw_wgsl"),
            source: wgpu::ShaderSource::Wgsl(DRAW_WGSL.into()),
        });
        let draw_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_draw_pipeline_layout"),
            bind_group_layouts: &[Some(world_group_layout), Some(&draw_layout)],
            immediate_size: 0,
        });

        let make_draw_pipeline = |label, cull_mode, blend, depth_write| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &draw_module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &draw_module,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let draw_solid_pipeline =
            make_draw_pipeline("voxel_lod_solid", Some(wgpu::Face::Back), None, true);
        let draw_cross_pipeline = make_draw_pipeline("voxel_lod_cross", None, None, true);
        let draw_translucent_pipeline = make_draw_pipeline(
            "voxel_lod_translucent",
            None,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
        );

        let quad_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_quads"),
            size: u64::from(INITIAL_QUAD_CAPACITY) * 8,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let brick_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_bricks"),
            size: u64::from(INITIAL_BRICK_CAPACITY) * std::mem::size_of::<BrickGpuMeta>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let total_indirect = u64::from(INITIAL_MAX_INDIRECT_PER_BUCKET) * BUCKET_COUNT as u64;
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_indirect"),
            size: total_indirect * INDIRECT_ARGS_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_draw_meta"),
            size: total_indirect * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_draw_counts"),
            size: (BUCKET_COUNT as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let material_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_materials"),
            size: u64::from(INITIAL_MATERIAL_CAPACITY)
                * std::mem::size_of::<MaterialEntry>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let biome_lut_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_biome_lut"),
            size: (BIOME_LUT_LEN * std::mem::size_of::<BiomeTintEntry>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let defaults = [BiomeTintEntry::default(); BIOME_LUT_LEN];
            biome_lut_buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped voxel_lod_biome_lut buffer")
                .copy_from_slice(bytemuck::cast_slice(&defaults));
        }
        biome_lut_buffer.unmap();
        let cull_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cull_params"),
            size: std::mem::size_of::<CullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_draw_uniforms"),
            size: std::mem::size_of::<VoxelLodDrawUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_hiz_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_dummy_hiz"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dummy_hiz_view = dummy_hiz_texture.create_view(&Default::default());

        let cull_group = Self::make_cull_group(
            device,
            &cull_layout,
            &cull_params_buffer,
            &brick_buffer,
            &indirect_buffer,
            &draw_meta_buffer,
            &draw_counts_buffer,
            &dummy_hiz_view,
        );
        let draw_group = Self::make_draw_group(
            device,
            &draw_layout,
            &quad_buffer,
            &brick_buffer,
            &draw_meta_buffer,
            &material_buffer,
            &draw_uniform_buffer,
            &biome_lut_buffer,
        );
        let octree_gpu = VoxelLodOctreeGpu::new(device, &dummy_hiz_view);

        Self {
            cull_pipeline,
            cull_layout,
            draw_solid_pipeline,
            draw_cross_pipeline,
            draw_translucent_pipeline,
            draw_layout,
            quad_buffer,
            quad_alloc: QuadSlabAllocator::new(INITIAL_QUAD_CAPACITY),
            brick_buffer,
            brick_capacity: INITIAL_BRICK_CAPACITY,
            brick_free_slots: Vec::new(),
            brick_next_slot: 0,
            resident: HashMap::new(),
            active_bucket_counts: [0; BUCKET_COUNT],
            indirect_buffer,
            draw_meta_buffer,
            draw_counts_buffer,
            max_indirect_per_bucket: INITIAL_MAX_INDIRECT_PER_BUCKET,
            material_buffer,
            material_count: 0,
            biome_lut_buffer,
            model_store: super::voxel_lod_models::VoxelLodModelStore::new(
                device,
                queue,
                device.limits().max_texture_array_layers,
            ),
            cull_params_buffer,
            draw_uniform_buffer,
            _dummy_hiz_texture: dummy_hiz_texture,
            dummy_hiz_view,
            cull_group,
            cull_group_uses_dummy_hiz: true,
            draw_group,
            octree_gpu,
            multi_draw_indirect_count,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_cull_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        bricks: &wgpu::Buffer,
        indirect: &wgpu::Buffer,
        draw_meta: &wgpu::Buffer,
        draw_counts: &wgpu::Buffer,
        hiz_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_cull_group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bricks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: indirect.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: draw_meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: draw_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(hiz_view),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_draw_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        quads: &wgpu::Buffer,
        bricks: &wgpu::Buffer,
        draw_meta: &wgpu::Buffer,
        materials: &wgpu::Buffer,
        uniforms: &wgpu::Buffer,
        biome_lut: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_draw_group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: quads.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bricks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: draw_meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: materials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: biome_lut.as_entire_binding(),
                },
            ],
        })
    }

    /// Uploads baked 6-face model impostors (`Texture2DArray`, 64B SSBO, biome LUT).
    pub fn upload_models(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bakery: &horizon_voxel_lod::ModelBakery,
    ) {
        self.model_store.upload_from_bakery(device, queue, bakery);
    }

    /// Invalidates baked models (e.g. resource-pack reload) without clearing bricks.
    pub fn invalidate_models(&mut self) {
        self.model_store.invalidate();
    }

    /// Returns a reference to the GPU [`super::voxel_lod_models::VoxelLodModelStore`].
    #[inline]
    pub fn model_store(&self) -> &super::voxel_lod_models::VoxelLodModelStore {
        &self.model_store
    }

    /// Returns a reference to the GPU octree traversal & readback subsystem.
    #[inline]
    pub fn octree_gpu(&self) -> &VoxelLodOctreeGpu {
        &self.octree_gpu
    }

    /// Uploads a minimal [`NodeUpdateBatch`] to the GPU `GpuNode` octree SSBO.
    pub fn apply_octree_updates(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        batch: &NodeUpdateBatch,
    ) {
        self.octree_gpu
            .apply_update_batch(device, encoder, queue, batch, &self.dummy_hiz_view);
    }

    /// Dispatches the 5-pass ping-pong compute octree traversal and schedules a
    /// non-blocking staging readback for `request_queue` and optional LRU cleaner candidates.
    pub fn dispatch_octree_traversal(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        uniforms: TraverseUniforms,
        hiz_view: Option<&wgpu::TextureView>,
        cleaner: Option<CleanerUniforms>,
    ) {
        self.octree_gpu.dispatch_traversal(
            device,
            encoder,
            queue,
            uniforms,
            hiz_view,
            &self.dummy_hiz_view,
            cleaner,
        );
    }

    /// Polls completed non-blocking octree readback slots (never waits on GPU).
    pub fn poll_octree_readback(&mut self) -> Vec<OctreeReadbackData> {
        self.octree_gpu.poll_readback()
    }

    /// Geometry quad arena usage `(used_bytes, capacity_bytes)` for `NodeCleaner`.
    #[inline]
    pub fn geometry_arena_usage_bytes(&self) -> (u64, u64) {
        (
            u64::from(self.quad_alloc.allocated()) * 8,
            u64::from(self.quad_alloc.capacity()) * 8,
        )
    }

    /// Returns `true` if no bricks are currently resident on the GPU.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    /// Number of resident bricks on the GPU.
    #[inline]
    pub fn brick_count(&self) -> usize {
        self.resident.len()
    }

    /// Number of allocated `PackedQuad` slots in the GPU buffer.
    #[inline]
    pub fn allocated_quads(&self) -> u32 {
        self.quad_alloc.allocated()
    }

    /// Uploads or replaces the material LUT used by `voxel_lod_draw.wgsl`.
    pub fn set_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[MaterialEntry],
    ) {
        if materials.is_empty() {
            return;
        }
        let needed = std::mem::size_of_val(materials) as u64;
        if needed > self.material_buffer.size() {
            let new_size = needed.next_power_of_two();
            self.material_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel_lod_materials"),
                size: new_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.rebuild_draw_group(device);
        }
        queue.write_buffer(&self.material_buffer, 0, bytemuck::cast_slice(materials));
        self.material_count = materials.len() as u32;
    }

    /// Uploads the 256-entry per-`biome_id` GPU tint LUT (`grass`, `foliage`, `water`).
    pub fn set_biome_lut(&mut self, queue: &wgpu::Queue, entries: &[BiomeTintEntry]) {
        let mut table = [BiomeTintEntry::default(); BIOME_LUT_LEN];
        let count = entries.len().min(BIOME_LUT_LEN);
        table[..count].copy_from_slice(&entries[..count]);
        queue.write_buffer(&self.biome_lut_buffer, 0, bytemuck::cast_slice(&table));
    }

    /// Uploads or replaces a brick's compacted 8-byte quads and metadata.
    pub fn upsert_brick(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        key: BrickKey,
        mesh: &BrickMesh,
        has_children_mask: u32,
    ) {
        if mesh.is_empty() {
            self.remove_brick(queue, key);
            return;
        }
        // Release old allocation first so space can be reused immediately.
        let reused_slot = if let Some(prev) = self.resident.remove(&key) {
            for (i, c) in prev.bucket_counts.iter().enumerate() {
                if *c > 0 {
                    self.active_bucket_counts[i] = self.active_bucket_counts[i].saturating_sub(1);
                }
            }
            self.quad_alloc.free(prev.quads);
            Some(prev.slot)
        } else {
            None
        };

        let quad_len = mesh.quad_count() as u32;
        let alloc = match self.quad_alloc.alloc(quad_len) {
            Some(a) => a,
            None => {
                self.grow_quad_buffer(
                    device,
                    encoder,
                    self.quad_alloc.capacity().max(quad_len) * 2,
                );
                self.quad_alloc
                    .alloc(quad_len)
                    .expect("quad buffer grown to fit allocation")
            }
        };

        let slot = match reused_slot {
            Some(s) => s,
            None => self.alloc_brick_slot(device, encoder),
        };

        // Upload PackedQuads directly as raw [u32; 2] bytes (zero CPU vertex expansion).
        let raw_quads: Vec<[u32; 2]> = mesh.quads.iter().map(|q| q.to_words()).collect();
        let quad_bytes = bytemuck::cast_slice(&raw_quads);
        queue.write_buffer(&self.quad_buffer, u64::from(alloc.offset) * 8, quad_bytes);

        let meta = BrickGpuMeta::from_mesh(key, alloc.offset, mesh, has_children_mask);
        let meta_offset = u64::from(slot) * std::mem::size_of::<BrickGpuMeta>() as u64;
        queue.write_buffer(&self.brick_buffer, meta_offset, bytemuck::bytes_of(&meta));

        for (i, c) in mesh.bucket_counts.iter().enumerate() {
            if *c > 0 {
                self.active_bucket_counts[i] += 1;
            }
        }
        self.resident.insert(
            key,
            ResidentBrick {
                slot,
                quads: alloc,
                bucket_counts: mesh.bucket_counts,
                meta,
            },
        );
    }

    /// Removes a brick from the GPU renderer and returns its quad & slot space to the free-lists.
    pub fn remove_brick(&mut self, queue: &wgpu::Queue, key: BrickKey) {
        let Some(prev) = self.resident.remove(&key) else {
            return;
        };
        for (i, c) in prev.bucket_counts.iter().enumerate() {
            if *c > 0 {
                self.active_bucket_counts[i] = self.active_bucket_counts[i].saturating_sub(1);
            }
        }
        self.quad_alloc.free(prev.quads);
        self.brick_free_slots.push(prev.slot);

        let inactive = BrickGpuMeta::default();
        let meta_offset = u64::from(prev.slot) * std::mem::size_of::<BrickGpuMeta>() as u64;
        queue.write_buffer(
            &self.brick_buffer,
            meta_offset,
            bytemuck::bytes_of(&inactive),
        );
    }

    /// Updates a brick's `has_children_mask` on the GPU without re-uploading its quads.
    pub fn set_children_mask(&mut self, queue: &wgpu::Queue, key: BrickKey, mask: u32) {
        let Some(entry) = self.resident.get_mut(&key) else {
            return;
        };
        if entry.meta.flags[0] == mask {
            return;
        }
        entry.meta.flags[0] = mask;
        let meta_offset = u64::from(entry.slot) * std::mem::size_of::<BrickGpuMeta>() as u64;
        queue.write_buffer(
            &self.brick_buffer,
            meta_offset,
            bytemuck::bytes_of(&entry.meta),
        );
    }

    /// Clears all resident bricks and resets allocators (e.g. on world exit/dimension change).
    pub fn clear(&mut self, queue: &wgpu::Queue) {
        self.octree_gpu.clear();
        if self.resident.is_empty() {
            return;
        }
        self.resident.clear();
        self.brick_free_slots.clear();
        self.brick_next_slot = 0;
        self.active_bucket_counts = [0; BUCKET_COUNT];
        self.quad_alloc = QuadSlabAllocator::new(self.quad_alloc.capacity());
        queue.write_buffer(&self.draw_counts_buffer, 0, &[0u8; BUCKET_COUNT * 4]);
    }

    /// Runs the GPU compute cull pass for the current frame.
    pub fn dispatch_cull(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        mut params: CullParams,
        draw_uniforms: VoxelLodDrawUniforms,
        hiz_view: Option<&wgpu::TextureView>,
    ) {
        if self.brick_next_slot == 0 || self.resident.is_empty() {
            return;
        }

        // Ensure indirect buffers can hold worst-case draws per bucket.
        let max_active = self.active_bucket_counts.iter().copied().max().unwrap_or(0);
        if max_active > self.max_indirect_per_bucket {
            self.grow_indirect_buffers(device, max_active.next_power_of_two());
        }

        // Bind either real Hi-Z pyramid or 1x1 dummy texture.
        match hiz_view {
            Some(view) => {
                self.cull_group = Self::make_cull_group(
                    device,
                    &self.cull_layout,
                    &self.cull_params_buffer,
                    &self.brick_buffer,
                    &self.indirect_buffer,
                    &self.draw_meta_buffer,
                    &self.draw_counts_buffer,
                    view,
                );
                self.cull_group_uses_dummy_hiz = false;
                params.counts[3] = 1;
            }
            None => {
                if !self.cull_group_uses_dummy_hiz {
                    self.rebuild_cull_group(device);
                }
                params.counts[3] = 0;
            }
        }

        params.counts[0] = self.brick_next_slot;
        params.counts[1] = self.max_indirect_per_bucket;

        let mut uniforms = draw_uniforms;
        uniforms.render_params[0] = self.material_count as f32;
        queue.write_buffer(&self.cull_params_buffer, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.draw_uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        encoder.clear_buffer(&self.draw_counts_buffer, 0, None);
        if !self.multi_draw_indirect_count {
            // Fallback path clears indirect args so unwritten slots have vertex_count == 0.
            encoder.clear_buffer(&self.indirect_buffer, 0, None);
        }

        let workgroups = self.brick_next_slot.div_ceil(64);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("voxel_lod_cull_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.cull_pipeline);
        cpass.set_bind_group(0, &self.cull_group, &[]);
        cpass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Draws the 6 opaque/cutout cardinal buckets and the double-sided cross bucket.
    pub fn draw_solid_and_cross<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        world_group: &'a wgpu::BindGroup,
    ) {
        if self.resident.is_empty() || self.material_count == 0 {
            return;
        }
        pass.set_bind_group(0, world_group, &[]);
        pass.set_bind_group(1, &self.draw_group, &[]);

        pass.set_pipeline(&self.draw_solid_pipeline);
        for b in 2..8usize {
            self.draw_bucket(pass, b);
        }

        let cross = MeshBucket::DoubleSided as usize;
        if self.active_bucket_counts[cross] > 0 {
            pass.set_pipeline(&self.draw_cross_pipeline);
            self.draw_bucket(pass, cross);
        }
    }

    /// Draws the translucent bucket (water, ice, stained glass).
    pub fn draw_translucent<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        world_group: &'a wgpu::BindGroup,
    ) {
        let trans = MeshBucket::Translucent as usize;
        if self.resident.is_empty()
            || self.material_count == 0
            || self.active_bucket_counts[trans] == 0
        {
            return;
        }
        pass.set_bind_group(0, world_group, &[]);
        pass.set_bind_group(1, &self.draw_group, &[]);
        pass.set_pipeline(&self.draw_translucent_pipeline);
        self.draw_bucket(pass, trans);
    }

    fn draw_bucket<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, bucket: usize) {
        let max_count = self.active_bucket_counts[bucket];
        if max_count == 0 {
            return;
        }
        let base_slot = (bucket as u64) * u64::from(self.max_indirect_per_bucket);
        let indirect_offset = base_slot * INDIRECT_ARGS_BYTES;
        if self.multi_draw_indirect_count {
            let count_offset = (bucket as u64) * 4;
            pass.multi_draw_indirect_count(
                &self.indirect_buffer,
                indirect_offset,
                &self.draw_counts_buffer,
                count_offset,
                self.max_indirect_per_bucket,
            );
        } else {
            for i in 0..u64::from(max_count) {
                pass.draw_indirect(
                    &self.indirect_buffer,
                    indirect_offset + i * INDIRECT_ARGS_BYTES,
                );
            }
        }
    }

    fn alloc_brick_slot(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) -> u32 {
        if let Some(slot) = self.brick_free_slots.pop() {
            return slot;
        }
        let slot = self.brick_next_slot;
        if slot >= self.brick_capacity {
            let new_cap = (self.brick_capacity * 2).max(slot + 1);
            let old_size = self.brick_buffer.size();
            let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel_lod_bricks"),
                size: u64::from(new_cap) * std::mem::size_of::<BrickGpuMeta>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&self.brick_buffer, 0, &new_buf, 0, old_size);
            self.brick_buffer = new_buf;
            self.brick_capacity = new_cap;
            self.rebuild_cull_group(device);
            self.rebuild_draw_group(device);
        }
        self.brick_next_slot += 1;
        slot
    }

    fn grow_quad_buffer(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        new_cap: u32,
    ) {
        let old_size = self.quad_buffer.size();
        let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_quads"),
            size: u64::from(new_cap) * 8,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.quad_buffer, 0, &new_buf, 0, old_size);
        self.quad_buffer = new_buf;
        self.quad_alloc.grow(new_cap);
        self.rebuild_draw_group(device);
    }

    fn grow_indirect_buffers(&mut self, device: &wgpu::Device, new_max_per_bucket: u32) {
        let total = u64::from(new_max_per_bucket) * BUCKET_COUNT as u64;
        self.indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_indirect"),
            size: total * INDIRECT_ARGS_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.draw_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_draw_meta"),
            size: total * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.max_indirect_per_bucket = new_max_per_bucket;
        self.rebuild_cull_group(device);
        self.rebuild_draw_group(device);
    }

    fn rebuild_cull_group(&mut self, device: &wgpu::Device) {
        self.cull_group = Self::make_cull_group(
            device,
            &self.cull_layout,
            &self.cull_params_buffer,
            &self.brick_buffer,
            &self.indirect_buffer,
            &self.draw_meta_buffer,
            &self.draw_counts_buffer,
            &self.dummy_hiz_view,
        );
        self.cull_group_uses_dummy_hiz = true;
    }

    fn rebuild_draw_group(&mut self, device: &wgpu::Device) {
        self.draw_group = Self::make_draw_group(
            device,
            &self.draw_layout,
            &self.quad_buffer,
            &self.brick_buffer,
            &self.draw_meta_buffer,
            &self.material_buffer,
            &self.draw_uniform_buffer,
            &self.biome_lut_buffer,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_voxel_lod::PackedQuad;

    fn validate_wgsl(name: &str, source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name} failed to parse: {}", e.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));

        // Verify zero 64-bit integer usage so the shaders work universally across APIs.
        for (_, ty) in module.types.iter() {
            if let naga::TypeInner::Scalar(s) | naga::TypeInner::Vector { scalar: s, .. } = ty.inner
            {
                assert!(
                    !(matches!(s.kind, naga::ScalarKind::Sint | naga::ScalarKind::Uint)
                        && s.width == 8),
                    "{name} must not use 64-bit integers"
                );
            }
        }

        // Cross-check SPIR-V emission via naga.
        let mut spv = Vec::new();
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .map(|w| spv = w)
            .unwrap_or_else(|e| panic!("{name} failed SPIR-V emission: {e:?}"));
        assert!(!spv.is_empty(), "{name} emitted empty SPIR-V");
    }

    #[test]
    fn wgsl_cull_shader_validates() {
        validate_wgsl("voxel_lod_cull.wgsl", CULL_WGSL);
    }

    #[test]
    fn wgsl_draw_shader_validates() {
        validate_wgsl("voxel_lod_draw.wgsl", DRAW_WGSL);
    }

    #[test]
    fn wgsl_traverse_shader_validates() {
        validate_wgsl("voxel_lod_traverse.wgsl", TRAVERSE_WGSL);
    }

    #[test]
    fn wgsl_cleaner_shader_validates() {
        validate_wgsl("voxel_lod_cleaner.wgsl", CLEANER_WGSL);
    }

    #[test]
    fn gpu_struct_layout_parity() {
        assert_eq!(std::mem::size_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::align_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::size_of::<GpuNode>(), 16);
        assert_eq!(std::mem::align_of::<GpuNode>(), 16);
        assert_eq!(std::mem::size_of::<TraverseUniforms>(), 240);
        assert!(std::mem::size_of::<TraverseUniforms>() as u64 <= TRAVERSE_UNIFORM_STRIDE);
        assert_eq!(std::mem::size_of::<CleanerUniforms>(), 32);
        assert_eq!(std::mem::size_of::<BrickGpuMeta>(), 96);
        assert_eq!(std::mem::align_of::<BrickGpuMeta>(), 4);
        assert_eq!(std::mem::size_of::<MaterialEntry>(), 32);
        assert_eq!(std::mem::size_of::<BiomeTintEntry>(), 16);
        assert_eq!(std::mem::size_of::<CullParams>(), 144);
        assert_eq!(std::mem::size_of::<VoxelLodDrawUniforms>(), 48);
    }

    #[test]
    fn camera_split_stays_exact_at_world_border() {
        let coords = [
            [0.0, 64.0, 0.0],
            [-0.25, -63.5, 31.75],
            [29_999_999.125, 128.5, -29_999_999.875],
        ];
        for cam in coords {
            let (sec, sub) = split_camera_position(cam);
            for axis in 0..3 {
                assert!(
                    (0.0..32.0).contains(&sub[axis]),
                    "cam_sub[{axis}]={} out of [0, 32)",
                    sub[axis]
                );
                let recon = f64::from(sec[axis]) * 32.0 + f64::from(sub[axis]);
                assert!(
                    (recon - cam[axis]).abs() < 1e-3,
                    "reconstruction error at axis {axis}: {recon} vs {}",
                    cam[axis]
                );
            }
        }
    }

    #[test]
    fn quad_slab_allocator_reuses_and_coalesces() {
        let mut alloc = QuadSlabAllocator::new(100);
        let a = alloc.alloc(20).unwrap();
        let b = alloc.alloc(30).unwrap();
        let c = alloc.alloc(10).unwrap();
        assert_eq!(alloc.allocated(), 60);

        // Free middle and left -> should coalesce into one 50-slot span at offset 0.
        alloc.free(b);
        alloc.free(a);
        assert_eq!(alloc.allocated(), 10);
        assert_eq!(alloc.free_span_count(), 2);

        let d = alloc.alloc(50).unwrap();
        assert_eq!(d.offset, 0);
        assert_eq!(d.len, 50);

        // Free everything -> back to a single full span.
        alloc.free(c);
        alloc.free(d);
        assert_eq!(alloc.allocated(), 0);
        assert_eq!(alloc.free_span_count(), 1);

        // Grow extends the tail span cleanly.
        alloc.grow(200);
        assert_eq!(alloc.capacity(), 200);
        assert_eq!(alloc.free_span_count(), 1);
    }

    #[test]
    fn live_bounds_cutout_overlaps_all_levels() {
        let bounds = [-32.0, -32.0, 64.0, 64.0];
        // Fully inside L0.
        assert!(brick_overlaps_live_bounds(
            BrickKey::new(0, 0, 0, 0),
            bounds
        ));
        assert!(brick_overlaps_live_bounds(
            BrickKey::new(0, -1, 2, 1),
            bounds
        ));
        // Touching edge only (strict inequality) is NOT overlapping.
        assert!(!brick_overlaps_live_bounds(
            BrickKey::new(0, 2, 0, 0),
            bounds
        ));
        assert!(!brick_overlaps_live_bounds(
            BrickKey::new(0, -2, 0, 0),
            bounds
        ));
        // Partially overlapping L0 is culled too.
        assert!(brick_overlaps_live_bounds(
            BrickKey::new(0, 1, 0, 0),
            [-32.0, -32.0, 40.0, 40.0]
        ));
        // Coarser levels L1..=L4 overlapping live bounds MUST be culled.
        for level in 1..=4 {
            assert!(
                brick_overlaps_live_bounds(BrickKey::new(level, 0, 0, 0), bounds),
                "L{level} brick overlapping live bounds must be culled"
            );
        }
        let cull = CULL_WGSL.replace("\r\n", "\n");
        let draw = DRAW_WGSL.replace("\r\n", "\n");
        // Cull WGSL must enforce strict overlap cutout and unconditional camera_inside guard.
        assert!(
            cull.contains("bx1 > params.live_bounds.x && bx0 < params.live_bounds.z"),
            "voxel_lod_cull.wgsl must use strict X overlap cutout"
        );
        assert!(
            cull.contains("bz1 > params.live_bounds.y && bz0 < params.live_bounds.w"),
            "voxel_lod_cull.wgsl must use strict Z overlap cutout"
        );
        assert!(
            cull.contains("if camera_inside {\n        return;\n    }"),
            "voxel_lod_cull.wgsl must guard camera_inside on all levels"
        );
        // Draw WGSL must clamp lightmap UV and force Cross UVs to [0, 1].
        assert!(
            draw.contains("corner_uv(1.0, 1.0, 1.0, corner_idx)"),
            "voxel_lod_draw.wgsl must keep Cross UVs in [0, 1]"
        );
        assert!(
            draw.contains("clamp(\n        (vec2<f32>(block_light, sky_light) + 0.5) / 16.0"),
            "voxel_lod_draw.wgsl must clamp light_uv to texel centers"
        );
    }
}
