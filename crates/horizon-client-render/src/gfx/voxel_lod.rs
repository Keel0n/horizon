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

use bytemuck::{Pod, Zeroable};
use horizon_voxel_lod::{BUCKET_COUNT, BrickKey, BrickMesh, MeshBucket};

/// WGSL compute shader for traversal, culling, and indirect draw generation.
pub const CULL_WGSL: &str = include_str!("voxel_lod_cull.wgsl");

/// WGSL vertex/fragment shader for decoding 8-byte quads and rendering bricks.
pub const DRAW_WGSL: &str = include_str!("voxel_lod_draw.wgsl");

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
        for b in 0..6usize {
            self.draw_bucket(pass, b);
        }

        let cross = MeshBucket::DoubleSidedCross as usize;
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
    fn gpu_struct_layout_parity() {
        assert_eq!(std::mem::size_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::align_of::<PackedQuad>(), 8);
        assert_eq!(std::mem::size_of::<BrickGpuMeta>(), 96);
        assert_eq!(std::mem::align_of::<BrickGpuMeta>(), 4);
        assert_eq!(std::mem::size_of::<MaterialEntry>(), 32);
        assert_eq!(std::mem::size_of::<BiomeTintEntry>(), 16);
        assert_eq!(std::mem::size_of::<CullParams>(), 144);
        assert_eq!(std::mem::size_of::<VoxelLodDrawUniforms>(), 48);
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
