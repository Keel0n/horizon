//! 9-phase temporal occlusion renderer for 3D voxel LOD (spec §8.1).
//!
//! Frame phases (executed between opaque terrain resolve and deferred sky /
//! translucent terrain in `gfx.rs`):
//! - **Phase 0 (`BoundRenderer`):** renders back faces of resident near-chunk
//!   column AABBs into `bound_depth_tex` (Reverse-Z clear `1.0`, `Less`, front
//!   culled) and copies near-world opaque depth into `lod_depth_tex`.
//! - **Phase 1 (Prev-frame opaque):** draws double-buffered `opaque_draws`
//!   generated on the previous frame into `lod_color_tex` + `lod_depth_tex`.
//! - **Phase 2 (Hi-Z pyramid):** builds conservative Reverse-Z `min`-reduction
//!   `R32Float` pyramid (up to 7 mips) over combined near-world + Phase 1 depth
//!   (compute path with automatic render-pass fallback if `R32Float` storage
//!   textures are unavailable).
//! - **Phase 3 (Octree traversal):** calls Stage 3's 5-pass ping-pong compute
//!   traversal feeding Phase 2 Hi-Z → `render_queue` + `request_queue`.
//! - **Phase 4 (Tight AABB visibility):** compute-tests each candidate section's
//!   30-bit `SectionMeta.aabb_packed` (expanded by 1 voxel, near-plane guarded)
//!   against Phase 2 Hi-Z; updates `visibility[sid] = frame_id | (prev << 31)`.
//! - **Phase 5 (`cmdgen` + translucent sort):** directional bucket culling,
//!   `opaque_draws` (next frame), `temporal_draws` (only `was_visible_prev == 0`),
//!   1024-bin Manhattan distance histogram → workgroup exclusive reverse prefix
//!   sum → back-to-front `translucent_draws` (splitting buckets `> 16_380` quads).
//! - **Phase 6 (Temporal catch-up):** draws only `temporal_draws` (zero 1-frame
//!   popping on rapid camera turns).
//! - **Phase 7 (Post-opaque SSAO):** lightweight compute SSAO reading alpha-packed
//!   `(face | lod<<3 | has_ao<<6 | drawn<<7)` + combined depth when enabled.
//!   Phase 7a writes raw AO to scratch; Phase 7b spatially filters it and
//!   multiplies the original LOD colour so per-pixel sampling noise is removed.
//! - **Phase 8 (Translucent back-to-front):** draws sorted `translucent_draws`
//!   with `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` and `depth_write = false`.
//! - **Phase 9 (Composite):** blends LOD into main scene `world_view` +
//!   `world_depth` with `WorldLook` fog and smooth `90%..100%` distance fade.

use glam::{Mat4, Vec3};
use horizon_voxel_lod::{AtlasPacking, SectionMeta};

use super::voxel_lod::{
    TraverseUniforms, VoxelLodOctreeGpu, extract_frustum_planes, split_camera_position,
};
use super::voxel_lod_models::VoxelLodModelStore;

/// WGSL compute shader for Phase 2 Reverse-Z Hi-Z pyramid construction.
pub const HIZ_WGSL: &str = include_str!("../voxel_lod_hiz.wgsl");

/// WGSL render-pass fallback for Phase 2 Hi-Z when `R32Float` storage is absent.
pub const HIZ_FALLBACK_WGSL: &str = include_str!("../voxel_lod_hiz_fallback.wgsl");

/// WGSL compute shader for Phase 4 visibility + Phase 5 cmdgen/prefix-sum/translucent sort.
pub const CMDGEN_WGSL: &str = include_str!("../voxel_lod_cmdgen.wgsl");

/// WGSL compute shader for Phase 7 post-opaque SSAO.
pub const SSAO_WGSL: &str = include_str!("../voxel_lod_ssao.wgsl");

/// WGSL compute shader for Phase 7b edge-aware SSAO denoise.
pub const SSAO_FILTER_WGSL: &str = include_str!("../voxel_lod_ssao_filter.wgsl");

/// WGSL vertex/fragment shader for Phases 1, 6, and 8 (vertex-pulled quads).
pub const DRAW_WGSL: &str = include_str!("../voxel_lod_draw.wgsl");

/// WGSL fullscreen shader for Phase 9 composite + fog + `90%..100%` distance fade.
pub const COMPOSITE_WGSL: &str = include_str!("../voxel_lod_composite.wgsl");

/// Maximum quads per indexed draw command (`16_380 * 4 = 65_520 <= u16::MAX`).
pub const MAX_QUADS_PER_CMD: u32 = 16_380;

/// Maximum mip levels built in the Phase 2 Hi-Z pyramid (spec §8.1).
pub const HIZ_MAX_MIPS: u32 = 7;

/// Number of Manhattan distance bins used for back-to-front translucent sorting.
pub const TRANSLUCENT_HIST_BINS: u32 = 1024;

/// Size in bytes of a single WebGPU `DrawIndexedIndirectArgs` struct (5 x `u32`).
const DRAW_INDEXED_INDIRECT_BYTES: u64 = 20;

/// Default maximum indexed indirect commands per buffer (opaque, temporal, translucent).
const MAX_DRAW_CMDS: u32 = 131_072;

/// Default maximum translucent section items queued before scattering.
const MAX_TRANSLUCENT_ITEMS: u32 = 65_536;

/// Render-queue capacity matching `VoxelLodOctreeGpu::render_queue_buffer()`.
const RENDER_QUEUE_CAPACITY: u32 = 131_072;

mod mask;
mod targets;
mod uniforms;

pub use mask::{
    ChunkCutoutMask, DrawnNearColumns, NearDrawnSection, build_chunk_mask,
    build_chunk_mask_for_drawn, build_static_quad_indices, camera_moved_for_hiz,
    drawn_near_columns, hiz_mip_count,
};
pub use uniforms::{
    CmdGenUniforms, CompositeUniforms, DrawStageUniforms, NinePhaseFrame, SsaoUniforms,
    VoxelLodSsaoMode,
};

use targets::ScreenTargets;
use uniforms::{
    ICE_CONTACT_DEFAULTS, ICE_TUNING_DEFAULTS, buf_entry, depth_tex_entry, float_tex_entry,
    size_of_u64, storage_buf, storage_ro_entry, storage_rw_entry, storage_tex_w_entry,
    uniform_buffer, uniform_entry,
};

/// Self-contained temporal occlusion + SSAO + composite pipeline.
pub struct VoxelLodNinePhase {
    // Phase 2: Hi-Z pyramid (compute or render-pass fallback)
    hiz_seed_pipeline: Option<wgpu::ComputePipeline>,
    hiz_seed_layout: Option<wgpu::BindGroupLayout>,
    hiz_reduce_pipeline: Option<wgpu::ComputePipeline>,
    hiz_reduce_layout: Option<wgpu::BindGroupLayout>,
    hiz_fb_seed_pipeline: Option<wgpu::RenderPipeline>,
    hiz_fb_seed_layout: Option<wgpu::BindGroupLayout>,
    hiz_fb_reduce_pipeline: Option<wgpu::RenderPipeline>,
    hiz_fb_reduce_layout: Option<wgpu::BindGroupLayout>,

    // Phases 4 & 5: Tight AABB visibility + cmdgen + translucent prefix-sum sort
    vis_pipeline: wgpu::ComputePipeline,
    cmdgen_pipeline: wgpu::ComputePipeline,
    prefix_pipeline: wgpu::ComputePipeline,
    trans_pipeline: wgpu::ComputePipeline,
    cmdgen_layout: wgpu::BindGroupLayout,
    cmdgen_uniform_buf: wgpu::Buffer,
    section_meta_buf: wgpu::Buffer,
    section_meta_cap: u32,
    visibility_buf: wgpu::Buffer,
    visible_sections_buf: wgpu::Buffer,
    cmd_counters_buf: wgpu::Buffer,
    opaque_draws_buf: [wgpu::Buffer; 2],
    opaque_meta_buf: [wgpu::Buffer; 2],
    opaque_count_buf: [wgpu::Buffer; 2],
    temporal_draws_buf: wgpu::Buffer,
    temporal_meta_buf: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    translucent_items_buf: wgpu::Buffer,
    translucent_draws_buf: wgpu::Buffer,
    translucent_meta_buf: wgpu::Buffer,

    // Phases 1, 6, 8: Shared static u16 index buffer + vertex-pulled quad pipelines
    static_index_buf: wgpu::Buffer,
    draw_solid_pipeline: wgpu::RenderPipeline,
    draw_translucent_pipeline: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    draw_uniform_buf: wgpu::Buffer,
    chunk_mask_buf: wgpu::Buffer,
    chunk_mask_cap_words: u32,
    resident_mask_buf: wgpu::Buffer,
    resident_mask_cap_words: u32,
    model_sampler: wgpu::Sampler,

    // Phase 7: Post-opaque SSAO
    ssao_pipeline: Option<wgpu::ComputePipeline>,
    ssao_layout: Option<wgpu::BindGroupLayout>,
    ssao_filter_pipeline: Option<wgpu::ComputePipeline>,
    ssao_filter_layout: Option<wgpu::BindGroupLayout>,
    ssao_uniform_buf: wgpu::Buffer,

    // Phase 9: Composite
    composite_pipeline: wgpu::RenderPipeline,
    composite_layout: wgpu::BindGroupLayout,
    composite_uniform_buf: wgpu::Buffer,

    // Screen-sized targets
    targets: Option<ScreenTargets>,

    // State & capability flags
    frame_id: u32,
    prev_frame_id: u32,
    write_parity: usize,
    prev_opaque_valid: bool,
    prev_view_proj: Option<Mat4>,
    multi_draw_indirect_count: bool,
    r32float_storage: bool,
    rgba8_storage: bool,
    ssao_mode: VoxelLodSsaoMode,
}

impl VoxelLodNinePhase {
    pub fn new(
        device: &wgpu::Device,
        scene_color_format: wgpu::TextureFormat,
        multi_draw_indirect_count: bool,
        r32float_storage: bool,
        rgba8_storage: bool,
    ) -> Self {
        // Phase 2: Hi-Z compute OR render-pass fallback
        let (
            hiz_seed_pipeline,
            hiz_seed_layout,
            hiz_reduce_pipeline,
            hiz_reduce_layout,
            hiz_fb_seed_pipeline,
            hiz_fb_seed_layout,
            hiz_fb_reduce_pipeline,
            hiz_fb_reduce_layout,
        ) = if r32float_storage {
            let hiz_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("voxel_lod_hiz_wgsl"),
                source: wgpu::ShaderSource::Wgsl(HIZ_WGSL.into()),
            });
            let seed_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_seed_layout"),
                entries: &[
                    depth_tex_entry(0, wgpu::ShaderStages::COMPUTE),
                    depth_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                    storage_tex_w_entry(2, wgpu::TextureFormat::R32Float),
                ],
            });
            let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_reduce_layout"),
                entries: &[
                    float_tex_entry(3, wgpu::ShaderStages::COMPUTE),
                    storage_tex_w_entry(4, wgpu::TextureFormat::R32Float),
                ],
            });
            let seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_seed_pl"),
                bind_group_layouts: &[Some(&seed_layout)],
                immediate_size: 0,
            });
            let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_reduce_pl"),
                bind_group_layouts: &[Some(&reduce_layout)],
                immediate_size: 0,
            });
            let seed_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("voxel_lod_hiz_seed"),
                layout: Some(&seed_pl),
                module: &hiz_mod,
                entry_point: Some("cs_hiz_seed"),
                compilation_options: Default::default(),
                cache: None,
            });
            let reduce_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("voxel_lod_hiz_reduce"),
                layout: Some(&reduce_pl),
                module: &hiz_mod,
                entry_point: Some("cs_hiz_reduce"),
                compilation_options: Default::default(),
                cache: None,
            });
            (
                Some(seed_pipe),
                Some(seed_layout),
                Some(reduce_pipe),
                Some(reduce_layout),
                None,
                None,
                None,
                None,
            )
        } else {
            let fb_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("voxel_lod_hiz_fb_wgsl"),
                source: wgpu::ShaderSource::Wgsl(HIZ_FALLBACK_WGSL.into()),
            });
            let seed_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_seed_layout"),
                entries: &[
                    depth_tex_entry(0, wgpu::ShaderStages::FRAGMENT),
                    depth_tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                ],
            });
            let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_reduce_layout"),
                entries: &[float_tex_entry(2, wgpu::ShaderStages::FRAGMENT)],
            });
            let seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_seed_pl"),
                bind_group_layouts: &[Some(&seed_layout)],
                immediate_size: 0,
            });
            let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_reduce_pl"),
                bind_group_layouts: &[Some(&reduce_layout)],
                immediate_size: 0,
            });
            let make_fb = |label, pl, entry| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(pl),
                    vertex: wgpu::VertexState {
                        module: &fb_mod,
                        entry_point: Some("vs_fullscreen"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &fb_mod,
                        entry_point: Some(entry),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::R32Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let seed_pipe = make_fb("voxel_lod_hiz_fb_seed", &seed_pl, "fs_hiz_seed");
            let reduce_pipe = make_fb("voxel_lod_hiz_fb_reduce", &reduce_pl, "fs_hiz_reduce");
            (
                None,
                None,
                None,
                None,
                Some(seed_pipe),
                Some(seed_layout),
                Some(reduce_pipe),
                Some(reduce_layout),
            )
        };

        // Phases 4 & 5: Visibility + CmdGen + PrefixSum + Translucent scatter
        let cmdgen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_cmdgen_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    size_of_u64::<CmdGenUniforms>(),
                ),
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE), // sections
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE), // render_queue
                storage_ro_entry(3, wgpu::ShaderStages::COMPUTE), // traverse_counters
                storage_rw_entry(4, wgpu::ShaderStages::COMPUTE), // visibility
                storage_rw_entry(5, wgpu::ShaderStages::COMPUTE), // visible_sections
                storage_rw_entry(6, wgpu::ShaderStages::COMPUTE), // cmd_counters
                storage_rw_entry(7, wgpu::ShaderStages::COMPUTE), // opaque_draws
                storage_rw_entry(8, wgpu::ShaderStages::COMPUTE), // opaque_draw_meta
                storage_rw_entry(9, wgpu::ShaderStages::COMPUTE), // temporal_draws
                storage_rw_entry(10, wgpu::ShaderStages::COMPUTE), // temporal_draw_meta
                storage_rw_entry(11, wgpu::ShaderStages::COMPUTE), // hist
                storage_rw_entry(12, wgpu::ShaderStages::COMPUTE), // translucent_items
                storage_rw_entry(13, wgpu::ShaderStages::COMPUTE), // translucent_draws
                storage_rw_entry(14, wgpu::ShaderStages::COMPUTE), // translucent_draw_meta
                float_tex_entry(15, wgpu::ShaderStages::COMPUTE), // hiz_tex
            ],
        });
        let cmdgen_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_cmdgen_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CMDGEN_WGSL.into()),
        });
        let cmdgen_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_cmdgen_pl"),
            bind_group_layouts: &[Some(&cmdgen_layout)],
            immediate_size: 0,
        });
        let make_cs = |label, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&cmdgen_pl),
                module: &cmdgen_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let vis_pipeline = make_cs("voxel_lod_vis_test", "cs_visibility_test");
        let cmdgen_pipeline = make_cs("voxel_lod_cmdgen", "cs_cmdgen");
        let prefix_pipeline = make_cs("voxel_lod_prefix_sum", "cs_prefix_sum");
        let trans_pipeline = make_cs("voxel_lod_build_translucents", "cs_build_translucents");

        let cmdgen_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_cmdgen_uniforms",
            size_of_u64::<CmdGenUniforms>(),
        );
        let section_meta_cap = 16_384u32;
        let section_meta_buf = storage_buf(
            device,
            "voxel_lod_section_meta",
            u64::from(section_meta_cap) * std::mem::size_of::<SectionMeta>() as u64,
        );
        let visibility_buf = storage_buf(
            device,
            "voxel_lod_visibility",
            u64::from(section_meta_cap) * 4,
        );
        let visible_sections_buf = storage_buf(
            device,
            "voxel_lod_visible_sections",
            u64::from(section_meta_cap) * 4,
        );
        let cmd_counters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cmd_counters"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_buf_bytes = u64::from(MAX_DRAW_CMDS) * DRAW_INDEXED_INDIRECT_BYTES;
        let draw_meta_bytes = u64::from(MAX_DRAW_CMDS) * 16;
        let make_indirect_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: draw_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let make_count_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let opaque_draws_buf = [
            make_indirect_buf("voxel_lod_opaque_draws_0"),
            make_indirect_buf("voxel_lod_opaque_draws_1"),
        ];
        let opaque_meta_buf = [
            storage_buf(device, "voxel_lod_opaque_meta_0", draw_meta_bytes),
            storage_buf(device, "voxel_lod_opaque_meta_1", draw_meta_bytes),
        ];
        let opaque_count_buf = [
            make_count_buf("voxel_lod_opaque_count_0"),
            make_count_buf("voxel_lod_opaque_count_1"),
        ];
        let temporal_draws_buf = make_indirect_buf("voxel_lod_temporal_draws");
        let temporal_meta_buf = storage_buf(device, "voxel_lod_temporal_meta", draw_meta_bytes);
        let hist_buf = storage_buf(
            device,
            "voxel_lod_trans_hist",
            u64::from(TRANSLUCENT_HIST_BINS) * 4,
        );
        let translucent_items_buf = storage_buf(
            device,
            "voxel_lod_trans_items",
            u64::from(MAX_TRANSLUCENT_ITEMS) * 8,
        );
        let translucent_draws_buf = make_indirect_buf("voxel_lod_trans_draws");
        let translucent_meta_buf = storage_buf(device, "voxel_lod_trans_meta", draw_meta_bytes);

        // Shared static u16 index buffer (0,1,2, 2,1,3).
        let idx_data = build_static_quad_indices(MAX_QUADS_PER_CMD);
        let static_index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_static_indices"),
            size: std::mem::size_of_val(idx_data.as_slice()) as u64,
            usage: wgpu::BufferUsages::INDEX,
            mapped_at_creation: true,
        });
        static_index_buf
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped static indices")
            .copy_from_slice(bytemuck::cast_slice(&idx_data));
        static_index_buf.unmap();

        // Phases 1, 6, 8: Vertex-pulled draw pipelines
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_stage4_draw_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    size_of_u64::<DrawStageUniforms>(),
                ),
                storage_ro_entry(1, wgpu::ShaderStages::VERTEX), // quads
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX), // sections
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX), // draw_meta
                storage_ro_entry(4, wgpu::ShaderStages::VERTEX), // models
                storage_ro_entry(5, wgpu::ShaderStages::VERTEX), // biome_colors
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_ro_entry(10, wgpu::ShaderStages::FRAGMENT), // chunk_mask
                storage_ro_entry(11, wgpu::ShaderStages::FRAGMENT), // resident_mask
            ],
        });
        let draw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_stage4_draw_wgsl"),
            source: wgpu::ShaderSource::Wgsl(DRAW_WGSL.into()),
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_stage4_draw_pl"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let make_draw = |label, cull_mode, blend, depth_write| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_pl),
                vertex: wgpu::VertexState {
                    module: &draw_mod,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &draw_mod,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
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
                    // Reverse-Z (GreaterEqual): negative bias pushes LOD fragments
                    // strictly behind coplanar/sloped near-world faces at any slope.
                    bias: wgpu::DepthBiasState {
                        constant: -2,
                        slope_scale: -2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        // Disable back-face culling here because bucket 1 (DoubleSided cross quads)
        // shares this indirect stream; directional buckets 2..7 are already camera-facing
        // culled in `cs_cmdgen`.
        let draw_solid_pipeline = make_draw("voxel_lod_stage4_solid", None, None, true);
        let draw_translucent_pipeline = make_draw(
            "voxel_lod_stage4_trans",
            Some(wgpu::Face::Back),
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            false,
        );
        let draw_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_stage4_draw_uniforms",
            size_of_u64::<DrawStageUniforms>(),
        );
        let chunk_mask_cap_words = 256u32;
        let chunk_mask_buf = storage_buf(
            device,
            "voxel_lod_chunk_mask",
            u64::from(chunk_mask_cap_words) * 4,
        );
        let resident_mask_cap_words = 256u32;
        let resident_mask_buf = storage_buf(
            device,
            "voxel_lod_resident_mask",
            u64::from(resident_mask_cap_words) * 4,
        );
        let model_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("voxel_lod_model_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // Phase 7a: Post-opaque SSAO (raw AO) + Phase 7b: edge-aware denoise.
        let (ssao_pipeline, ssao_layout, ssao_filter_pipeline, ssao_filter_layout) =
            if rgba8_storage {
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("voxel_lod_ssao_layout"),
                    entries: &[
                        uniform_entry(
                            0,
                            wgpu::ShaderStages::COMPUTE,
                            size_of_u64::<SsaoUniforms>(),
                        ),
                        float_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                        depth_tex_entry(2, wgpu::ShaderStages::COMPUTE),
                        storage_tex_w_entry(3, wgpu::TextureFormat::Rgba8Unorm),
                    ],
                });
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("voxel_lod_ssao_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(SSAO_WGSL.into()),
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("voxel_lod_ssao_pl"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                });
                let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("voxel_lod_ssao_pipeline"),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("cs_ssao"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let filter_layout =
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("voxel_lod_ssao_filter_layout"),
                        entries: &[
                            uniform_entry(
                                0,
                                wgpu::ShaderStages::COMPUTE,
                                size_of_u64::<SsaoUniforms>(),
                            ),
                            // Original opaque LOD colour (not the raw-AO scratch target).
                            float_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                            // Phase 7a raw AO + metadata + coverage.
                            float_tex_entry(2, wgpu::ShaderStages::COMPUTE),
                            depth_tex_entry(3, wgpu::ShaderStages::COMPUTE),
                            storage_tex_w_entry(4, wgpu::TextureFormat::Rgba8Unorm),
                        ],
                    });
                let filter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("voxel_lod_ssao_filter_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(SSAO_FILTER_WGSL.into()),
                });
                let filter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("voxel_lod_ssao_filter_pl"),
                    bind_group_layouts: &[Some(&filter_layout)],
                    immediate_size: 0,
                });
                let filter_pipe =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("voxel_lod_ssao_filter_pipeline"),
                        layout: Some(&filter_pl),
                        module: &filter_module,
                        entry_point: Some("cs_ssao_filter"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                (
                    Some(pipe),
                    Some(layout),
                    Some(filter_pipe),
                    Some(filter_layout),
                )
            } else {
                (None, None, None, None)
            };
        let ssao_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_ssao_uniforms",
            size_of_u64::<SsaoUniforms>(),
        );

        // Phase 9: Composite into main scene color + depth
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_composite_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    size_of_u64::<CompositeUniforms>(),
                ),
                float_tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                depth_tex_entry(2, wgpu::ShaderStages::FRAGMENT),
                float_tex_entry(3, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let comp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_composite_pl"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel_lod_composite_pipeline"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &comp_mod,
                entry_point: Some("vs_composite"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_mod,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: scene_color_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let composite_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_composite_uniforms",
            size_of_u64::<CompositeUniforms>(),
        );

        Self {
            hiz_seed_pipeline,
            hiz_seed_layout,
            hiz_reduce_pipeline,
            hiz_reduce_layout,
            hiz_fb_seed_pipeline,
            hiz_fb_seed_layout,
            hiz_fb_reduce_pipeline,
            hiz_fb_reduce_layout,
            vis_pipeline,
            cmdgen_pipeline,
            prefix_pipeline,
            trans_pipeline,
            cmdgen_layout,
            cmdgen_uniform_buf,
            section_meta_buf,
            section_meta_cap,
            visibility_buf,
            visible_sections_buf,
            cmd_counters_buf,
            opaque_draws_buf,
            opaque_meta_buf,
            opaque_count_buf,
            temporal_draws_buf,
            temporal_meta_buf,
            hist_buf,
            translucent_items_buf,
            translucent_draws_buf,
            translucent_meta_buf,
            static_index_buf,
            draw_solid_pipeline,
            draw_translucent_pipeline,
            draw_layout,
            draw_uniform_buf,
            chunk_mask_buf,
            chunk_mask_cap_words,
            resident_mask_buf,
            resident_mask_cap_words,
            model_sampler,
            ssao_pipeline,
            ssao_layout,
            ssao_filter_pipeline,
            ssao_filter_layout,
            ssao_uniform_buf,
            composite_pipeline,
            composite_layout,
            composite_uniform_buf,
            targets: None,
            frame_id: 1,
            prev_frame_id: 0,
            write_parity: 0,
            prev_opaque_valid: false,
            prev_view_proj: None,
            multi_draw_indirect_count,
            r32float_storage,
            rgba8_storage,
            ssao_mode: VoxelLodSsaoMode::On,
        }
    }

    pub fn set_ssao_mode(&mut self, mode: VoxelLodSsaoMode) {
        self.ssao_mode = mode;
    }

    pub fn ssao_mode(&self) -> VoxelLodSsaoMode {
        self.ssao_mode
    }

    /// Estimated GPU memory used by indirect buffers, section metadata, and screen targets.
    pub fn estimated_vram_bytes(&self) -> u64 {
        let mut bytes = self.section_meta_buf.size()
            + self.visibility_buf.size()
            + self.visible_sections_buf.size()
            + self.cmd_counters_buf.size()
            + self.opaque_draws_buf[0].size()
            + self.opaque_draws_buf[1].size()
            + self.opaque_meta_buf[0].size()
            + self.opaque_meta_buf[1].size()
            + self.opaque_count_buf[0].size()
            + self.opaque_count_buf[1].size()
            + self.temporal_draws_buf.size()
            + self.temporal_meta_buf.size()
            + self.hist_buf.size()
            + self.translucent_items_buf.size()
            + self.translucent_draws_buf.size()
            + self.translucent_meta_buf.size()
            + self.static_index_buf.size();
        if let Some(t) = &self.targets {
            let px = u64::from(t.width) * u64::from(t.height);
            // lod_depth (4) + lod_color (4) + lod_trans (4)
            // + lod_ssao (4) + hiz chain (~5.33).
            bytes += px * 22;
        }
        bytes
    }

    /// Writes a single 32-byte [`SectionMeta`] record at `mesh_id` and resets its visibility slot.
    pub fn write_section_meta(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_id: u32,
        meta: SectionMeta,
    ) {
        if mesh_id >= self.section_meta_cap {
            let new_cap = (mesh_id + 1).next_power_of_two();
            let old_meta_bytes = self.section_meta_buf.size();
            let new_meta = storage_buf(
                device,
                "voxel_lod_section_meta",
                u64::from(new_cap) * std::mem::size_of::<SectionMeta>() as u64,
            );
            let old_vis_bytes = self.visibility_buf.size();
            let new_vis = storage_buf(device, "voxel_lod_visibility", u64::from(new_cap) * 4);
            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("voxel_lod_section_meta_grow"),
            });
            copy_enc.copy_buffer_to_buffer(&self.section_meta_buf, 0, &new_meta, 0, old_meta_bytes);
            copy_enc.copy_buffer_to_buffer(&self.visibility_buf, 0, &new_vis, 0, old_vis_bytes);
            queue.submit(std::iter::once(copy_enc.finish()));
            self.section_meta_buf = new_meta;
            self.visibility_buf = new_vis;

            self.visible_sections_buf =
                storage_buf(device, "voxel_lod_visible_sections", u64::from(new_cap) * 4);
            self.section_meta_cap = new_cap;
        }
        let off = u64::from(mesh_id) * std::mem::size_of::<SectionMeta>() as u64;
        queue.write_buffer(&self.section_meta_buf, off, bytemuck::bytes_of(&meta));
        queue.write_buffer(&self.visibility_buf, u64::from(mesh_id) * 4, &[0u8; 4]);
    }

    /// Marks `mesh_id`'s [`SectionMeta`] as empty (`EMPTY_AABB_PACKED`) so Phase 4 skips it.
    pub fn clear_section_meta(&mut self, queue: &wgpu::Queue, mesh_id: u32) {
        if mesh_id >= self.section_meta_cap {
            return;
        }
        let empty = SectionMeta::default();
        let off = u64::from(mesh_id) * std::mem::size_of::<SectionMeta>() as u64;
        queue.write_buffer(&self.section_meta_buf, off, bytemuck::bytes_of(&empty));
        queue.write_buffer(&self.visibility_buf, u64::from(mesh_id) * 4, &[0u8; 4]);
    }

    /// Current Phase 3..9 frame ID (next frame to be executed).
    #[inline]
    pub fn current_frame_id(&self) -> u32 {
        self.frame_id
    }

    /// Invalidates screen-sized targets so they are recreated cleanly at the new size.
    pub fn resize(&mut self, _width: u32, _height: u32) {
        self.targets = None;
        self.prev_opaque_valid = false;
    }

    /// Resets frame history and visibility state (e.g. world exit / dimension change).
    pub fn clear(&mut self, queue: &wgpu::Queue) {
        self.prev_opaque_valid = false;
        self.prev_view_proj = None;
        self.prev_frame_id = 0;
        self.write_parity = 0;
        queue.write_buffer(&self.opaque_count_buf[0], 0, &[0u8; 16]);
        queue.write_buffer(&self.opaque_count_buf[1], 0, &[0u8; 16]);
    }

    /// Executes all 9 phases into `frame.scene_color_view` + `frame.scene_depth_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        quad_buffer: &wgpu::Buffer,
        model_store: &VoxelLodModelStore,
        octree_gpu: &mut VoxelLodOctreeGpu,
        dummy_hiz_view: &wgpu::TextureView,
        frame: NinePhaseFrame<'_>,
    ) {
        // Safely skip when no octree roots or baked models are uploaded yet.
        if octree_gpu.root_count() == 0 || model_store.model_count() <= 1 {
            return;
        }
        let w = frame.near_depth_texture.width();
        let h = frame.near_depth_texture.height();
        if w == 0 || h == 0 {
            return;
        }

        // Ensure screen-sized render targets match current depth dimensions.
        let needs_alloc = self
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h);
        if needs_alloc {
            self.targets = Some(ScreenTargets::new(
                device,
                w,
                h,
                self.r32float_storage,
                self.rgba8_storage,
            ));
            self.prev_opaque_valid = false;
        }
        let targets = self.targets.as_ref().expect("targets initialized");

        let (cam_sec, cam_sub) = split_camera_position(frame.cam_world);
        let view_proj_sec = frame.view_proj * Mat4::from_translation(-Vec3::from(cam_sub));
        let inv_proj = frame.proj.inverse();
        let frame_id = self.frame_id;
        let prev_frame_id = self.prev_frame_id;
        let write_idx = self.write_parity;
        let read_idx = write_idx ^ 1;

        // Seed LOD depth with near-world opaque depth so Phase 1/6 reject occluded LOD.
        encoder.copy_texture_to_texture(
            frame.near_depth_texture.as_image_copy(),
            targets.lod_depth_tex.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        // Upload both 2D rendered-chunk bitmasks for fragment cutout in Phases 1, 6, 8.
        let mask_words = if frame.resident_mask_words.is_empty() {
            &[0u32][..]
        } else {
            frame.resident_mask_words
        };
        if mask_words.len() as u32 > self.chunk_mask_cap_words {
            let new_cap = (mask_words.len() as u32).next_power_of_two();
            self.chunk_mask_buf =
                storage_buf(device, "voxel_lod_chunk_mask", u64::from(new_cap) * 4);
            self.chunk_mask_cap_words = new_cap;
        }
        queue.write_buffer(&self.chunk_mask_buf, 0, bytemuck::cast_slice(mask_words));
        let resident_words = if frame.resident_translucent_words.is_empty() {
            &[0u32][..]
        } else {
            frame.resident_translucent_words
        };
        if resident_words.len() as u32 > self.resident_mask_cap_words {
            let new_cap = (resident_words.len() as u32).next_power_of_two();
            self.resident_mask_buf =
                storage_buf(device, "voxel_lod_resident_mask", u64::from(new_cap) * 4);
            self.resident_mask_cap_words = new_cap;
        }
        queue.write_buffer(
            &self.resident_mask_buf,
            0,
            bytemuck::cast_slice(resident_words),
        );

        // Prepare shared draw uniforms for Phases 1, 6, and 8.
        let packing = model_store.packing();
        let (atlas_w, atlas_h) = packing.layer_size(0);
        let draw_u = DrawStageUniforms {
            view_proj: view_proj_sec.to_cols_array_2d(),
            cam_sec_bias: [cam_sec[0], cam_sec[1], cam_sec[2], 0],
            atlas_params: [
                if matches!(packing, AtlasPacking::Grid8x4) {
                    1.0
                } else {
                    0.0
                },
                model_store.model_count() as f32,
                1.0 / atlas_w.max(1) as f32,
                1.0 / atlas_h.max(1) as f32,
            ],
            render_params: [
                16.0 / atlas_w.max(1) as f32,
                16.0 / atlas_h.max(1) as f32,
                0.5,
                -5e-7,
            ],
            mask_bounds: frame.resident_mask_bounds,
            debug_params: [u32::from(frame.debug_level_colors), 0, 0, 0],
            ice_tuning: ICE_TUNING_DEFAULTS,
        };
        queue.write_buffer(&self.draw_uniform_buf, 0, bytemuck::bytes_of(&draw_u));

        // ---------------------------------------------------------------------
        // Phase 1: Draw previous frame's opaque_draws into LOD color + depth.
        // ---------------------------------------------------------------------
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase1_prev_opaque"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.lod_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.lod_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if self.prev_opaque_valid {
                let dg = self.make_draw_group(
                    device,
                    quad_buffer,
                    &self.opaque_meta_buf[read_idx],
                    model_store,
                    frame.lightmap_view,
                    frame.lightmap_sampler,
                );
                pass.set_pipeline(&self.draw_solid_pipeline);
                pass.set_bind_group(0, &dg, &[]);
                pass.set_index_buffer(self.static_index_buf.slice(..), wgpu::IndexFormat::Uint16);
                self.issue_indirect(
                    &mut pass,
                    &self.opaque_draws_buf[read_idx],
                    &self.opaque_count_buf[read_idx],
                    0,
                    MAX_DRAW_CMDS,
                );
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2: Build Reverse-Z min-reduction Hi-Z pyramid (near + Phase 1).
        // ---------------------------------------------------------------------
        self.build_hiz(device, encoder, frame.near_depth_view, targets);

        // ---------------------------------------------------------------------
        // Phase 3: 5-pass ping-pong octree traversal feeding Phase 2 Hi-Z.
        // ---------------------------------------------------------------------
        let vp_cols = frame.view_proj.to_cols_array_2d();
        let min_sss = (frame.subdivision_px.max(1.0).powi(2)) / (w as f32 * h as f32).max(1.0);
        let trav_u = TraverseUniforms {
            view_proj: vp_cols,
            frustum_planes: extract_frustum_planes(vp_cols),
            cam_sec: [cam_sec[0], cam_sec[1], cam_sec[2], 0],
            cam_sub: [
                cam_sub[0],
                cam_sub[1],
                cam_sub[2],
                frame.lod_distance_blocks,
            ],
            viewport: [w as f32, h as f32, min_sss, targets.hiz_mips as f32],
            frame_params: [
                frame_id,
                0,
                frame.request_queue_limit,
                RENDER_QUEUE_CAPACITY,
            ],
            misc_params: [0; 4],
        };
        // Guard against stale previous-frame Hi-Z falsely occluding newly exposed
        // islands during camera panning or rotation.
        let use_hiz = !camera_moved_for_hiz(self.prev_view_proj, frame.view_proj);
        octree_gpu.dispatch_traversal(
            device,
            encoder,
            queue,
            trav_u,
            use_hiz.then_some(&targets.hiz_full_view),
            dummy_hiz_view,
            frame.cleaner,
        );

        // ---------------------------------------------------------------------
        // Phase 4 + Phase 5: Tight AABB visibility test, cmdgen, prefix-sum,
        // and back-to-front translucent scatter.
        // ---------------------------------------------------------------------
        let cmd_u = CmdGenUniforms {
            view_proj: vp_cols,
            cam_sec: [cam_sec[0], cam_sec[1], cam_sec[2], i32::from(use_hiz)],
            cam_sub: [
                cam_sub[0],
                cam_sub[1],
                cam_sub[2],
                frame.lod_distance_blocks * 1.75,
            ],
            viewport: [w as f32, h as f32, targets.hiz_mips as f32, 0.0],
            frame_params: [
                frame_id,
                prev_frame_id,
                self.section_meta_cap,
                MAX_DRAW_CMDS,
            ],
            caps: [
                MAX_TRANSLUCENT_ITEMS,
                MAX_DRAW_CMDS,
                RENDER_QUEUE_CAPACITY,
                0,
            ],
        };
        queue.write_buffer(&self.cmdgen_uniform_buf, 0, bytemuck::bytes_of(&cmd_u));

        encoder.clear_buffer(&self.cmd_counters_buf, 0, None);
        encoder.clear_buffer(&self.hist_buf, 0, None);
        if !self.multi_draw_indirect_count {
            // Ensure inactive slots have instance_count == 0 when count draws are absent.
            encoder.clear_buffer(&self.opaque_draws_buf[write_idx], 0, None);
            encoder.clear_buffer(&self.temporal_draws_buf, 0, None);
            encoder.clear_buffer(&self.translucent_draws_buf, 0, None);
        }

        let cmd_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_cmdgen_group"),
            layout: &self.cmdgen_layout,
            entries: &[
                buf_entry(0, &self.cmdgen_uniform_buf),
                buf_entry(1, &self.section_meta_buf),
                buf_entry(2, octree_gpu.render_queue_buffer()),
                buf_entry(3, octree_gpu.counters_buffer()),
                buf_entry(4, &self.visibility_buf),
                buf_entry(5, &self.visible_sections_buf),
                buf_entry(6, &self.cmd_counters_buf),
                buf_entry(7, &self.opaque_draws_buf[write_idx]),
                buf_entry(8, &self.opaque_meta_buf[write_idx]),
                buf_entry(9, &self.temporal_draws_buf),
                buf_entry(10, &self.temporal_meta_buf),
                buf_entry(11, &self.hist_buf),
                buf_entry(12, &self.translucent_items_buf),
                buf_entry(13, &self.translucent_draws_buf),
                buf_entry(14, &self.translucent_meta_buf),
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&targets.hiz_full_view),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_lod_phase4_5_cmdgen"),
                timestamp_writes: None,
            });
            // Phase 4: Tight 30-bit AABB Hi-Z visibility test.
            cpass.set_pipeline(&self.vis_pipeline);
            cpass.set_bind_group(0, &cmd_group, &[]);
            cpass.dispatch_workgroups(RENDER_QUEUE_CAPACITY.div_ceil(64), 1, 1);

            // Phase 5a: Emit opaque_draws[write_idx], temporal_draws, histogram.
            cpass.set_pipeline(&self.cmdgen_pipeline);
            cpass.dispatch_workgroups(self.section_meta_cap.div_ceil(64), 1, 1);

            // Phase 5b: Exclusive reverse prefix sum over 1024 bins.
            cpass.set_pipeline(&self.prefix_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);

            // Phase 5c: Back-to-front translucent draw scatter.
            cpass.set_pipeline(&self.trans_pipeline);
            cpass.dispatch_workgroups(MAX_TRANSLUCENT_ITEMS.div_ceil(64), 1, 1);
        }
        // Snapshot current frame's opaque_count (offset 4 in CmdGenCounters) for next frame Phase 1.
        encoder.copy_buffer_to_buffer(
            &self.cmd_counters_buf,
            4,
            &self.opaque_count_buf[write_idx],
            0,
            4,
        );

        // ---------------------------------------------------------------------
        // Phase 6: Temporal catch-up opaque pass (only was_visible_prev == 0).
        // ---------------------------------------------------------------------
        {
            let dg = self.make_draw_group(
                device,
                quad_buffer,
                &self.temporal_meta_buf,
                model_store,
                frame.lightmap_view,
                frame.lightmap_sampler,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase6_temporal"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.lod_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.lod_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw_solid_pipeline);
            pass.set_bind_group(0, &dg, &[]);
            pass.set_index_buffer(self.static_index_buf.slice(..), wgpu::IndexFormat::Uint16);
            self.issue_indirect(
                &mut pass,
                &self.temporal_draws_buf,
                &self.cmd_counters_buf,
                8,
                MAX_DRAW_CMDS,
            );
        }

        // ---------------------------------------------------------------------
        // Phase 7a/7b: Post-opaque SSAO + edge-aware denoise. Always runs when
        // supported so the final alpha is clean 1.0/0.0 coverage even when AO
        // shading itself is disabled (raw AO is then flat 1.0).
        // ---------------------------------------------------------------------
        let active_color_view =
            if let (Some(pipe), Some(layout), Some(filter_pipe), Some(filter_layout)) = (
                &self.ssao_pipeline,
                &self.ssao_layout,
                &self.ssao_filter_pipeline,
                &self.ssao_filter_layout,
            ) {
                let view_mat = inv_proj * frame.view_proj;
                let enabled = f32::from(u8::from(self.ssao_mode == VoxelLodSsaoMode::On));
                let su = SsaoUniforms {
                    inv_proj: inv_proj.to_cols_array_2d(),
                    proj: view_mat.to_cols_array_2d(),
                    params: [w as f32, h as f32, 1.65, enabled],
                    tuning: [1.15, 0.18, 0.0, 0.0],
                };
                queue.write_buffer(&self.ssao_uniform_buf, 0, bytemuck::bytes_of(&su));
                let sg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_ssao_group"),
                    layout,
                    entries: &[
                        buf_entry(0, &self.ssao_uniform_buf),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            // Raw AO scratch; Phase 7b reads it and writes lod_ssao.
                            resource: wgpu::BindingResource::TextureView(&targets.lod_trans_view),
                        },
                    ],
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("voxel_lod_phase7a_ssao_raw"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(pipe);
                    cpass.set_bind_group(0, &sg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }

                // Phase 7b: average raw AO over the same coplanar face pixels
                // (9x9 Gaussian), removing the 12-tap per-pixel sampling grain
                // without blurring snow texels, lighting, or neighbouring faces.
                let fg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_ssao_filter_group"),
                    layout: filter_layout,
                    entries: &[
                        buf_entry(0, &self.ssao_uniform_buf),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_trans_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_ssao_view),
                        },
                    ],
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("voxel_lod_phase7b_ssao_denoise"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(filter_pipe);
                    cpass.set_bind_group(0, &fg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }
                &targets.lod_ssao_view
            } else {
                &targets.lod_color_view
            };

        // ---------------------------------------------------------------------
        // Phase 8: Translucent back-to-front pass (depth_write = false).
        // ---------------------------------------------------------------------
        {
            let dg = self.make_draw_group(
                device,
                quad_buffer,
                &self.translucent_meta_buf,
                model_store,
                frame.lightmap_view,
                frame.lightmap_sampler,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase8_translucent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.lod_trans_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.lod_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw_translucent_pipeline);
            pass.set_bind_group(0, &dg, &[]);
            pass.set_index_buffer(self.static_index_buf.slice(..), wgpu::IndexFormat::Uint16);
            self.issue_indirect(
                &mut pass,
                &self.translucent_draws_buf,
                &self.cmd_counters_buf,
                16,
                MAX_DRAW_CMDS,
            );
        }

        // ---------------------------------------------------------------------
        // Phase 9: Composite into main scene color + depth (fog + 85%..98% fade).
        // ---------------------------------------------------------------------
        {
            let fade_start = frame.lod_distance_blocks * 0.85;
            let fade_end = (frame.lod_distance_blocks * 0.98).max(fade_start + 1.0);
            let inv_view_proj = frame.view_proj.inverse();
            // Vertical focal length in pixels for the unjittered projection.
            let focal_px = 0.5 * h as f32 * frame.proj.y_axis.y;
            // Camera-relative height of the sea-level ice plane (Y=63). Worked
            // out in f64 before narrowing so high-altitude cameras keep precision.
            let contact_plane_y = (63.0 - frame.cam_world[1]) as f32;
            let shadow_tune = ICE_CONTACT_DEFAULTS;
            let ao_on = self.ssao_mode == VoxelLodSsaoMode::On;
            let cu = CompositeUniforms {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                fog_color: frame.fog_color,
                fog_params: [frame.fog_env[0], frame.fog_env[1], fade_start, fade_end],
                misc: [
                    f32::from(u8::from(frame.fog_enabled)),
                    w as f32,
                    h as f32,
                    f32::from(u8::from(frame.has_far_2d_lod)),
                ],
                debug_params: [u32::from(frame.debug_level_colors), 0, 0, 0],
                view_proj: frame.view_proj.to_cols_array_2d(),
                ice_contact: [
                    shadow_tune[0],
                    if ao_on { shadow_tune[1] } else { 0.0 },
                    shadow_tune[2],
                    focal_px,
                ],
                ice_contact_shape: [
                    shadow_tune[3],
                    contact_plane_y,
                    shadow_tune[4],
                    shadow_tune[5],
                ],
                ice_contact_wall: [
                    shadow_tune[6],
                    shadow_tune[7],
                    if ao_on { shadow_tune[8] } else { 0.0 },
                    shadow_tune[9],
                ],
            };
            queue.write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&cu));
            let cg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel_lod_composite_group"),
                layout: &self.composite_layout,
                entries: &[
                    buf_entry(0, &self.composite_uniform_buf),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(active_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_trans_view),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase9_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.scene_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: frame.scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &cg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Advance double-buffered temporal state (keep frame_id strictly in 1..=0x7FFF_FFFF).
        self.prev_opaque_valid = true;
        self.prev_view_proj = Some(frame.view_proj);
        self.prev_frame_id = frame_id;
        self.frame_id = (frame_id & 0x7FFF_FFFF) + 1;
        if self.frame_id == 0 || self.frame_id > 0x7FFF_FFFF {
            self.frame_id = 1;
        }
        self.write_parity ^= 1;
    }

    fn build_hiz(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        near_depth_view: &wgpu::TextureView,
        targets: &ScreenTargets,
    ) {
        if let (Some(seed_pipe), Some(seed_layout), Some(reduce_pipe), Some(reduce_layout)) = (
            &self.hiz_seed_pipeline,
            &self.hiz_seed_layout,
            &self.hiz_reduce_pipeline,
            &self.hiz_reduce_layout,
        ) {
            let sg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel_lod_hiz_seed_group"),
                layout: seed_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(near_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.hiz_mip_views[0]),
                    },
                ],
            });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("voxel_lod_hiz_seed_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(seed_pipe);
                cpass.set_bind_group(0, &sg, &[]);
                cpass.dispatch_workgroups(targets.width.div_ceil(8), targets.height.div_ceil(8), 1);
            }
            let mut mw = targets.width;
            let mut mh = targets.height;
            for mip in 1..targets.hiz_mips {
                mw = (mw >> 1).max(1);
                mh = (mh >> 1).max(1);
                let rg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_hiz_reduce_group"),
                    layout: reduce_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &targets.hiz_mip_views[mip as usize - 1],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                &targets.hiz_mip_views[mip as usize],
                            ),
                        },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("voxel_lod_hiz_reduce_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(reduce_pipe);
                cpass.set_bind_group(0, &rg, &[]);
                cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            }
        } else if let (Some(seed_pipe), Some(seed_layout), Some(reduce_pipe), Some(reduce_layout)) = (
            &self.hiz_fb_seed_pipeline,
            &self.hiz_fb_seed_layout,
            &self.hiz_fb_reduce_pipeline,
            &self.hiz_fb_reduce_layout,
        ) {
            let sg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel_lod_hiz_fb_seed_group"),
                layout: seed_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(near_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("voxel_lod_hiz_fb_seed_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hiz_mip_views[0],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(seed_pipe);
                pass.set_bind_group(0, &sg, &[]);
                pass.draw(0..3, 0..1);
            }
            for mip in 1..targets.hiz_mips {
                let rg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_hiz_fb_reduce_group"),
                    layout: reduce_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &targets.hiz_mip_views[mip as usize - 1],
                        ),
                    }],
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("voxel_lod_hiz_fb_reduce_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hiz_mip_views[mip as usize],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(reduce_pipe);
                pass.set_bind_group(0, &rg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_draw_group(
        &self,
        device: &wgpu::Device,
        quad_buffer: &wgpu::Buffer,
        draw_meta_buf: &wgpu::Buffer,
        model_store: &VoxelLodModelStore,
        lightmap_view: &wgpu::TextureView,
        lightmap_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_stage4_draw_group"),
            layout: &self.draw_layout,
            entries: &[
                buf_entry(0, &self.draw_uniform_buf),
                buf_entry(1, quad_buffer),
                buf_entry(2, &self.section_meta_buf),
                buf_entry(3, draw_meta_buf),
                buf_entry(4, model_store.model_buffer()),
                buf_entry(5, model_store.biome_color_buffer()),
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(model_store.atlas_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&self.model_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(lightmap_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(lightmap_sampler),
                },
                buf_entry(10, &self.chunk_mask_buf),
                buf_entry(11, &self.resident_mask_buf),
            ],
        })
    }

    fn issue_indirect<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'a>,
        indirect_buf: &'a wgpu::Buffer,
        count_buf: &'a wgpu::Buffer,
        count_offset: u64,
        max_count: u32,
    ) {
        if self.multi_draw_indirect_count {
            pass.multi_draw_indexed_indirect_count(
                indirect_buf,
                0,
                count_buf,
                count_offset,
                max_count,
            );
        } else {
            // Portable fallback: inactive commands are cleared (instance_count = 0).
            let safe_cap = max_count.min(2048);
            for i in 0..u64::from(safe_cap) {
                pass.draw_indexed_indirect(indirect_buf, i * DRAW_INDEXED_INDIRECT_BYTES);
            }
        }
    }
}

#[cfg(test)]
mod tests;
