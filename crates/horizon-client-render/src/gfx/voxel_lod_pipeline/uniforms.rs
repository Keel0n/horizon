use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use super::super::voxel_lod::CleanerUniforms;

/// Toggle for Phase 7 post-opaque SSAO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxelLodSsaoMode {
    Off,
    #[default]
    On,
}


#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CmdGenUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cam_sec: [i32; 4],
    pub cam_sub: [f32; 4],
    pub viewport: [f32; 4],
    pub frame_params: [u32; 4],
    pub caps: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DrawStageUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cam_sec_bias: [i32; 4],
    pub atlas_params: [f32; 4],
    pub render_params: [f32; 4],
    /// `[min_cx, min_cz, width_chunks, height_chunks]` (`0` when empty).
    pub mask_bounds: [i32; 4],
    /// x: `1` when flat per-level debug colours are enabled; other lanes reserved.
    pub debug_params: [u32; 4],
    /// Runtime ice tone recovery: opaque gain/saturation, translucent gain/saturation.
    pub ice_tuning: [f32; 4],
}

/// Ice-family color recovery defaults: opaque gain/saturation, translucent gain/saturation.
pub(super) const ICE_TUNING_DEFAULTS: [f32; 4] = [1.05, 1.15, 1.115, 0.974];

/// Defaults for the 3D-localized ice-ground and vertical wall-base contact AO.
///
/// Indices:
/// 0: radius_blocks, 1: strength, 2: min_factor, 3: soft_lead_blocks,
/// 4: min_alpha, 5: tap_pairs, 6: max_height_blocks, 7: reach_scale,
/// 8: wall_strength, 9: wall_height_blocks.
pub(super) const ICE_CONTACT_DEFAULTS: [f32; 10] = [
    1.05,  // radius_blocks
    0.50,  // strength
    0.55,  // min_factor
    0.08,  // soft_lead_blocks
    0.962, // min_alpha (admits single-layer ice 247/255 and ice+water 253/255)
    128.0, // tap_pairs (256 antipodal sunflower probes)
    1.75,  // max_height_blocks
    1.25,  // reach_scale
    0.32,  // wall_strength
    1.05,  // wall_height_blocks
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SsaoUniforms {
    pub inv_proj: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub params: [f32; 4],
    pub tuning: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CompositeUniforms {
    /// Inverse of camera-relative Reverse-Z `view_proj` (no absolute world translation).
    pub inv_view_proj: [[f32; 4]; 4],
    pub fog_color: [f32; 4],
    pub fog_params: [f32; 4],
    pub misc: [f32; 4],
    /// x: `1` when LOD-level debug colours bypass fog/fade; other lanes reserved.
    pub debug_params: [u32; 4],
    /// Forward camera-relative Reverse-Z view-projection. Projects world-space
    /// ice-ground footprint probes back into the opaque depth map.
    pub view_proj: [[f32; 4]; 4],
    /// Ice-ground contact AO tuning: x = footprint radius (blocks),
    /// y = darkening strength, z = minimum factor, w = vertical focal length.
    pub ice_contact: [f32; 4],
    /// x = soft occlusion lead (blocks), y = camera-relative Y of the sea-level
    /// ice plane, z = minimum near-opaque ice alpha, w = active tap pairs.
    pub ice_contact_shape: [f32; 4],
    /// x = max occluder height above Y=63 (blocks), y = horizontal 3D reach
    /// scale (multiple of radius), z = vertical wall-base AO strength,
    /// w = vertical wall-base AO height above Y=63 (blocks).
    pub ice_contact_wall: [f32; 4],
}

/// Per-frame parameters passed into [`VoxelLodNinePhase::execute`].
pub struct NinePhaseFrame<'a> {
    /// Camera-relative Reverse-Z view-projection matrix (matches Horizon's world pass).
    pub view_proj: Mat4,
    /// Projection matrix used to reconstruct view-space depth in SSAO and Composite.
    pub proj: Mat4,
    /// Exact double-precision world camera position.
    pub cam_world: [f64; 3],
    /// Exact 2D rendered-chunk bitmask bounds `[min_cx, min_cz, width, height]`.
    pub resident_mask_bounds: [i32; 4],
    /// Eroded 1-bit-per-chunk words for opaque LOD, matching `resident_mask_bounds`.
    pub resident_mask_words: &'a [u32],
    /// Un-eroded 1-bit-per-chunk resident-column words for translucent LOD water.
    pub resident_translucent_words: &'a [u32],
    /// Resolved single-sampled near-world opaque depth buffer (`Depth32Float`).
    pub near_depth_view: &'a wgpu::TextureView,
    pub near_depth_texture: &'a wgpu::Texture,
    /// Main scene single-sampled color target (composited in Phase 9).
    pub scene_color_view: &'a wgpu::TextureView,
    /// Main scene single-sampled depth target (written with `GreaterEqual` in Phase 9).
    pub scene_depth_view: &'a wgpu::TextureView,
    /// Horizon lightmap texture view and sampler.
    pub lightmap_view: &'a wgpu::TextureView,
    pub lightmap_sampler: &'a wgpu::Sampler,
    /// Fog color `[r, g, b, strength]` and `[env_start, env_end]` from `fog_uniform(frame)`.
    pub fog_color: [f32; 4],
    pub fog_env: [f32; 2],
    pub fog_enabled: bool,
    /// Maximum LOD render distance in blocks (drives circular cull + `90%..100%` fade).
    pub lod_distance_blocks: f32,
    /// Screen-space subdivision pixel threshold for Stage 3 traversal.
    pub subdivision_px: f32,
    /// Backpressure request-queue limit for Stage 3 traversal.
    pub request_queue_limit: u32,
    /// Whether 2.5D far LODs are drawn beyond the 3D Voxel LOD radius.
    pub has_far_2d_lod: bool,
    /// Whether 3D LOD geometry is drawn in flat colours keyed by level.
    pub debug_level_colors: bool,
    /// Optional LRU cleaner scan parameters for Stage 3 traversal.
    pub cleaner: Option<CleanerUniforms>,
}


pub(super) const fn size_of_u64<T>() -> u64 {
    std::mem::size_of::<T>() as u64
}

pub(super) fn uniform_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(super) fn storage_buf(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(super) fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(super) fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_bytes: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_bytes),
        },
        count: None,
    }
}

pub(super) fn storage_ro_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn storage_rw_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn depth_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

pub(super) fn float_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

pub(super) fn storage_tex_w_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

