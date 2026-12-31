use super::mask::hiz_mip_count;

pub(super) struct ScreenTargets {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) _lod_color_tex: wgpu::Texture,
    pub(super) lod_color_view: wgpu::TextureView,
    pub(super) _lod_ssao_tex: wgpu::Texture,
    pub(super) lod_ssao_view: wgpu::TextureView,
    pub(super) _lod_trans_tex: wgpu::Texture,
    pub(super) lod_trans_view: wgpu::TextureView,
    pub(super) lod_depth_tex: wgpu::Texture,
    pub(super) lod_depth_view: wgpu::TextureView,
    pub(super) _hiz_tex: wgpu::Texture,
    pub(super) hiz_full_view: wgpu::TextureView,
    pub(super) hiz_mip_views: Vec<wgpu::TextureView>,
    pub(super) hiz_mips: u32,
}

impl ScreenTargets {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        r32float_storage: bool,
        rgba8_storage: bool,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let lod_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_color_view = lod_color_tex.create_view(&Default::default());

        let mut ssao_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if rgba8_storage {
            ssao_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let lod_ssao_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_ssao_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: ssao_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_ssao_view = lod_ssao_tex.create_view(&Default::default());

        // Phase 7a temporarily stores raw SSAO here (storage binding) until
        // Phase 7b denoises it into lod_ssao; Phase 8 then clears and renders
        // translucent LOD into the same target as before.
        let mut trans_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if rgba8_storage {
            trans_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let lod_trans_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_trans_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: trans_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_trans_view = lod_trans_tex.create_view(&Default::default());

        let lod_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_depth_view = lod_depth_tex.create_view(&Default::default());

        let hiz_mips = hiz_mip_count(width, height);
        let mut hiz_usage = wgpu::TextureUsages::TEXTURE_BINDING;
        if r32float_storage {
            hiz_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        } else {
            hiz_usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        let hiz_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_hiz"),
            size,
            mip_level_count: hiz_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: hiz_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hiz_full_view = hiz_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("voxel_lod_hiz_full"),
            base_mip_level: 0,
            mip_level_count: Some(hiz_mips),
            ..Default::default()
        });
        let hiz_mip_views = (0..hiz_mips)
            .map(|mip| {
                hiz_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(&format!("voxel_lod_hiz_mip_{mip}")),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        Self {
            width,
            height,
            _lod_color_tex: lod_color_tex,
            lod_color_view,
            _lod_ssao_tex: lod_ssao_tex,
            lod_ssao_view,
            _lod_trans_tex: lod_trans_tex,
            lod_trans_view,
            lod_depth_tex,
            lod_depth_view,
            _hiz_tex: hiz_tex,
            hiz_full_view,
            hiz_mip_views,
            hiz_mips,
        }
    }
}

