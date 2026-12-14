//! The block atlas's sampler follows the player's Texture Filtering / Max Anisotropy: with
//! anisotropic filtering on, `gtexture` (and the atlas as a custom texture, the path the probe
//! packs #9307 used) samples like vanilla's `LevelRenderer.chunkLayerSampler`: linear, with the
//! chosen anisotropy (#23294). Without it the nearest-texel sampler stays.
use super::destination_tests::Fixture;
use super::*;
use std::io::{Cursor, Write};

const VERTEX: &str = "#version 120\nvarying vec2 uv;\nvoid main() { uv = gl_MultiTexCoord0.xy; gl_Position = ftransform(); }\n";

/// The atlas as composite's `noisetex`, read at level 0.5 at a point between two texel centres.
fn pack() -> Post {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let mut add = |name: &str, source: &str| {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(source.as_bytes()).unwrap();
    };
    add(
        "shaders/shaders.properties",
        "texture.composite.noisetex=minecraft:textures/atlas/blocks.png\n",
    );
    add("shaders/composite.vsh", VERTEX);
    add(
        "shaders/composite.fsh",
        "#version 130\nuniform sampler2D noisetex;\nvoid main() {\n/* DRAWBUFFERS:0 */\n\
         \x20   gl_FragData[0] = vec4(vec3(textureLod(noisetex, vec2(0.3, 0.5), 0.5).r), 1.0);\n}\n",
    );
    let pack = horizon_shaders::Pack::from_zip_bytes(
        "original-atlas-filtering",
        zip.finish().unwrap().into_inner(),
    )
    .unwrap();
    let mut macros = horizon_shaders::Macros::standard();
    let (properties, _) = horizon_shaders::read_properties(&pack, &mut macros);
    horizon_shaders::load_post(&pack, "", &properties, &macros, &Default::default())
}

/// A 4x4, two-level atlas: level 0 alternates black and white columns (`[0, 255, 0, 255]`), and
/// level 1 is flat mid grey. At `u = 0.3` a nearest minification filter reads the white texel,
/// while a linear one blends in its black neighbour.
fn atlas(gpu: &Fixture) -> wgpu::TextureView {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Original filtered atlas"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 2,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, side) in [(0u32, 4u32), (1, 2)] {
        let mut pixels = Vec::new();
        for _ in 0..side {
            for x in 0..side {
                let v = match (level, x % 2) {
                    (0, 1) => 255u8,
                    (0, _) => 0u8,
                    _ => 128u8,
                };
                pixels.extend_from_slice(&[v, v, v, 255]);
            }
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&Default::default())
}

fn post(gpu: &Fixture) -> PackPost {
    // The pack reads no lightmap: any texture serves.
    let lightmap = atlas(gpu);
    PackPost::new(
        &gpu.device,
        &gpu.queue,
        &gpu.adapter,
        pack(),
        wgpu::TextureFormat::Rgba8Unorm,
        World {
            atlas: Some((atlas(gpu), [4, 4])),
            material_maps: None,
            lightmap,
            terrain: None,
            block_ids: &[],
            sprite_rects: &[],
            celestial: None,
            gui_size: [16, 16],
            clouds: None,
            weather: false,
            hand: false,
        },
        &Default::default(),
    )
    .expect("the pack runs")
}

#[test]
fn the_atlas_sampler_follows_texture_filtering() {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(gpu) = Fixture::new() else { return };
    let mut post = post(&gpu);
    let red = |pixels: &[[u8; 4]]| pixels[0][0];
    // No anisotropic filtering: nearest texels within the level, as before (#9307).
    let nearest = red(&gpu.render(&mut post, [4, 4]));
    // Anisotropic filtering: the sampler turns linear and takes the anisotropy; the cached
    // bind groups name the old sampler, so they are made again.
    for anisotropy in [2, 4, 8] {
        post.set_texture_filtering(&gpu.device, 2, anisotropy);
        let linear = red(&gpu.render(&mut post, [4, 4]));
        if gpu.blends_exactly() {
            // Half of 255 and 128, and the linear read of 0.7 * 255 and 0.3 * 0.
            assert!(nearest.abs_diff(192) <= 2, "nearest read {nearest}");
            assert!(linear.abs_diff(153) <= 2, "linear read {linear}");
        }
        assert!(
            linear < nearest,
            "anisotropy {anisotropy}: linear minification read {linear}, nearest {nearest}"
        );
    }
    // None and RGSS are not anisotropic: nearest texels again.
    for filtering in [0, 1] {
        post.set_texture_filtering(&gpu.device, filtering, 1);
        assert_eq!(
            red(&gpu.render(&mut post, [4, 4])),
            nearest,
            "filtering {filtering} reads the atlas with nearest minification"
        );
    }
}
