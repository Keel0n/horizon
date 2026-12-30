//! Original end-to-end material routing, timing and blending control; no pack assets.
use super::depth_test::{Gpu, SIZE, VERTEX, fixture_frame};
use super::*;
use crate::gfx::{OIT_ENTITY, TRANSLUCENT_PARTICLE_OVERLAY, Vertex, pack_draw::EntitySpan};
use crate::hud::HudBatch;
use horizon_shaders::render_stage;
use wgpu::TextureFormat as T;

#[test]
#[ignore = "daily"]
fn block_text_offset_wins_but_discard_reveals_outline_in_final() {
    let _gpu = crate::gfx::test_gpu::lock();
    let gpu = Gpu::new().expect("a GPU");
    let mut vertices = Vec::new();
    // The fill is one depth step behind the outline: only the polygon offset wins.
    for (layer, z) in [
        (0, 0.0),
        (crate::block_entity_render::SIGN_OFFSET, 0.0000002),
    ] {
        for [x, y] in [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]] {
            vertices.push(Vertex {
                pos: [x, y, z],
                layer,
                color: u32::MAX,
                ..bytemuck::Zeroable::zeroed()
            });
        }
    }
    let files = vec![
        ("final.vsh".into(), VERTEX.into()),
        ("final.fsh".into(), "#version 120\nuniform sampler2D colortex1; varying vec2 uv; void main(){gl_FragColor=texture2D(colortex1,uv);}".into()),
        ("gbuffers_block.vsh".into(), "#version 120\nvarying float fill; void main(){gl_Position=gl_Vertex; fill=gl_Vertex.z;}".into()),
        ("gbuffers_block.fsh".into(), "#version 120\n/* DRAWBUFFERS:1 */\nuniform int blockEntityId; varying float fill; void main(){if(blockEntityId!=17 || (fill>0.0 && gl_FragCoord.x>=8.0))discard;gl_FragData[0]=fill>0.0?vec4(1,0,0,1):vec4(0,0,1,1);}".into()),
        ("shaders.properties".into(), "blend.gbuffers_block=off\n".into()),
    ];
    let color = gpu.texture(T::Rgba8Unorm);
    let depth = gpu.texture(T::Depth32Float);
    let mut input = super::super::pack_entities::inputs();
    input.body = "hz_Vertex=vec4(hz_v_pos,1.0); hz_Color=vec4(1.0);".into();
    let mut post = gpu.load(
        files,
        World {
            atlas: None,
            material_maps: None,
            lightmap: color.clone(),
            terrain: None,
            block_ids: &[],
            sprite_rects: &[],
            celestial: None,
            gui_size: SIZE,
            clouds: None,
            weather: false,
            hand: false,
        },
        horizon_shaders::GameInputs {
            entities: Some(input),
            ..Default::default()
        },
    );
    let hud = HudBatch::scratch(SIZE);
    gpu.clear(&color, &depth, 0.);
    let mut rest = Vec::new();
    post.prepare_entities(
        &gpu.device,
        &gpu.queue,
        &vertices,
        &[EntitySpan {
            stage: render_stage("BLOCK_ENTITIES"),
            id: 17,
            ..Default::default()
        }],
        [0.; 4],
        [0.; 4],
        &mut rest,
        None,
        (&[], &[]),
    );
    assert!(rest.is_empty());
    let pixels = gpu.render(
        &mut post,
        &color,
        &depth,
        &fixture_frame(&hud),
        &mut |_, _, _, _, _| {},
    );
    eprintln!(
        "block program colortex1: fill={:?} discarded={:?}",
        pixels[4], pixels[12]
    );
    for row in pixels.as_chunks::<{ SIZE[0] as usize }>().0 {
        assert!(row[..8].iter().all(|p| *p == [255, 0, 0, 255]));
        assert!(row[8..].iter().all(|p| *p == [0, 0, 255, 255]));
    }
}

#[test]
#[ignore = "daily"]
fn authored_material_programs_render_and_legacy_draws_stay_unsplit() {
    let _gpu = crate::gfx::test_gpu::lock();
    let gpu = Gpu::new().expect("an executed adapter is required for this control");
    let mut vertices = Vec::new();
    for (i, layer) in [0, OIT_ENTITY, 0, TRANSLUCENT_PARTICLE_OVERLAY]
        .into_iter()
        .enumerate()
    {
        let x = -1.0 + i as f32 * 0.5;
        for pos in [
            [x, -1.0, 0.0],
            [x + 0.5, -1.0, 0.0],
            [x + 0.5, 1.0, 0.0],
            [x, 1.0, 0.0],
        ] {
            vertices.push(Vertex {
                pos,
                layer: layer | 2 << 16,
                color: 0xffff_ffff,
                ..bytemuck::Zeroable::zeroed()
            });
        }
    }
    let spans = [
        EntitySpan {
            stage: render_stage("BLOCK_ENTITIES"),
            id: 17,
            ..Default::default()
        },
        EntitySpan {
            start: 8,
            stage: render_stage("PARTICLES"),
            ..Default::default()
        },
    ];
    for variants in [false, true] {
        let vertex = "#version 120\nvoid main(){gl_Position=gl_Vertex;}";
        let mut files = vec![
            ("final.vsh".into(), VERTEX.into()),
            ("final.fsh".into(), "#version 120\nuniform sampler2D colortex0; varying vec2 uv; void main(){gl_FragColor=vec4(texture2D(colortex0,uv).rgb,1.0);}".into()),
            ("deferred.vsh".into(), VERTEX.into()),
            ("deferred.fsh".into(), "#version 120\nuniform sampler2D colortex0; varying vec2 uv; void main(){gl_FragData[0]=vec4(texture2D(colortex0,uv).rgb*0.5,1.0);}".into()),
            ("shaders.properties".into(), "particles.ordering=mixed\nseparateEntityDraws=true\nblend.gbuffers_block=off\nblend.gbuffers_particles=off\nblend.gbuffers_block_translucent=SRC_ALPHA ONE_MINUS_SRC_ALPHA ZERO ZERO\nblend.gbuffers_particles_translucent=SRC_ALPHA ONE_MINUS_SRC_ALPHA ZERO ZERO\n".into()),
        ];
        let programs = [
            ("gbuffers_block", "vec4(1.0,0.0,0.0,1.0)"),
            ("gbuffers_particles", "vec4(0.0,0.0,1.0,1.0)"),
            ("gbuffers_block_translucent", "vec4(0.0,1.0,0.0,0.5)"),
            ("gbuffers_particles_translucent", "vec4(1.0,1.0,0.0,0.5)"),
        ];
        for (name, color) in programs.into_iter().take(if variants { 4 } else { 2 }) {
            let expected_id = if name.starts_with("gbuffers_block") {
                17
            } else {
                0
            };
            files.push((format!("{name}.vsh"), vertex.into()));
            files.push((format!("{name}.fsh"), format!("#version 120\nuniform int blockEntityId; void main(){{gl_FragData[0]={color}; if (blockEntityId != {expected_id}) gl_FragData[0]=vec4(1.0);}}")));
        }
        let color = gpu.texture(T::Rgba8Unorm);
        let depth = gpu.texture(T::Depth32Float);
        let mut input = super::super::pack_entities::inputs();
        input.body = "hz_Vertex=vec4(hz_v_pos,1.0); hz_Color=vec4(1.0);".into();
        let mut post = gpu.load(
            files,
            World {
                atlas: None,
                material_maps: None,
                lightmap: color.clone(),
                terrain: None,
                block_ids: &[],
                sprite_rects: &[],
                celestial: None,
                gui_size: SIZE,
                clouds: None,
                weather: false,
                hand: false,
            },
            horizon_shaders::GameInputs {
                entities: Some(input),
                ..Default::default()
            },
        );
        let hud = HudBatch::scratch(SIZE);
        for frame in 0..2 {
            gpu.clear(&color, &depth, 0.0);
            let mut rest = Vec::new();
            post.prepare_entities(
                &gpu.device,
                &gpu.queue,
                &vertices,
                &spans,
                [0.; 4],
                [0.; 4],
                &mut rest,
                None,
                (&[], &[]),
            );
            assert!(rest.is_empty());
            let entities = post.entities.as_ref().unwrap();
            assert_eq!(entities.geometry.draws.len(), if variants { 4 } else { 2 });
            let pixels = gpu.render(
                &mut post,
                &color,
                &depth,
                &fixture_frame(&hud),
                &mut |_, _, _, _, _| {},
            );
            // Early opaque draws are halved by deferred. Late variants blend alpha 1/2
            // over world clear 1/16 halved by deferred, giving 1/64 + color/2.
            let expected = if variants {
                [[128, 0, 0], [4, 132, 4], [0, 0, 128], [132, 132, 4]]
            } else {
                [[128, 0, 0], [128, 0, 0], [0, 0, 255], [0, 0, 255]]
            };
            for (i, rgb) in expected.into_iter().enumerate() {
                let pixel = pixels[(SIZE[1] / 2 * SIZE[0] + i as u32 * 4 + 2) as usize];
                eprintln!(
                    "MATERIAL_ROUTE variants={variants} frame={frame} strip={i} actual={pixel:?} expected={rgb:?}"
                );
                assert!(pixel[..3].iter().zip(rgb).all(|(&a, b)| a.abs_diff(b) <= 2));
            }
        }
    }
}

/// The block outline comes toward the camera before the pack's transform, as in vanilla's
/// rendertype_lines.vsh, so its whole width shows over the face it runs along: an upright edge 4
/// pixels wide in a wall turned a little away. Level with the wall, the half on the near side of
/// the edge would be behind it.
#[test]
fn a_packs_outline_shows_its_whole_width_over_the_face_it_lies_on() {
    outline_is_four_pixels_wide(
        "#version 120\nvarying vec4 c; void main(){gl_Position=ftransform(); c=gl_Color;}",
    );
}

/// The same of a pack that widens the edge itself, by its vertices' numbers as vanilla's shader
/// does (Complementary): each half of the strip on its own side, and no second widening (#29251).
#[test]
fn a_pack_that_widens_the_outline_itself_draws_it_whole() {
    outline_is_four_pixels_wide(
        "#version 130
uniform mat4 modelViewMatrix, projectionMatrix;
uniform float viewWidth, viewHeight;
in vec3 vaPosition, vaNormal;
in vec4 vaColor;
out vec4 c;
vec4 at(vec3 p) {
    return projectionMatrix * vec4((modelViewMatrix * vec4(p, 1.0)).xyz * (255.0 / 256.0), 1.0);
}
void main() {
    vec2 size = vec2(viewWidth, viewHeight);
    vec4 a = at(vaPosition), b = at(vaPosition + vaNormal);
    vec2 along = normalize((b.xy / b.w - a.xy / a.w) * size);
    vec2 side = vec2(-along.y, along.x) * 4.0 / size;
    if (side.x < 0.0) side = -side;
    if (gl_VertexID % 2 != 0) side = -side;
    gl_Position = a + vec4(side * a.w, 0.0, 0.0);
    c = vaColor;
}",
    );
}

fn outline_is_four_pixels_wide(lines: &str) {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(gpu) = Gpu::new() else {
        return;
    };
    const ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    let layouts = [Some(wgpu::VertexBufferLayout {
        array_stride: 12,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    })];
    let transformed =
        "#version 120\nvarying vec4 c; void main(){gl_Position=ftransform(); c=gl_Color;}";
    let coloured = "#version 120\nvarying vec4 c; void main(){gl_FragData[0]=c;}";
    let files = vec![
        ("final.vsh".into(), VERTEX.into()),
        ("final.fsh".into(), "#version 120\nuniform sampler2D colortex0; varying vec2 uv; void main(){gl_FragColor=texture2D(colortex0,uv);}".into()),
        ("gbuffers_terrain.vsh".into(), transformed.into()),
        ("gbuffers_terrain.fsh".into(), coloured.into()),
        ("gbuffers_basic.vsh".into(), lines.into()),
        ("gbuffers_basic.fsh".into(), coloured.into()),
    ];
    let color = gpu.texture(T::Rgba8Unorm);
    let depth = gpu.texture(T::Depth32Float);
    gpu.clear(&color, &depth, 0.);
    let mut post = gpu.load(
        files,
        World {
            atlas: None,
            material_maps: None,
            lightmap: color.clone(),
            terrain: Some(Geometry {
                buffers: &layouts,
                table: None,
                depth_write: true,
                atlas: None,
                material_maps: false,
                ids: None,
                cull: false,
            }),
            block_ids: &[],
            sprite_rects: &[],
            celestial: None,
            gui_size: SIZE,
            clouds: None,
            weather: false,
            hand: false,
        },
        horizon_shaders::GameInputs {
            terrain: Some(horizon_shaders::GbuffersInputs {
                declarations: "layout(location=0)in vec3 fixture_position;\n".into(),
                body: "hz_Vertex=vec4(fixture_position,1.0);hz_Color=vec4(0.0,0.0,1.0,1.0);".into(),
                ..Default::default()
            }),
            lines: Some(super::super::pack_lines::inputs()),
            lines_widened_by_pack: Some(super::super::pack_lines::widened_by_pack()),
            ..Default::default()
        },
    );
    assert!(post.has_lines(), "{:?}", post.notes);
    let buffer = |contents: &[u8]| {
        use wgpu::util::DeviceExt;
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::VERTEX,
            })
    };
    // Looking along +z at a wall 3 blocks away, a hundredth nearer a block to one side.
    let wall = |x: f32, y: f32| [x, y, 3.0 + x * 0.01];
    let corners = [
        wall(-9., -9.),
        wall(9., -9.),
        wall(9., 9.),
        wall(-9., -9.),
        wall(9., 9.),
        wall(-9., 9.),
    ];
    let vertices = buffer(bytemuck::cast_slice(&corners));
    let red = f32::from_bits(0xffff_0000);
    let ([ax, ay, az], [bx, by, bz]) = (wall(0., -9.), wall(0., 9.));
    let edge = [ax, ay, az, bx, by, bz, red, 4.0];
    post.set_lines(Some(Lines {
        edges: buffer(bytemuck::cast_slice(&edge)),
        count: 1,
    }));
    let hud = HudBatch::scratch(SIZE);
    let frame = fixture_frame(&hud);
    let pixels = gpu.render(
        &mut post,
        &color,
        &depth,
        &frame,
        &mut |rp, list, _, _, _| {
            if list == TerrainList::Solid {
                rp.set_vertex_buffer(0, vertices.slice(..));
                rp.draw(0..6, 0..1);
            }
        },
    );
    for row in pixels.as_chunks::<{ SIZE[0] as usize }>().0 {
        let edge: String = row
            .iter()
            .map(|p| match (p[0] > 128, p[2] > 128) {
                (true, _) => 'r',
                (_, true) => 'b',
                _ => '.', // no wall
            })
            .collect();
        assert_eq!(edge, "bbbbbbrrrrbbbbbb");
    }
}
