// Phase 9 Composite pass for 3D voxel LOD.
//
// Blends the finished LOD buffer (Phase 7 SSAO opaque + Phase 8 back-to-front
// translucent) into the main scene color target with Horizon `WorldLook` /
// environment fog and a smooth 90%..100% distance fade at the far edge of the
// LOD render distance, writing Reverse-Z `lod_depth` with `GreaterEqual` so
// near-world opaque terrain always wins while sky pixels receive LOD depth
// before deferred sky, translucent terrain, clouds, weather, and entities.
//
// Zero 64-bit integer usage.

struct CompositeUniforms {
    inv_proj: mat4x4<f32>,
    fog_color: vec4<f32>,
    // x: env_start, y: env_end, z: fade_start (90% rd), w: fade_end (100% rd).
    fog_params: vec4<f32>,
    // x: fog_enabled (1/0), y: width, z: height, w: unused.
    misc: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lod_color: texture_2d<f32>;
@group(0) @binding(2) var lod_depth: texture_depth_2d;
@group(0) @binding(3) var bound_depth_tex: texture_depth_2d;

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vs_composite(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, -y, 0.0, 1.0);
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> FsOut {
    let dim = vec2<i32>(textureDimensions(lod_color, 0));
    let px = clamp(vec2<i32>(pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let d = textureLoad(lod_depth, px, 0);
    if d <= 0.0 {
        discard;
    }

    // Extra safety check against resident near-chunk back-face shell.
    let bound_d = textureLoad(bound_depth_tex, px, 0);
    if bound_d < 1.0 && d > bound_d {
        discard;
    }

    let c = textureLoad(lod_color, px, 0);
    if c.a <= 0.001 {
        discard;
    }
    var rgb = select(c.rgb / max(c.a, 0.05), c.rgb, c.a >= 0.49);

    // Reconstruct camera distance from Reverse-Z depth.
    let uv = (vec2<f32>(px) + 0.5) / max(u.misc.yz, vec2<f32>(1.0));
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, d, 1.0);
    let view = u.inv_proj * ndc;
    let dist = length(view.xyz / max(view.w, 1e-6));

    // Smooth 90%..100% distance fade at the far edge of the LOD horizon.
    let fade_start = u.fog_params.z;
    let fade_end = max(u.fog_params.w, fade_start + 1.0);
    let fade = 1.0 - smoothstep(fade_start, fade_end, dist);
    if fade <= 0.002 {
        discard;
    }

    if u.misc.x > 0.5 {
        let env_start = u.fog_params.x;
        let env_end = max(u.fog_params.y, env_start + 1.0);
        let env_f = clamp((dist - env_start) / (env_end - env_start), 0.0, 1.0);
        let fog_f = max(env_f, 1.0 - fade) * u.fog_color.a;
        rgb = mix(rgb, u.fog_color.rgb, fog_f);
    }

    var out: FsOut;
    let out_alpha = select(c.a * fade, fade, c.a >= 0.49);
    out.color = vec4<f32>(rgb, out_alpha);
    out.depth = d;
    return out;
}
