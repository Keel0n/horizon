// Phase 7b: edge-aware spatial denoise of Phase 7 raw voxel-LOD SSAO.
//
// Phase 7 estimates contact AO with only 12 taps rotated by a per-pixel hash.
// On bright snow its residual sampling error shows as salt-and-pepper dark
// pixels along block boundaries. A single spatial pass turns that stochastic
// estimate into a soft contact shadow while rejecting taps across block edges.
//
// The 9x9 Gaussian (sigma 2.25 px, 81 taps) is gated three ways:
// 1. Same face/lod/has_ao metadata, so top/side faces and LOD seams never mix.
// 2. Same plane: the view-space delta must lie in the centre pixel's face plane.
// 3. Local: the delta must stay within one AO radius.
// The filter averages the raw AO scalar, not the shaded RGB, so snow texture
// and lighting detail are left untouched.
//
// Zero subgroup dependency, zero 64-bit integer usage.

struct SsaoUniforms {
    inv_proj: mat4x4<f32>,
    view_mat: mat4x4<f32>,
    params: vec4<f32>,
    tuning: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
// Original Phase 6 LOD colour (still intact: Phase 7 wrote only raw AO to scratch).
@group(0) @binding(1) var lod_color: texture_2d<f32>;
// Phase 7 raw AO scratch (`R = AO`, `G = metadata`, `A = coverage`).
@group(0) @binding(2) var raw_ao: texture_2d<f32>;
@group(0) @binding(3) var combined_depth: texture_depth_2d;
@group(0) @binding(4) var out_color: texture_storage_2d<rgba8unorm, write>;

const FILTER_RADIUS: i32 = 4;
// 1 / (2 * sigma^2) for sigma = 2.25 pixels.
const FILTER_INV_2SIGMA2: f32 = 0.09876543;

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let view = u.inv_proj * ndc;
    return view.xyz / max(view.w, 1e-6);
}

fn face_normal(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 1u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 0.0, -1.0); }
        case 3u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 4u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 5u: { return vec3<f32>(1.0, 0.0, 0.0); }
        default: { return vec3<f32>(0.0, 1.0, 0.0); }
    }
}

fn meta_byte(c: vec4<f32>) -> u32 {
    return u32(round(clamp(c.g, 0.0, 1.0) * 255.0));
}

@compute @workgroup_size(8, 8)
fn cs_ssao_filter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = vec2<i32>(textureDimensions(out_color));
    let px = vec2<i32>(gid.xy);
    if px.x >= dim.x || px.y >= dim.y {
        return;
    }

    let raw_c = textureLoad(raw_ao, px, 0);
    // Coverage was written by Phase 7; untouched/sky pixels stay empty.
    if raw_c.a < 0.5 {
        textureStore(out_color, px, vec4<f32>(0.0));
        return;
    }

    let bits_c = meta_byte(raw_c);
    // Fast bypass when SSAO is disabled (`u.params.w < 0.5`) or on non-AO blocks
    // (debug colours, foliage, cutouts): skip the 9x9 bilateral tap loop entirely.
    if u.params.w < 0.5 || (bits_c & 64u) == 0u {
        let lit_rgb = textureLoad(lod_color, px, 0).rgb;
        textureStore(out_color, px, vec4<f32>(lit_rgb, raw_c.g));
        return;
    }
    // face:3 | lod:3 | has_ao:1. Excluding the drawn bit, identical metadata
    // means the same face orientation, same LOD level, and same AO eligibility.
    let meta_c = bits_c & 0x7Fu;
    let face = bits_c & 7u;
    let lod_level = (bits_c >> 3u) & 7u;

    let p_center = reconstruct_view_pos((vec2<f32>(px) + 0.5) / vec2<f32>(dim), textureLoad(combined_depth, px, 0));
    let radius_scale = u.tuning.x * f32(1u << min(lod_level, 4u));
    let world_n = face_normal(face);
    let view_n_raw = (u.view_mat * vec4<f32>(world_n, 0.0)).xyz;
    let view_n_len = length(view_n_raw);
    let normal_hint = select(vec3<f32>(0.0, 0.0, 1.0), view_n_raw / max(view_n_len, 1e-6), view_n_len > 1e-5);

    var sum_ao = raw_c.r;
    var sum_w = 1.0;
    for (var dy: i32 = -FILTER_RADIUS; dy <= FILTER_RADIUS; dy = dy + 1) {
        for (var dx: i32 = -FILTER_RADIUS; dx <= FILTER_RADIUS; dx = dx + 1) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let n_px = px + vec2<i32>(dx, dy);
            if n_px.x < 0 || n_px.y < 0 || n_px.x >= dim.x || n_px.y >= dim.y {
                continue;
            }
            let raw_n = textureLoad(raw_ao, n_px, 0);
            if raw_n.a < 0.5 || (meta_byte(raw_n) & 0x7Fu) != meta_c {
                continue;
            }
            let n_depth = textureLoad(combined_depth, n_px, 0);
            if n_depth <= 0.0 {
                continue;
            }
            let p_n = reconstruct_view_pos((vec2<f32>(n_px) + 0.5) / vec2<f32>(dim), n_depth);
            let delta = p_n - p_center;
            let delta_len = length(delta);
            if delta_len > radius_scale {
                continue;
            }
            if delta_len > 1e-6 {
                // Coplanar with the centre face: delta has no significant
                // component along its normal. Reject adjacent faces/back layers.
                let along_n = abs(dot(delta, normal_hint));
                let lateral = sqrt(max(delta_len * delta_len - along_n * along_n, 0.0));
                if along_n > lateral * 0.2 {
                    continue;
                }
            }
            let r2 = f32(dx * dx + dy * dy);
            let w = exp(-r2 * FILTER_INV_2SIGMA2);
            sum_ao = sum_ao + raw_n.r * w;
            sum_w = sum_w + w;
        }
    }

    let lit_rgb = textureLoad(lod_color, px, 0).rgb;
    let ao = clamp(sum_ao / max(sum_w, 1e-6), 0.42, 1.0);
    // Preserve the Phase 1/6 SSAO metadata byte (`face:3 | lod:3 | has_ao:1 | 0x80`,
    // always >= 128/255 > 0.49) in alpha so Phase 9 composite knows the exact face
    // normal and AO eligibility without an extra texture binding.
    textureStore(out_color, px, vec4<f32>(lit_rgb * ao, raw_c.g));
}
