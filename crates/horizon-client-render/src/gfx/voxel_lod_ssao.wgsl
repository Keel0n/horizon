// Phase 7 Post-Opaque Screen-Space Ambient Occlusion (SSAO) for 3D voxel LOD.
//
// Reads LOD opaque color (alpha packs `face:3 | lod:3 | has_ao:1`) and combined
// Reverse-Z depth (near-world opaque + LOD opaque depth), computes a stochastic
// 12-tap golden-angle contact AO respecting cardinal face normals and LOD scale,
// and writes the raw AO scalar to the scratch storage texture. Phase 7b then
// spatially filters it before multiplying the opaque color.
//
// The 12 taps are intentionally too sparse for a clean per-pixel result: the
// per-pixel rotation decorrelates the residual error, and Phase 7b removes it.
// Do NOT multiply `c.rgb` by this raw, noisy AO here.
//
// Raw output layout (`rgba8unorm` scratch texture):
//   R = AO factor in [0.42, 1.0]
//   G = original SSAO metadata byte (`face | lod<<3 | has_ao<<6 | drawn<<7`)
//   B = 0
//   A = coverage (1 for drawn opaque, 0 for untouched pixels)
//
// Zero subgroup dependency, zero 64-bit integer usage.

struct SsaoUniforms {
    inv_proj: mat4x4<f32>,
    // Camera view matrix (inv_proj * view_proj) used to rotate cardinal face normals into view space.
    view_mat: mat4x4<f32>,
    // x: width, y: height, z: intensity, w: enabled (1/0).
    params: vec4<f32>,
    // x: radius_blocks, y: bias, z: unused, w: unused.
    tuning: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: SsaoUniforms;
@group(0) @binding(1) var lod_color: texture_2d<f32>;
@group(0) @binding(2) var combined_depth: texture_depth_2d;
@group(0) @binding(3) var out_color: texture_storage_2d<rgba8unorm, write>;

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

fn hash12(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

@compute @workgroup_size(8, 8)
fn cs_ssao(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = vec2<i32>(textureDimensions(out_color));
    let px = vec2<i32>(gid.xy);
    if px.x >= dim.x || px.y >= dim.y {
        return;
    }

    let c = textureLoad(lod_color, px, 0);
    let ssao_bits = u32(round(clamp(c.a, 0.0, 1.0) * 255.0));
    let has_ao = (ssao_bits >> 6u) & 1u;
    let d_center = textureLoad(combined_depth, px, 0);

    // Skip empty/untouched pixels (bit 7 = LOD_DRAWN_BIT). Coverage lives in
    // alpha now, so Phase 7b/9 never see the metadata byte as translucency.
    if (ssao_bits & 0x80u) == 0u || d_center <= 0.0 {
        textureStore(out_color, px, vec4<f32>(0.0));
        return;
    }
    let meta_f = f32(ssao_bits) / 255.0;
    if has_ao == 0u || u.params.w < 0.5 {
        textureStore(out_color, px, vec4<f32>(1.0, meta_f, 0.0, 1.0));
        return;
    }

    let lod_level = (ssao_bits >> 3u) & 7u;
    let face = ssao_bits & 7u;
    let inv_dim = vec2<f32>(1.0 / max(u.params.x, 1.0), 1.0 / max(u.params.y, 1.0));
    let uv = (vec2<f32>(px) + 0.5) * inv_dim;
    let p_center = reconstruct_view_pos(uv, d_center);
    // Radial view-space distance avoids wider/darker bands on left & right FOV edges.
    let dist = max(length(p_center), 1.0);
    let radius_scale = u.tuning.x * f32(1u << min(lod_level, 4u));
    let px_radius = clamp((radius_scale / dist) * u.params.y * 0.55, 2.0, 28.0);

    // Golden-angle rotated 12-tap screen-space spiral tuned to match vanilla
    // Minecraft concave block-corner Ambient Occlusion (Smooth Lighting).
    let angle0 = hash12(vec2<f32>(px)) * 6.2831853;
    var occ = 0.0;
    var valid_taps = 0.0;
    // Distance-scaled bias prevents Reverse-Z depth_bias across the live-chunk / LOD
    // boundary from triggering a false dark SSAO crease line on flat terrain.
    let bias = max(u.tuning.y * f32(1u << min(lod_level, 4u)), dist * 0.004);
    let world_n = face_normal(face);
    let view_n_raw = (u.view_mat * vec4<f32>(world_n, 0.0)).xyz;
    let view_n_len = length(view_n_raw);
    let normal_hint = select(vec3<f32>(0.0, 0.0, 1.0), view_n_raw / max(view_n_len, 1e-6), view_n_len > 1e-5);

    for (var i = 0u; i < 12u; i = i + 1u) {
        let frac = (f32(i) + 0.5) / 12.0;
        let ang = angle0 + f32(i) * 2.39996323;
        let r = sqrt(frac) * px_radius;
        let s_px = px + vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * r));
        // Skip out-of-bounds taps instead of clamping to screen edges (prevents
        // shifting dark bands on left/right borders when turning the camera).
        if s_px.x < 0 || s_px.y < 0 || s_px.x >= dim.x || s_px.y >= dim.y {
            continue;
        }
        valid_taps = valid_taps + 1.0;
        let s_depth = textureLoad(combined_depth, s_px, 0);
        if s_depth <= 0.0 {
            continue;
        }
        let s_uv = (vec2<f32>(s_px) + 0.5) * inv_dim;
        let s_pos = reconstruct_view_pos(s_uv, s_depth);
        let delta = s_pos - p_center;
        let delta_len = length(delta);
        if delta_len <= bias || delta_len >= radius_scale * 2.2 {
            continue;
        }
        // Normal-oriented hemisphere check with 0.28 threshold rejects shallow
        // coplanar depth-bias steps while preserving crisp 90-degree corner AO.
        let ndotl = dot(delta / delta_len, normal_hint);
        if ndotl > 0.28 {
            let range_w = 1.0 - smoothstep(radius_scale * 0.35, radius_scale * 2.2, delta_len);
            occ = occ + range_w * pow(ndotl, 0.75);
        }
    }

    let ao_raw = select(0.0, (occ / valid_taps) * u.params.z, valid_taps > 0.0);
    let ao = clamp(1.0 - ao_raw, 0.42, 1.0);
    textureStore(out_color, px, vec4<f32>(ao, meta_f, 0.0, 1.0));
}
