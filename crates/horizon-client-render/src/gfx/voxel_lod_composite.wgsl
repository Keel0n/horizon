// Phase 9 Composite pass for 3D voxel LOD.
//
// Blends the finished LOD buffer (Phase 7 SSAO opaque + Phase 8 back-to-front
// translucent) into the main scene color target with Horizon `WorldLook` /
// environment fog and a smooth 85%..98% distance fade at the far edge of the
// LOD render distance, writing Reverse-Z `lod_depth` with `GreaterEqual` so
// near-world opaque terrain always wins while sky pixels receive LOD depth
// before deferred sky, translucent terrain, clouds, weather, and entities.
//
// Zero 64-bit integer usage.

struct CompositeUniforms {
    // Inverse of camera-relative Reverse-Z view_proj (no absolute world translation).
    inv_view_proj: mat4x4<f32>,
    fog_color: vec4<f32>,
    // x: env_start, y: env_end, z: fade_start (90% rd), w: fade_end (100% rd).
    fog_params: vec4<f32>,
    // x: fog_enabled (1/0), y: width, z: height, w: has_far_2d_lod (1/0).
    misc: vec4<f32>,
    // x: 1 when LOD-level debug colours are active; fog and far fade are
    // bypassed so each level keeps its exact flat colour out to the LOD edge.
    debug_params: vec4<u32>,
}

// WATER-ONLY restoration of the pre-aac21d3707 water smoothing (8366c506d6 /
// e10c3bd0de), with the regressions of that version gated out.
//
// The former screen-space filter ran on every translucent pixel, so it also
// smeared ice/glass and sharpened their layer edges. LOD water is now tagged
// explicitly by `voxel_lod_draw.wgsl` with a fixed alpha sentinel
// (WATER_TAG_ALPHA), and the same shader nudges every non-water translucent
// fragment at least one 8-bit step away from that sentinel. This lets the
// composite recognise a pure, single-layer water surface from the existing
// `lod_trans` buffer alone: no new render target or binding is required.
//
// 1. Bilateral filtering keeps the low-frequency biome/tint field smooth
//    (matching vanilla Biome Blend) while preserving depth edges. Only water
//    pixels can be a centre or a tap, so ice, glass, lava and land pass
//    through unchanged.
// 2. Its wide near-water kernel attenuates the 16x16 water sprite's wave
//    detail, so restore microtexture at vanilla-parity amplitude for water
//    only. The detail is a local 4-neighbour high-pass of the raw translucent
//    buffer, not raw minus the wide bilateral result: the wide residual still
//    contains low-frequency tint steps at coarse voxel boundaries, and
//    boosting it sharpens those into artificial staircases. The pass band is
//    per-channel premultiplied linear RGB: |detail| <= START passes fully,
//    fades smoothly through smoothstep, and is rejected above END. Large
//    one-pixel jumps are tint/biome boundaries, not waves, and get no boost.
//    All four neighbours must be water-tagged at the same depth, so a
//    water/ice or water/land edge is never high-passed.
const WATER_DETAIL_GAIN: f32 = 1.8;
const WATER_DETAIL_PASS_START: vec3<f32> = vec3<f32>(0.0059, 0.0118, 0.0157);
const WATER_DETAIL_PASS_END: vec3<f32> = vec3<f32>(0.0157, 0.0353, 0.0451);
// Restore contrast in the foreground where the bilateral kernel reaches its
// widest radius around the real-chunk boundary. Beyond it, keep the smooth
// low-frequency field: minified LOD water needs no extra grain on mid-distance
// shallows. `dist_world` is the opaque seabed behind the translucent water.
const WATER_DETAIL_NEAR_FULL: f32 = 128.0;
const WATER_DETAIL_NEAR_END: f32 = 148.0;
// Pure single-layer water is written with exactly 180/255 alpha by
// `voxel_lod_draw.wgsl` (the vanilla water_still sprite alpha, so opacity is
// unchanged). Every other translucent fragment is moved off this value before
// blending, so ice (190/255 and other texel alphas), glass, lava, nether portal
// and modded translucents can never match. Mixed layers (water over ice or
// stacked water) blend to an alpha above the sentinel and are deliberately not
// filtered. The epsilon only covers RGBA8 quantization of the premultiplied
// `lod_trans` target; even the nudged values are a full 1/255 away.
const WATER_TAG_ALPHA: f32 = 180.0 / 255.0;
const WATER_TAG_EPS: f32 = 0.75 / 255.0;

fn is_water_tag(a: f32) -> bool {
    return abs(a - WATER_TAG_ALPHA) <= WATER_TAG_EPS;
}

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lod_color: texture_2d<f32>;
@group(0) @binding(2) var lod_depth: texture_depth_2d;
@group(0) @binding(3) var bound_depth_tex: texture_depth_2d;
@group(0) @binding(4) var lod_trans: texture_2d<f32>;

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
    let bound_d = textureLoad(bound_depth_tex, px, 0);

    // Separate opaque and translucent buffers avoid overloading alpha for SSAO metadata.
    let opaque_c = textureLoad(lod_color, px, 0);
    let trans_c = textureLoad(lod_trans, px, 0);

    let in_resident_shell = bound_d < 1.0 && d > bound_d;
    let has_opaque = d > 0.0 && !in_resident_shell && opaque_c.a >= 0.49;

    // If translucent water was drawn over a tiny seabed crack (`d == 0.0`), probe
    // nearby opaque depth so underwater cave cracks are filled with deep-water
    // backing instead of punching bright sky holes through oceans, while still
    // rejecting isolated translucent slivers at the far horizon sky edge.
    var eff_d = d;
    var underwater_gap = false;
    if d <= 0.0 && trans_c.a > 0.001 && !in_resident_shell {
        let d_l = textureLoad(lod_depth, clamp(px + vec2<i32>(-4, 0), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_r = textureLoad(lod_depth, clamp(px + vec2<i32>(4, 0), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_u = textureLoad(lod_depth, clamp(px + vec2<i32>(0, -4), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_d = textureLoad(lod_depth, clamp(px + vec2<i32>(0, 4), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_l2 = textureLoad(lod_depth, clamp(px + vec2<i32>(-10, 0), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_r2 = textureLoad(lod_depth, clamp(px + vec2<i32>(10, 0), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_u2 = textureLoad(lod_depth, clamp(px + vec2<i32>(0, -10), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_d2 = textureLoad(lod_depth, clamp(px + vec2<i32>(0, 10), vec2<i32>(0), dim - vec2<i32>(1)), 0);
        let d_nbr = max(max(max(d_l, d_r), max(d_u, d_d)), max(max(d_l2, d_r2), max(d_u2, d_d2)));
        if d_nbr > 0.0 {
            eff_d = d_nbr;
            underwater_gap = true;
        }
    }

    let has_trans = eff_d > 0.0 && trans_c.a > 0.001 && !in_resident_shell;

    if !has_opaque && !has_trans {
        discard;
    }

    let fade_start = u.fog_params.z;
    let fade_end = max(u.fog_params.w, fade_start + 1.0);
    let env_start = u.fog_params.x;
    let env_end = max(u.fog_params.y, env_start + 1.0);

    var fade = 1.0;
    var env_f = 0.0;
    var dist_world = 64.0;
    let debug_level_colors = u.debug_params.x != 0u;
    // Pure single-layer water only. Everything else (ice, glass, lava, mixed
    // translucent stacks, debug output, underwater gap fill) keeps the raw
    // composite path of HEAD.
    let is_pure_water = has_trans
        && is_water_tag(trans_c.a)
        && !underwater_gap
        && !debug_level_colors;
    if eff_d > 0.0 && !debug_level_colors {
        let uv = (vec2<f32>(px) + 0.5) / max(u.misc.yz, vec2<f32>(1.0));
        let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, eff_d, 1.0);
        let world_h = u.inv_view_proj * ndc;
        let world_rel = world_h.xyz / max(world_h.w, 1e-6);
        dist_world = max(length(world_rel), 1.0);
        // Horizontal XZ distance matches voxel_lod_traverse.wgsl so high-altitude
        // views (e.g. Y = 10000) never fade out or haze-wash terrain directly underfoot.
        let dist_xz = length(world_rel.xz);
        fade = 1.0 - smoothstep(fade_start, fade_end, dist_xz);
        if u.misc.x > 0.5 {
            env_f = clamp((dist_xz - env_start) / (env_end - env_start), 0.0, 1.0);
        }
    }

    // Keep aerial haze strictly unchanged inside 0..85% (where fade == 1.0).
    // When 2.5D LODs extend beyond 3D Voxel LOD (`u.misc.w > 0.5`), crossfade
    // purely by alpha onto the 2.5D terrain behind without injecting a sky-fog seam.
    let fog_f = select(
        max(env_f * u.fog_color.a, 1.0 - fade),
        env_f * u.fog_color.a,
        u.misc.w > 0.5,
    );

    // Depth-aware bilateral screen-space blur on translucent LOD water so sharp
    // per-voxel biome boundaries smoothly blend like vanilla Biome Blend. Only
    // water-tagged texels can be averaged or contribute taps; the opaque-seabed
    // depth gate still rejects taps across seabed steps and water edges.
    var blurred_trans = trans_c;
    if is_pure_water && eff_d > 0.0 {
        let r_px = clamp(2.5 * (u.misc.z * 0.65) / dist_world, 1.5, 14.0);
        let max_px = dim - vec2<i32>(1);
        let d_tol = eff_d * 0.14;
        var sum_c = trans_c * 2.0;
        var sum_w = 2.0;
        let offsets = array<vec2<f32>, 12>(
            vec2<f32>(0.5, 0.0),
            vec2<f32>(-0.5, 0.0),
            vec2<f32>(0.0, 0.5),
            vec2<f32>(0.0, -0.5),
            vec2<f32>(1.0, 0.0),
            vec2<f32>(-1.0, 0.0),
            vec2<f32>(0.0, 1.0),
            vec2<f32>(0.0, -1.0),
            vec2<f32>(0.707, 0.707),
            vec2<f32>(-0.707, 0.707),
            vec2<f32>(0.707, -0.707),
            vec2<f32>(-0.707, -0.707),
        );
        for (var i = 0u; i < 12u; i = i + 1u) {
            let n_px = clamp(px + vec2<i32>(round(offsets[i] * r_px)), vec2<i32>(0), max_px);
            let n_t = textureLoad(lod_trans, n_px, 0);
            if !is_water_tag(n_t.a) {
                continue;
            }
            let n_d = textureLoad(lod_depth, n_px, 0);
            if n_d <= 0.0 || abs(n_d - eff_d) > d_tol {
                continue;
            }
            let spatial_w = select(0.7, 1.25, i < 4u);
            sum_c = sum_c + n_t * spatial_w;
            sum_w = sum_w + spatial_w;
        }
        blurred_trans = sum_c / max(sum_w, 1e-4);
    }

    // Keep the smoothed colour/alpha field for smooth biome blending, then add
    // back bounded microtexture measured against the local 4-neighbour mean.
    // Water only: ice/glass never enter this high-pass, so its edges cannot be
    // sharpened into halos and its layers are never smeared.
    var blended_trans = blurred_trans;
    if is_pure_water && eff_d > 0.0 {
        let hi_px = dim - vec2<i32>(1);
        let p_l = clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), hi_px);
        let p_r = clamp(px + vec2<i32>(1, 0), vec2<i32>(0), hi_px);
        let p_u = clamp(px + vec2<i32>(0, -1), vec2<i32>(0), hi_px);
        let p_d = clamp(px + vec2<i32>(0, 1), vec2<i32>(0), hi_px);
        let t_l = textureLoad(lod_trans, p_l, 0);
        let t_r = textureLoad(lod_trans, p_r, 0);
        let t_u = textureLoad(lod_trans, p_u, 0);
        let t_d = textureLoad(lod_trans, p_d, 0);
        let all_water = is_water_tag(t_l.a)
            && is_water_tag(t_r.a)
            && is_water_tag(t_u.a)
            && is_water_tag(t_d.a);
        let d_tol = eff_d * 0.14;
        let d_l = textureLoad(lod_depth, p_l, 0);
        let d_r = textureLoad(lod_depth, p_r, 0);
        let d_u = textureLoad(lod_depth, p_u, 0);
        let d_d = textureLoad(lod_depth, p_d, 0);
        let same_layer = all_water
            && abs(d_l - eff_d) <= d_tol
            && abs(d_r - eff_d) <= d_tol
            && abs(d_u - eff_d) <= d_tol
            && abs(d_d - eff_d) <= d_tol;
        // Never take a high-pass across a water edge: mixed water/land/sky
        // neighbours would darken the shore silhouette (undershoot fringe).
        // Only interior texels of one translucent water surface are eligible.
        let near_weight = select(
            0.0,
            1.0 - smoothstep(WATER_DETAIL_NEAR_FULL, WATER_DETAIL_NEAR_END, dist_world),
            same_layer,
        );
        if near_weight > 0.001 {
            let local_mean = (t_l.rgb + t_r.rgb + t_u.rgb + t_d.rgb) * 0.25;
            let local_detail = trans_c.rgb - local_mean;
            let keep = vec3<f32>(1.0) - smoothstep(
                WATER_DETAIL_PASS_START,
                WATER_DETAIL_PASS_END,
                abs(local_detail),
            );
            let detail = local_detail * keep * near_weight;
            // Bound the restored wave contrast around the smoothed base. On
            // shallow water over bright sand an unbounded negative high-pass
            // excursion could darken a whole stroke to near black along the
            // shoreline; vanilla waves modulate the surface, they never turn
            // it into an opaque black fringe.
            let restored_rgb = clamp(
                blurred_trans.rgb + detail * WATER_DETAIL_GAIN,
                blurred_trans.rgb * 0.75,
                blurred_trans.rgb * 1.35,
            );
            blended_trans = vec4<f32>(restored_rgb, clamp(blurred_trans.a, 0.0, 1.0));
        }
    }

    // Premultiplied-alpha composition: output (rgb * alpha, alpha).
    var acc_rgb = vec3<f32>(0.0);
    var acc_a = 0.0;
    if has_opaque && fade > 0.004 {
        let op_rgb = select(opaque_c.rgb, mix(opaque_c.rgb, u.fog_color.rgb, fog_f), u.misc.x > 0.5);
        acc_rgb = op_rgb * fade;
        acc_a = fade;
    } else if underwater_gap && fade > 0.004 {
        // Dark deep-water seabed backing prevents bright sky from shining through
        // underwater cave gaps where `lod_depth == 0.0`.
        let t_a0 = clamp(blended_trans.a, 0.0, 1.0);
        let deep_base = (blended_trans.rgb / max(t_a0, 1e-4)) * 0.22;
        let op_rgb = select(deep_base, mix(deep_base, u.fog_color.rgb, fog_f), u.misc.x > 0.5);
        acc_rgb = op_rgb * fade;
        acc_a = fade;
    }
    if has_trans && fade > 0.004 {
        let t_a = clamp(blended_trans.a, 0.0, 1.0);
        let t_straight = blended_trans.rgb / max(t_a, 1e-4);
        let t_rgb = select(t_straight, mix(t_straight, u.fog_color.rgb, fog_f), u.misc.x > 0.5 && eff_d > 0.0);
        let src_a = t_a * fade;
        acc_rgb = t_rgb * src_a + acc_rgb * (1.0 - src_a);
        acc_a = src_a + acc_a * (1.0 - src_a);
    }

    if acc_a <= 0.004 {
        discard;
    }

    var out: FsOut;
    out.color = vec4<f32>(acc_rgb, acc_a);
    out.depth = select(0.0, eff_d, has_opaque || underwater_gap);
    return out;
}
