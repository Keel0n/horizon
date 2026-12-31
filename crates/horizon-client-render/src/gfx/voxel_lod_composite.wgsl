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
    // Forward camera-relative Reverse-Z view-projection. Used only to project
    // world-space ice-ground footprint probes back into the opaque depth map.
    view_proj: mat4x4<f32>,
    // Ice-ground contact AO tuning:
    // x: footprint radius in blocks, y: darkening strength,
    // z: minimum light factor, w: vertical focal length in pixels.
    ice_contact: vec4<f32>,
    // Ice-ground contact AO shape:
    // x: soft occlusion edge in blocks, y: sea-level plane in camera-relative
    // Y (63 - camera Y, worked out in f64), z: minimum ice alpha for the
    // opaque-tile depth write and contact AO, w: active antipodal tap pairs
    // (each pair contributes two opposite samples).
    ice_contact_shape: vec4<f32>,
    // 3D localization and vertical wall-base ice contact AO:
    // x: max occluder height above Y=63 (blocks), y: horizontal 3D reach scale
    // (multiple of radius), z: vertical wall-base AO strength (0 disables),
    // w: vertical wall-base AO height above Y=63 (blocks).
    ice_contact_wall: vec4<f32>,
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
// 1. A dense, wide bilateral kernel keeps the low-frequency biome/tint field
//    smooth (stronger than vanilla Biome Blend, per r8 feedback) while
//    preserving depth edges. Radius now has a screen-space floor and grows
//    with an enlarged world radius, so far LOD cells no longer collapse to a
//    1.5 px kernel. Taps are two concentric rings (8 at 0.5R every 45 deg,
//    16 at R every 22.5 deg): the old 12 taps covered only four directions
//    and read as radial spokes at wide radius. Only water pixels can be a
//    centre or a tap, so ice, glass, lava and land pass through unchanged.
// 2. The wide kernel attenuates the 16x16 water sprite's wave detail, so
//    restore microtexture for water only. The detail is a local 4-neighbour
//    high-pass of the raw translucent buffer, not raw minus the wide
//    bilateral result: the wide residual still contains low-frequency tint
//    steps at coarse voxel boundaries, and boosting it sharpens those into
//    artificial staircases. The pass band is per-channel premultiplied linear
//    RGB: |detail| <= START passes fully, fades smoothly through smoothstep,
//    and is rejected above END. Large one-pixel jumps are tint/biome
//    boundaries, not waves, and get no boost. All four neighbours must be
//    water-tagged at the same depth, so a water/ice or water/land edge is
//    never high-passed. GAIN stays 1.8 in this candidate: after the wider
//    blur the simulated wave contrast is still 0.81..0.87 of raw and the
//    high-pass energy is actually slightly below the r8 HEAD kernel; dropping
//    GAIN to 1.5 would cut wave contrast to ~0.68..0.75 of raw (matte risk).
//    If the GPU pass still shows radial streaks, tune GAIN to 1.5 first.
const WATER_DETAIL_GAIN: f32 = 1.8;
const WATER_DETAIL_PASS_START: vec3<f32> = vec3<f32>(0.0059, 0.0118, 0.0157);
const WATER_DETAIL_PASS_END: vec3<f32> = vec3<f32>(0.0157, 0.0353, 0.0451);
// Restore contrast in the foreground where the bilateral kernel reaches its
// widest radius around the real-chunk boundary. Beyond it, keep the smooth
// low-frequency field: minified LOD water needs no extra grain on mid-distance
// shallows. `dist_world` is the opaque seabed behind the translucent water.
const WATER_DETAIL_NEAR_FULL: f32 = 128.0;
const WATER_DETAIL_NEAR_END: f32 = 148.0;
// Stronger pure-water tint kernel. The old radius was
// clamp(2.5*(height*0.65)/dist, 1.5, 14.0), collapsing to 1.5 px on far water.
// 4.0 world-equivalent radius gives 1.5x..2.1x wider gradients near/mid
// water; screen-relative floor (0.7% height) and cap (2.1% height) make far
// coarse cells blend over ~14 px at 1440p instead of ~2..4 px.
const WATER_BLEND_WORLD_RADIUS: f32 = 4.0;
const WATER_BLEND_MIN_PX: f32 = 5.0;
const WATER_BLEND_MIN_FRAC: f32 = 0.007;
const WATER_BLEND_MAX_PX: f32 = 24.0;
const WATER_BLEND_MAX_FRAC: f32 = 0.021;
// Centre weight is lowered from 2.0 to 1.0 so the rings dominate more of the
// average (12.6 total weight before -> 17.8 now, centre share 15.9% -> 5.6%).
// Inner ring (8 taps) weights sum 8.0; outer ring (16 taps) sum 8.8.
const WATER_BLEND_CENTER_WEIGHT: f32 = 1.0;
const WATER_BLEND_INNER_WEIGHT: f32 = 1.0;
const WATER_BLEND_OUTER_WEIGHT: f32 = 0.55;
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

// Contact AO for translucent ice-over-water ground around opaque walls.
//
// For a ground pixel, take the world-space disk of radius R (~1.05 blocks) on
// the sea-level plane Y=63 around its ground point G. A conservative 24-tap
// guard ring (8 inner at 0.62*R + 16 outer at R + 0.38) skips open-ice pixels
// far from any wall without missing 90-degree corners or 1x1x1 blocks. When an
// occluder is nearby, each tap S on the 128-pair sunflower disk is projected
// through the forward VP and compared with opaque `lod_depth`. For occluded
// taps, reconstruct the 3D camera-relative point P via `inv_view_proj` and
// accept it only when P rises above Y=63, stays within `max_height_blocks`
// above Y=63, and lies locally near G in XZ (`|P.xz - G.xz| <= reach_scale * R`).
// Calibrated r12b defaults: R=1.05, strength=0.50, min_factor=0.55,
// soft_lead=0.08, min_alpha=0.962, wall_strength=0.32, wall_height=1.05:
//
//     occ    = (1/N) * sum_i coverage_i
//     factor = clamp(1 - strength * occ, min_factor, 1)
//
// Opaque LOD draws apply render_params.w = -5e-7 to Reverse-Z. Add it back so
// the world-lead ramp stays valid at overview distances instead of the bias
// eating the whole depth gap beyond ~100 blocks.
const ICE_CONTACT_DEPTH_BIAS: f32 = 5e-7;
// Each base point is paired with its antipode: N pairs give 2N uniform-area
// samples. Antipodal symmetry makes the half-disk contact estimate exactly
// 1/2 for any wall orientation before the depth-lead ramp. The active pair
// count arrives in ice_contact_shape.w; this is only the compile-time ceiling.
// Higher counts shrink the area-quadrature step (strength / (2*N)), which is
// what turns coherent contour bands into a smooth gradient on flat ice.
const ICE_CONTACT_MAX_PAIRS: u32 = 128u;
// Unit-radius sunflower offsets for the 128-pair ceiling, precomputed so the
// per-pixel loop needs no sqrt/cos/sin. For N active pairs take the first N
// entries and scale by sqrt(128/N), which restores sqrt((i+0.5)/N) radii.
const ICE_CONTACT_SUNFLOWER = array<vec2<f32>, 128>(
    vec2<f32>(0.058270459, 0.022600964), vec2<f32>(-0.100863476, 0.039310420), vec2<f32>(0.061735072, -0.125379547), vec2<f32>(0.046347926, 0.158731282),
    vec2<f32>(-0.160329080, -0.097215410), vec2<f32>(0.203297757, -0.040481749), vec2<f32>(-0.133237213, 0.181739085), vec2<f32>(-0.026336571, -0.240624469),
    vec2<f32>(0.193710426, 0.169948583), vec2<f32>(-0.272368341, 0.005851237), vec2<f32>(0.206986553, -0.197959129), vec2<f32>(-0.019785785, 0.299085728),
    vec2<f32>(-0.195419797, -0.243859290), vec2<f32>(0.320936259, 0.049685687), vec2<f32>(-0.280039642, 0.186705782), vec2<f32>(0.083099905, -0.337917380),
    vec2<f32>(0.172287042, 0.314997500), vec2<f32>(-0.349962871, -0.119351325), vec2<f32>(0.348214326, -0.152571404), vec2<f32>(-0.157801341, 0.356990878),
    vec2<f32>(-0.127945716, -0.379191434), vec2<f32>(0.358929916, 0.197833429), vec2<f32>(-0.407455790, 0.098797922), vec2<f32>(0.238845238, -0.355734033),
    vec2<f32>(0.065529101, 0.432564662), vec2<f32>(-0.347392083, -0.280245411), vec2<f32>(0.454109666, -0.028559782), vec2<f32>(-0.321453205, 0.333933507),
    vec2<f32>(0.011667263, -0.471720389), vec2<f32>(0.315431862, 0.361899834), vec2<f32>(-0.485067664, -0.054686485), vec2<f32>(0.401030897, -0.292006797),
    vec2<f32>(-0.100010591, 0.493866512), vec2<f32>(-0.263824855, -0.438309475), vec2<f32>(0.497878726, 0.147132674), vec2<f32>(-0.473219647, 0.231099363),
    vec2<f32>(0.195529146, -0.496915086), vec2<f32>(0.194089558, 0.505270218), vec2<f32>(-0.490837176, -0.244663272), vec2<f32>(0.533998530, -0.153099052),
    vec2<f32>(-0.293989155, 0.479558784), vec2<f32>(-0.108473732, -0.558974239), vec2<f32>(0.463046865, 0.342956048), vec2<f32>(-0.579802979, 0.060599138),
    vec2<f32>(0.391012910, -0.441322053), vec2<f32>(0.009897379, 0.596129845), vec2<f32>(-0.414458710, -0.437613103), vec2<f32>(0.607642619, 0.043176352),
    vec2<f32>(-0.482219188, 0.382584506), vec2<f32>(0.098137648, -0.614074712), vec2<f32>(0.345879533, 0.524307733), vec2<f32>(-0.615207758, -0.154477066),
    vec2<f32>(0.563374077, -0.304574948), vec2<f32>(-0.211664595, 0.610873841), vec2<f32>(-0.258951163, -0.598937013), vec2<f32>(0.600957307, 0.269154352),
    vec2<f32>(-0.630543308, 0.209335583), vec2<f32>(0.326389475, -0.585396157), vec2<f32>(0.156099919, 0.657772047), vec2<f32>(-0.564182978, -0.382807154),
    vec2<f32>(0.680238719, -0.099657088), vec2<f32>(-0.437843760, 0.537365418), vec2<f32>(-0.040457729, -0.697599041), vec2<f32>(0.505046174, 0.490940029),
    vec2<f32>(-0.709552448, -0.021013643), vec2<f32>(0.541546245, -0.467382514), vec2<f32>(-0.084242799, 0.715845235), vec2<f32>(-0.424585302, -0.589127381),
    vec2<f32>(0.716273310, 0.148690267), vec2<f32>(-0.633168150, 0.376917556), vec2<f32>(0.213796037, -0.710684532), vec2<f32>(0.324692532, 0.673177918),
    vec2<f32>(-0.698980612, -0.278984505), vec2<f32>(0.708695443, -0.268271353), vec2<f32>(-0.343669568, 0.681118549), vec2<f32>(-0.208060200, -0.739293381),
    vec2<f32>(0.657111595, 0.407259871), vec2<f32>(-0.764582535, 0.144507081), vec2<f32>(0.469164120, -0.627029727), vec2<f32>(0.078098211, 0.784215799),
    vec2<f32>(-0.590999628, -0.528796454), vec2<f32>(0.797891755, -0.009354028), vec2<f32>(-0.585581794, 0.549204163), vec2<f32>(0.061175130, -0.805357904),
    vec2<f32>(0.501881361, 0.638961149), vec2<f32>(-0.806413489, -0.132913636), vec2<f32>(0.688396821, -0.449322898), vec2<f32>(-0.205265451, 0.800911883),
    vec2<f32>(-0.391872105, -0.733377463), vec2<f32>(0.788762525, 0.277619216), vec2<f32>(-0.773422949, 0.329921494), vec2<f32>(0.349353526, -0.769932376),
    vec2<f32>(0.263909846, 0.808089007), vec2<f32>(-0.744446889, -0.419842327), vec2<f32>(0.836971583, -0.194318859), vec2<f32>(-0.488460408, 0.712390468),
    vec2<f32>(-0.121669397, -0.859710886), vec2<f32>(0.673906423, 0.554588931), vec2<f32>(-0.875995083, 0.046517361), vec2<f32>(0.617620946, -0.629196406),
    vec2<f32>(-0.030550773, 0.885563606), vec2<f32>(-0.578519335, -0.676966860), vec2<f32>(0.888210048, 0.108922731), vec2<f32>(-0.732059799, 0.522189813),
    vec2<f32>(0.187965481, -0.883784605), vec2<f32>(0.460576049, 0.782360820), vec2<f32>(-0.872196060, -0.267030490), vec2<f32>(0.827363930, -0.394097293),
    vec2<f32>(-0.345459180, 0.853413268), vec2<f32>(-0.323220810, -0.866600864), vec2<f32>(0.827466139, 0.422588498), vec2<f32>(-0.899645579, 0.248458412),
    vec2<f32>(0.497756595, -0.794446110), vec2<f32>(0.170362571, 0.926118429), vec2<f32>(-0.754506079, -0.570308536), vec2<f32>(0.945689978, -0.089522152),
    vec2<f32>(-0.639602002, 0.707859823), vec2<f32>(-0.006557794, -0.958084415), vec2<f32>(0.654780878, 0.705012945), vec2<f32>(-0.963082542, -0.077883031),
    vec2<f32>(0.765941126, -0.595600908), vec2<f32>(-0.163131225, 0.960524312), vec2<f32>(-0.530707553, -0.821815516), vec2<f32>(0.950310870, 0.248501508),
    vec2<f32>(-0.872099486, 0.460541786), vec2<f32>(0.333298050, -0.932406113), vec2<f32>(0.385594784, 0.916295756), vec2<f32>(-0.906837710, -0.416820246),
);
// The footprint's major screen radius fades below 2..5 px: no subpixel sparkle
// on distant coastlines.
const ICE_CONTACT_FADE_MIN_PX: f32 = 2.0;
const ICE_CONTACT_FADE_FULL_PX: f32 = 5.0;
// Conservative 24-tap guard offsets (8 inner at 0.62*R interleaved by 11.25 deg
// + 16 outer unit directions scaled by R + 0.38). Any >= 1x1 block corner
// touching radius R spans >= 27.8 deg > 22.5 deg on radius R + 0.38.
const ICE_CONTACT_INNER_8 = array<vec2<f32>, 8>(
    vec2<f32>(0.60808687, 0.12095600),
    vec2<f32>(0.34445354, 0.51551116),
    vec2<f32>(-0.12095600, 0.60808687),
    vec2<f32>(-0.51551116, 0.34445354),
    vec2<f32>(-0.60808687, -0.12095600),
    vec2<f32>(-0.34445354, -0.51551116),
    vec2<f32>(0.12095600, -0.60808687),
    vec2<f32>(0.51551116, -0.34445354),
);
const ICE_CONTACT_UNIT_16 = array<vec2<f32>, 16>(
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.9238795, 0.3826834),
    vec2<f32>(0.7071068, 0.7071068),
    vec2<f32>(0.3826834, 0.9238795),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(-0.3826834, 0.9238795),
    vec2<f32>(-0.7071068, 0.7071068),
    vec2<f32>(-0.9238795, 0.3826834),
    vec2<f32>(-1.0, 0.0),
    vec2<f32>(-0.9238795, -0.3826834),
    vec2<f32>(-0.7071068, -0.7071068),
    vec2<f32>(-0.3826834, -0.9238795),
    vec2<f32>(0.0, -1.0),
    vec2<f32>(0.3826834, -0.9238795),
    vec2<f32>(0.7071068, -0.7071068),
    vec2<f32>(0.9238795, -0.3826834),
);

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var lod_color: texture_2d<f32>;
@group(0) @binding(2) var lod_depth: texture_depth_2d;
@group(0) @binding(3) var bound_depth_tex: texture_depth_2d;
@group(0) @binding(4) var lod_trans: texture_2d<f32>;

// Fast depth-only pre-check: returns true if any opaque surface stands in front
// of any guard sample around G, waking up the full 128-pair sunflower integral.
// Clamps screen coordinates instead of skipping border taps so screen edges can
// never suffer a false-negative miss.
fn ice_contact_guard_probe(sample_rel: vec3<f32>, dim_f: vec2<f32>, max_px: vec2<i32>) -> bool {
    let clip = u.view_proj * vec4<f32>(sample_rel, 1.0);
    if clip.w <= 1e-4 {
        return false;
    }
    let ndc = clip.xyz / clip.w;
    if ndc.z <= 0.0 || ndc.z > 1.0 {
        return false;
    }
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let sp = clamp(vec2<i32>(floor(uv * dim_f)), vec2<i32>(0), max_px);
    let actual = textureLoad(lod_depth, sp, 0);
    return actual > 0.0 && min(actual + ICE_CONTACT_DEPTH_BIAS, 1.0) > ndc.z;
}

fn ice_contact_any_occluder_near(ground_rel: vec3<f32>, r_blocks: f32, dim_f: vec2<f32>) -> bool {
    let max_px = vec2<i32>(dim_f) - vec2<i32>(1);
    for (var i = 0u; i < 8u; i = i + 1u) {
        let off = ICE_CONTACT_INNER_8[i] * r_blocks;
        if ice_contact_guard_probe(ground_rel + vec3<f32>(off.x, 0.0, off.y), dim_f, max_px) {
            return true;
        }
    }
    let r_outer = r_blocks + 0.38;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let off = ICE_CONTACT_UNIT_16[i] * r_outer;
        if ice_contact_guard_probe(ground_rel + vec3<f32>(off.x, 0.0, off.y), dim_f, max_px) {
            return true;
        }
    }
    return false;
}

// Returns the soft, 3D-localized occlusion [0,1] of one ground probe S = G + step_rel.
// Reconstructs the 3D position P of the opaque surface in `lod_depth` so only walls
// rising locally above Y=63 near G contribute (no foreground silhouette halos onto
// distant ice, no flush Y=63 top self-shadowing, and no submerged seabed false hits).
fn ice_contact_tap_hidden(
    ground_rel: vec3<f32>,
    step_rel: vec3<f32>,
    dim_f: vec2<f32>,
) -> f32 {
    let sample_rel = ground_rel + step_rel;
    let clip = u.view_proj * vec4<f32>(sample_rel, 1.0);
    if clip.w <= 1e-4 {
        return 0.0;
    }
    let inv_w = 1.0 / clip.w;
    let ndc = clip.xyz * inv_w;
    if ndc.z <= 0.0 || ndc.z > 1.0 {
        return 0.0;
    }
    // Same NDC -> pixel convention as fs_composite's centre pixel.
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
        return 0.0;
    }
    let max_px = vec2<i32>(dim_f) - vec2<i32>(1);
    let sp = clamp(vec2<i32>(floor(uv * dim_f)), vec2<i32>(0), max_px);
    let actual = textureLoad(lod_depth, sp, 0);
    if actual <= 0.0 {
        return 0.0;
    }
    // `actual` was written by an opaque LOD draw with a constant -5e-7 NDC
    // bias, so add it back before converting the gap to world blocks.
    let actual_z = min(actual + ICE_CONTACT_DEPTH_BIAS, 1.0);
    let depth_gap = actual_z - ndc.z;
    if depth_gap <= 0.0 {
        return 0.0;
    }
    // Reconstruct the exact camera-relative 3D point P on the opaque surface at `sp`.
    let sp_uv = (vec2<f32>(sp) + 0.5) / dim_f;
    let sp_ndc = vec4<f32>(sp_uv.x * 2.0 - 1.0, (1.0 - sp_uv.y) * 2.0 - 1.0, actual_z, 1.0);
    let p_h = u.inv_view_proj * sp_ndc;
    if p_h.w <= 1e-6 {
        return 0.0;
    }
    let p_rel = p_h.xyz / p_h.w;
    // P must rise above the Y=63 ice plane (rejects submerged keels and flush Y=63 tops).
    let p_height = p_rel.y - ground_rel.y;
    if p_height <= 0.015 {
        return 0.0;
    }
    let height_rise = smoothstep(0.015, 0.06, p_height);
    let max_h = max(u.ice_contact_wall.x, 0.3);
    let height_w = 1.0 - smoothstep(max_h * 0.65, max_h, p_height);
    // Local 3D horizontal proximity to G eliminates foreground silhouette halos.
    let r_blocks = max(u.ice_contact.x, 1e-3);
    let reach_max = max(u.ice_contact_wall.y, 0.9) * r_blocks;
    let reach_start = min(0.78 * r_blocks, reach_max - 0.05);
    let horiz_dist = length(p_rel.xz - ground_rel.xz);
    let range_w = 1.0 - smoothstep(reach_start, reach_max, horiz_dist);
    // Reverse-Z ray-aligned depth lead antialiases the exact wall-floor seam
    // without introducing a 0.5-pixel lateral floor at medium distances.
    let world_lead = (depth_gap / max(ndc.z, 1e-7)) * max(clip.w, 0.05);
    let lead_w = smoothstep(0.0, max(u.ice_contact_shape.x, 1e-3), world_lead);
    return lead_w * height_rise * height_w * range_w;
}

// Vertical wall-base contact AO for opaque cardinal walls standing directly on
// the sea-level translucent ice sheet (Y=63). Phase 7 SSAO only sees opaque
// seabed depth, leaving the lower 1 block of iceberg walls unshaded against ice.
fn ice_wall_base_factor(
    px: vec2<i32>,
    d: f32,
    opaque_a: f32,
    approx_y: f32,
    dist_w: f32,
    dim: vec2<i32>,
) -> f32 {
    if u.ice_contact_wall.z <= 0.0
        || u.ice_contact_wall.w <= 0.0
        || u.ice_contact.w <= 0.0
        || u.ice_contact_shape.y >= -0.05
    {
        return 1.0;
    }
    let opaque_meta = u32(round(clamp(opaque_a, 0.0, 1.0) * 255.0));
    let face = opaque_meta & 7u;
    let has_ao = ((opaque_meta >> 6u) & 1u) != 0u;
    if !has_ao || face < 2u || face > 5u {
        return 1.0;
    }
    let plane_y = u.ice_contact_shape.y;
    let wall_max_h = u.ice_contact_wall.w;
    if approx_y - plane_y < -0.15 || approx_y - plane_y > wall_max_h + 0.15 {
        return 1.0;
    }
    let dim_f = max(u.misc.yz, vec2<f32>(1.0));
    let uv0 = (vec2<f32>(px) + 0.5) / dim_f;
    let unbiased_d = min(d + ICE_CONTACT_DEPTH_BIAS, 1.0);
    let ndc0 = vec4<f32>(uv0.x * 2.0 - 1.0, (1.0 - uv0.y) * 2.0 - 1.0, unbiased_d, 1.0);
    let w_h = u.inv_view_proj * ndc0;
    if w_h.w <= 1e-6 {
        return 1.0;
    }
    let w_rel = w_h.xyz / w_h.w;
    let wall_h = w_rel.y - plane_y;
    if wall_h < -0.02 || wall_h >= wall_max_h {
        return 1.0;
    }
    let r_px = max(u.ice_contact.x, 0.5) * u.ice_contact.w / max(dist_w, 0.1);
    let size_w = smoothstep(ICE_CONTACT_FADE_MIN_PX, ICE_CONTACT_FADE_FULL_PX, r_px);
    if size_w <= 0.001 {
        return 1.0;
    }

    var n_xz = vec2<f32>(0.0, 0.0);
    var t_xz = vec2<f32>(0.0, 0.0);
    switch face {
        case 2u: { n_xz = vec2<f32>(0.0, -1.0); t_xz = vec2<f32>(1.0, 0.0); }
        case 3u: { n_xz = vec2<f32>(0.0, 1.0);  t_xz = vec2<f32>(1.0, 0.0); }
        case 4u: { n_xz = vec2<f32>(-1.0, 0.0); t_xz = vec2<f32>(0.0, 1.0); }
        default: { n_xz = vec2<f32>(1.0, 0.0);  t_xz = vec2<f32>(0.0, 1.0); }
    }
    let base_rel = vec3<f32>(w_rel.x, plane_y, w_rel.z);
    let probe_nt = array<vec2<f32>, 6>(
        vec2<f32>(0.25, 0.0),
        vec2<f32>(0.55, 0.0),
        vec2<f32>(0.35, 0.45),
        vec2<f32>(0.35, -0.45),
        vec2<f32>(0.30, 0.85),
        vec2<f32>(0.30, -0.85),
    );
    let max_px = dim - vec2<i32>(1);
    var sum_w = 0.0;
    var sum_ice = 0.0;
    for (var i = 0u; i < 6u; i = i + 1u) {
        let nt = probe_nt[i];
        let off_xz = n_xz * nt.x + t_xz * nt.y;
        let pr = base_rel + vec3<f32>(off_xz.x, 0.0, off_xz.y);
        let clip_p = u.view_proj * vec4<f32>(pr, 1.0);
        if clip_p.w <= 1e-4 {
            continue;
        }
        let ndc_p = clip_p.xyz / clip_p.w;
        if ndc_p.z <= 0.0 || ndc_p.z > 1.0 {
            continue;
        }
        let uv_p = vec2<f32>(ndc_p.x * 0.5 + 0.5, 0.5 - ndc_p.y * 0.5);
        if uv_p.x <= 0.0 || uv_p.x >= 1.0 || uv_p.y <= 0.0 || uv_p.y >= 1.0 {
            continue;
        }
        let bx = min(smoothstep(0.0, 0.04, uv_p.x), smoothstep(1.0, 0.96, uv_p.x));
        let by = min(smoothstep(0.0, 0.04, uv_p.y), smoothstep(1.0, 0.96, uv_p.y));
        let bw = bx * by;
        if bw <= 0.001 {
            continue;
        }
        let sp = clamp(vec2<i32>(floor(uv_p * dim_f)), vec2<i32>(0), max_px);
        let t_p = textureLoad(lod_trans, sp, 0);
        let d_p = textureLoad(lod_depth, sp, 0);
        let is_ice = !is_water_tag(t_p.a)
            && t_p.a > u.ice_contact_shape.z
            && (ndc_p.z + 2e-5 >= d_p);
        sum_w = sum_w + bw;
        if is_ice {
            sum_ice = sum_ice + bw;
        }
    }
    let presence = sum_ice / max(sum_w, 0.25);
    let t_h = clamp(wall_h / max(wall_max_h, 1e-3), 0.0, 1.0);
    let v_ramp = pow(1.0 - t_h, 1.35);
    return clamp(1.0 - u.ice_contact_wall.z * presence * v_ramp * size_w, u.ice_contact.z, 1.0);
}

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
        } else if (is_water_tag(trans_c.a) || u.debug_params.x != 0u) && u.ice_contact_shape.y < -0.5 {
            // Pure ocean water over a wide missing-seabed trench (> 10 px):
            // reconstruct sea-level depth from the downward camera ray so oceans
            // never punch bright sky holes while keeping horizon edges rejected.
            let uv_s = (vec2<f32>(px) + 0.5) / max(u.misc.yz, vec2<f32>(1.0));
            let p_h = u.inv_view_proj
                * vec4<f32>(uv_s.x * 2.0 - 1.0, (1.0 - uv_s.y) * 2.0 - 1.0, 0.5, 1.0);
            let ray_rel = p_h.xyz / max(p_h.w, 1e-6);
            if ray_rel.y < -1e-3 {
                let t_sea = u.ice_contact_shape.y / ray_rel.y;
                if t_sea > 0.0 {
                    let sea_rel = ray_rel * t_sea;
                    let max_r = max(u.fog_params.w, u.fog_params.z + 1.0);
                    if length(sea_rel.xz) < max_r {
                        let clip_s = u.view_proj * vec4<f32>(sea_rel, 1.0);
                        if clip_s.w > 1e-4 {
                            let sea_d = clip_s.z / clip_s.w;
                            if sea_d > 0.0 && sea_d <= 1.0 {
                                eff_d = sea_d;
                                underwater_gap = true;
                            }
                        }
                    }
                }
            }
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
    var world_rel_y = 0.0;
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
        world_rel_y = world_rel.y;
        dist_world = max(length(world_rel), 1.0);
        // Horizontal XZ distance matches voxel_lod_traverse.wgsl so high-altitude
        // views (e.g. Y = 10000) never fade out or haze-wash terrain directly underfoot.
        // For dense special fog (underground caves / underwater / blindness, where
        // `fog_color.a > 0.95`), use 3D spherical distance so sunlit surface terrain
        // high above a cave ceiling is fully fogged into cave darkness.
        let dist_xz = length(world_rel.xz);
        let fog_dist = select(dist_xz, dist_world, u.fog_color.a > 0.95);
        fade = 1.0 - smoothstep(fade_start, fade_end, dist_xz);
        if u.misc.x > 0.5 {
            env_f = clamp((fog_dist - env_start) / (env_end - env_start), 0.0, 1.0);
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
    // per-voxel biome boundaries blend into a wider, smoother tint gradient.
    // Only water-tagged texels can be averaged or contribute taps; the
    // opaque-seabed depth gate still rejects taps across seabed steps and
    // water edges. Stronger dense-ring kernel: see constants above.
    var blurred_trans = trans_c;
    if is_pure_water && eff_d > 0.0 {
        let screen_h = max(u.misc.z, 1.0);
        let r_min = max(WATER_BLEND_MIN_PX, screen_h * WATER_BLEND_MIN_FRAC);
        let r_max = max(WATER_BLEND_MAX_PX, screen_h * WATER_BLEND_MAX_FRAC);
        let r_px = clamp(
            WATER_BLEND_WORLD_RADIUS * (screen_h * 0.65) / dist_world,
            r_min,
            r_max,
        );
        let max_px = dim - vec2<i32>(1);
        let d_tol = eff_d * 0.14;
        var sum_c = trans_c * WATER_BLEND_CENTER_WEIGHT;
        var sum_w = WATER_BLEND_CENTER_WEIGHT;
        // Two dense concentric rings. Angles are measured from +X, matching
        // the screen-space pixel offsets multiplied by r_px below.
        let offsets = array<vec2<f32>, 24>(
            // Inner ring, radius 0.5R, every 45 degrees (8 taps).
            vec2<f32>(0.5, 0.0),
            vec2<f32>(0.353553, 0.353553),
            vec2<f32>(0.0, 0.5),
            vec2<f32>(-0.353553, 0.353553),
            vec2<f32>(-0.5, 0.0),
            vec2<f32>(-0.353553, -0.353553),
            vec2<f32>(0.0, -0.5),
            vec2<f32>(0.353553, -0.353553),
            // Outer ring, radius R, every 22.5 degrees (16 taps).
            vec2<f32>(1.0, 0.0),
            vec2<f32>(0.923880, 0.382683),
            vec2<f32>(0.707107, 0.707107),
            vec2<f32>(0.382683, 0.923880),
            vec2<f32>(0.0, 1.0),
            vec2<f32>(-0.382683, 0.923880),
            vec2<f32>(-0.707107, 0.707107),
            vec2<f32>(-0.923880, 0.382683),
            vec2<f32>(-1.0, 0.0),
            vec2<f32>(-0.923880, -0.382683),
            vec2<f32>(-0.707107, -0.707107),
            vec2<f32>(-0.382683, -0.923880),
            vec2<f32>(0.0, -1.0),
            vec2<f32>(0.382683, -0.923880),
            vec2<f32>(0.707107, -0.707107),
            vec2<f32>(0.923880, -0.382683),
        );
        for (var i = 0u; i < 24u; i = i + 1u) {
            let n_px = clamp(px + vec2<i32>(round(offsets[i] * r_px)), vec2<i32>(0), max_px);
            let n_t = textureLoad(lod_trans, n_px, 0);
            if !is_water_tag(n_t.a) {
                continue;
            }
            let n_d = textureLoad(lod_depth, n_px, 0);
            if n_d <= 0.0 || abs(n_d - eff_d) > d_tol {
                continue;
            }
            let spatial_w = select(WATER_BLEND_OUTER_WEIGHT, WATER_BLEND_INNER_WEIGHT, i < 8u);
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

    // Sea-level translucent ice is nearly opaque, so it both occludes what is
    // behind it and casts contact AO onto itself. Both single-layer ice over a
    // submerged opaque keel (247/255 ~= 0.969) and ice over water (~253/255)
    // pass the alpha threshold (0.962), while 1-layer water (180/255), 2-layer
    // water (233/255), stained glass and portals stay below it.
    //
    // Its surface depth is reconstructed from the Y=63 ice top. The composite
    // writes that depth to the scene buffer so particles below the ice (e.g.
    // vanilla underwater ambient particles) are depth-rejected instead of
    // showing through the near-opaque LOD sheet.
    var ice_ground_depth = 0.0;
    if has_trans
        && !is_pure_water
        && !underwater_gap
        && !debug_level_colors
        && trans_c.a > u.ice_contact_shape.z
        && u.ice_contact.w > 0.0
    {
        let plane_y = u.ice_contact_shape.y;
        // Camera must be safely above the ice plane; the ray must hit it.
        if plane_y < -0.05 {
            let uv0 = (vec2<f32>(px) + 0.5) / max(u.misc.yz, vec2<f32>(1.0));
            let ndc0 = vec4<f32>(uv0.x * 2.0 - 1.0, (1.0 - uv0.y) * 2.0 - 1.0, 0.5, 1.0);
            let ray_h = u.inv_view_proj * ndc0;
            let ray_raw = ray_h.xyz / max(ray_h.w, 1e-6);
            let ray_dir = ray_raw / max(length(ray_raw), 1e-6);
            if ray_dir.y < -1e-4 {
                let hit_t = plane_y / ray_dir.y;
                if hit_t > 0.0 {
                    // G is the true ground point on Y=63, camera-relative.
                    let ground_rel = ray_dir * hit_t;
                    let clip_g = u.view_proj * vec4<f32>(ground_rel, 1.0);
                    let view_z_g = max(clip_g.w, 0.05);
                    let ground_depth = clip_g.z / view_z_g;
                    // Ground consistency: the ice top must be in front of the
                    // opaque surface seen through it (the seabed). This rejects
                    // translucent wall faces with an opaque core in front of
                    // their y=63 ray hit; free-standing ice over open water is
                    // still protected only by the alpha gate (same as r10).
                    let ground_is_ice_top = clip_g.w > 0.0 && ground_depth >= eff_d;
                    if ground_is_ice_top && ground_depth > 0.0 {
                        ice_ground_depth = ground_depth;
                        // Multiply only premultiplied RGB; alpha and straight
                        // colour ratio are unchanged.
                        if u.ice_contact.x > 0.0 && u.ice_contact.y > 0.0 {
                            let pair_count = clamp(
                                u.ice_contact_shape.w,
                                1.0,
                                f32(ICE_CONTACT_MAX_PAIRS),
                            );
                            // Major projected footprint radius in pixels.
                            let r_px = u.ice_contact.x * u.ice_contact.w / view_z_g;
                            let size_w = smoothstep(
                                ICE_CONTACT_FADE_MIN_PX,
                                ICE_CONTACT_FADE_FULL_PX,
                                r_px,
                            );
                            if size_w > 0.001 {
                                let dim_f = vec2<f32>(dim);
                                if ice_contact_any_occluder_near(ground_rel, u.ice_contact.x, dim_f) {
                                    var hidden = 0.0;
                                    let pair_scale =
                                        u.ice_contact.x * sqrt(f32(ICE_CONTACT_MAX_PAIRS) / pair_count);
                                    // Sunflower disk sampling in WORLD XZ: camera-independent
                                    // and independent of screen resolution/FOV. Pair i is
                                    // evaluated at +offset and -offset (antipodal).
                                    for (var i = 0u; i < ICE_CONTACT_MAX_PAIRS; i = i + 1u) {
                                        if f32(i) >= pair_count {
                                            break;
                                        }
                                        let off = ICE_CONTACT_SUNFLOWER[i] * pair_scale;
                                        let step_rel = vec3<f32>(off.x, 0.0, off.y);
                                        hidden = hidden
                                            + ice_contact_tap_hidden(ground_rel, step_rel, dim_f)
                                            + ice_contact_tap_hidden(ground_rel, -step_rel, dim_f);
                                    }
                                    let occ = hidden / (2.0 * pair_count);
                                    let contact_factor = clamp(
                                        1.0 - u.ice_contact.y * occ,
                                        u.ice_contact.z,
                                        1.0,
                                    );
                                    let factor = mix(1.0, contact_factor, size_w);
                                    blended_trans =
                                        vec4<f32>(blended_trans.rgb * factor, blended_trans.a);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Premultiplied-alpha composition: output (rgb * alpha, alpha).
    var acc_rgb = vec3<f32>(0.0);
    var acc_a = 0.0;
    if has_opaque && fade > 0.004 {
        var opaque_base = opaque_c.rgb;
        if !debug_level_colors {
            let wall_factor = ice_wall_base_factor(px, d, opaque_c.a, world_rel_y, dist_world, dim);
            opaque_base = opaque_base * wall_factor;
        }
        let op_rgb = select(opaque_base, mix(opaque_base, u.fog_color.rgb, fog_f), u.misc.x > 0.5);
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
    // Near-opaque ice writes its own surface depth (closer than the opaque
    // seabed seen through it) so later particle/entity passes are occluded.
    let opaque_depth = select(0.0, eff_d, has_opaque || underwater_gap);
    out.depth = select(opaque_depth, ice_ground_depth, ice_ground_depth > 0.0);
    return out;
}
