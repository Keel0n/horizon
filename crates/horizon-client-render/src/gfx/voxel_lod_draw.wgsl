// Stage 4 vertex-pulled 3D voxel LOD shader (Spec §8.2 & §8.3).
//
// - Zero vertex buffers; shared static u16 index buffer (0, 1, 2, 2, 1, 3).
// - Camera-relative integer section math: sub-millimeter precision at ±30M blocks.
// - Decodes 8-byte PackedQuad + 64-byte GpuBlockModel + face_data[face]:
//   tight face_bounds (eps = 5e-5), indent_64 plane offset, cardinal shade,
//   lightmap sampling, flat biome_color_buffer LUT tint, and SSAO meta in alpha.
// - Fragment shader splits tile = floor(uv) / local_uv = fract(uv), computes
//   dx/dy BEFORE fract, samples packed Texture2DArray (PerModel or Grid8x4) via
//   `textureSampleGrad`, enforces Reverse-Z Resident Shell Cutout via
//   `bound_depth_tex`, performs mip-0 alpha cutout, and supports full (2) and
//   partial (1, LSB mip-0 alpha) biome tinting.
//
// Zero 64-bit integer usage.

const FACE_EPS: f32 = 5e-5;
// (1 - 1/sqrt(2)) / 2 so each diagonal cross quad has unit width 1.0 instead of sqrt(2).
const CROSS_INSET: f32 = 0.1464466;
const FACE_BIT_ALPHA_CUTOUT: u32 = 1u << 22u;
const FACE_BIT_CUTOUT_IF_MERGED: u32 = 1u << 23u;
const MODEL_FLAG_HAS_TINT: u32 = 1u << 0u;
const MODEL_FLAG_USES_BIOME_LUT: u32 = 1u << 1u;
const MODEL_FLAG_IS_TRANSLUCENT: u32 = 1u << 2u;
const MODEL_FLAG_SHADED_AND_AO: u32 = 1u << 3u;
const MODEL_FLAG_IS_FLUID: u32 = 1u << 4u;
const MODEL_FLAG_IS_ICE_FAMILY: u32 = 1u << 12u;
// Real vanilla water receives sky/specular lift from the animated surface;
// the static baked water impostor lacks that term and reads ~6.5% low at the
// RD boundary. Match the mean luminance of the real surface so the residual
// LOD ocean continues seamlessly instead of outlining the real-chunk square.
const WATER_SHADING_GAIN: f32 = 1.065;
// Ice-family colour recovery. LOD ice loses saturation in the baked atlas mips
// and misses the near-world ambient/AO lift, so packed/blue-ice spires read
// washed-out grey-blue and translucent ice sheets read ~8% dark against real
// chunks. Tune only the final ice-family colour: cardinal face shading stays
// untouched (no flat-shaded overbright bug), snow/water/glass/terrain keep
// their exact current output. Luma Rec.709 weights are applied in display space
// to match the sRGB-ish Rgba8 LOD targets.
// Defaults live in voxel_lod_pipeline.rs and can be overridden at runtime via
// `voxel-lod-ice-tune.txt` beside the executable (hot-reloaded, no rebuild).

fn tune_ice_color(rgb: vec3<f32>, gain: f32, saturation: f32) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let saturated = vec3<f32>(luma) + (rgb - vec3<f32>(luma)) * saturation;
    return clamp(saturated * gain, vec3<f32>(0.0), vec3<f32>(1.0));
}
// Explicit material tag for pure water, consumed by `voxel_lod_composite.wgsl`
// to restrict the low-frequency tint blend and microtexture restore to water.
// 180/255 is the vanilla water_still alpha, so water opacity is unchanged.
// Every non-water translucent fragment is nudged off this value below, so the
// tag cannot rely on other materials happening to use a different alpha.
const WATER_TAG_ALPHA: f32 = 180.0 / 255.0;
// Regular ice is authored at alpha 190/255. Over the dark LOD water top that
// caps the composited blue channel at 190 + 65*(98/255) ~= 215, no straight
// colour gain can reach the opaque-looking real ice albedo (B ~= 255). It also
// lets 25.5% of the underlying water texture bleed through as pale diagonal
// stripes. Keep ice-family translucency for non-fluid ice models but clamp its
// floor near-opaque; the paired tune (1.115 / 0.974) then restores real R/G.
const ICE_TRANSLUCENT_ALPHA_FLOOR: f32 = 247.0 / 255.0;

struct SectionMeta {
    pos_lo: u32,
    pos_hi: u32,
    quad_start: u32,
    aabb_packed: u32,
    counts: array<u32, 4>,
}

// Exact 64-byte GpuBlockModel mirroring horizon-voxel-lod/src/model_bakery.rs.
struct GpuBlockModel {
    face_data: array<u32, 6>,
    flags: u32,
    tint_or_lut_base: u32,
    custom_material_id: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    pad4: u32,
    pad5: u32,
    pad6: u32,
}

struct DrawUniforms {
    // Camera-relative Reverse-Z view-projection matrix (pre-translated by -cam_sub).
    view_proj: mat4x4<f32>,
    // xyz: integer L0 section coord floor(cam_world / 32), w: reserved (0).
    cam_sec_bias: vec4<i32>,
    // x: packing_mode (0 = PerModel 48x32, 1 = Grid8x4 384x128),
    // y: model_count, z: inv_atlas_w, w: inv_atlas_h.
    atlas_params: vec4<f32>,
    // x: tile_u (16/w), y: tile_v (16/h), z: cutout_alpha_ref (0.5), w: depth_bias_f32.
    render_params: vec4<f32>,
    // x: min_cx, y: min_cz, z: width_chunks, w: height_chunks (0 when empty).
    mask_bounds: vec4<i32>,
    // x: 1 when LOD geometry is tinted by its level for debugging; 0 normally.
    debug_params: vec4<u32>,
    // Runtime ice color recovery from voxel-lod-ice-tune.txt:
    // x opaque gain, y opaque saturation, z translucent gain, w translucent saturation.
    ice_tuning: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: DrawUniforms;
@group(0) @binding(1) var<storage, read> quads: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> sections: array<SectionMeta>;
@group(0) @binding(3) var<storage, read> draw_meta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> models: array<GpuBlockModel>;
@group(0) @binding(5) var<storage, read> biome_colors: array<u32>;
@group(0) @binding(6) var model_atlas: texture_2d_array<f32>;
@group(0) @binding(7) var model_sampler: sampler;
@group(0) @binding(8) var bound_depth_tex: texture_depth_2d;
@group(0) @binding(9) var lightmap: texture_2d<f32>;
@group(0) @binding(10) var lightmap_sampler: sampler;
// Eroded interior mask for opaque LOD (keeps boundary opaque fallback behind silhouettes).
@group(0) @binding(11) var<storage, read> chunk_mask: array<u32>;
// Raw mask of every complete real near-world column, including its outer ring.
@group(0) @binding(12) var<storage, read> resident_mask: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // .x = packed flags (cutout | tint_state<<1 | face<<3 | len_m1<<6 | wid_m1<<10 | translucent<<14 | emissive<<15 | has_ao<<16 | lvl<<17 | fluid<<20)
    // .y = model_id
    // .z = packed light_rgb (24b) | ssao_meta (8b)
    // .w = packed tint_rgb (24b) | 0xFF (8b)
    @location(1) @interpolate(flat) inter_data: vec4<u32>,
    // Position relative to `cam_sec_bias * 32` (exact integer section origin, zero i64).
    @location(2) world_rel: vec3<f32>,
}

fn sign_extend_24(v: u32) -> i32 {
    return (bitcast<i32>(v) << 8u) >> 8u;
}

fn sign_extend_8(v: u32) -> i32 {
    return (bitcast<i32>(v) << 24u) >> 24u;
}

fn unpack_section_pos(w0: u32, w1: u32) -> vec4<i32> {
    let x_raw = (w0 >> 4u) & 0x00FFFFFFu;
    let z_lo = (w0 >> 28u) & 0x0Fu;
    let z_hi = w1 & 0x000FFFFFu;
    let z_raw = z_lo | (z_hi << 4u);
    let y_raw = (w1 >> 20u) & 0xFFu;
    let lvl = i32((w1 >> 28u) & 0x0Fu);
    return vec4<i32>(sign_extend_24(x_raw), sign_extend_8(y_raw), sign_extend_24(z_raw), lvl);
}

fn extract_indent(face_data: u32) -> f32 {
    let enc = (face_data >> 16u) & 0x3Fu;
    let steps = select(enc, 64u, enc >= 63u);
    return f32(steps) / 64.0;
}

fn cardinal_shade(face: u32) -> f32 {
    switch face {
        case 1u: { return 1.0; }      // +Y Up
        case 0u: { return 0.5; }      // -Y Down
        case 2u, 3u: { return 0.8; }  // -Z / +Z
        case 4u, 5u: { return 0.6; }  // -X / +X
        default: { return 1.0; }      // Cross vegetation has no directional darkening in vanilla
    }
}

// Deterministic world-space XZ offset in [-0.25, +0.25] matching vanilla offsetType: XZ.
fn cross_xz_offset(wx: i32, wz: i32) -> vec2<f32> {
    var h = u32(wx) * 3129871u ^ (u32(wz) * 116129781u);
    h = h * h * 42317861u + h * 11u;
    let ox = (f32(h & 0xFu) / 15.0 - 0.5) * 0.5;
    let oz = (f32((h >> 8u) & 0xFu) / 15.0 - 0.5) * 0.5;
    return vec2<f32>(ox, oz);
}

fn pack_rgba8(rgb: vec3<f32>, a_byte: u32) -> u32 {
    let r = u32(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    let g = u32(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    let b = u32(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    return r | (g << 8u) | (b << 16u) | ((a_byte & 0xFFu) << 24u);
}

fn unpack_rgba8(packed: u32) -> vec3<f32> {
    let r = f32(packed & 0xFFu) / 255.0;
    let g = f32((packed >> 8u) & 0xFFu) / 255.0;
    let b = f32((packed >> 16u) & 0xFFu) / 255.0;
    return vec3<f32>(r, g, b);
}

fn unpack_rgb_be(packed: u32) -> vec3<f32> {
    let r = f32((packed >> 16u) & 0xFFu) / 255.0;
    let g = f32((packed >> 8u) & 0xFFu) / 255.0;
    let b = f32(packed & 0xFFu) / 255.0;
    return vec3<f32>(r, g, b);
}

// Flat, unlit colours for the debug LOD-level overlay: blue (finest, L0)
// through cyan, green and yellow to red (coarsest, L4).
fn lod_level_debug_rgb(level: u32) -> vec3<f32> {
    switch level {
        case 0u: { return vec3<f32>(0.08, 0.25, 1.0); }
        case 1u: { return vec3<f32>(0.0, 0.85, 1.0); }
        case 2u: { return vec3<f32>(0.10, 0.95, 0.20); }
        case 3u: { return vec3<f32>(1.0, 0.85, 0.05); }
        default: { return vec3<f32>(1.0, 0.08, 0.10); }
    }
}

// Computes corner position (in voxel units inside the section) and tiled UV.
// Uses face_bounds [min_u, max_u, min_v, max_v] expanded by FACE_EPS and
// indent_64 plane offset (+indent for neg faces, 1.0 - indent for pos faces).
fn quad_corner_and_uv(
    origin: vec3<f32>,
    du: f32,
    dv: f32,
    face: u32,
    corner_id: u32,
    bounds: vec4<f32>,
    indent: f32,
) -> array<vec3<f32>, 2> {
    // 2D corner selectors matching static index buffer (0,1,2, 2,1,3) for outward CCW:
    // 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1).
    let cu = f32((corner_id >> 1u) & 1u);
    let cv = f32(corner_id & 1u);

    let min_u = max(bounds.x - FACE_EPS, 0.0);
    let max_u = min(bounds.y + FACE_EPS, 1.0);
    let min_v = max(bounds.z - FACE_EPS, 0.0);
    let max_v = min(bounds.w + FACE_EPS, 1.0);
    let u_span = select(du, 1.0, face >= 6u);
    let v_span = select(dv, 1.0, face >= 6u);
    let u_coord = mix(min_u, max_u + (u_span - 1.0), cu);
    let v_coord = mix(min_v, max_v + (v_span - 1.0), cv);

    var p = origin;
    switch face {
        case 0u: { // -Y (normal -Y, offset +indent)
            p = vec3<f32>(origin.x + u_coord, origin.y + indent, origin.z + (v_span - v_coord));
        }
        case 1u: { // +Y (normal +Y, offset 1.0 - indent)
            p = vec3<f32>(origin.x + u_coord, origin.y + (1.0 - indent), origin.z + v_coord);
        }
        case 2u: { // -Z (normal -Z, offset +indent)
            p = vec3<f32>(origin.x + (u_span - u_coord), origin.y + (v_span - v_coord), origin.z + indent);
        }
        case 3u: { // +Z (normal +Z, offset 1.0 - indent)
            p = vec3<f32>(origin.x + u_coord, origin.y + (v_span - v_coord), origin.z + (1.0 - indent));
        }
        case 4u: { // -X (normal -X, offset +indent)
            p = vec3<f32>(origin.x + indent, origin.y + (v_span - v_coord), origin.z + u_coord);
        }
        case 5u: { // +X (normal +X, offset 1.0 - indent)
            p = vec3<f32>(origin.x + (1.0 - indent), origin.y + (v_span - v_coord), origin.z + (u_span - u_coord));
        }
        case 6u: { // CrossA diagonal (unit width = 1.0 centered at 0.5, 0.5)
            let a = mix(CROSS_INSET, 1.0 - CROSS_INSET, cu);
            p = vec3<f32>(origin.x + a, origin.y + (1.0 - cv), origin.z + a);
        }
        default: { // CrossB diagonal (unit width = 1.0 centered at 0.5, 0.5)
            let a = mix(CROSS_INSET, 1.0 - CROSS_INSET, cu);
            p = vec3<f32>(origin.x + a, origin.y + (1.0 - cv), origin.z + (1.0 - a));
        }
    }
    return array<vec3<f32>, 2>(p, vec3<f32>(u_coord, v_coord, 0.0));
}

// Resolves (model_id, face) into (array_layer, uv_origin_in_layer) matching
// AtlasPacking::face_uv_rect in horizon-voxel-lod/src/model_bakery.rs.
fn atlas_face_origin(model_id: u32, face: u32) -> vec3<f32> {
    let f = min(face, 5u);
    let cx = f32(f % 3u);
    let cy = f32(f / 3u);
    let is_grid = u.atlas_params.x > 0.5;
    if is_grid {
        let layer = f32(model_id >> 5u);
        let slot = model_id & 31u;
        let col = f32(slot & 7u);
        let row = f32(slot >> 3u);
        let ox = (col * 48.0 + cx * 16.0) * u.atlas_params.z;
        let oy = (row * 32.0 + cy * 16.0) * u.atlas_params.w;
        return vec3<f32>(ox, oy, layer);
    } else {
        let ox = (cx * 16.0) * u.atlas_params.z;
        let oy = (cy * 16.0) * u.atlas_params.w;
        return vec3<f32>(ox, oy, f32(model_id));
    }
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VsOut {
    let dmeta = draw_meta[instance_index];
    let sid = dmeta.x;
    let quad_base = dmeta.y;

    // Shared static u16 index buffer (0,1,2, 2,1,3): 4 vertices per quad.
    let local_quad = vertex_index >> 2u;
    let corner_id = vertex_index & 3u;
    let raw_quad = quads[quad_base + local_quad];
    let w0 = raw_quad.x;
    let w1 = raw_quad.y;

    // Unpack 8-byte PackedQuad (spec §6.3).
    let face = w0 & 0x07u;
    let len_m1 = (w0 >> 3u) & 0x0Fu;
    let wid_m1 = (w0 >> 7u) & 0x0Fu;
    let qz = f32((w0 >> 11u) & 0x1Fu);
    let qy = f32((w0 >> 16u) & 0x1Fu);
    let qx = f32((w0 >> 21u) & 0x1Fu);
    let raw_model_id = ((w0 >> 26u) & 0x3Fu) | ((w1 & 0x3FFu) << 6u);
    let biome_id = (w1 >> 14u) & 0x1FFu;
    let sky_light = f32((w1 >> 23u) & 0x0Fu);
    let block_light = f32((w1 >> 27u) & 0x0Fu);

    let model_cap = max(u32(u.atlas_params.y), 1u);
    let model_id = min(raw_model_id, model_cap - 1u);
    let model = models[model_id];
    let face_idx = select(face, 2u, face >= 6u);
    let face_data = model.face_data[face_idx];

    let is_merged = len_m1 > 0u || wid_m1 > 0u;
    let cutout_flag = (face_data & FACE_BIT_ALPHA_CUTOUT) != 0u
        || (is_merged && (face_data & FACE_BIT_CUTOUT_IF_MERGED) != 0u)
        || face >= 6u;
    let tint_state = (face_data >> 24u) & 0x03u;
    let is_translucent = (model.flags & MODEL_FLAG_IS_TRANSLUCENT) != 0u;
    let is_fluid = (model.flags & MODEL_FLAG_IS_FLUID) != 0u;
    let is_ice_family = (model.flags & MODEL_FLAG_IS_ICE_FAMILY) != 0u;
    let has_ao = (model.flags & MODEL_FLAG_SHADED_AND_AO) != 0u;
    let emission = f32((model.flags >> 8u) & 0x0Fu);
    let is_emissive = emission >= 14.0;

    // Camera-relative integer section math (spec §8.2).
    let sec = sections[sid];
    let pos_lvl = unpack_section_pos(sec.pos_lo, sec.pos_hi);
    let lvl = u32(clamp(pos_lvl.w, 0, 4));
    let scale_i = 1 << lvl;
    let scale_f = f32(scale_i);
    let base_sec = vec3<i32>(
        pos_lvl.x * scale_i,
        pos_lvl.y * scale_i,
        pos_lvl.z * scale_i,
    ) - u.cam_sec_bias.xyz;

    // Extract face bounds in [0..1] (inclusive 4-bit endpoints in 1/16 steps).
    // For coarse fluids (L1..L4), keep side walls full-height and scale the
    // 2/16 surface indent into world units (indent / scale_f) so ocean tops
    // stay coplanar instead of stair-stepping 0.5..2.0 blocks across LOD seams.
    let min_u = f32(face_data & 0x0Fu) / 16.0;
    let max_u = f32(((face_data >> 4u) & 0x0Fu) + 1u) / 16.0;
    let min_v = f32((face_data >> 8u) & 0x0Fu) / 16.0;
    let max_v = f32(((face_data >> 12u) & 0x0Fu) + 1u) / 16.0;
    let full_bounds = vec4<f32>(0.0, 1.0, 0.0, 1.0);
    let use_full_bounds = face >= 6u || (is_fluid && lvl > 0u);
    let face_bounds = select(vec4<f32>(min_u, max_u, min_v, max_v), full_bounds, use_full_bounds);
    let raw_indent = select(extract_indent(face_data), 0.0, face >= 6u);
    let indent = select(raw_indent, raw_indent / scale_f, is_fluid && lvl > 0u);

    let du = f32(len_m1 + 1u);
    let dv = f32(wid_m1 + 1u);
    let pos_uv = quad_corner_and_uv(vec3<f32>(qx, qy, qz), du, dv, face, corner_id, face_bounds, indent);
    var local_p = pos_uv[0] * scale_f;
    if face >= 6u && lvl == 0u {
        let wx = pos_lvl.x * 32 + i32((w0 >> 21u) & 0x1Fu);
        let wz = pos_lvl.z * 32 + i32((w0 >> 11u) & 0x1Fu);
        let off = cross_xz_offset(wx, wz);
        local_p.x = local_p.x + off.x;
        local_p.z = local_p.z + off.y;
    }
    var world_rel = local_p + vec3<f32>(base_sec * 32);
    // Coarse (L1..L4) sea-level water/translucent ice is stored in the voxel
    // whose top grid plane is world Y=64 (L1 base 62, L2 60, L3 56, L4 48),
    // while the real/L0 ice slab is [62.0, 63.0] and water [62.0, 62.875].
    // Merely shifting that coarse voxel down one block aligns its top but
    // leaves sides 2..16 blocks tall (L1 [61,63], L2 [59,63], ...) hanging
    // below the waterline as dark glass boxes. Compress only that coarse
    // sea-level layer vertically onto the true one-block slab: bottom at 62,
    // ice top at 63.0, water top at 62.875. Opaque packed/blue ice, glass,
    // terrain and every L0 vertex are untouched.
    let coarse_sea_top_grid = (pos_lvl.y * 32 + i32(qy) + 1) * scale_i;
    let coarse_sea_layer = lvl > 0u
        && is_translucent
        && (is_fluid || is_ice_family)
        && coarse_sea_top_grid == 64;
    if coarse_sea_layer {
        let top_raw_indent = extract_indent(model.face_data[1]);
        let pre_top = 64.0 - top_raw_indent;
        let target_top = 63.0 - top_raw_indent;
        let base_world_y = (f32(pos_lvl.y * 32) + qy) * scale_f;
        let cam_y_origin = f32(u.cam_sec_bias.y * 32);
        // Coarse fluid side walls use full bounds and reach Y=64 while the top
        // face sits at 64-indent; clamp them onto the top plane in world Y before
        // mapping, then return to camera-relative Y (`cam_sec_bias.y * 32`).
        let pre_y = min(world_rel.y + cam_y_origin, pre_top);
        let mapped_world_y =
            62.0 + (pre_y - base_world_y) * ((target_top - 62.0) / (pre_top - base_world_y));
        world_rel.y = mapped_world_y - cam_y_origin;
    }

    var clip = u.view_proj * vec4<f32>(world_rel, 1.0);
    let biased_z = clip.z + u.render_params.w * clip.w;
    // Guard Reverse-Z far/high-altitude fragments (e.g. Y = 10000 / 16384 blocks)
    // so negative depth_bias can never push clip.z <= 0.0 and clip the terrain.
    clip.z = select(biased_z, max(biased_z, clip.z * 0.99), clip.w > 0.0 && clip.z > 0.0);

    // Sample the exact vanilla lightmap texture directly (matching real chunks 1:1
    // so underwater seabed depth attenuation and cave skylight gradients have zero
    // brightness jump across the RD boundary).
    let eff_bl = max(block_light, emission);
    let light_uv = clamp(
        (vec2<f32>(eff_bl, sky_light) + 0.5) / 16.0,
        vec2<f32>(0.5 / 16.0),
        vec2<f32>(15.5 / 16.0),
    );
    let raw_light = select(
        textureSampleLevel(lightmap, lightmap_sampler, light_uv, 0.0).rgb,
        vec3<f32>(1.0),
        is_emissive,
    );
    let lit_rgb = raw_light * cardinal_shade(face);

    // Resolve biome or constant tint color.
    var tint_rgb = vec3<f32>(1.0);
    if (model.flags & MODEL_FLAG_USES_BIOME_LUT) != 0u {
        let lut_len = arrayLength(&biome_colors);
        let lut_idx = min(model.tint_or_lut_base + biome_id, max(lut_len, 1u) - 1u);
        tint_rgb = unpack_rgba8(biome_colors[lut_idx]);
    } else if (model.flags & MODEL_FLAG_HAS_TINT) != 0u {
        tint_rgb = unpack_rgb_be(model.tint_or_lut_base);
    }

    // SSAO metadata packed into opaque alpha: face:3 | lod:3 | has_ao:1 | drawn:1 (0x80).
    let ssao_meta = (face_idx & 7u) | ((lvl & 7u) << 3u) | (select(0u, 1u, has_ao && !is_emissive) << 6u) | 0x80u;
    let flags_packed = select(0u, 1u, cutout_flag)
        | (tint_state << 1u)
        | (face_idx << 3u)
        | (len_m1 << 6u)
        | (wid_m1 << 10u)
        | (select(0u, 1u, is_translucent) << 14u)
        | (select(0u, 1u, is_emissive) << 15u)
        | (select(0u, 1u, has_ao) << 16u)
        | (lvl << 17u)
        | (select(0u, 1u, is_fluid) << 20u)
        | (select(0u, 1u, is_ice_family) << 21u);

    var out: VsOut;
    out.clip_pos = clip;
    out.uv = pos_uv[1].xy;
    out.inter_data = vec4<u32>(
        flags_packed,
        model_id,
        pack_rgba8(lit_rgb, ssao_meta),
        pack_rgba8(tint_rgb, 255u),
    );
    out.world_rel = world_rel;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let flags = in.inter_data.x;
    let use_discard = (flags & 1u) != 0u;
    let tint_state = (flags >> 1u) & 0x03u;
    let face_idx = (flags >> 3u) & 0x07u;
    let max_u_tile = f32((flags >> 6u) & 0x0Fu);
    let max_v_tile = f32((flags >> 10u) & 0x0Fu);
    let is_translucent = ((flags >> 14u) & 1u) != 0u;
    let is_emissive = ((flags >> 15u) & 1u) != 0u;
    let is_fluid = ((flags >> 20u) & 1u) != 0u;
    let is_ice_family = ((flags >> 21u) & 1u) != 0u;
    let model_id = in.inter_data.y;

    // 1. Derivatives MUST be computed BEFORE any discard or fract() for strict
    // WGSL uniformity and artifact-free mipmaps.
    let tile_scale = u.render_params.xy;
    let dx = dpdx(in.uv * tile_scale);
    let dy = dpdy(in.uv * tile_scale);

    // 2. Exact 2D rendered-chunk bitmask cutout (zero i64/u64).
    // Opaque LOD uses the eroded mask so outer boundary columns can still fill
    // opaque gaps behind real silhouettes. Translucent LOD (water surface) uses
    // the un-eroded resident mask: the water plane is closer than the real
    // seabed depth stored in the near depth buffer, so depth alone cannot stop
    // it blending over real water in the outer ring of RD=2 and leaving a
    // visible transition frame. No LOD water is allowed inside any real column.
    if u.mask_bounds.z > 0 && u.mask_bounds.w > 0 {
        let rel_bx = i32(floor(in.world_rel.x));
        let rel_bz = i32(floor(in.world_rel.z));
        let cx = u.cam_sec_bias.x * 2 + (rel_bx >> 4u);
        let cz = u.cam_sec_bias.z * 2 + (rel_bz >> 4u);
        let lx = cx - u.mask_bounds.x;
        let lz = cz - u.mask_bounds.y;
        if lx >= 0 && lz >= 0 && lx < u.mask_bounds.z && lz < u.mask_bounds.w {
            let bit_idx = u32(lz * u.mask_bounds.z + lx);
            let bit = 1u << (bit_idx & 31u);
            if is_translucent {
                if (resident_mask[bit_idx >> 5u] & bit) != 0u {
                    discard;
                }
            } else {
                if (chunk_mask[bit_idx >> 5u] & bit) != 0u {
                    discard;
                }
            }
        }
    }

    // 3. Resident Shell Cutout (Reverse-Z): bound_depth < 1.0 means pixel is
    // covered by a loaded near chunk whose farthest back-face is bound_depth.
    // Any LOD fragment strictly in front of/inside that shell is discarded.
    let px = vec2<i32>(in.clip_pos.xy);
    let b_dim = vec2<i32>(textureDimensions(bound_depth_tex, 0));
    if px.x >= 0 && px.y >= 0 && px.x < b_dim.x && px.y < b_dim.y {
        let bound_depth = textureLoad(bound_depth_tex, px, 0);
        if bound_depth < 1.0 && in.clip_pos.z > bound_depth {
            discard;
        }
    }

    let u_clamped = clamp(in.uv.x, 0.0, max_u_tile + 0.999);
    let v_clamped = clamp(in.uv.y, 0.0, max_v_tile + 0.999);
    let raw_local_uv = fract(vec2<f32>(u_clamped, v_clamped));
    // Mip-aware inset: keep bilinear/trilinear taps strictly inside the 16x16
    // face tile on mip 0..3 so adjacent faces/models in the packed atlas
    // cannot bleed across block boundaries.
    let dx_face = (dx / max(tile_scale, vec2<f32>(1e-6))) * 16.0;
    let dy_face = (dy / max(tile_scale, vec2<f32>(1e-6))) * 16.0;
    let rho = max(length(dx_face), length(dy_face));
    let mip = clamp(log2(max(rho, 1.0)), 0.0, 3.0);
    let inset = clamp(0.5 * exp2(ceil(mip)) / 16.0, 0.5 / 16.0, 0.49);
    let local_uv = clamp(raw_local_uv, vec2<f32>(inset), vec2<f32>(1.0 - inset));
    let origin_layer = atlas_face_origin(model_id, face_idx);
    let tex_pos = origin_layer.xy + local_uv * tile_scale;
    let layer = i32(origin_layer.z);

    // 3. Sample baked impostor Texture2DArray with explicit gradients.
    var texel = textureSampleGrad(model_atlas, model_sampler, tex_pos, layer, dx, dy);

    // 4. Mip-0 alpha cutout & partial-tint LSB check (prevents vanishing foliage).
    // Uses mip-0 0.5-texel inset so cutout silhouettes stay crisp at distance.
    var mip0_alpha = texel.a;
    if use_discard || tint_state == 1u {
        let local_uv_mip0 = clamp(
            raw_local_uv,
            vec2<f32>(0.5 / 16.0),
            vec2<f32>(15.5 / 16.0),
        );
        let tex_pos_mip0 = origin_layer.xy + local_uv_mip0 * tile_scale;
        mip0_alpha = textureSampleLevel(model_atlas, model_sampler, tex_pos_mip0, layer, 0.0).a;
        if use_discard && mip0_alpha <= u.render_params.z {
            discard;
        }
    }

    // 5. Biome/constant tinting: state 2 = full, state 1 = LSB alpha bit on mip 0.
    let tint_rgb = unpack_rgba8(in.inter_data.w);
    if tint_state == 2u {
        texel = vec4<f32>(texel.rgb * tint_rgb, texel.a);
    } else if tint_state == 1u {
        if (u32(round(mip0_alpha * 255.0)) & 1u) == 1u {
            texel = vec4<f32>(texel.rgb * tint_rgb, texel.a);
        }
    }

    let light_packed = in.inter_data.z;
    let light_rgb = unpack_rgba8(light_packed);
    let ssao_meta = (light_packed >> 24u) & 0xFFu;
    let lit_rgb = texel.rgb * light_rgb;

    // Debug LOD-level colours bypass texture/tint/light so only the level
    // decides the hue. Translucent LOD is drawn opaque for an unambiguous map.
    // Opaque keeps bit 7 (LOD drawn) but clears has_ao, so Phase 7 passes the
    // flat colour through and normalizes coverage alpha to 1.0.
    if u.debug_params.x != 0u {
        let lod_level = (flags >> 17u) & 0x7u;
        let debug_rgb = lod_level_debug_rgb(lod_level);
        if is_translucent {
            return vec4<f32>(debug_rgb, 1.0);
        }
        return vec4<f32>(debug_rgb, 128.0 / 255.0);
    }

    let ice_lit_rgb = select(
        select(lit_rgb, tune_ice_color(lit_rgb, u.ice_tuning.x, u.ice_tuning.y), !is_translucent),
        tune_ice_color(lit_rgb, u.ice_tuning.z, u.ice_tuning.w),
        is_ice_family,
    );

    if is_translucent {
        let water_rgb = select(ice_lit_rgb, ice_lit_rgb * WATER_SHADING_GAIN, is_fluid);
        // Water is the only translucent fluid with a full biome tint and no
        // emission (lava is emissive, glass/ice/portal are not fluids).
        let water_tagged = is_fluid && tint_state == 2u && !is_emissive;
        var out_alpha = select(max(texel.a, 0.05), WATER_TAG_ALPHA, water_tagged);
        if is_ice_family && !is_fluid {
            out_alpha = max(out_alpha, ICE_TRANSLUCENT_ALPHA_FLOOR);
        }
        if !water_tagged {
            // Reserve the sentinel: an 8-bit alpha write rounds to WATER_TAG_ALPHA
            // anywhere within half a step, so move non-water values inside a
            // full step to the next 8-bit bucket away from it. Vanilla ice
            // (190/255), stained glass, portal and modded translucents thus
            // never enter the water filter, at a cost of at most 1/255 opacity
            // for a non-water colour already within one step of the sentinel.
            let tag_dist = abs(out_alpha - WATER_TAG_ALPHA);
            if tag_dist < 1.0 / 255.0 {
                out_alpha = WATER_TAG_ALPHA + select(
                    1.0 / 255.0,
                    -1.0 / 255.0,
                    out_alpha >= WATER_TAG_ALPHA,
                );
            }
        }
        return vec4<f32>(water_rgb, out_alpha);
    }
    // Opaque pass writes SSAO metadata into alpha for Phase 7 compute SSAO.
    return vec4<f32>(ice_lit_rgb, f32(ssao_meta) / 255.0);
}
