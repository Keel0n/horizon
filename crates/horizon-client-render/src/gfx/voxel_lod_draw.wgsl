// 3D voxel LOD vertex and fragment shader.
//
// Decodes compact 8-byte `vec2<u32>` quads directly in the vertex shader (exact
// mirror of `DecodedQuad::corners()` in `horizon-voxel-lod/src/mesh.rs`).
// Reuses Horizon's existing `sprites` texture arrays and `lightmap` with
// explicit-level software anisotropic wrapped sampling for crisp grazing terrain.
//
// Zero SHADER_INT64 usage.

struct Globals {
    view_proj: mat4x4<f32>,
    fog_color: vec4<f32>,
    // x: env start, y: env end, z: render-distance start, w: render-distance end
    fog: vec4<f32>,
}

struct BrickGpuMeta {
    origin_level: vec4<i32>,
    flags: vec4<u32>,
    quad_offsets_lo: vec4<u32>,
    quad_offsets_hi: vec4<u32>,
    quad_counts_lo: vec4<u32>,
    quad_counts_hi: vec4<u32>,
}

struct MaterialEntry {
    // Packed face sprite layers:
    // .x = PosX | (NegX << 16)
    // .y = PosY | (NegY << 16)
    // .z = PosZ | (NegZ << 16)
    // .w = flags (bit0=cutout, bit1=translucent, bit2=tint_grass, bit3=tint_foliage, bit4=tint_water, bit5=emissive)
    faces_flags: vec4<u32>,
    // Base linear/sRGB tint multiplier (rgb in 0..1, a = base alpha)
    tint: vec4<f32>,
}

struct VoxelLodDrawUniforms {
    // xyz: camera world position, w: depth_bias (small negative reversed-Z bias to avoid z-fighting)
    cam_pos: vec4<f32>,
    // x: sprite_split, y: sprite_arrays, z: tex_size (e.g. 16.0), w: log2(tex_size)
    sprite_params: vec4<f32>,
    // x: material_count, y: fog_enabled (1/0), z: cutout_alpha_ref, w: unused
    render_params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var sprites: texture_2d_array<f32>;
@group(0) @binding(2) var sprite_sampler: sampler;
@group(0) @binding(3) var lightmap: texture_2d<f32>;
@group(0) @binding(4) var lightmap_sampler: sampler;
@group(0) @binding(5) var sprites_1: texture_2d_array<f32>;
@group(0) @binding(6) var sprites_2: texture_2d_array<f32>;
@group(0) @binding(7) var sprites_3: texture_2d_array<f32>;
@group(0) @binding(8) var sprites_4: texture_2d_array<f32>;
@group(0) @binding(9) var sprites_5: texture_2d_array<f32>;
@group(0) @binding(10) var sprites_6: texture_2d_array<f32>;
@group(0) @binding(11) var sprites_7: texture_2d_array<f32>;

@group(1) @binding(0) var<storage, read> quads: array<vec2<u32>>;
@group(1) @binding(1) var<storage, read> bricks: array<BrickGpuMeta>;
@group(1) @binding(2) var<storage, read> draw_meta: array<vec4<u32>>;
@group(1) @binding(3) var<storage, read> materials: array<MaterialEntry>;
@group(1) @binding(4) var<uniform> lod_uniforms: VoxelLodDrawUniforms;
// Per-biome_id (0..=255) packed RGB tints: .x = grass, .y = foliage, .z = water, .w = unused.
@group(1) @binding(5) var<storage, read> biome_lut: array<vec4<u32>>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) tiled_uv: vec2<f32>,
    @location(1) @interpolate(flat) layer: u32,
    @location(2) @interpolate(flat) light_uv: vec2<f32>,
    @location(3) @interpolate(flat) face_shade: f32,
    @location(4) @interpolate(flat) flags: u32,
    @location(5) tint: vec4<f32>,
    @location(6) view_dist: f32,
    @location(7) @interpolate(flat) ao: f32,
}

fn unpack_rgb(packed: u32) -> vec3<f32> {
    let r = f32((packed >> 16u) & 0xFFu) / 255.0;
    let g = f32((packed >> 8u) & 0xFFu) / 255.0;
    let b = f32(packed & 0xFFu) / 255.0;
    return vec3<f32>(r, g, b);
}

fn sprite_layer_for_face(mat: MaterialEntry, face: u32) -> u32 {
    // FaceDir order (spec §6.3 / ModelFace): 0=-Y, 1=+Y, 2=-Z, 3=+Z, 4=-X, 5=+X.
    // MaterialEntry stores .x = PosX | (NegX<<16), .y = PosY | (NegY<<16), .z = PosZ | (NegZ<<16).
    switch face {
        case 0u: { return (mat.faces_flags.y >> 16u) & 0xFFFFu; } // -Y
        case 1u: { return mat.faces_flags.y & 0xFFFFu; }         // +Y
        case 2u: { return (mat.faces_flags.z >> 16u) & 0xFFFFu; } // -Z
        case 3u: { return mat.faces_flags.z & 0xFFFFu; }         // +Z
        case 4u: { return (mat.faces_flags.x >> 16u) & 0xFFFFu; } // -X
        case 5u: { return mat.faces_flags.x & 0xFFFFu; }         // +X
        default: { return mat.faces_flags.y & 0xFFFFu; }         // Cross uses top/side sprite
    }
}

fn cardinal_shade(face: u32) -> f32 {
    switch face {
        case 1u: { return 1.0; }      // +Y Up
        case 0u: { return 0.5; }      // -Y Down
        case 2u, 3u: { return 0.8; }  // -Z / +Z
        case 4u, 5u: { return 0.6; }  // -X / +X
        default: { return 0.85; }     // Cross vegetation
    }
}

fn corner_pos(x: f32, y: f32, z: f32, du: f32, dv: f32, face: u32, corner: u32) -> vec3<f32> {
    // Exact mirror of DecodedQuad::corners() in horizon-voxel-lod/src/mesh.rs (outward CCW).
    switch face {
        case 0u: { // -Y
            switch corner {
                case 0u: { return vec3<f32>(x, y, z + dv); }
                case 1u: { return vec3<f32>(x, y, z); }
                case 2u: { return vec3<f32>(x + du, y, z); }
                default: { return vec3<f32>(x + du, y, z + dv); }
            }
        }
        case 1u: { // +Y
            switch corner {
                case 0u: { return vec3<f32>(x, y + 1.0, z); }
                case 1u: { return vec3<f32>(x, y + 1.0, z + dv); }
                case 2u: { return vec3<f32>(x + du, y + 1.0, z + dv); }
                default: { return vec3<f32>(x + du, y + 1.0, z); }
            }
        }
        case 2u: { // -Z
            switch corner {
                case 0u: { return vec3<f32>(x + du, y, z); }
                case 1u: { return vec3<f32>(x, y, z); }
                case 2u: { return vec3<f32>(x, y + dv, z); }
                default: { return vec3<f32>(x + du, y + dv, z); }
            }
        }
        case 3u: { // +Z
            switch corner {
                case 0u: { return vec3<f32>(x, y, z + 1.0); }
                case 1u: { return vec3<f32>(x + du, y, z + 1.0); }
                case 2u: { return vec3<f32>(x + du, y + dv, z + 1.0); }
                default: { return vec3<f32>(x, y + dv, z + 1.0); }
            }
        }
        case 4u: { // -X
            switch corner {
                case 0u: { return vec3<f32>(x, y, z); }
                case 1u: { return vec3<f32>(x, y, z + du); }
                case 2u: { return vec3<f32>(x, y + dv, z + du); }
                default: { return vec3<f32>(x, y + dv, z); }
            }
        }
        case 5u: { // +X
            switch corner {
                case 0u: { return vec3<f32>(x + 1.0, y, z + du); }
                case 1u: { return vec3<f32>(x + 1.0, y, z); }
                case 2u: { return vec3<f32>(x + 1.0, y + dv, z); }
                default: { return vec3<f32>(x + 1.0, y + dv, z + du); }
            }
        }
        case 6u: { // CrossA
            switch corner {
                case 0u: { return vec3<f32>(x, y, z); }
                case 1u: { return vec3<f32>(x + 1.0, y, z + 1.0); }
                case 2u: { return vec3<f32>(x + 1.0, y + 1.0, z + 1.0); }
                default: { return vec3<f32>(x, y + 1.0, z); }
            }
        }
        default: { // CrossB
            switch corner {
                case 0u: { return vec3<f32>(x, y, z + 1.0); }
                case 1u: { return vec3<f32>(x + 1.0, y, z); }
                case 2u: { return vec3<f32>(x + 1.0, y + 1.0, z); }
                default: { return vec3<f32>(x, y + 1.0, z + 1.0); }
            }
        }
    }
}

fn corner_uv(du: f32, dv: f32, scale: f32, corner: u32) -> vec2<f32> {
    let u = du * scale;
    let v = dv * scale;
    switch corner {
        case 0u: { return vec2<f32>(0.0, v); }
        case 1u: { return vec2<f32>(u, v); }
        case 2u: { return vec2<f32>(u, 0.0); }
        default: { return vec2<f32>(0.0, 0.0); }
    }
}

fn sprite_level(uv: vec2<f32>, layer: u32, lod: f32) -> vec4<f32> {
    let split = max(u32(lod_uniforms.sprite_params.x), 1u);
    let arrays = max(u32(lod_uniforms.sprite_params.y), 1u);
    let l = i32(layer % split);
    if arrays == 1u {
        return textureSampleLevel(sprites, sprite_sampler, uv, l, lod);
    }
    switch layer / split {
        case 0u: { return textureSampleLevel(sprites, sprite_sampler, uv, l, lod); }
        case 1u: { return textureSampleLevel(sprites_1, sprite_sampler, uv, l, lod); }
        case 2u: { return textureSampleLevel(sprites_2, sprite_sampler, uv, l, lod); }
        case 3u: { return textureSampleLevel(sprites_3, sprite_sampler, uv, l, lod); }
        case 4u: { return textureSampleLevel(sprites_4, sprite_sampler, uv, l, lod); }
        case 5u: { return textureSampleLevel(sprites_5, sprite_sampler, uv, l, lod); }
        case 6u: { return textureSampleLevel(sprites_6, sprite_sampler, uv, l, lod); }
        default: { return textureSampleLevel(sprites_7, sprite_sampler, uv, l, lod); }
    }
}

// Software anisotropic wrapped sampling using explicit minor-axis mip level
// so tiled greedy quads stay sharp at grazing angles without clamped-sampler streaks.
const MAX_ANISO: f32 = 8.0;

fn sample_wrapped_aniso(tiled_uv: vec2<f32>, layer: u32) -> vec4<f32> {
    let dx = dpdx(tiled_uv);
    let dy = dpdy(tiled_uv);
    let len_x = dot(dx, dx);
    let len_y = dot(dy, dy);
    let major = select(dy, dx, len_x >= len_y);
    let minor_sq = max(min(len_x, len_y), 1e-18);
    let major_sq = max(max(len_x, len_y), 1e-18);
    let ratio = min(sqrt(major_sq / minor_sq), MAX_ANISO);
    let lod = max(0.0, 0.5 * log2(minor_sq) + lod_uniforms.sprite_params.w);

    if ratio <= 1.25 {
        return sprite_level(fract(tiled_uv), layer, lod);
    }

    let taps = clamp(i32(ceil(ratio)), 2, 8);
    let inv_taps = 1.0 / f32(taps);
    var acc = vec4<f32>(0.0);
    for (var i = 0; i < 8; i = i + 1) {
        if i >= taps {
            break;
        }
        let t = (f32(i) + 0.5) * inv_taps - 0.5;
        acc = acc + sprite_level(fract(tiled_uv + major * t), layer, lod);
    }
    return acc * inv_taps;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VsOut {
    let dmeta = draw_meta[instance_index];
    let brick_idx = dmeta.x;
    let quad_offset = dmeta.y;
    let level = dmeta.w;

    let local_quad = vertex_index / 6u;
    let tri_corner = vertex_index % 6u;
    var corner_idx = 0u;
    switch tri_corner {
        case 0u, 5u: { corner_idx = 0u; }
        case 1u: { corner_idx = 1u; }
        case 2u, 3u: { corner_idx = 2u; }
        default: { corner_idx = 3u; }
    }

    let packed = quads[quad_offset + local_quad];
    let w0 = packed.x;
    let w1 = packed.y;

    // Exact spec §6.3 unpack (mirrors decode_quad() in horizon-voxel-lod/src/mesh.rs).
    let face = w0 & 0x07u;
    let du = f32(((w0 >> 3u) & 0x0Fu) + 1u);
    let dv = f32(((w0 >> 7u) & 0x0Fu) + 1u);
    let z = f32((w0 >> 11u) & 0x1Fu);
    let y = f32((w0 >> 16u) & 0x1Fu);
    let x = f32((w0 >> 21u) & 0x1Fu);
    let block_id = ((w0 >> 26u) & 0x3Fu) | ((w1 & 0x3FFu) << 6u);
    let biome_id = ((w1 >> 14u) & 0x1FFu) & 0xFFu;
    let sky_light = f32((w1 >> 23u) & 0x0Fu);
    let block_light = f32((w1 >> 27u) & 0x0Fu);
    let ao_level = 0u;

    let brick = bricks[brick_idx];
    let scale = f32(1u << min(level, 4u));
    let local_pos = corner_pos(x, y, z, du, dv, face, corner_idx) * scale;
    let world_origin = vec3<f32>(
        f32(brick.origin_level.x),
        f32(brick.origin_level.y),
        f32(brick.origin_level.z),
    );
    let rel_pos = (world_origin + local_pos) - lod_uniforms.cam_pos.xyz;

    let mat_count = u32(lod_uniforms.render_params.x);
    let mat_idx = min(block_id, select(0u, mat_count - 1u, mat_count > 0u));
    let mat = materials[mat_idx];
    let flags = mat.faces_flags.w;
    let bt = biome_lut[biome_id];
    var tint = mat.tint;
    if (flags & 4u) != 0u {
        tint = vec4<f32>(tint.rgb * unpack_rgb(bt.x), tint.a);
    } else if (flags & 8u) != 0u {
        tint = vec4<f32>(tint.rgb * unpack_rgb(bt.y), tint.a);
    } else if (flags & 16u) != 0u {
        tint = vec4<f32>(tint.rgb * unpack_rgb(bt.z), tint.a);
    }

    var out: VsOut;
    var clip = globals.view_proj * vec4<f32>(rel_pos, 1.0);
    clip.z = clip.z + lod_uniforms.cam_pos.w * clip.w;
    out.clip_pos = clip;
    // Crossed vegetation quads (face >= 6) must always sample the full sprite once in [0, 1].
    let is_cross = face >= 6u;
    out.tiled_uv = select(
        corner_uv(du, dv, scale, corner_idx),
        corner_uv(1.0, 1.0, 1.0, corner_idx),
        is_cross,
    );
    out.layer = sprite_layer_for_face(mat, face);
    // Lightmap UV maps 0..15 -> clamped texel centers in 16x16 lightmap (matches terrain.wgsl).
    out.light_uv = clamp(
        (vec2<f32>(block_light, sky_light) + 0.5) / 16.0,
        vec2<f32>(0.5 / 16.0),
        vec2<f32>(15.5 / 16.0),
    );
    out.face_shade = cardinal_shade(face);
    out.flags = select(flags, flags | 1u, is_cross);
    out.tint = tint;
    out.view_dist = length(rel_pos);
    // 2-bit quantized AO: 0 -> 1.00, 1 -> 0.88, 2 -> 0.76, 3 -> 0.64.
    out.ao = 1.0 - f32(ao_level) * 0.12;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = sample_wrapped_aniso(in.tiled_uv, in.layer);

    let is_cutout = (in.flags & 1u) != 0u;
    let is_translucent = (in.flags & 2u) != 0u;
    let is_emissive = (in.flags & 32u) != 0u;

    if is_cutout && texel.a < lod_uniforms.render_params.z {
        discard;
    }

    let light = select(
        textureSampleLevel(lightmap, lightmap_sampler, in.light_uv, 0.0).rgb,
        vec3<f32>(1.0),
        is_emissive,
    );

    var rgb = texel.rgb * in.tint.rgb * light * in.face_shade * in.ao;
    var alpha = select(1.0, texel.a * in.tint.a, is_translucent);

    // Apply horizon fog matching the world pass.
    if lod_uniforms.render_params.y > 0.5 {
        let env_start = globals.fog.x;
        let env_end = globals.fog.y;
        let rd_start = globals.fog.z;
        let rd_end = globals.fog.w;
        let env_f = clamp((in.view_dist - env_start) / max(env_end - env_start, 1e-3), 0.0, 1.0);
        let rd_f = clamp((in.view_dist - rd_start) / max(rd_end - rd_start, 1e-3), 0.0, 1.0);
        let fog_f = max(env_f, rd_f) * globals.fog_color.a;
        rgb = mix(rgb, globals.fog_color.rgb, fog_f);
    }

    return vec4<f32>(rgb, alpha);
}
