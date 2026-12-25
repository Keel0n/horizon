// Phase 2 Reverse-Z min-reduction Hi-Z pyramid builder for 3D voxel LOD.
//
// `cs_hiz_seed` (bindings 0..=2): combines near-world opaque depth and Phase 1
// LOD opaque depth into mip 0 (`max(near_z, lod_z)` = front-most occluder in
// Reverse-Z).
// `cs_hiz_reduce` (bindings 3..=4): downsamples `src_mip` -> `dst_mip` (up to
// 7 mips) with conservative Reverse-Z `min`-reduction (handling odd dimensions
// via overlapping border texel taps).
//
// Zero subgroup dependency, zero 64-bit integer usage.

@group(0) @binding(0) var src_depth_a: texture_depth_2d;
@group(0) @binding(1) var src_depth_b: texture_depth_2d;
@group(0) @binding(2) var dst_mip: texture_storage_2d<r32float, write>;

@group(0) @binding(3) var src_hiz: texture_2d<f32>;
@group(0) @binding(4) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn cs_hiz_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = textureDimensions(dst_mip);
    if gid.x >= dst_dim.x || gid.y >= dst_dim.y {
        return;
    }
    let src_dim = textureDimensions(src_depth_a);
    let coord = min(vec2<i32>(gid.xy), vec2<i32>(src_dim) - vec2<i32>(1));
    let near_z = textureLoad(src_depth_a, coord, 0);
    let lod_z = textureLoad(src_depth_b, coord, 0);
    // Reverse-Z: 1.0 is closest, 0.0 is farthest. Front-most occluder is max.
    let combined = max(near_z, lod_z);
    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(combined, 0.0, 0.0, 1.0));
}

fn hiz_clamp(coord: vec2<i32>, max_c: vec2<i32>) -> vec2<i32> {
    return clamp(coord, vec2<i32>(0), max_c);
}

@compute @workgroup_size(8, 8)
fn cs_hiz_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = vec2<i32>(textureDimensions(dst_hiz));
    let p = vec2<i32>(gid.xy);
    if p.x >= dst_dim.x || p.y >= dst_dim.y {
        return;
    }
    let src_dim = vec2<i32>(textureDimensions(src_hiz, 0));
    let max_src = src_dim - vec2<i32>(1);
    let base = p * 2;
    let d00 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(0, 0), max_src), 0).r;
    let d10 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(1, 0), max_src), 0).r;
    let d01 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(0, 1), max_src), 0).r;
    let d11 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(1, 1), max_src), 0).r;
    var m = min(min(d00, d10), min(d01, d11));

    // Conservative extra border taps when source width or height is odd.
    let odd_x = (src_dim.x & 1) != 0;
    let odd_y = (src_dim.y & 1) != 0;
    if odd_x {
        let d20 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(2, 0), max_src), 0).r;
        let d21 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(2, 1), max_src), 0).r;
        m = min(m, min(d20, d21));
    }
    if odd_y {
        let d02 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(0, 2), max_src), 0).r;
        let d12 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(1, 2), max_src), 0).r;
        m = min(m, min(d02, d12));
    }
    if odd_x && odd_y {
        let d22 = textureLoad(src_hiz, hiz_clamp(base + vec2<i32>(2, 2), max_src), 0).r;
        m = min(m, d22);
    }

    textureStore(dst_hiz, p, vec4<f32>(m, 0.0, 0.0, 1.0));
}
