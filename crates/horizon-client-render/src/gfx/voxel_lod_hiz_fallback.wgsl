// Fallback render-pass Reverse-Z Hi-Z builder for adapters without R32Float
// storage textures (spec §10.2). Zero 64-bit integer usage.

@group(0) @binding(0) var src_depth_a: texture_depth_2d;
@group(0) @binding(1) var src_depth_b: texture_depth_2d;
@group(0) @binding(2) var src_hiz: texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, -y, 0.0, 1.0);
}

@fragment
fn fs_hiz_seed(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let src_dim = vec2<i32>(textureDimensions(src_depth_a));
    let coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0), src_dim - vec2<i32>(1));
    let combined = max(textureLoad(src_depth_a, coord, 0), textureLoad(src_depth_b, coord, 0));
    return vec4<f32>(combined, 0.0, 0.0, 1.0);
}

@fragment
fn fs_hiz_reduce(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let src_dim = vec2<i32>(textureDimensions(src_hiz, 0));
    let max_src = src_dim - vec2<i32>(1);
    let base = vec2<i32>(pos.xy) * 2;
    let d00 = textureLoad(src_hiz, min(base + vec2<i32>(0, 0), max_src), 0).r;
    let d10 = textureLoad(src_hiz, min(base + vec2<i32>(1, 0), max_src), 0).r;
    let d01 = textureLoad(src_hiz, min(base + vec2<i32>(0, 1), max_src), 0).r;
    let d11 = textureLoad(src_hiz, min(base + vec2<i32>(1, 1), max_src), 0).r;
    var m = min(min(d00, d10), min(d01, d11));
    let odd_x = (src_dim.x & 1) != 0;
    let odd_y = (src_dim.y & 1) != 0;
    if odd_x {
        m = min(m, textureLoad(src_hiz, min(base + vec2<i32>(2, 0), max_src), 0).r);
        m = min(m, textureLoad(src_hiz, min(base + vec2<i32>(2, 1), max_src), 0).r);
    }
    if odd_y {
        m = min(m, textureLoad(src_hiz, min(base + vec2<i32>(0, 2), max_src), 0).r);
        m = min(m, textureLoad(src_hiz, min(base + vec2<i32>(1, 2), max_src), 0).r);
    }
    if odd_x && odd_y {
        m = min(m, textureLoad(src_hiz, min(base + vec2<i32>(2, 2), max_src), 0).r);
    }
    return vec4<f32>(m, 0.0, 0.0, 1.0);
}
