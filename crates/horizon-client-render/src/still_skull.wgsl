// Still skulls and heads: each distinct mesh's vertices once, three texels a vertex (a `Vertex`'s
// words in order), and one instance per head. Placed as `vs_static_entity` places a section and
// shaded as `vs_entity` shades the same vertices in the entity stream.
@group(2) @binding(0) var skull_meshes: texture_2d<u32>;

fn skull_texel(at: u32) -> vec4<u32> {
    let width = textureDimensions(skull_meshes).x;
    return textureLoad(skull_meshes, vec2<u32>(at % width, at / width), 0);
}

@vertex fn vs_still_skull(@builtin(vertex_index) corner: u32, @location(0) block: vec3<i32>,
    @location(1) mesh: u32, @location(2) block_light: u32) -> Out {
    let at = (mesh + corner) * 3u;
    let a = skull_texel(at);
    let b = skull_texel(at + 1u);
    let c = skull_texel(at + 2u);
    let origin = vec3<f32>(block - static_entity.camera_block.xyz);
    let from_camera = origin + vec3(0.5) - static_entity.camera_fraction.xyz;
    var position = origin + bitcast<vec3<f32>>(a.xyz) - static_entity.camera_fraction.xyz;
    // `BlockEntityRenderer.shouldRender`: within 64 blocks of the block's centre. Past it every
    // corner is one point, which covers no pixel.
    if dot(from_camera, from_camera) > 4096.0 {
        position = vec3(0.0);
    }
    let uv = bitcast<vec2<f32>>(vec2(a.w, b.x));
    // A mesh corner with no light of its own takes the block's; an emissive overlay keeps its.
    let packed = select(b.w, block_light, b.w == 0u);
    let light = vec4(packed & 0xffu, (packed >> 8u) & 0xffu, 0u, 0u);
    var out = entity_vertex(position, uv, b.y & 0xffffu, unorm8x4(b.z), light,
        unpack4x8snorm(c.x));
    out.uv_glint = vec4(uv, bitcast<vec2<f32>>(c.yz));
    out.flat_data.x |= ((b.y >> 16u) & 0xffu) << 17u;
    return out;
}

// The colour as the vertex fetch converts it (terrain.wgsl's `unorm8x4`).
fn unorm8x4(c: u32) -> vec4<f32> {
    return vec4<f32>(vec4(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u, c >> 24u))
        * (1.0 / 255.0);
}
