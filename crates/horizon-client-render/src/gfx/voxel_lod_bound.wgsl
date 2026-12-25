// Phase 0 Resident Shell Mask (`BoundRenderer`) for 3D voxel LOD.
//
// Renders the **back faces** of loaded near-chunk column AABBs into
// `bound_depth_tex` (Depth32Float, cleared to 1.0, CompareFunction::Less,
// cull_mode = Front).
//
// Reverse-Z convention (Horizon): 0.0 = far/sky, 1.0 = near plane.
// For any pixel covered by one or more resident chunks along the camera ray,
// `bound_depth_tex` stores the smallest positive `z_back` (the farthest back face
// of the resident shell). Uncovered pixels remain at 1.0.
// In the LOD fragment shader, `if bound_depth < 1.0 && frag_pos.z > bound_depth { discard; }`
// discards overlapping LOD inside/in-front-of resident chunks while keeping
// distant mountains visible behind air-filled resident chunks.
//
// Zero vertex buffers, zero 64-bit integer usage.

struct BoundUniforms {
    // Camera-relative Reverse-Z view-projection matrix (pre-translated by -cam_sub).
    view_proj: mat4x4<f32>,
    // xyz: integer L0 section coordinate floor(cam_world / 32), w: unused.
    cam_sec: vec4<i32>,
    // xyz: fractional offset inside L0 section [0..32), w: unused.
    cam_sub: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: BoundUniforms;
// Each column box: .x = chunk_x, .y = min_y_blocks, .z = chunk_z, .w = max_y_blocks.
@group(0) @binding(1) var<storage, read> columns: array<vec4<i32>>;

// Unit cube vertices [0..1]^3 with outward CCW winding (12 triangles = 36 verts).
fn cube_corner(vertex_index: u32) -> vec3<f32> {
    switch vertex_index {
        // -Y (down)
        case 0u: { return vec3<f32>(0.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(1.0, 0.0, 1.0); }
        case 3u: { return vec3<f32>(0.0, 0.0, 0.0); }
        case 4u: { return vec3<f32>(1.0, 0.0, 1.0); }
        case 5u: { return vec3<f32>(0.0, 0.0, 1.0); }
        // +Y (up)
        case 6u: { return vec3<f32>(0.0, 1.0, 1.0); }
        case 7u: { return vec3<f32>(1.0, 1.0, 1.0); }
        case 8u: { return vec3<f32>(1.0, 1.0, 0.0); }
        case 9u: { return vec3<f32>(0.0, 1.0, 1.0); }
        case 10u: { return vec3<f32>(1.0, 1.0, 0.0); }
        case 11u: { return vec3<f32>(0.0, 1.0, 0.0); }
        // -Z (north)
        case 12u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 13u: { return vec3<f32>(0.0, 0.0, 0.0); }
        case 14u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 15u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 16u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 17u: { return vec3<f32>(1.0, 1.0, 0.0); }
        // +Z (south)
        case 18u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 19u: { return vec3<f32>(1.0, 0.0, 1.0); }
        case 20u: { return vec3<f32>(1.0, 1.0, 1.0); }
        case 21u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 22u: { return vec3<f32>(1.0, 1.0, 1.0); }
        case 23u: { return vec3<f32>(0.0, 1.0, 1.0); }
        // -X (west)
        case 24u: { return vec3<f32>(0.0, 0.0, 0.0); }
        case 25u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 26u: { return vec3<f32>(0.0, 1.0, 1.0); }
        case 27u: { return vec3<f32>(0.0, 0.0, 0.0); }
        case 28u: { return vec3<f32>(0.0, 1.0, 1.0); }
        case 29u: { return vec3<f32>(0.0, 1.0, 0.0); }
        // +X (east)
        case 30u: { return vec3<f32>(1.0, 0.0, 1.0); }
        case 31u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 32u: { return vec3<f32>(1.0, 1.0, 0.0); }
        case 33u: { return vec3<f32>(1.0, 0.0, 1.0); }
        case 34u: { return vec3<f32>(1.0, 1.0, 0.0); }
        default: { return vec3<f32>(1.0, 1.0, 1.0); }
    }
}

@vertex
fn vs_bound(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> @builtin(position) vec4<f32> {
    let col = columns[instance_index];
    // Compute column origin relative to cam_sec * 32 strictly in integer space.
    let cam_origin_blocks = uniforms.cam_sec.xyz * 32;
    let bmin = vec3<f32>(
        f32(col.x * 16 - cam_origin_blocks.x),
        f32(col.y - cam_origin_blocks.y),
        f32(col.z * 16 - cam_origin_blocks.z),
    );
    let bsize = vec3<f32>(16.0, f32(max(col.w - col.y, 16)), 16.0);
    // Slightly inset (0.01 blocks) so near/LOD boundary never fights on exact integer faces.
    let unit = cube_corner(vertex_index);
    let world_rel = bmin + unit * bsize;
    return uniforms.view_proj * vec4<f32>(world_rel, 1.0);
}
