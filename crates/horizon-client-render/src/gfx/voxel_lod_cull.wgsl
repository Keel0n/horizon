// GPU-driven compute traversal, frustum culling, optional Hi-Z occlusion,
// live-chunk cutout, and per-bucket indirect draw generation for 3D voxel LOD bricks.
//
// Zero SHADER_INT64 usage: pure 32-bit integer and f32 math across Vulkan, DX12, Metal, GL.

const BRICK_SIZE_F32: f32 = 32.0;
const BUCKET_COUNT: u32 = 8u;
const MAX_LEVEL: u32 = 4u;

struct CullParams {
    view_proj: mat4x4<f32>,
    // xyz: camera world position, w: unused
    cam_pos: vec4<f32>,
    // x: viewport width, y: viewport height, z: 1/w, w: 1/h
    viewport: vec4<f32>,
    // x: brick_count, y: max_indirect_per_bucket, z: flags (bit 0 = live cutout), w: hiz_enabled
    counts: vec4<u32>,
    // Live-chunk exclusion box in world blocks: x=min_x, y=min_z, z=max_x, w=max_z
    live_bounds: vec4<f32>,
    // x: screen-space pixel threshold to prefer finer children, y: hiz_mip_count, z/w: reserved
    lod_params: vec4<f32>,
}

struct BrickGpuMeta {
    // xyz: world block origin of brick corner (0,0,0), w: LOD level (0..=4)
    origin_level: vec4<i32>,
    // x: has_children_mask (non-zero when finer children are resident), y: active (1/0), z/w: reserved
    flags: vec4<u32>,
    // Starting index in the global PackedQuad buffer for buckets 0..4 and 4..8
    quad_offsets_lo: vec4<u32>,
    quad_offsets_hi: vec4<u32>,
    // Quad count for buckets 0..4 and 4..8
    quad_counts_lo: vec4<u32>,
    quad_counts_hi: vec4<u32>,
}

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var<storage, read> bricks: array<BrickGpuMeta>;
@group(0) @binding(2) var<storage, read_write> indirect_args: array<DrawIndirectArgs>;
@group(0) @binding(3) var<storage, read_write> draw_meta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> draw_counts: array<atomic<u32>>;
@group(0) @binding(5) var hiz_tex: texture_2d<f32>;

fn bucket_offset(brick: BrickGpuMeta, b: u32) -> u32 {
    switch b {
        case 0u: { return brick.quad_offsets_lo.x; }
        case 1u: { return brick.quad_offsets_lo.y; }
        case 2u: { return brick.quad_offsets_lo.z; }
        case 3u: { return brick.quad_offsets_lo.w; }
        case 4u: { return brick.quad_offsets_hi.x; }
        case 5u: { return brick.quad_offsets_hi.y; }
        case 6u: { return brick.quad_offsets_hi.z; }
        default: { return brick.quad_offsets_hi.w; }
    }
}

fn bucket_count(brick: BrickGpuMeta, b: u32) -> u32 {
    switch b {
        case 0u: { return brick.quad_counts_lo.x; }
        case 1u: { return brick.quad_counts_lo.y; }
        case 2u: { return brick.quad_counts_lo.z; }
        case 3u: { return brick.quad_counts_lo.w; }
        case 4u: { return brick.quad_counts_hi.x; }
        case 5u: { return brick.quad_counts_hi.y; }
        case 6u: { return brick.quad_counts_hi.z; }
        default: { return brick.quad_counts_hi.w; }
    }
}

fn bucket_faces_camera(b: u32, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    // Camera is at origin in camera-relative coordinates.
    // Bucket order matches spec §6.4:
    // [0: Translucent, 1: DoubleSided, 2: -Y, 3: +Y, 4: -Z, 5: +Z, 6: -X, 7: +X].
    switch b {
        case 2u: { return 0.0 < bmax.y; } // -Y faces camera when cam.y < max.y
        case 3u: { return 0.0 > bmin.y; } // +Y
        case 4u: { return 0.0 < bmax.z; } // -Z
        case 5u: { return 0.0 > bmin.z; } // +Z
        case 6u: { return 0.0 < bmax.x; } // -X
        case 7u: { return 0.0 > bmin.x; } // +X
        default: { return true; }         // Translucent (0) and DoubleSided (1) always considered
    }
}

fn hiz_occluded(ndc_min: vec2<f32>, ndc_max: vec2<f32>, box_max_z: f32) -> bool {
    let mip_count = i32(params.lod_params.y);
    if mip_count <= 0 {
        return false;
    }
    let uv0 = clamp(vec2<f32>(ndc_min.x * 0.5 + 0.5, 0.5 - ndc_max.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv1 = clamp(vec2<f32>(ndc_max.x * 0.5 + 0.5, 0.5 - ndc_min.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let px_span = max((uv1.x - uv0.x) * params.viewport.x, (uv1.y - uv0.y) * params.viewport.y);
    let mip = clamp(i32(ceil(log2(max(px_span, 1.0)))), 0, mip_count - 1);
    let dim = vec2<i32>(textureDimensions(hiz_tex, mip));
    if dim.x <= 0 || dim.y <= 0 {
        return false;
    }
    let p0 = clamp(vec2<i32>(floor(uv0 * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    let p1 = clamp(vec2<i32>(floor(uv1 * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    // Reversed-Z: smaller depth is farther away, so the conservative occluder depth is the min.
    let d00 = textureLoad(hiz_tex, vec2<i32>(p0.x, p0.y), mip).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(p1.x, p0.y), mip).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(p0.x, p1.y), mip).r;
    let d11 = textureLoad(hiz_tex, vec2<i32>(p1.x, p1.y), mip).r;
    let min_occluder_z = min(min(d00, d10), min(d01, d11));
    return box_max_z < min_occluder_z;
}

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let brick_idx = gid.x;
    if brick_idx >= params.counts.x {
        return;
    }

    let brick = bricks[brick_idx];
    if brick.flags.y == 0u {
        return;
    }

    let level = u32(max(brick.origin_level.w, 0));
    let brick_size = BRICK_SIZE_F32 * f32(1u << min(level, MAX_LEVEL));
    let origin_f = vec3<f32>(
        f32(brick.origin_level.x),
        f32(brick.origin_level.y),
        f32(brick.origin_level.z),
    );

    // Strict live-chunk overlap cutout across ALL levels (L0..=L4) so coarse
    // bricks and partially-overlapping L0 bricks never draw on top of live chunks.
    let cutout_enabled = (params.counts.z & 1u) != 0u;
    if cutout_enabled {
        let bx0 = origin_f.x;
        let bz0 = origin_f.z;
        let bx1 = bx0 + brick_size;
        let bz1 = bz0 + brick_size;
        if bx1 > params.live_bounds.x && bx0 < params.live_bounds.z
            && bz1 > params.live_bounds.y && bz0 < params.live_bounds.w {
            return;
        }
    }

    let bmin = origin_f - params.cam_pos.xyz;
    let bmax = bmin + vec3<f32>(brick_size);

    let camera_inside =
        bmin.x <= 0.0 && bmax.x >= 0.0
        && bmin.y <= 0.0 && bmax.y >= 0.0
        && bmin.z <= 0.0 && bmax.z >= 0.0;

    // Never draw any brick (L0..=L4) that encloses the camera position.
    if camera_inside {
        return;
    }

    // Project all 8 AABB corners once for frustum, SSE, and optional Hi-Z checks.
    var out_neg_x = true;
    var out_pos_x = true;
    var out_neg_y = true;
    var out_pos_y = true;
    var out_neg_z = true;
    var out_pos_z = true;
    var crosses_near = false;
    var ndc_min = vec2<f32>(1e9, 1e9);
    var ndc_max = vec2<f32>(-1e9, -1e9);
    var box_max_z = 0.0;

    for (var i = 0u; i < 8u; i = i + 1u) {
        let c = vec3<f32>(
            select(bmin.x, bmax.x, (i & 1u) != 0u),
            select(bmin.y, bmax.y, (i & 2u) != 0u),
            select(bmin.z, bmax.z, (i & 4u) != 0u),
        );
        let clip = params.view_proj * vec4<f32>(c, 1.0);
        out_neg_x = out_neg_x && (clip.x < -clip.w);
        out_pos_x = out_pos_x && (clip.x > clip.w);
        out_neg_y = out_neg_y && (clip.y < -clip.w);
        out_pos_y = out_pos_y && (clip.y > clip.w);
        out_neg_z = out_neg_z && (clip.z < 0.0);
        out_pos_z = out_pos_z && (clip.z > clip.w);

        if clip.w <= 1e-4 {
            crosses_near = true;
        } else {
            let inv_w = 1.0 / clip.w;
            let ndc = clip.xyz * inv_w;
            ndc_min = min(ndc_min, ndc.xy);
            ndc_max = max(ndc_max, ndc.xy);
            box_max_z = max(box_max_z, ndc.z);
        }
    }

    if out_neg_x || out_pos_x || out_neg_y || out_pos_y || out_neg_z || out_pos_z {
        return;
    }

    // Screen-space voxel size LOD selection (auto-sharpens on spyglass zoom).
    // Only skip a coarse brick when its finer children are actually resident (`has_children_mask != 0`)
    // so there are never holes at any distance or FOV.
    if level > 0u && brick.flags.x != 0u {
        if crosses_near {
            return;
        }
        let px_w = (ndc_max.x - ndc_min.x) * 0.5 * params.viewport.x;
        let px_h = (ndc_max.y - ndc_min.y) * 0.5 * params.viewport.y;
        let voxel_px = max(px_w, px_h) / BRICK_SIZE_F32;
        if voxel_px > params.lod_params.x {
            return;
        }
    }

    // Optional conservative reversed-Z Hi-Z occlusion culling.
    if params.counts.w != 0u && !crosses_near {
        if hiz_occluded(ndc_min, ndc_max, box_max_z) {
            return;
        }
    }

    let max_per_bucket = params.counts.y;
    for (var b = 0u; b < BUCKET_COUNT; b = b + 1u) {
        let count = bucket_count(brick, b);
        if count == 0u {
            continue;
        }
        if !bucket_faces_camera(b, bmin, bmax) {
            continue;
        }
        let slot = atomicAdd(&draw_counts[b], 1u);
        if slot >= max_per_bucket {
            continue;
        }
        let global_slot = b * max_per_bucket + slot;
        indirect_args[global_slot] = DrawIndirectArgs(
            count * 6u,
            1u,
            0u,
            global_slot,
        );
        draw_meta[global_slot] = vec4<u32>(
            brick_idx,
            bucket_offset(brick, b),
            b,
            level,
        );
    }
}
