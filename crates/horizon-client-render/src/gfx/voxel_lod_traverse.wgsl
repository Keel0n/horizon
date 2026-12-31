// 5-pass ping-pong compute octree traversal (L4 -> L0) for 3D voxel LOD.
//
// Zero 64-bit integer usage: pure u32/i32/f32 math for Vulkan, DX12, Metal, and GLES.
// Matches specification §7.1, §7.2, and §8.2 (camera-relative math).

const WORKGROUP_SIZE: u32 = 64u;
const BRICK_SIZE_F32: f32 = 32.0;

const NULL_MESH: u32 = 0x00FFFFFFu;
const EMPTY_MESH: u32 = 0x00FFFFFEu;
const NO_CHILDREN: u32 = 0x00FFFFFFu;
const EMPTY_CHILDREN: u32 = 0x00FFFFFEu;
const NODE_PTR_MASK: u32 = 0x00FFFFFFu;
const NODE_FLAG_REQUEST_SUBMITTED: u32 = 1u;
const NODE_FLAG_CHILDREN_COMPLETE: u32 = 1u << 2u;
const NODE_CHILD_COUNT_MASK: u32 = 0x07u;

struct TraverseUniforms {
    // Camera-relative reversed-Z view-projection matrix (pre-translated by -cam_sub).
    view_proj: mat4x4<f32>,
    // 6 inward-facing camera-relative frustum planes: dot(n, p) + d >= 0 is inside.
    frustum_planes: array<vec4<f32>, 6>,
    // xyz: integer L0 section coordinate floor(cam_world) >> 5; w: pass index (0..=4).
    cam_sec: vec4<i32>,
    // xyz: fractional offset inside L0 section [0..32); w: render distance in blocks.
    cam_sub: vec4<f32>,
    // x: viewport width, y: viewport height, z: min_sss = (subdiv_px^2)/(w*h), w: hiz_mip_count.
    viewport: vec4<f32>,
    // x: frame_id, y: src_is_roots (1 on pass 0, else 0), z: request_queue_limit, w: render_queue_cap.
    frame_params: vec4<u32>,
    // x: hiz_enabled (0/1), y: root_count, z: request_queue_cap, w: ping_pong_queue_cap.
    misc_params: vec4<u32>,
}

struct QueueMeta {
    dispatch_x: atomic<u32>,
    dispatch_y: u32,
    dispatch_z: u32,
    count: atomic<u32>,
}

struct Counters {
    render_count: atomic<u32>,
    request_count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: TraverseUniforms;
// 16-byte GpuNode packed as 4 consecutive atomic<u32> words so GPU can atomically OR flags_lo.
@group(0) @binding(1) var<storage, read_write> nodes: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> last_render_frame: array<u32>;
@group(0) @binding(3) var<storage, read> src_queue: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst_queue: array<u32>;
@group(0) @binding(5) var<storage, read_write> queue_meta: array<QueueMeta>;
@group(0) @binding(6) var<storage, read_write> render_queue: array<u32>;
@group(0) @binding(7) var<storage, read_write> request_queue: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: Counters;
@group(0) @binding(9) var hiz_tex: texture_2d<f32>;

fn sign_extend_24(v: u32) -> i32 {
    return (bitcast<i32>(v) << 8u) >> 8u;
}

fn sign_extend_8(v: u32) -> i32 {
    return (bitcast<i32>(v) << 24u) >> 24u;
}

// Decodes 64-bit positional SectionKey from (pos_lo, pos_hi) using pure 32-bit math:
// [63..60] lvl:u4, [59..52] y:i8, [51..28] z:i24, [27..4] x:i24, [3..0] 0.
fn unpack_section_pos(w0: u32, w1: u32) -> vec4<i32> {
    let x_raw = (w0 >> 4u) & 0x00FFFFFFu;
    let z_lo = (w0 >> 28u) & 0x0Fu;
    let z_hi = w1 & 0x000FFFFFu;
    let z_raw = z_lo | (z_hi << 4u);
    let y_raw = (w1 >> 20u) & 0xFFu;
    let lvl = i32((w1 >> 28u) & 0x0Fu);
    return vec4<i32>(sign_extend_24(x_raw), sign_extend_8(y_raw), sign_extend_24(z_raw), lvl);
}

fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

fn emit_render_mesh(mesh_id: u32) {
    let idx = atomicAdd(&counters.render_count, 1u);
    if idx < params.frame_params.w {
        render_queue[idx] = mesh_id;
    }
}

fn try_enqueue_request(node_id: u32, w0: u32, w1: u32, flags_lo: u32) {
    if (flags_lo & NODE_FLAG_REQUEST_SUBMITTED) != 0u {
        return;
    }
    let limit = min(params.frame_params.z, params.misc_params.z);
    if atomicLoad(&counters.request_count) >= limit {
        return;
    }
    let idx = atomicAdd(&counters.request_count, 1u);
    if idx < limit {
        request_queue[idx] = vec2<u32>(w0, w1);
        atomicOr(&nodes[node_id * 4u + 2u], NODE_FLAG_REQUEST_SUBMITTED << 24u);
    }
}

fn push_children(pass_idx: u32, child_ptr: u32, child_count: u32) {
    if pass_idx >= 4u || child_count == 0u {
        return;
    }
    let base = atomicAdd(&queue_meta[pass_idx].count, child_count);
    let queue_cap = params.misc_params.w;
    let writable = select(0u, min(child_count, queue_cap - base), base < queue_cap);
    for (var i = 0u; i < writable; i = i + 1u) {
        dst_queue[base + i] = child_ptr + i;
    }
    if writable > 0u {
        let end_count = base + writable;
        let needed_wg = (end_count + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
        atomicMax(&queue_meta[pass_idx].dispatch_x, needed_wg);
    }
}

fn hiz_occluded(uv_min: vec2<f32>, uv_max: vec2<f32>, max_bb_z: f32) -> bool {
    let max_mip = i32(params.viewport.w) - 1;
    if max_mip < 0 {
        return false;
    }
    let pad_uv = vec2<f32>(2.0 / max(params.viewport.x, 1.0), 2.0 / max(params.viewport.y, 1.0));
    let cmin = clamp(uv_min - pad_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let cmax = clamp(uv_max + pad_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    if cmin.x >= cmax.x || cmin.y >= cmax.y {
        return false;
    }
    let w_px = (cmax.x - cmin.x) * params.viewport.x;
    let h_px = (cmax.y - cmin.y) * params.viewport.y;
    let max_px = max(max(w_px, h_px), 1.0);
    let ml = clamp(i32(floor(log2(max_px))) - 1, 0, max_mip);
    let dim = vec2<i32>(textureDimensions(hiz_tex, ml));
    if dim.x <= 0 || dim.y <= 0 {
        return false;
    }
    let p0 = clamp(vec2<i32>(floor(cmin * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    let p1 = clamp(vec2<i32>(floor(cmax * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    // Guard against unexpectedly wide footprint; stay conservative.
    if (p1.x - p0.x) > 4 || (p1.y - p0.y) > 4 {
        return false;
    }

    var hiz_min = 1.0;
    for (var y = p0.y; y <= p1.y; y = y + 1) {
        for (var x = p0.x; x <= p1.x; x = x + 1) {
            let d = textureLoad(hiz_tex, vec2<i32>(x, y), ml).r;
            hiz_min = min(hiz_min, d);
        }
    }
    // Reverse-Z: 0.0 = far, 1.0 = near. Conservative epsilon prevents distant
    // flat islands from losing precision ties and popping out during panning.
    return (max_bb_z * 1.005 + 1e-5) <= hiz_min;
}

@compute @workgroup_size(64)
fn cs_traverse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pass_idx = u32(max(params.cam_sec.w, 0));
    let idx = gid.x;
    let src_is_roots = params.frame_params.y != 0u;
    var src_count = params.misc_params.y;
    if !src_is_roots && pass_idx > 0u {
        src_count = min(atomicLoad(&queue_meta[pass_idx - 1u].count), params.misc_params.w);
    }
    if idx >= src_count {
        return;
    }

    let node_id = src_queue[idx];
    let node_count = arrayLength(&nodes) / 4u;
    if node_id >= node_count {
        return;
    }

    let base = node_id * 4u;
    let w0 = atomicLoad(&nodes[base]);
    let w1 = atomicLoad(&nodes[base + 1u]);
    let w2 = atomicLoad(&nodes[base + 2u]);
    let w3 = atomicLoad(&nodes[base + 3u]);

    let mesh_id = w2 & NODE_PTR_MASK;
    let flags_lo = w2 >> 24u;
    let child_ptr = w3 & NODE_PTR_MASK;
    let child_count = ((w3 >> 24u) & NODE_CHILD_COUNT_MASK) + 1u;

    let pos_lvl = unpack_section_pos(w0, w1);
    let lvl = u32(clamp(pos_lvl.w, 0, 4));
    let scale = 1 << lvl;
    let size = BRICK_SIZE_F32 * f32(scale);

    // Camera-relative position in integer L0 section units before float conversion (spec §8.2).
    let base_sec = vec3<i32>(
        pos_lvl.x * scale,
        pos_lvl.y * scale,
        pos_lvl.z * scale,
    ) - params.cam_sec.xyz;
    let bmin = vec3<f32>(base_sec) * BRICK_SIZE_F32 - params.cam_sub.xyz;
    let bmax = bmin + vec3<f32>(size);

    // 1. Circular render distance check to closest point on node cube.
    let closest = clamp(vec3<f32>(0.0), bmin, bmax);
    let dist_sq = closest.x * closest.x + closest.z * closest.z;
    let max_r = params.cam_sub.w;
    if dist_sq > max_r * max_r {
        return;
    }

    // 2. 6-plane frustum culling in camera-relative coordinates with a conservative
    // margin so bricks straddling the viewport edge never pop while panning.
    let plane_margin = max(2.0, size * 0.05);
    for (var i = 0u; i < 6u; i = i + 1u) {
        let p = params.frustum_planes[i];
        let pv = vec3<f32>(
            select(bmin.x, bmax.x, p.x >= 0.0),
            select(bmin.y, bmax.y, p.y >= 0.0),
            select(bmin.z, bmax.z, p.z >= 0.0),
        );
        if dot(p.xyz, pv) + p.w < -plane_margin {
            return;
        }
    }

    // 3. Project all 8 corners p000..p111 into UV [0..1] + Reverse-Z depth.
    var p: array<vec3<f32>, 8>;
    var crosses_near = false;
    var uv_min = vec2<f32>(1e9, 1e9);
    var uv_max = vec2<f32>(-1e9, -1e9);
    var max_bb_z = 0.0;

    for (var i = 0u; i < 8u; i = i + 1u) {
        let corner = vec3<f32>(
            select(bmin.x, bmax.x, (i & 1u) != 0u),
            select(bmin.y, bmax.y, (i & 2u) != 0u),
            select(bmin.z, bmax.z, (i & 4u) != 0u),
        );
        let clip = params.view_proj * vec4<f32>(corner, 1.0);
        if clip.w <= 0.0 {
            crosses_near = true;
            p[i] = vec3<f32>(0.0, 0.0, 1.0);
        } else {
            let inv_w = 1.0 / clip.w;
            let ndc = clip.xyz * inv_w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            p[i] = vec3<f32>(uv, ndc.z);
            uv_min = min(uv_min, uv);
            uv_max = max(uv_max, uv);
            max_bb_z = max(max_bb_z, ndc.z);
        }
    }

    // Exact 6-face projected screen-space area S_screen (spec §7.2).
    var s_screen = 1.0;
    if !crosses_near {
        let e100 = p[1].xy - p[0].xy;
        let e010 = p[2].xy - p[0].xy;
        let e001 = p[4].xy - p[0].xy;
        let f011 = p[6].xy - p[7].xy;
        let f101 = p[5].xy - p[7].xy;
        let f110 = p[3].xy - p[7].xy;
        s_screen = 0.5 * (
            abs(cross2(e100, e010))
            + abs(cross2(e100, e001))
            + abs(cross2(e001, e010))
            + abs(cross2(f011, f101))
            + abs(cross2(f011, f110))
            + abs(cross2(f110, f101))
        );
    }

    // 4. Conservative Reverse-Z Hi-Z occlusion test (skipped when crossing near plane).
    if !crosses_near && params.misc_params.x != 0u {
        if hiz_occluded(uv_min, uv_max, max_bb_z) {
            return;
        }
    }

    let has_children = child_ptr != NO_CHILDREN && child_ptr != EMPTY_CHILDREN;
    let children_complete = (flags_lo & NODE_FLAG_CHILDREN_COMPLETE) != 0u;
    let has_mesh = mesh_id != NULL_MESH;
    let can_draw_mesh = has_mesh && mesh_id != EMPTY_MESH;
    // Refine coarse horizon tiers (L4/L3) and elevated mountain peaks (L2 by >= 1,
    // Y >= 128) one extra LOD level finer so mountain silhouettes never appear as
    // giant blocky squares on the horizon.
    let eff_thresh = select(
        params.viewport.z,
        params.viewport.z * 0.25,
        lvl >= 3u || (lvl == 2u && pos_lvl.y >= 1),
    );
    let should_descend = (lvl != 0u) && (crosses_near || s_screen > eff_thresh);
    let frame_id = params.frame_params.x;

    // 5. Split / emit decision:
    //    - Only descend when all 4 horizontal child quadrants are populated
    //      (`children_complete`) OR when the parent itself has no drawable mesh.
    //    - Otherwise keep drawing the parent mesh AND request the missing children
    //      so partial RD-border or streaming bricks never leave air holes.
    if should_descend {
        if has_children && (children_complete || !can_draw_mesh) {
            push_children(pass_idx, child_ptr, child_count);
        } else if child_ptr == EMPTY_CHILDREN {
            if can_draw_mesh {
                last_render_frame[node_id] = frame_id;
                emit_render_mesh(mesh_id);
            }
        } else {
            try_enqueue_request(node_id, w0, w1, flags_lo);
            last_render_frame[node_id] = frame_id;
            if can_draw_mesh {
                emit_render_mesh(mesh_id);
            }
        }
    } else if can_draw_mesh {
        last_render_frame[node_id] = frame_id;
        emit_render_mesh(mesh_id);
    } else if child_ptr == EMPTY_CHILDREN {
        last_render_frame[node_id] = frame_id;
    } else {
        try_enqueue_request(node_id, w0, w1, flags_lo);
        if lvl != 0u && has_children {
            push_children(pass_idx, child_ptr, child_count);
        }
    }
}
