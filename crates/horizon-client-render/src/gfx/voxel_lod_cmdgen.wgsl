// Phase 4 (tight 30-bit AABB Hi-Z visibility test) + Phase 5 (directional
// bucket culling, temporal catch-up draw list, 1024-bin Manhattan distance
// histogram, workgroup exclusive reverse prefix sum, and back-to-front
// translucent draw generation) for 3D voxel LOD.
//
// Zero subgroup dependency, zero 64-bit integer usage.

const BUCKET_COUNT: u32 = 8u;
const MAX_QUADS_PER_CMD: u32 = 16380u;
const HIST_BINS: u32 = 1024u;
const EMPTY_AABB_PACKED: u32 = 0x00007FFFu;
const NULL_MESH: u32 = 0x00FFFFFFu;
const EMPTY_MESH: u32 = 0x00FFFFFEu;

// Exact 32-byte SectionMeta mirroring horizon-voxel-lod/src/mesh.rs.
struct SectionMeta {
    pos_lo: u32,
    pos_hi: u32,
    quad_start: u32,
    aabb_packed: u32,
    counts: array<u32, 4>,
}

// WebGPU DrawIndexedIndirectArgs (20 bytes = 5 x u32).
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

struct TraverseCounters {
    render_count: u32,
    request_count: u32,
    _pad0: u32,
    _pad1: u32,
}

struct CmdGenCounters {
    visible_count: atomic<u32>,
    opaque_count: atomic<u32>,
    temporal_count: atomic<u32>,
    translucent_item_count: atomic<u32>,
    translucent_draw_count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct CmdGenUniforms {
    // Camera-relative Reverse-Z view-projection matrix (pre-translated by -cam_sub).
    view_proj: mat4x4<f32>,
    // xyz: integer L0 section coord floor(cam_world / 32), w: hiz_enabled (0/1).
    cam_sec: vec4<i32>,
    // xyz: fractional offset inside L0 section [0..32), w: max_manhattan_dist (blocks).
    cam_sub: vec4<f32>,
    // x: viewport_w, y: viewport_h, z: hiz_mip_count, w: unused.
    viewport: vec4<f32>,
    // x: frame_id (1..0x7FFFFFFF), y: prev_frame_id, z: section_cap, w: max_draws.
    frame_params: vec4<u32>,
    // x: max_translucent_items, y: max_translucent_draws, z: render_queue_cap, w: unused.
    caps: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: CmdGenUniforms;
@group(0) @binding(1) var<storage, read> sections: array<SectionMeta>;
@group(0) @binding(2) var<storage, read> render_queue: array<u32>;
@group(0) @binding(3) var<storage, read> traverse_counters: TraverseCounters;
@group(0) @binding(4) var<storage, read_write> visibility: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible_sections: array<u32>;
@group(0) @binding(6) var<storage, read_write> cmd_counters: CmdGenCounters;
@group(0) @binding(7) var<storage, read_write> opaque_draws: array<DrawIndexedIndirectArgs>;
@group(0) @binding(8) var<storage, read_write> opaque_draw_meta: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> temporal_draws: array<DrawIndexedIndirectArgs>;
@group(0) @binding(10) var<storage, read_write> temporal_draw_meta: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> translucent_items: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read_write> translucent_draws: array<DrawIndexedIndirectArgs>;
@group(0) @binding(14) var<storage, read_write> translucent_draw_meta: array<vec4<u32>>;
@group(0) @binding(15) var hiz_tex: texture_2d<f32>;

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

fn section_bucket_count(sec_meta: SectionMeta, bucket: u32) -> u32 {
    let pair = sec_meta.counts[bucket >> 1u];
    return select((pair >> 16u) & 0xFFFFu, pair & 0xFFFFu, (bucket & 1u) == 0u);
}

fn section_bucket_offset(sec_meta: SectionMeta, bucket: u32) -> u32 {
    var off = sec_meta.quad_start;
    for (var b = 0u; b < bucket; b = b + 1u) {
        off = off + section_bucket_count(sec_meta, b);
    }
    return off;
}

fn hiz_occluded(uv_min: vec2<f32>, uv_max: vec2<f32>, max_bb_z: f32) -> bool {
    let max_mip = i32(params.viewport.z) - 1;
    if max_mip < 0 {
        return false;
    }
    let pad_uv = vec2<f32>(2.0 / max(params.viewport.x, 1.0), 2.0 / max(params.viewport.y, 1.0));
    let cmin = clamp(uv_min - pad_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let cmax = clamp(uv_max + pad_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    if cmin.x >= cmax.x || cmin.y >= cmax.y {
        return false;
    }
    let px_span = max((cmax.x - cmin.x) * params.viewport.x, (cmax.y - cmin.y) * params.viewport.y);
    let ml = clamp(i32(floor(log2(max(px_span, 1.0)))) - 1, 0, max_mip);
    let dim = vec2<i32>(textureDimensions(hiz_tex, ml));
    if dim.x <= 0 || dim.y <= 0 {
        return false;
    }
    let p0 = clamp(vec2<i32>(floor(cmin * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    let p1 = clamp(vec2<i32>(floor(cmax * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    if (p1.x - p0.x) > 4 || (p1.y - p0.y) > 4 {
        return false;
    }
    var hiz_min = 1.0;
    for (var y = p0.y; y <= p1.y; y = y + 1) {
        for (var x = p0.x; x <= p1.x; x = x + 1) {
            hiz_min = min(hiz_min, textureLoad(hiz_tex, vec2<i32>(x, y), ml).r);
        }
    }
    // Reverse-Z: conservative epsilon prevents distant flat islands from losing
    // precision ties and popping out during camera rotation.
    return (max_bb_z * 1.005 + 1e-5) <= hiz_min;
}

fn section_cam_rel_origin(pos_lvl: vec4<i32>) -> vec3<f32> {
    let lvl = u32(clamp(pos_lvl.w, 0, 4));
    let scale = 1 << lvl;
    let base_sec = vec3<i32>(
        pos_lvl.x * scale,
        pos_lvl.y * scale,
        pos_lvl.z * scale,
    ) - params.cam_sec.xyz;
    return vec3<f32>(base_sec * 32);
}

fn unpacked_tight_bounds(sec_meta: SectionMeta, pos_lvl: vec4<i32>) -> array<vec3<f32>, 2> {
    let lvl = u32(clamp(pos_lvl.w, 0, 4));
    let voxel_scale = f32(1u << lvl);
    let origin = section_cam_rel_origin(pos_lvl);
    let p = sec_meta.aabb_packed;
    let mn = vec3<f32>(
        f32(p & 0x1Fu),
        f32((p >> 5u) & 0x1Fu),
        f32((p >> 10u) & 0x1Fu),
    );
    let mx = vec3<f32>(
        f32((p >> 15u) & 0x1Fu) + 1.0,
        f32((p >> 20u) & 0x1Fu) + 1.0,
        f32((p >> 25u) & 0x1Fu) + 1.0,
    );
    // Expand by 1 voxel on every side for conservative Hi-Z safety.
    let bmin = origin + (mn - vec3<f32>(1.0)) * voxel_scale;
    let bmax = origin + (mx + vec3<f32>(1.0)) * voxel_scale;
    return array<vec3<f32>, 2>(bmin, bmax);
}

fn bucket_faces_camera(bucket: u32, bmin: vec3<f32>, bmax: vec3<f32>, cam_sub: vec3<f32>) -> bool {
    // Camera sits at `cam_sub` in `cam_sec * 32` relative coordinates.
    // Bucket order: [0: Translucent, 1: DoubleSided, 2: -Y, 3: +Y, 4: -Z, 5: +Z, 6: -X, 7: +X].
    switch bucket {
        case 2u: { return cam_sub.y < bmax.y; } // -Y
        case 3u: { return cam_sub.y > bmin.y; } // +Y
        case 4u: { return cam_sub.z < bmax.z; } // -Z
        case 5u: { return cam_sub.z > bmin.z; } // +Z
        case 6u: { return cam_sub.x < bmax.x; } // -X
        case 7u: { return cam_sub.x > bmin.x; } // +X
        default: { return true; }
    }
}

// Phase 4: Tight 30-bit AABB Hi-Z visibility test against Phase 2 Hi-Z pyramid.
@compute @workgroup_size(64)
fn cs_visibility_test(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = min(traverse_counters.render_count, params.caps.z);
    if idx >= count {
        return;
    }
    let sid = render_queue[idx];
    if sid >= params.frame_params.z || sid == NULL_MESH || sid == EMPTY_MESH {
        return;
    }
    let sec_meta = sections[sid];
    if sec_meta.aabb_packed == EMPTY_AABB_PACKED {
        return;
    }

    let pos_lvl = unpack_section_pos(sec_meta.pos_lo, sec_meta.pos_hi);
    let bounds = unpacked_tight_bounds(sec_meta, pos_lvl);
    let bmin = bounds[0] - params.cam_sub.xyz;
    let bmax = bounds[1] - params.cam_sub.xyz;

    var crosses_near = false;
    var uv_min = vec2<f32>(1e9, 1e9);
    var uv_max = vec2<f32>(-1e9, -1e9);
    var max_bb_z = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let c = vec3<f32>(
            select(bmin.x, bmax.x, (i & 1u) != 0u),
            select(bmin.y, bmax.y, (i & 2u) != 0u),
            select(bmin.z, bmax.z, (i & 4u) != 0u),
        );
        let clip = params.view_proj * vec4<f32>(c, 1.0);
        if clip.w <= 0.0 {
            crosses_near = true;
        } else {
            let inv_w = 1.0 / clip.w;
            let ndc = clip.xyz * inv_w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            uv_min = min(uv_min, uv);
            uv_max = max(uv_max, uv);
            max_bb_z = max(max_bb_z, ndc.z);
        }
    }

    if !crosses_near && params.cam_sec.w != 0 {
        if hiz_occluded(uv_min, uv_max, max_bb_z) {
            return;
        }
    }

    let prev = visibility[sid] & 0x7FFFFFFFu;
    let was_visible_prev = select(0u, 1u, params.frame_params.y != 0u && prev == params.frame_params.y);
    visibility[sid] = (params.frame_params.x & 0x7FFFFFFFu) | (was_visible_prev << 31u);

    let out_slot = atomicAdd(&cmd_counters.visible_count, 1u);
    if out_slot < params.frame_params.z {
        visible_sections[out_slot] = sid;
    }
}

// Phase 5a: Emit opaque_draws (next frame Phase 1), temporal_draws (newly visible
// only), and 1024-bin Manhattan distance histogram for translucent sorting.
@compute @workgroup_size(64)
fn cs_cmdgen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let vis_count = min(atomicLoad(&cmd_counters.visible_count), params.frame_params.z);
    if idx >= vis_count {
        return;
    }
    let sid = visible_sections[idx];
    let sec_meta = sections[sid];
    let pos_lvl = unpack_section_pos(sec_meta.pos_lo, sec_meta.pos_hi);
    let bounds = unpacked_tight_bounds(sec_meta, pos_lvl);
    let was_visible_prev = (visibility[sid] >> 31u) & 1u;

    // Buckets 1..8: DoubleSided + 6 directional opaque/cutout buckets.
    for (var b = 1u; b < BUCKET_COUNT; b = b + 1u) {
        let total_quads = section_bucket_count(sec_meta, b);
        if total_quads == 0u {
            continue;
        }
        if !bucket_faces_camera(b, bounds[0], bounds[1], params.cam_sub.xyz) {
            continue;
        }
        var q_off = section_bucket_offset(sec_meta, b);
        var rem = total_quads;
        while rem > 0u {
            let chunk = min(rem, MAX_QUADS_PER_CMD);
            let cmd_slot = atomicAdd(&cmd_counters.opaque_count, 1u);
            if cmd_slot < params.frame_params.w {
                opaque_draws[cmd_slot] = DrawIndexedIndirectArgs(chunk * 6u, 1u, 0u, 0, cmd_slot);
                opaque_draw_meta[cmd_slot] = vec4<u32>(sid, q_off, b, 0u);
            }
            if was_visible_prev == 0u {
                let t_slot = atomicAdd(&cmd_counters.temporal_count, 1u);
                if t_slot < params.frame_params.w {
                    temporal_draws[t_slot] = DrawIndexedIndirectArgs(chunk * 6u, 1u, 0u, 0, t_slot);
                    temporal_draw_meta[t_slot] = vec4<u32>(sid, q_off, b, 0u);
                }
            }
            q_off = q_off + chunk;
            rem = rem - chunk;
        }
    }

    // Bucket 0: Translucent -> histogram by Manhattan distance for back-to-front sort.
    let trans_quads = section_bucket_count(sec_meta, 0u);
    if trans_quads > 0u {
        let center = (bounds[0] + bounds[1]) * 0.5 - params.cam_sub.xyz;
        let manhattan = abs(center.x) + abs(center.y) + abs(center.z);
        let norm = clamp(manhattan / max(params.cam_sub.w, 1.0), 0.0, 0.9999);
        let bin = min(u32(norm * f32(HIST_BINS)), HIST_BINS - 1u);
        let cmd_chunks = (trans_quads + MAX_QUADS_PER_CMD - 1u) / MAX_QUADS_PER_CMD;
        let item_slot = atomicAdd(&cmd_counters.translucent_item_count, 1u);
        if item_slot < params.caps.x {
            translucent_items[item_slot] = vec2<u32>(sid, bin);
            atomicAdd(&hist[bin], cmd_chunks);
        }
    }
}

// Phase 5b: Exclusive reverse prefix sum over 1024 histogram bins using plain
// workgroup memory + workgroupBarrier() (zero subgroup dependency).
// Bin 1023 (farthest) receives offset 0; bin 0 (nearest) receives the largest offset.
var<workgroup> wg_sums: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_prefix_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    // Reverse order: lane 0 holds farthest 4 bins (1023..1020), lane 255 holds nearest (3..0).
    let base_rev = tid * 4u;
    let b0 = (HIST_BINS - 1u) - base_rev;
    let b1 = (HIST_BINS - 2u) - base_rev;
    let b2 = (HIST_BINS - 3u) - base_rev;
    let b3 = (HIST_BINS - 4u) - base_rev;

    let c0 = atomicLoad(&hist[b0]);
    let c1 = atomicLoad(&hist[b1]);
    let c2 = atomicLoad(&hist[b2]);
    let c3 = atomicLoad(&hist[b3]);
    let local_sum = c0 + c1 + c2 + c3;
    wg_sums[tid] = local_sum;
    workgroupBarrier();

    // Hillis-Steele inclusive scan over 256 workgroup sums.
    for (var offset = 1u; offset < 256u; offset = offset << 1u) {
        var addend = 0u;
        if tid >= offset {
            addend = wg_sums[tid - offset];
        }
        workgroupBarrier();
        wg_sums[tid] = wg_sums[tid] + addend;
        workgroupBarrier();
    }

    let excl_base = select(0u, wg_sums[tid - 1u], tid > 0u);
    if tid == 255u {
        atomicStore(&cmd_counters.translucent_draw_count, min(wg_sums[255u], params.caps.y));
    }
    atomicStore(&hist[b0], excl_base);
    atomicStore(&hist[b1], excl_base + c0);
    atomicStore(&hist[b2], excl_base + c0 + c1);
    atomicStore(&hist[b3], excl_base + c0 + c1 + c2);
}

// Phase 5c: Scatter translucent draw commands in back-to-front bin order.
@compute @workgroup_size(64)
fn cs_build_translucents(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let item_count = min(atomicLoad(&cmd_counters.translucent_item_count), params.caps.x);
    if idx >= item_count {
        return;
    }
    let item = translucent_items[idx];
    let sid = item.x;
    let bin = item.y;
    let sec_meta = sections[sid];
    var rem = section_bucket_count(sec_meta, 0u);
    var q_off = section_bucket_offset(sec_meta, 0u);
    while rem > 0u {
        let chunk = min(rem, MAX_QUADS_PER_CMD);
        let slot = atomicAdd(&hist[bin], 1u);
        if slot < params.caps.y {
            translucent_draws[slot] = DrawIndexedIndirectArgs(chunk * 6u, 1u, 0u, 0, slot);
            translucent_draw_meta[slot] = vec4<u32>(sid, q_off, 0u, 0u);
        }
        q_off = q_off + chunk;
        rem = rem - chunk;
    }
}
