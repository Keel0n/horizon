// GPU LRU candidate scanner for VRAM-pressure node cleaning (spec §7.3).
//
// Scans `last_render_frame[node_id]` and writes up to 256 oldest visible leaf
// or collapsible-parent candidates `(node_id, last_render_frame)` to a compact
// readback buffer. Zero 64-bit integer usage.

const NULL_MESH: u32 = 0x00FFFFFFu;
const NO_CHILDREN: u32 = 0x00FFFFFFu;
const EMPTY_CHILDREN: u32 = 0x00FFFFFEu;
const NODE_PTR_MASK: u32 = 0x00FFFFFFu;
const NODE_FLAG_IS_ROOT: u32 = 1u << 1u;

struct CleanerUniforms {
    node_count: u32,
    current_frame: u32,
    min_idle_frames: u32,
    max_candidates: u32,
    age_threshold: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct CleanerHeader {
    count: atomic<u32>,
    oldest_frame: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: CleanerUniforms;
@group(0) @binding(1) var<storage, read> nodes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> last_render_frame: array<u32>;
@group(0) @binding(3) var<storage, read_write> header: CleanerHeader;
@group(0) @binding(4) var<storage, read_write> candidates: array<vec2<u32>>;

@compute @workgroup_size(64)
fn cs_collect_lru(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node_id = gid.x;
    if node_id >= params.node_count {
        return;
    }

    let node = nodes[node_id];
    let mesh_id = node.z & NODE_PTR_MASK;
    let flags_lo = node.z >> 24u;
    let child_ptr = node.w & NODE_PTR_MASK;
    let is_root = (flags_lo & NODE_FLAG_IS_ROOT) != 0u;
    let has_children = child_ptr != NO_CHILDREN && child_ptr != EMPTY_CHILDREN;

    // Skip unused slots.
    if node.x == 0u && node.y == 0u && mesh_id == NULL_MESH && !has_children {
        return;
    }
    // Never propose root nodes without children for freeing.
    if is_root && !has_children {
        return;
    }
    // Keep only collapsible inner nodes or non-root leaf nodes with valid mesh slots.
    if !has_children && mesh_id == NULL_MESH {
        return;
    }

    let last_frame = last_render_frame[node_id];
    if last_frame == 0u {
        return;
    }
    let age = params.current_frame - last_frame;
    if age < params.min_idle_frames {
        return;
    }

    atomicMin(&header.oldest_frame, last_frame);

    if age < params.age_threshold {
        return;
    }
    let cap = min(params.max_candidates, arrayLength(&candidates));
    if atomicLoad(&header.count) >= cap {
        return;
    }
    let slot = atomicAdd(&header.count, 1u);
    if slot < cap {
        candidates[slot] = vec2<u32>(node_id, last_frame);
    }
}
