// GPU LRU candidate scanner for VRAM-pressure node cleaning (spec §7.3).
//
// Scans collapsible parent nodes (parents with a real drawable fallback mesh
// whose direct children are all leaves) and computes each child block's most
// recent render frame `max(last_render_frame[child])`. Never-rendered child
// blocks (`children_last_frame == 0u`, e.g. background-uploaded L0 bricks) are
// prioritized first so active on-screen subtrees are never collapsed. Zero
// 64-bit integer usage.

const EMPTY_MESH: u32 = 0x00FFFFFEu;
const NO_CHILDREN: u32 = 0x00FFFFFFu;
const EMPTY_CHILDREN: u32 = 0x00FFFFFEu;
const NODE_PTR_MASK: u32 = 0x00FFFFFFu;
const NODE_CHILD_COUNT_MASK: u32 = 0x7u;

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
    let child_ptr = node.w & NODE_PTR_MASK;
    let has_children = child_ptr != NO_CHILDREN && child_ptr != EMPTY_CHILDREN;

    // Emit only collapsible parent nodes that carry their own drawable fallback
    // mesh (never collapse a placeholder parent into an invisible hole).
    if !has_children || mesh_id >= EMPTY_MESH {
        return;
    }

    let child_count = ((node.w >> 24u) & NODE_CHILD_COUNT_MASK) + 1u;
    var children_last_frame = 0u;
    for (var c = 0u; c < child_count; c = c + 1u) {
        let cid = child_ptr + c;
        if cid >= params.node_count {
            return;
        }
        let c_child_ptr = nodes[cid].w & NODE_PTR_MASK;
        if c_child_ptr != NO_CHILDREN && c_child_ptr != EMPTY_CHILDREN {
            // Active grandchildren exist: wait until lower tier collapses first.
            return;
        }
        children_last_frame = max(children_last_frame, last_render_frame[cid]);
    }

    var age = 0u;
    if children_last_frame == 0u {
        // Children were never rendered on screen (e.g. background L0 upload):
        // treat as oldest possible so they are reclaimed first under pressure.
        age = max(params.current_frame, params.min_idle_frames);
    } else {
        if params.current_frame < children_last_frame {
            return;
        }
        age = params.current_frame - children_last_frame;
        if age < params.min_idle_frames {
            return;
        }
    }

    atomicMin(&header.oldest_frame, children_last_frame);

    if children_last_frame != 0u && age < params.age_threshold {
        return;
    }
    let cap = min(params.max_candidates, arrayLength(&candidates));
    if atomicLoad(&header.count) >= cap {
        return;
    }
    let slot = atomicAdd(&header.count, 1u);
    if slot < cap {
        candidates[slot] = vec2<u32>(node_id, children_last_frame);
    }
}
