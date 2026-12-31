//! 16-byte `GpuNode` octree representation, contiguous child-block arena (`1..=8`),
//! CPU mirror [`NodeManager`], and VRAM-pressure LRU [`NodeCleaner`].
//!
//! Matches specification §7.1 and §7.3 verbatim with zero 64-bit integer usage on GPU:
//! every [`GpuNode`] packs into `[u32; 4]` (`vec4<u32>` in WGSL).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use bytemuck::{Pod, Zeroable};

use crate::coords::{BrickKey, MAX_LEVEL};

/// Sentinel `mesh_id` meaning the node has no meshed geometry yet.
pub const NULL_MESH: u32 = 0x00FF_FFFF;

/// Sentinel `mesh_id` meaning the node is meshed and completely empty (no quads).
pub const EMPTY_MESH: u32 = 0x00FF_FFFE;

/// Sentinel `child_ptr` meaning no children have been allocated yet.
pub const NO_CHILDREN: u32 = 0x00FF_FFFF;

/// Sentinel `child_ptr` meaning the node was subdivided and all children are empty.
pub const EMPTY_CHILDREN: u32 = 0x00FF_FFFE;

/// Sentinel parent index stored for top-level roots and free slots.
pub const NO_PARENT: u32 = u32::MAX;

/// Mask for 24-bit `mesh_id` and `child_ptr` fields.
pub const NODE_PTR_MASK: u32 = 0x00FF_FFFF;

/// `flags_lo` bit 0 (`word2` bit 24): GPU or CPU has already submitted a request.
pub const NODE_FLAG_REQUEST_SUBMITTED: u32 = 1 << 0;

/// `flags_lo` bit 1 (`word2` bit 25): node is a top-level `L4` root (protected from freeing).
pub const NODE_FLAG_IS_ROOT: u32 = 1 << 1;

/// `flags_lo` bit 2 (`word2` bit 26): all 4 horizontal child quadrants `(ox, oz)` have
/// drawable geometry (or complete subtrees), so GPU traversal can descend without air holes.
pub const NODE_FLAG_CHILDREN_COMPLETE: u32 = 1 << 2;

/// `flags_hi` mask (`word3` bits `[26..24]`): stores `child_count - 1` (`0..=7` -> `1..=8`).
pub const NODE_CHILD_COUNT_MASK: u32 = 0x07;

/// Maximum addressable node count (`2^21 = 2_097_152` nodes = `32 MiB` SSBO, spec §7.1).
pub const MAX_NODE_CAPACITY: usize = 1 << 21;

/// Maximum number of direct children in a single octree node.
pub const MAX_CHILDREN_PER_NODE: usize = 8;

/// Default maximum cleaner candidates read back per pass (spec §7.3).
pub const DEFAULT_CLEANER_CANDIDATE_CAP: usize = 256;

/// Exact 16-byte GPU octree node (`vec4<u32>` in WGSL, spec §7.1).
///
/// Word layout:
/// - `w0`: low 32 bits of 64-bit `SectionKey` (`[3..0]=0`, `[27..4]=x:i24`, `[31..28]=z[3..0]`)
/// - `w1`: high 32 bits of 64-bit `SectionKey` (`[19..0]=z[23..4]`, `[27..20]=y:i8`, `[31..28]=lvl:u4`)
/// - `w2`: `[23..0]=mesh_id` (`NULL_MESH`/`EMPTY_MESH` sentinels), `[31..24]=flags_lo`
///   (`bit 0 = request_submitted`, `bit 1 = is_root`)
/// - `w3`: `[23..0]=child_ptr` (`NO_CHILDREN`/`EMPTY_CHILDREN` sentinels), `[31..24]=flags_hi`
///   (`bits [2..0] = child_count - 1`, encoding `1..=8` contiguous children)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct GpuNode(pub [u32; 4]);

const _: () = assert!(std::mem::size_of::<GpuNode>() == 16);
const _: () = assert!(std::mem::align_of::<GpuNode>() == 16);

impl Default for GpuNode {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl GpuNode {
    /// Empty / unused slot sentinel.
    pub const EMPTY: Self = Self([0, 0, NULL_MESH, NO_CHILDREN]);

    /// Constructs a new `GpuNode` from key, mesh ID, child block, and low flags.
    #[inline]
    pub const fn new(
        key: BrickKey,
        mesh_id: u32,
        child_ptr: u32,
        child_count: u8,
        flags_lo: u8,
    ) -> Self {
        let sec = key.to_section_key();
        let w0 = sec as u32;
        let w1 = (sec >> 32) as u32;
        let w2 = (mesh_id & NODE_PTR_MASK) | ((flags_lo as u32) << 24);
        let count_m1 =
            if child_ptr == NO_CHILDREN || child_ptr == EMPTY_CHILDREN || child_count == 0 {
                0u32
            } else {
                ((child_count - 1) as u32) & NODE_CHILD_COUNT_MASK
            };
        let w3 = (child_ptr & NODE_PTR_MASK) | (count_m1 << 24);
        Self([w0, w1, w2, w3])
    }

    /// Creates a leaf node with `NO_CHILDREN`.
    #[inline]
    pub const fn leaf(key: BrickKey, mesh_id: u32, is_root: bool) -> Self {
        let flags = if is_root { NODE_FLAG_IS_ROOT as u8 } else { 0 };
        Self::new(key, mesh_id, NO_CHILDREN, 0, flags)
    }

    /// Returns the raw `[w0, w1, w2, w3]` words.
    #[inline]
    pub const fn to_words(self) -> [u32; 4] {
        self.0
    }

    /// Returns the 64-bit positional `SectionKey` stored in `w0`/`w1`.
    #[inline]
    pub const fn section_key(self) -> u64 {
        (self.0[0] as u64) | ((self.0[1] as u64) << 32)
    }

    /// Decodes `w0`/`w1` back into a [`BrickKey`].
    #[inline]
    pub const fn brick_key(self) -> BrickKey {
        BrickKey::from_section_key(self.section_key())
    }

    /// Returns the 24-bit `mesh_id` (or `NULL_MESH`/`EMPTY_MESH`).
    #[inline]
    pub const fn mesh_id(self) -> u32 {
        self.0[2] & NODE_PTR_MASK
    }

    /// Returns `true` if `mesh_id != NULL_MESH` (includes `EMPTY_MESH`).
    #[inline]
    pub const fn has_mesh(self) -> bool {
        self.mesh_id() != NULL_MESH
    }

    /// Returns `true` if the node has drawable geometry (`mesh_id < EMPTY_MESH`).
    #[inline]
    pub const fn has_drawable_mesh(self) -> bool {
        self.mesh_id() < EMPTY_MESH
    }

    /// Returns the 8-bit `flags_lo` field from `word2[31..24]`.
    #[inline]
    pub const fn flags_lo(self) -> u8 {
        (self.0[2] >> 24) as u8
    }

    /// Returns `true` if `NODE_FLAG_REQUEST_SUBMITTED` is set.
    #[inline]
    pub const fn is_request_submitted(self) -> bool {
        (self.flags_lo() as u32 & NODE_FLAG_REQUEST_SUBMITTED) != 0
    }

    /// Returns `true` if `NODE_FLAG_IS_ROOT` is set.
    #[inline]
    pub const fn is_root(self) -> bool {
        (self.flags_lo() as u32 & NODE_FLAG_IS_ROOT) != 0
    }

    /// Returns `true` if `NODE_FLAG_CHILDREN_COMPLETE` is set (all 4 horizontal child
    /// quadrants have drawable coverage).
    #[inline]
    pub const fn children_complete(self) -> bool {
        (self.flags_lo() as u32 & NODE_FLAG_CHILDREN_COMPLETE) != 0
    }

    /// Returns the 24-bit `child_ptr` (or `NO_CHILDREN`/`EMPTY_CHILDREN`).
    #[inline]
    pub const fn child_ptr(self) -> u32 {
        self.0[3] & NODE_PTR_MASK
    }

    /// Returns the 8-bit `flags_hi` field from `word3[31..24]`.
    #[inline]
    pub const fn flags_hi(self) -> u8 {
        (self.0[3] >> 24) as u8
    }

    /// Returns `true` if the node points to a contiguous block of `1..=8` children.
    #[inline]
    pub const fn has_children(self) -> bool {
        let ptr = self.child_ptr();
        ptr != NO_CHILDREN && ptr != EMPTY_CHILDREN
    }

    /// Returns the number of contiguous children (`0` if `NO_CHILDREN`/`EMPTY_CHILDREN`, else `1..=8`).
    #[inline]
    pub const fn child_count(self) -> u8 {
        if !self.has_children() {
            0
        } else {
            ((self.flags_hi() as u32) & NODE_CHILD_COUNT_MASK) as u8 + 1
        }
    }

    /// Returns `Some((start_idx, count))` if this node has contiguous children.
    #[inline]
    pub const fn child_range(self) -> Option<(u32, u8)> {
        if self.has_children() {
            Some((self.child_ptr(), self.child_count()))
        } else {
            None
        }
    }

    /// Returns a copy with `mesh_id` updated, preserving `flags_lo`.
    #[inline]
    pub const fn with_mesh_id(mut self, mesh_id: u32) -> Self {
        self.0[2] = (self.0[2] & !NODE_PTR_MASK) | (mesh_id & NODE_PTR_MASK);
        self
    }

    /// Returns a copy with `NODE_FLAG_REQUEST_SUBMITTED` set or cleared.
    #[inline]
    pub const fn with_request_submitted(mut self, submitted: bool) -> Self {
        let bit = NODE_FLAG_REQUEST_SUBMITTED << 24;
        if submitted {
            self.0[2] |= bit;
        } else {
            self.0[2] &= !bit;
        }
        self
    }

    /// Returns a copy with `NODE_FLAG_IS_ROOT` set or cleared.
    #[inline]
    pub const fn with_is_root(mut self, is_root: bool) -> Self {
        let bit = NODE_FLAG_IS_ROOT << 24;
        if is_root {
            self.0[2] |= bit;
        } else {
            self.0[2] &= !bit;
        }
        self
    }

    /// Returns a copy with `NODE_FLAG_CHILDREN_COMPLETE` set or cleared.
    #[inline]
    pub const fn with_children_complete(mut self, complete: bool) -> Self {
        let bit = NODE_FLAG_CHILDREN_COMPLETE << 24;
        if complete {
            self.0[2] |= bit;
        } else {
            self.0[2] &= !bit;
        }
        self
    }

    /// Returns a copy with `child_ptr` and `child_count` updated.
    #[inline]
    pub const fn with_children(mut self, child_ptr: u32, child_count: u8) -> Self {
        let count_m1 =
            if child_ptr == NO_CHILDREN || child_ptr == EMPTY_CHILDREN || child_count == 0 {
                0u32
            } else {
                ((child_count - 1) as u32) & NODE_CHILD_COUNT_MASK
            };
        self.0[3] = (child_ptr & NODE_PTR_MASK) | (count_m1 << 24);
        self
    }

    /// Returns `true` if this node is a root with no mesh and no children (unused slot).
    #[inline]
    pub const fn is_empty_slot(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0 && self.mesh_id() == NULL_MESH && !self.has_children()
    }
}

/// Coalescing contiguous block arena with size-binned free-lists for `1..=8` child blocks.
///
/// Guarantees every internal node's children occupy a single contiguous range
/// `child_ptr .. child_ptr + child_count` inside the GPU `node_buffer`.
#[derive(Debug, Clone)]
pub struct ChildBlockArena {
    /// Maximum capacity in node slots.
    capacity: usize,
    /// Exclusive upper bound of ever-allocated slots.
    high_water: usize,
    /// Currently allocated slots.
    allocated: usize,
    /// Free intervals keyed by starting slot offset (`start -> len`).
    free_by_start: BTreeMap<u32, u32>,
    /// Size-binned free sets for exact `1..=8` O(log n) lookup (`len - 1`).
    bins: [BTreeSet<u32>; MAX_CHILDREN_PER_NODE],
    /// Coalesced free intervals strictly larger than 8 slots (`len > 8`).
    overflow: BTreeSet<u32>,
}

impl ChildBlockArena {
    /// Creates an arena with maximum capacity `capacity` (clamped to [`MAX_NODE_CAPACITY`]).
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.min(MAX_NODE_CAPACITY),
            high_water: 0,
            allocated: 0,
            free_by_start: BTreeMap::new(),
            bins: Default::default(),
            overflow: BTreeSet::new(),
        }
    }

    /// Maximum number of node slots addressable by this arena.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Exclusive upper bound of slots touched (determines minimum GPU buffer size).
    #[inline]
    pub fn high_water(&self) -> usize {
        self.high_water
    }

    /// Total number of currently allocated slots.
    #[inline]
    pub fn allocated(&self) -> usize {
        self.allocated
    }

    /// Number of fragmented free intervals currently tracked.
    #[inline]
    pub fn free_span_count(&self) -> usize {
        self.free_by_start.len()
    }

    fn index_insert(&mut self, start: u32, len: u32) {
        debug_assert!(len > 0);
        self.free_by_start.insert(start, len);
        if (len as usize) <= MAX_CHILDREN_PER_NODE {
            self.bins[len as usize - 1].insert(start);
        } else {
            self.overflow.insert(start);
        }
    }

    fn index_remove(&mut self, start: u32, len: u32) {
        let removed = self.free_by_start.remove(&start);
        debug_assert_eq!(removed, Some(len));
        if (len as usize) <= MAX_CHILDREN_PER_NODE {
            self.bins[len as usize - 1].remove(&start);
        } else {
            self.overflow.remove(&start);
        }
    }

    /// Allocates a contiguous block of `len` slots (`1..=8`), returning the starting `node_id`.
    pub fn alloc(&mut self, len: u8) -> Option<u32> {
        let need = len as u32;
        if need == 0 || need as usize > MAX_CHILDREN_PER_NODE {
            return None;
        }

        // 1. Exact-fit bin first.
        let exact_bin = need as usize - 1;
        if let Some(&start) = self.bins[exact_bin].first() {
            self.index_remove(start, need);
            self.allocated += need as usize;
            return Some(start);
        }

        // 2. Next-larger bin `need+1 ..= 8` (splits remainder).
        for bin in (exact_bin + 1)..MAX_CHILDREN_PER_NODE {
            if let Some(&start) = self.bins[bin].first() {
                let span_len = (bin + 1) as u32;
                self.index_remove(start, span_len);
                let rem = span_len - need;
                if rem > 0 {
                    self.index_insert(start + need, rem);
                }
                self.allocated += need as usize;
                return Some(start);
            }
        }

        // 3. Overflow coalesced span (`len > 8`).
        if let Some(&start) = self.overflow.first() {
            let span_len = *self
                .free_by_start
                .get(&start)
                .expect("overflow span present");
            self.index_remove(start, span_len);
            let rem = span_len - need;
            if rem > 0 {
                self.index_insert(start + need, rem);
            }
            self.allocated += need as usize;
            return Some(start);
        }

        // 4. Bump from `high_water`.
        let end = self.high_water.checked_add(need as usize)?;
        if end > self.capacity {
            return None;
        }
        let start = self.high_water as u32;
        self.high_water = end;
        self.allocated += need as usize;
        Some(start)
    }

    /// Frees a previously allocated contiguous block `(start, len)` and coalesces neighbors.
    pub fn free(&mut self, start: u32, len: u8) {
        if len == 0 {
            return;
        }
        let mut s = start;
        let mut l = len as u32;
        debug_assert!((s as usize) + (l as usize) <= self.high_water);
        debug_assert!(self.allocated >= l as usize);
        self.allocated -= l as usize;

        // Coalesce with immediate predecessor if contiguous.
        if let Some((&prev_s, &prev_l)) = self.free_by_start.range(..s).next_back()
            && prev_s + prev_l == s
        {
            self.index_remove(prev_s, prev_l);
            s = prev_s;
            l += prev_l;
        }

        // Coalesce with immediate successor if contiguous.
        let end = s + l;
        if let Some(&next_l) = self.free_by_start.get(&end) {
            self.index_remove(end, next_l);
            l += next_l;
        }

        // If the coalesced span sits at the very tail, shrink `high_water`.
        if (s + l) as usize == self.high_water {
            self.high_water = s as usize;
        } else {
            self.index_insert(s, l);
        }
    }

    /// Clears all allocations back to empty.
    pub fn clear(&mut self) {
        self.high_water = 0;
        self.allocated = 0;
        self.free_by_start.clear();
        for b in &mut self.bins {
            b.clear();
        }
        self.overflow.clear();
    }

    /// Verifies arena invariants (no overlaps, no adjacent uncoalesced spans, accurate counts).
    pub fn verify_invariants(&self) -> Result<(), String> {
        let mut total_free = 0usize;
        let mut prev_end: Option<u32> = None;
        for (&s, &l) in &self.free_by_start {
            if l == 0 {
                return Err(format!("zero-length free span at {s}"));
            }
            if let Some(pe) = prev_end {
                if s < pe {
                    return Err(format!("overlapping free spans: prev_end={pe}, next={s}"));
                }
                if s == pe {
                    return Err(format!("uncoalesced adjacent free spans at {s}"));
                }
            }
            let end = s + l;
            if end as usize >= self.high_water && end as usize == self.high_water {
                return Err(format!("tail free span [{s}..{end}) was not trimmed"));
            }
            if end as usize > self.high_water {
                return Err(format!(
                    "free span [{s}..{end}) exceeds high_water {}",
                    self.high_water
                ));
            }
            if (l as usize) <= MAX_CHILDREN_PER_NODE {
                if !self.bins[l as usize - 1].contains(&s) {
                    return Err(format!("free span ({s}, {l}) missing from bin"));
                }
            } else if !self.overflow.contains(&s) {
                return Err(format!("free span ({s}, {l}) missing from overflow"));
            }
            total_free += l as usize;
            prev_end = Some(end);
        }
        let binned_count: usize =
            self.bins.iter().map(BTreeSet::len).sum::<usize>() + self.overflow.len();
        if binned_count != self.free_by_start.len() {
            return Err(format!(
                "bin index count {binned_count} != free_by_start len {}",
                self.free_by_start.len()
            ));
        }
        if self.allocated + total_free != self.high_water {
            return Err(format!(
                "slot leak: allocated={} + free={total_free} != high_water={}",
                self.allocated, self.high_water
            ));
        }
        Ok(())
    }
}

/// Minimal GPU upload batch emitted by [`NodeManager::take_update_batch`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodeUpdateBatch {
    /// Contiguous ranges `(first_node_id, nodes)` to write into the GPU `node_buffer`.
    pub arena_ranges: Vec<(u32, Vec<GpuNode>)>,
    /// Updated dense `top_level_node_ids` array (`Some` only when roots changed).
    pub top_level_roots: Option<Vec<u32>>,
    /// Geometry `mesh_id`s reclaimed by node collapses/removals (never `NULL_MESH`/`EMPTY_MESH`).
    pub reclaimed_mesh_ids: Vec<u32>,
    /// Minimum required GPU `node_buffer` length in nodes.
    pub high_water: u32,
}

impl NodeUpdateBatch {
    /// Returns `true` if there are no node, root, or reclamation updates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.arena_ranges.is_empty()
            && self.top_level_roots.is_none()
            && self.reclaimed_mesh_ids.is_empty()
    }
}

/// Outcome of attempting to collapse an internal node back into its parent leaf.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CollapseOutcome {
    /// Whether the collapse actually occurred.
    pub collapsed: bool,
    /// Number of direct child nodes freed.
    pub freed_children: usize,
    /// Geometry mesh IDs returned for reclamation (drawable meshes only).
    pub reclaimed_mesh_ids: Vec<u32>,
}

struct PendingChildSplit {
    expected: Vec<BrickKey>,
    ready: HashMap<BrickKey, u32>,
}

/// CPU mirror of the GPU `GpuNode` octree with atomic zero-hole `leaf -> inner` transitions.
pub struct NodeManager {
    nodes: Vec<GpuNode>,
    parents: Vec<u32>,
    required_quads: Vec<u8>,
    required_octants: Vec<u8>,
    key_to_node: HashMap<BrickKey, u32>,
    top_level_roots: Vec<u32>,
    root_positions: HashMap<u32, usize>,
    in_flight_requests: HashSet<BrickKey>,
    pending_splits: HashMap<BrickKey, PendingChildSplit>,
    dirty_nodes: BTreeSet<u32>,
    roots_dirty: bool,
    reclaimed_mesh_ids: Vec<u32>,
    arena: ChildBlockArena,
    backpressure_paused: bool,
}

impl Default for NodeManager {
    fn default() -> Self {
        Self::new(MAX_NODE_CAPACITY)
    }
}

impl NodeManager {
    /// Creates a new `NodeManager` with maximum slot capacity `capacity`.
    pub fn new(capacity: usize) -> Self {
        Self {
            nodes: Vec::new(),
            parents: Vec::new(),
            required_quads: Vec::new(),
            required_octants: Vec::new(),
            key_to_node: HashMap::new(),
            top_level_roots: Vec::new(),
            root_positions: HashMap::new(),
            in_flight_requests: HashSet::new(),
            pending_splits: HashMap::new(),
            dirty_nodes: BTreeSet::new(),
            roots_dirty: false,
            reclaimed_mesh_ids: Vec::new(),
            arena: ChildBlockArena::new(capacity),
            backpressure_paused: false,
        }
    }

    /// Number of live (allocated) nodes in the octree.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.key_to_node.len()
    }

    /// High-water slot count determining minimum GPU `node_buffer` length.
    #[inline]
    pub fn high_water(&self) -> usize {
        self.arena.high_water()
    }

    /// Dense slice of top-level `L4` root node indices.
    #[inline]
    pub fn top_level_roots(&self) -> &[u32] {
        &self.top_level_roots
    }

    /// Mirror slice of all `GpuNode` slots up to `high_water()`.
    #[inline]
    pub fn nodes(&self) -> &[GpuNode] {
        let hw = self.arena.high_water().min(self.nodes.len());
        &self.nodes[..hw]
    }

    /// Looks up a node ID by [`BrickKey`].
    #[inline]
    pub fn node_id(&self, key: BrickKey) -> Option<u32> {
        self.key_to_node.get(&key).copied()
    }

    /// Looks up a node by ID.
    #[inline]
    pub fn node(&self, node_id: u32) -> Option<GpuNode> {
        self.nodes.get(node_id as usize).copied()
    }

    /// Looks up the parent node ID for `node_id` (`NO_PARENT` for roots).
    #[inline]
    pub fn parent_id(&self, node_id: u32) -> Option<u32> {
        self.parents.get(node_id as usize).copied()
    }

    /// Returns whether VRAM backpressure is currently pausing new requests.
    #[inline]
    pub fn is_backpressure_paused(&self) -> bool {
        self.backpressure_paused
    }

    /// Sets the VRAM backpressure pause flag (driven by [`NodeCleaner`]).
    #[inline]
    pub fn set_backpressure_paused(&mut self, paused: bool) {
        self.backpressure_paused = paused;
    }

    /// Returns the number of currently deduplicated in-flight requests.
    #[inline]
    pub fn in_flight_request_count(&self) -> usize {
        self.in_flight_requests.len()
    }

    /// Returns `true` if `key` is currently tracked as an in-flight GPU request.
    #[inline]
    pub fn is_request_in_flight(&self, key: BrickKey) -> bool {
        self.in_flight_requests.contains(&key)
    }

    /// Iterates over all keys currently tracked in `in_flight_requests`.
    #[inline]
    pub fn in_flight_requests(&self) -> impl Iterator<Item = BrickKey> + '_ {
        self.in_flight_requests.iter().copied()
    }

    /// Returns `true` if `key` exists in the octree and its `NODE_FLAG_CHILDREN_COMPLETE`
    /// flag is currently set.
    #[inline]
    pub fn is_children_complete(&self, key: BrickKey) -> bool {
        self.key_to_node
            .get(&key)
            .and_then(|&id| self.nodes.get(id as usize))
            .is_some_and(|n| n.children_complete())
    }

    /// Returns the 4-bit required horizontal quadrant mask for `key` (defaults to `0x0F`).
    #[inline]
    pub fn required_quad_mask(&self, key: BrickKey) -> u8 {
        self.key_to_node
            .get(&key)
            .and_then(|&id| self.required_quads.get(id as usize))
            .copied()
            .unwrap_or(0x0F)
            & 0x0F
    }

    /// Returns the 4-bit horizontal quadrant mask currently covered by direct children
    /// of `key` that have a drawable mesh or a complete subtree.
    pub fn covered_quad_mask(&self, key: BrickKey) -> u8 {
        let Some(&id) = self.key_to_node.get(&key) else {
            return 0;
        };
        let Some((ptr, count)) = self.nodes[id as usize].child_range() else {
            return 0;
        };
        let mut quad_mask = 0u8;
        for i in 0..u32::from(count) {
            let child = self.nodes[(ptr + i) as usize];
            if child.has_drawable_mesh() || child.children_complete() {
                let ck = child.brick_key();
                let q = ((ck.z.rem_euclid(2) as u8) << 1) | (ck.x.rem_euclid(2) as u8);
                quad_mask |= 1u8 << q;
            }
        }
        quad_mask
    }

    /// Sets the 4-bit required horizontal quadrant mask for `key` (based on which
    /// quadrants actually contain voxels in `key`'s brick) and recomputes
    /// `NODE_FLAG_CHILDREN_COMPLETE` upward.
    pub fn set_required_quads(&mut self, key: BrickKey, mask: u8) {
        let Some(&id) = self.key_to_node.get(&key) else {
            return;
        };
        let clamped = mask & 0x0F;
        if self.required_quads[id as usize] != clamped {
            self.required_quads[id as usize] = clamped;
            self.refresh_children_complete(id);
        }
    }

    /// Returns the authoritative 8-bit required octant mask for `key` (`0` = unset,
    /// fall back to 4-bit `required_quad_mask`).
    #[inline]
    pub fn required_octant_mask(&self, key: BrickKey) -> u8 {
        self.key_to_node
            .get(&key)
            .and_then(|&id| self.required_octants.get(id as usize))
            .copied()
            .unwrap_or(0)
    }

    /// Returns the 8-bit octant mask `((oy << 2) | (oz << 1) | ox)` currently covered
    /// by direct children of `key` that have a drawable mesh or a complete subtree.
    pub fn covered_octant_mask(&self, key: BrickKey) -> u8 {
        let Some(&id) = self.key_to_node.get(&key) else {
            return 0;
        };
        let Some((ptr, count)) = self.nodes[id as usize].child_range() else {
            return 0;
        };
        let mut oct_mask = 0u8;
        for i in 0..u32::from(count) {
            let child = self.nodes[(ptr + i) as usize];
            if child.has_drawable_mesh() || child.children_complete() {
                let ck = child.brick_key();
                let oct = ((ck.y.rem_euclid(2) as u8) << 2)
                    | ((ck.z.rem_euclid(2) as u8) << 1)
                    | (ck.x.rem_euclid(2) as u8);
                oct_mask |= 1u8 << oct;
            }
        }
        oct_mask
    }

    /// Sets the authoritative 8-bit required octant mask for `key` (`0` clears the
    /// override and reverts to 4-bit `required_quads`) and recomputes
    /// `NODE_FLAG_CHILDREN_COMPLETE` upward.
    pub fn set_required_octants(&mut self, key: BrickKey, mask: u8) {
        let Some(&id) = self.key_to_node.get(&key) else {
            return;
        };
        if self.required_octants[id as usize] != mask {
            self.required_octants[id as usize] = mask;
            self.refresh_children_complete(id);
        }
    }

    /// Returns `true` if `key` currently has a pending `leaf -> inner` split.
    #[inline]
    pub fn has_pending_split(&self, key: BrickKey) -> bool {
        self.pending_splits.contains_key(&key)
    }

    /// Clears all octree state.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.parents.clear();
        self.required_quads.clear();
        self.required_octants.clear();
        self.key_to_node.clear();
        self.top_level_roots.clear();
        self.root_positions.clear();
        self.in_flight_requests.clear();
        self.pending_splits.clear();
        self.dirty_nodes.clear();
        self.reclaimed_mesh_ids.clear();
        self.arena.clear();
        self.roots_dirty = true;
        self.backpressure_paused = false;
    }

    fn ensure_storage_len(&mut self, len: usize) {
        if self.nodes.len() < len {
            self.nodes.resize(len, GpuNode::EMPTY);
            self.parents.resize(len, NO_PARENT);
            self.required_quads.resize(len, 0x0F);
            self.required_octants.resize(len, 0);
        }
    }

    fn mark_dirty(&mut self, node_id: u32) {
        self.dirty_nodes.insert(node_id);
    }

    /// Inserts (or updates) a top-level `L4` root node.
    pub fn insert_root(&mut self, key: BrickKey, mesh_id: u32) -> Option<u32> {
        debug_assert_eq!(key.level, MAX_LEVEL, "top-level roots must be at MAX_LEVEL");
        if let Some(&existing) = self.key_to_node.get(&key) {
            if mesh_id != NULL_MESH {
                let old = self.nodes[existing as usize];
                let prev_mesh = old.mesh_id();
                if prev_mesh < EMPTY_MESH && prev_mesh != mesh_id {
                    self.reclaimed_mesh_ids.push(prev_mesh);
                }
                self.nodes[existing as usize] = old
                    .with_mesh_id(mesh_id)
                    .with_is_root(true)
                    .with_request_submitted(false);
                self.in_flight_requests.remove(&key);
                self.mark_dirty(existing);
            }
            return Some(existing);
        }

        let id = self.arena.alloc(1)?;
        self.ensure_storage_len(self.arena.high_water());
        self.nodes[id as usize] = GpuNode::leaf(key, mesh_id, true);
        self.parents[id as usize] = NO_PARENT;
        self.required_quads[id as usize] = 0x0F;
        self.required_octants[id as usize] = 0;
        self.key_to_node.insert(key, id);
        let pos = self.top_level_roots.len();
        self.top_level_roots.push(id);
        self.root_positions.insert(id, pos);
        self.roots_dirty = true;
        self.mark_dirty(id);
        Some(id)
    }

    /// Removes a top-level root and recursively frees all of its descendants.
    /// Returns drawable `mesh_id`s reclaimed from the root and its subtree.
    pub fn remove_root(&mut self, key: BrickKey) -> Vec<u32> {
        let Some(&root_id) = self.key_to_node.get(&key) else {
            return Vec::new();
        };
        if !self.nodes[root_id as usize].is_root() {
            return Vec::new();
        }
        let mut reclaimed = Vec::new();
        self.free_subtree_recursive(root_id, &mut reclaimed);

        // Swap-remove from dense `top_level_roots`.
        if let Some(pos) = self.root_positions.remove(&root_id) {
            let last = self.top_level_roots.pop().expect("root present");
            if pos < self.top_level_roots.len() {
                self.top_level_roots[pos] = last;
                self.root_positions.insert(last, pos);
            }
            self.roots_dirty = true;
        }
        let root_mesh = self.nodes[root_id as usize].mesh_id();
        if root_mesh < EMPTY_MESH {
            reclaimed.push(root_mesh);
        }
        self.key_to_node.remove(&key);
        self.in_flight_requests.remove(&key);
        self.pending_splits.remove(&key);
        self.nodes[root_id as usize] = GpuNode::EMPTY;
        self.parents[root_id as usize] = NO_PARENT;
        self.required_quads[root_id as usize] = 0x0F;
        self.required_octants[root_id as usize] = 0;
        self.arena.free(root_id, 1);
        self.mark_dirty(root_id);
        self.reclaimed_mesh_ids.extend_from_slice(&reclaimed);
        reclaimed
    }

    fn free_subtree_recursive(&mut self, parent_id: u32, reclaimed: &mut Vec<u32>) {
        let parent_node = self.nodes[parent_id as usize];
        let Some((child_ptr, child_count)) = parent_node.child_range() else {
            return;
        };
        for i in 0..u32::from(child_count) {
            let cid = child_ptr + i;
            self.free_subtree_recursive(cid, reclaimed);
            let cnode = self.nodes[cid as usize];
            let ckey = cnode.brick_key();
            let cmesh = cnode.mesh_id();
            if cmesh < EMPTY_MESH {
                reclaimed.push(cmesh);
            }
            self.key_to_node.remove(&ckey);
            self.in_flight_requests.remove(&ckey);
            self.pending_splits.remove(&ckey);
            self.nodes[cid as usize] = GpuNode::EMPTY;
            self.parents[cid as usize] = NO_PARENT;
            self.required_quads[cid as usize] = 0x0F;
            self.required_octants[cid as usize] = 0;
            self.mark_dirty(cid);
        }
        self.arena.free(child_ptr, child_count);
        self.nodes[parent_id as usize] = parent_node
            .with_children(NO_CHILDREN, 0)
            .with_children_complete(false)
            .with_request_submitted(false);
        self.mark_dirty(parent_id);
        let grand_parent = self.parents[parent_id as usize];
        if grand_parent != NO_PARENT {
            self.refresh_children_complete(grand_parent);
        }
    }

    /// Updates a node's `mesh_id`. Clears `request_submitted` only if the node
    /// previously had no mesh (`NULL_MESH`) so an in-flight child-refinement
    /// request on an already-drawable parent is not prematurely reset by a
    /// neighbor re-mesh. Returns the previous drawable `mesh_id` if replaced.
    pub fn set_node_mesh(&mut self, key: BrickKey, mesh_id: u32) -> Option<u32> {
        let &id = self.key_to_node.get(&key)?;
        let old = self.nodes[id as usize];
        let prev = old.mesh_id();
        let mut updated = old.with_mesh_id(mesh_id);
        if prev == NULL_MESH {
            updated = updated.with_request_submitted(false);
            self.in_flight_requests.remove(&key);
        }
        self.nodes[id as usize] = updated;
        self.mark_dirty(id);
        let parent_id = self.parents[id as usize];
        if parent_id != NO_PARENT {
            self.refresh_children_complete(parent_id);
        }
        if prev < EMPTY_MESH && prev != mesh_id {
            self.reclaimed_mesh_ids.push(prev);
            Some(prev)
        } else {
            None
        }
    }

    /// Begins an atomic zero-hole `leaf -> inner` transition for `parent_key`.
    ///
    /// The parent retains its own valid `mesh_id` and `child_ptr = NO_CHILDREN` until
    /// every child in `required_children` receives a mesh via [`Self::complete_child_mesh`].
    /// Returns the subset of child keys that still need to be meshed.
    pub fn begin_split(
        &mut self,
        parent_key: BrickKey,
        required_children: &[BrickKey],
    ) -> Vec<BrickKey> {
        let Some(&parent_id) = self.key_to_node.get(&parent_key) else {
            return Vec::new();
        };
        if self.nodes[parent_id as usize].has_children() {
            return Vec::new();
        }
        if parent_key.level == 0 {
            return Vec::new();
        }
        if required_children.is_empty() {
            // Subdivided with zero non-empty children: mark EMPTY_CHILDREN immediately.
            self.nodes[parent_id as usize] = self.nodes[parent_id as usize]
                .with_children(EMPTY_CHILDREN, 0)
                .with_request_submitted(false);
            self.in_flight_requests.remove(&parent_key);
            self.mark_dirty(parent_id);
            return Vec::new();
        }

        let mut expected = Vec::with_capacity(required_children.len().min(MAX_CHILDREN_PER_NODE));
        let mut seen = HashSet::new();
        for &ck in required_children {
            if ck.parent() == Some(parent_key)
                && seen.insert(ck)
                && expected.len() < MAX_CHILDREN_PER_NODE
            {
                expected.push(ck);
            }
        }
        if expected.is_empty() {
            return Vec::new();
        }
        let needed = expected.clone();
        self.pending_splits.insert(
            parent_key,
            PendingChildSplit {
                expected,
                ready: HashMap::new(),
            },
        );
        needed
    }

    /// Supplies a finished child mesh for a pending split started by [`Self::begin_split`].
    ///
    /// Once all required children are ready, allocates a contiguous child block and
    /// atomically swaps the parent's `child_ptr` / `child_count` so no frame can ever
    /// observe a hole. Returns `true` when the atomic switch completes.
    pub fn complete_child_mesh(
        &mut self,
        parent_key: BrickKey,
        child_key: BrickKey,
        mesh_id: u32,
    ) -> bool {
        if mesh_id == NULL_MESH {
            return false;
        }
        let Some(split) = self.pending_splits.get_mut(&parent_key) else {
            return false;
        };
        if !split.expected.contains(&child_key) {
            return false;
        }
        split.ready.insert(child_key, mesh_id);
        if split.ready.len() < split.expected.len() {
            return false;
        }

        let split = self.pending_splits.remove(&parent_key).expect("present");
        let children: Vec<(BrickKey, u32)> = split
            .expected
            .into_iter()
            .map(|ck| (ck, *split.ready.get(&ck).expect("ready")))
            .collect();
        self.set_children(parent_key, &children).is_some()
    }

    /// Cancels a pending split and clears `request_submitted` so the parent may be re-requested.
    pub fn cancel_split(&mut self, parent_key: BrickKey) {
        self.pending_splits.remove(&parent_key);
        self.in_flight_requests.remove(&parent_key);
        if let Some(&id) = self.key_to_node.get(&parent_key) {
            let old = self.nodes[id as usize];
            if old.is_request_submitted() {
                self.nodes[id as usize] = old.with_request_submitted(false);
                self.mark_dirty(id);
            }
        }
    }

    /// Atomically replaces or attaches the contiguous child block (`1..=8`) for `parent_key`.
    ///
    /// Every child must have `mesh_id != NULL_MESH` so leaves always obey §7.1 invariant 2.
    /// The parent's own `mesh_id` is preserved intact. Returns `Some(child_ptr)` on success.
    pub fn set_children(
        &mut self,
        parent_key: BrickKey,
        children: &[(BrickKey, u32)],
    ) -> Option<u32> {
        let &parent_id = self.key_to_node.get(&parent_key)?;
        if parent_key.level == 0 || children.len() > MAX_CHILDREN_PER_NODE {
            return None;
        }
        if children.is_empty() {
            let old = self.nodes[parent_id as usize];
            if let Some((old_ptr, old_count)) = old.child_range() {
                let mut reclaimed = Vec::new();
                self.free_subtree_recursive(parent_id, &mut reclaimed);
                self.reclaimed_mesh_ids.extend_from_slice(&reclaimed);
                let _ = (old_ptr, old_count);
            }
            self.nodes[parent_id as usize] = self.nodes[parent_id as usize]
                .with_children(EMPTY_CHILDREN, 0)
                .with_request_submitted(false);
            self.in_flight_requests.remove(&parent_key);
            self.pending_splits.remove(&parent_key);
            self.mark_dirty(parent_id);
            return Some(EMPTY_CHILDREN);
        }

        // Reject any invalid child before mutating state.
        let mut unique = HashSet::new();
        for &(ck, mesh_id) in children {
            if ck.parent() != Some(parent_key) || mesh_id == NULL_MESH || !unique.insert(ck) {
                return None;
            }
        }

        // If parent already had children, free the old block (preserving any nested subtrees? No,
        // callers collapsing/replacing replace direct children cleanly).
        if self.nodes[parent_id as usize].has_children() {
            let mut reclaimed = Vec::new();
            self.free_subtree_recursive(parent_id, &mut reclaimed);
            self.reclaimed_mesh_ids.extend_from_slice(&reclaimed);
        }

        let count = children.len() as u8;
        let child_ptr = self.arena.alloc(count)?;
        self.ensure_storage_len(self.arena.high_water());

        for (i, &(ck, mesh_id)) in children.iter().enumerate() {
            let cid = child_ptr + i as u32;
            self.nodes[cid as usize] = GpuNode::leaf(ck, mesh_id, false);
            self.parents[cid as usize] = parent_id;
            self.required_quads[cid as usize] = 0x0F;
            self.required_octants[cid as usize] = 0;
            self.key_to_node.insert(ck, cid);
            self.in_flight_requests.remove(&ck);
            self.mark_dirty(cid);
        }

        let parent_node = self.nodes[parent_id as usize];
        self.nodes[parent_id as usize] = parent_node
            .with_children(child_ptr, count)
            .with_request_submitted(false);
        self.in_flight_requests.remove(&parent_key);
        self.pending_splits.remove(&parent_key);
        self.mark_dirty(parent_id);
        self.refresh_children_complete(parent_id);
        Some(child_ptr)
    }

    /// Inserts or updates a single child under `parent_key` **without** freeing
    /// existing siblings' nested subtrees (order-independent registration).
    ///
    /// If `child_key` already exists, its `mesh_id` is updated in place. Otherwise
    /// allocates a contiguous block of `old_count + 1`, copies existing direct
    /// children verbatim (updating grandchild parent backlinks and `key_to_node`),
    /// appends the new leaf, frees only the old direct-child block, and updates
    /// the parent pointer atomically.
    pub fn upsert_child(
        &mut self,
        parent_key: BrickKey,
        child_key: BrickKey,
        mesh_id: u32,
    ) -> Option<u32> {
        let &parent_id = self.key_to_node.get(&parent_key)?;
        if parent_key.level == 0 || child_key.parent() != Some(parent_key) || mesh_id == NULL_MESH {
            return None;
        }

        // Fast path: child already exists — update mesh_id in place, keeping subtree intact.
        if let Some(&cid) = self.key_to_node.get(&child_key) {
            let old = self.nodes[cid as usize];
            if old.mesh_id() != mesh_id {
                self.nodes[cid as usize] = old.with_mesh_id(mesh_id);
                self.mark_dirty(cid);
                self.refresh_children_complete(parent_id);
            }
            self.in_flight_requests.remove(&child_key);
            return Some(cid);
        }

        let parent_node = self.nodes[parent_id as usize];
        let existing_range = parent_node.child_range();
        let old_count = existing_range.map_or(0, |(_, c)| c);
        if usize::from(old_count) >= MAX_CHILDREN_PER_NODE {
            return None;
        }
        let new_count = old_count + 1;
        let new_ptr = self.arena.alloc(new_count)?;
        self.ensure_storage_len(self.arena.high_water());

        // Copy existing direct children verbatim while re-pointing grandchildren.
        if let Some((old_ptr, cnt)) = existing_range {
            for i in 0..u32::from(cnt) {
                let old_cid = old_ptr + i;
                let new_cid = new_ptr + i;
                let child_node = self.nodes[old_cid as usize];
                let child_req = self.required_quads[old_cid as usize];
                let child_oct_req = self.required_octants[old_cid as usize];
                let ck = child_node.brick_key();
                self.nodes[new_cid as usize] = child_node;
                self.parents[new_cid as usize] = parent_id;
                self.required_quads[new_cid as usize] = child_req;
                self.required_octants[new_cid as usize] = child_oct_req;
                self.key_to_node.insert(ck, new_cid);
                if let Some((g_ptr, g_cnt)) = child_node.child_range() {
                    for g in 0..u32::from(g_cnt) {
                        self.parents[(g_ptr + g) as usize] = new_cid;
                    }
                }
                self.mark_dirty(new_cid);
            }
            // Free only the old direct-child block (descendants moved intact above).
            self.arena.free(old_ptr, cnt);
        }

        let new_leaf_id = new_ptr + u32::from(old_count);
        self.nodes[new_leaf_id as usize] = GpuNode::leaf(child_key, mesh_id, false);
        self.parents[new_leaf_id as usize] = parent_id;
        self.required_quads[new_leaf_id as usize] = 0x0F;
        self.required_octants[new_leaf_id as usize] = 0;
        self.key_to_node.insert(child_key, new_leaf_id);
        self.in_flight_requests.remove(&child_key);
        self.mark_dirty(new_leaf_id);

        // Preserve `request_submitted` on `parent_id` until `refresh_children_complete`
        // confirms all required horizontal quadrants are covered; clearing it on partial
        // child insertion would trigger redundant GPU re-requests while siblings load.
        self.nodes[parent_id as usize] =
            self.nodes[parent_id as usize].with_children(new_ptr, new_count);
        self.pending_splits.remove(&parent_key);
        self.mark_dirty(parent_id);
        self.refresh_children_complete(parent_id);
        Some(new_leaf_id)
    }

    /// Recomputes `NODE_FLAG_CHILDREN_COMPLETE` on `start_id` and propagates upward.
    ///
    /// A parent's children are horizontally complete iff every required `(ox, oz)`
    /// quadrant (default `0x0F`, or the parent brick's occupied quadrants) is covered
    /// by at least one direct child that has a drawable mesh or a complete subtree.
    /// When a node transitions to complete, any in-flight refinement request on that
    /// node is automatically fulfilled.
    fn refresh_children_complete(&mut self, start_id: u32) {
        let mut cur = start_id;
        while cur != NO_PARENT && (cur as usize) < self.nodes.len() {
            let node = self.nodes[cur as usize];
            let oct_req = self.required_octants.get(cur as usize).copied().unwrap_or(0);
            let req = self.required_quads.get(cur as usize).copied().unwrap_or(0x0F) & 0x0F;
            let complete = if oct_req != 0 {
                if let Some((ptr, count)) = node.child_range() {
                    let mut oct_mask = 0u8;
                    for i in 0..u32::from(count) {
                        let child = self.nodes[(ptr + i) as usize];
                        if child.has_drawable_mesh() || child.children_complete() {
                            let ck = child.brick_key();
                            let oct = ((ck.y.rem_euclid(2) as u8) << 2)
                                | ((ck.z.rem_euclid(2) as u8) << 1)
                                | (ck.x.rem_euclid(2) as u8);
                            oct_mask |= 1u8 << oct;
                        }
                    }
                    (oct_mask & oct_req) == oct_req
                } else {
                    false
                }
            } else if req == 0 {
                false
            } else if let Some((ptr, count)) = node.child_range() {
                let mut quad_mask = 0u8;
                for i in 0..u32::from(count) {
                    let child = self.nodes[(ptr + i) as usize];
                    if child.has_drawable_mesh() || child.children_complete() {
                        let ck = child.brick_key();
                        let q = ((ck.z.rem_euclid(2) as u8) << 1) | (ck.x.rem_euclid(2) as u8);
                        quad_mask |= 1u8 << q;
                    }
                }
                (quad_mask & req) == req
            } else {
                false
            };
            if complete {
                let key = node.brick_key();
                self.in_flight_requests.remove(&key);
                if node.children_complete() && !node.is_request_submitted() {
                    break;
                }
                self.nodes[cur as usize] = node
                    .with_children_complete(true)
                    .with_request_submitted(false);
                self.mark_dirty(cur);
            } else {
                if !node.children_complete() {
                    break;
                }
                self.nodes[cur as usize] = node.with_children_complete(false);
                self.mark_dirty(cur);
            }
            cur = self.parents[cur as usize];
        }
    }

    /// Deduplicates GPU `request_queue` keys, respecting VRAM backpressure pause.
    ///
    /// Returns only newly accepted keys and marks `NODE_FLAG_REQUEST_SUBMITTED` in the mirror.
    pub fn submit_gpu_requests(&mut self, keys: &[BrickKey]) -> Vec<BrickKey> {
        if self.backpressure_paused || keys.is_empty() {
            return Vec::new();
        }
        let mut accepted = Vec::new();
        for &key in keys {
            if !self.in_flight_requests.insert(key) {
                continue;
            }
            if let Some(&id) = self.key_to_node.get(&key) {
                let old = self.nodes[id as usize];
                if !old.is_request_submitted() {
                    self.nodes[id as usize] = old.with_request_submitted(true);
                    self.mark_dirty(id);
                }
            }
            accepted.push(key);
        }
        accepted
    }

    /// Clears a request from deduplication tracking and unsets `request_submitted` on the node.
    pub fn fulfill_request(&mut self, key: BrickKey) {
        self.clear_request_bit(key);
    }

    /// Alias for clearing a rejected/cancelled request so it can be re-requested later.
    pub fn reject_request(&mut self, key: BrickKey) {
        self.clear_request_bit(key);
    }

    fn clear_request_bit(&mut self, key: BrickKey) {
        self.in_flight_requests.remove(&key);
        if let Some(&id) = self.key_to_node.get(&key) {
            let old = self.nodes[id as usize];
            if old.is_request_submitted() {
                self.nodes[id as usize] = old.with_request_submitted(false);
                self.mark_dirty(id);
            }
        }
    }

    /// Collapses a node's direct all-leaf children back into `parent_id`, preserving the
    /// parent's own valid mesh (zero holes) and never freeing a root or a node with active
    /// nested children.
    pub fn collapse_node(&mut self, parent_id: u32) -> CollapseOutcome {
        let Some(&parent_node) = self.nodes.get(parent_id as usize) else {
            return CollapseOutcome::default();
        };
        let Some((child_ptr, child_count)) = parent_node.child_range() else {
            return CollapseOutcome::default();
        };
        // Parent must keep a real drawable fallback mesh so collapsing never introduces a hole.
        if !parent_node.has_drawable_mesh() {
            return CollapseOutcome::default();
        }
        // Only collapse when all direct children are leaves (no active grandchildren).
        for i in 0..u32::from(child_count) {
            if self.nodes[(child_ptr + i) as usize].has_children() {
                return CollapseOutcome::default();
            }
        }

        let mut reclaimed = Vec::with_capacity(child_count as usize);
        for i in 0..u32::from(child_count) {
            let cid = child_ptr + i;
            let cnode = self.nodes[cid as usize];
            if cnode.is_root() {
                return CollapseOutcome::default();
            }
            let ckey = cnode.brick_key();
            let cmesh = cnode.mesh_id();
            if cmesh < EMPTY_MESH {
                reclaimed.push(cmesh);
            }
            self.key_to_node.remove(&ckey);
            self.in_flight_requests.remove(&ckey);
            self.pending_splits.remove(&ckey);
            self.nodes[cid as usize] = GpuNode::EMPTY;
            self.parents[cid as usize] = NO_PARENT;
            self.required_quads[cid as usize] = 0x0F;
            self.required_octants[cid as usize] = 0;
            self.mark_dirty(cid);
        }

        self.arena.free(child_ptr, child_count);
        self.nodes[parent_id as usize] = parent_node
            .with_children(NO_CHILDREN, 0)
            .with_children_complete(false)
            .with_request_submitted(false);
        self.mark_dirty(parent_id);
        let grand_parent = self.parents[parent_id as usize];
        if grand_parent != NO_PARENT {
            self.refresh_children_complete(grand_parent);
        }
        self.reclaimed_mesh_ids.extend_from_slice(&reclaimed);

        CollapseOutcome {
            collapsed: true,
            freed_children: child_count as usize,
            reclaimed_mesh_ids: reclaimed,
        }
    }

    /// Computes dynamic GPU `request_queue` limit using the spec §7.2 backpressure curve:
    /// `base_limit * (1 - queue_fill)^2`.
    #[inline]
    pub fn dynamic_request_limit(base_limit: u32, queue_fill: f32) -> u32 {
        let fill = queue_fill.clamp(0.0, 1.0);
        let factor = (1.0 - fill) * (1.0 - fill);
        ((base_limit as f32) * factor).floor() as u32
    }

    /// Drains all dirty node writes, root updates, and reclaimed mesh IDs into a minimal batch.
    pub fn take_update_batch(&mut self) -> NodeUpdateBatch {
        let hw = self.arena.high_water() as u32;
        let mut arena_ranges: Vec<(u32, Vec<GpuNode>)> = Vec::new();
        let mut cur_start: Option<u32> = None;
        let mut cur_end: u32 = 0;
        let mut cur_nodes: Vec<GpuNode> = Vec::new();

        for node_id in std::mem::take(&mut self.dirty_nodes) {
            if node_id >= hw {
                continue;
            }
            let node = self.nodes[node_id as usize];
            if cur_start.is_some() && node_id == cur_end {
                cur_nodes.push(node);
                cur_end += 1;
            } else {
                if let Some(start) = cur_start.take() {
                    arena_ranges.push((start, std::mem::take(&mut cur_nodes)));
                }
                cur_start = Some(node_id);
                cur_end = node_id + 1;
                cur_nodes.push(node);
            }
        }
        if let Some(start) = cur_start {
            arena_ranges.push((start, cur_nodes));
        }

        let top_level_roots = if self.roots_dirty {
            self.roots_dirty = false;
            Some(self.top_level_roots.clone())
        } else {
            None
        };

        let reclaimed_mesh_ids = std::mem::take(&mut self.reclaimed_mesh_ids);
        NodeUpdateBatch {
            arena_ranges,
            top_level_roots,
            reclaimed_mesh_ids,
            high_water: hw,
        }
    }

    /// Produces a complete GPU snapshot containing all live nodes and `top_level_roots`
    /// (used when a fresh `Renderer` replaces the previous one on pack reload).
    pub fn full_snapshot_batch(&self) -> NodeUpdateBatch {
        let hw = self.arena.high_water() as u32;
        let arena_ranges = if hw > 0 {
            vec![(0, self.nodes[..hw as usize].to_vec())]
        } else {
            Vec::new()
        };
        NodeUpdateBatch {
            arena_ranges,
            top_level_roots: Some(self.top_level_roots.clone()),
            reclaimed_mesh_ids: Vec::new(),
            high_water: hw,
        }
    }

    /// Verifies all octree, arena, bijection, and backlink invariants.
    pub fn verify_invariants(&self) -> Result<(), String> {
        self.arena.verify_invariants()?;

        if self.key_to_node.len() != self.arena.allocated() {
            return Err(format!(
                "key_to_node len {} != arena allocated {}",
                self.key_to_node.len(),
                self.arena.allocated()
            ));
        }

        let mut seen_nodes = HashSet::new();
        for (&key, &id) in &self.key_to_node {
            if (id as usize) >= self.arena.high_water() {
                return Err(format!("node {id} ({key:?}) >= high_water"));
            }
            if !seen_nodes.insert(id) {
                return Err(format!("duplicate node_id {id} in key_to_node"));
            }
            let node = self.nodes[id as usize];
            if node.brick_key() != key {
                return Err(format!(
                    "node {id} key mismatch: node={:?} map={key:?}",
                    node.brick_key()
                ));
            }
            if node.is_root() {
                if self.parents[id as usize] != NO_PARENT {
                    return Err(format!(
                        "root {id} has parent {}",
                        self.parents[id as usize]
                    ));
                }
                if !self.root_positions.contains_key(&id) {
                    return Err(format!("root {id} missing from root_positions"));
                }
            } else {
                let pid = self.parents[id as usize];
                if pid == NO_PARENT || (pid as usize) >= self.arena.high_water() {
                    return Err(format!("non-root {id} has invalid parent {pid}"));
                }
                let pnode = self.nodes[pid as usize];
                let Some((ptr, count)) = pnode.child_range() else {
                    return Err(format!("child {id} parent {pid} has no children"));
                };
                if id < ptr || id >= ptr + u32::from(count) {
                    return Err(format!(
                        "child {id} outside parent {pid} range [{ptr}..{})",
                        ptr + u32::from(count)
                    ));
                }
            }
            if let Some((ptr, count)) = node.child_range() {
                if count == 0 || count as usize > MAX_CHILDREN_PER_NODE {
                    return Err(format!("node {id} invalid child_count {count}"));
                }
                if (ptr as usize) + (count as usize) > self.arena.high_water() {
                    return Err(format!("node {id} children exceed high_water"));
                }
                for i in 0..u32::from(count) {
                    let cid = ptr + i;
                    if self.parents[cid as usize] != id {
                        return Err(format!(
                            "parent {id} child {cid} backlink mismatch ({})",
                            self.parents[cid as usize]
                        ));
                    }
                    let cnode = self.nodes[cid as usize];
                    if !cnode.has_mesh() {
                        return Err(format!("child {cid} of {id} has NULL_MESH"));
                    }
                    if self.key_to_node.get(&cnode.brick_key()) != Some(&cid) {
                        return Err(format!("child {cid} missing from key_to_node"));
                    }
                }
            }
        }

        if self.top_level_roots.len() != self.root_positions.len() {
            return Err("top_level_roots / root_positions length mismatch".into());
        }
        for (pos, &rid) in self.top_level_roots.iter().enumerate() {
            if self.root_positions.get(&rid) != Some(&pos) {
                return Err(format!("root_positions mismatch for root {rid} at {pos}"));
            }
            if !self.nodes[rid as usize].is_root() {
                return Err(format!("entry {rid} in top_level_roots missing IS_ROOT"));
            }
        }
        Ok(())
    }
}

/// Configuration for [`NodeCleaner`] VRAM-pressure LRU collapsing (spec §7.3).
#[derive(Clone, Copy, Debug)]
pub struct NodeCleanerConfig {
    /// Enter VRAM pressure when `used / capacity > pressure_ratio_high` (default `0.80`).
    pub pressure_ratio_high: f32,
    /// Exit VRAM pressure when `used / capacity <= pressure_ratio_low` (default `0.70`).
    pub pressure_ratio_low: f32,
    /// Enter VRAM pressure when `capacity > min_free_bytes && free < min_free_bytes` (default `256 MiB`).
    pub min_free_bytes: u64,
    /// Minimum frames a node must stay unrendered before it may be collapsed (default `2`).
    pub min_idle_frames: u32,
    /// Maximum candidates processed per cleaner pass (default `256`).
    pub max_candidates_per_pass: usize,
}

impl Default for NodeCleanerConfig {
    fn default() -> Self {
        Self {
            pressure_ratio_high: 0.80,
            pressure_ratio_low: 0.70,
            min_free_bytes: 256 * 1024 * 1024,
            min_idle_frames: 2,
            max_candidates_per_pass: DEFAULT_CLEANER_CANDIDATE_CAP,
        }
    }
}

/// Summary returned by [`NodeCleaner::process_candidates`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CleanerReport {
    /// Whether VRAM pressure remains active after this pass.
    pub pressure_active: bool,
    /// Number of parent subtrees collapsed back into leaves.
    pub collapsed_parents: usize,
    /// Total child nodes freed.
    pub freed_children: usize,
    /// Drawable geometry mesh IDs reclaimed.
    pub reclaimed_mesh_ids: Vec<u32>,
}

/// LRU subtree collapser triggered when geometry arena usage exceeds thresholds (spec §7.3).
pub struct NodeCleaner {
    config: NodeCleanerConfig,
    pressure_active: bool,
    total_collapsed_subtrees: u64,
    total_reclaimed_meshes: u64,
}

impl Default for NodeCleaner {
    fn default() -> Self {
        Self::new(NodeCleanerConfig::default())
    }
}

impl NodeCleaner {
    /// Creates a new `NodeCleaner` with `config`.
    pub fn new(config: NodeCleanerConfig) -> Self {
        Self {
            config,
            pressure_active: false,
            total_collapsed_subtrees: 0,
            total_reclaimed_meshes: 0,
        }
    }

    /// Returns whether VRAM pressure is currently active.
    #[inline]
    pub fn pressure_active(&self) -> bool {
        self.pressure_active
    }

    /// Total collapsed parent subtrees since creation.
    #[inline]
    pub fn total_collapsed_subtrees(&self) -> u64 {
        self.total_collapsed_subtrees
    }

    /// Total reclaimed drawable meshes since creation.
    #[inline]
    pub fn total_reclaimed_meshes(&self) -> u64 {
        self.total_reclaimed_meshes
    }

    /// Evaluates VRAM pressure with hysteresis and returns whether pressure is active.
    pub fn evaluate_pressure(&mut self, used_bytes: u64, capacity_bytes: u64) -> bool {
        if capacity_bytes == 0 {
            self.pressure_active = false;
            return false;
        }
        let free_bytes = capacity_bytes.saturating_sub(used_bytes);
        let ratio = (used_bytes as f64 / capacity_bytes as f64) as f32;
        let low_free_trigger =
            capacity_bytes > self.config.min_free_bytes && free_bytes < self.config.min_free_bytes;
        let high_ratio_trigger = ratio > self.config.pressure_ratio_high;

        if high_ratio_trigger || low_free_trigger {
            self.pressure_active = true;
        } else if self.pressure_active
            && ratio <= self.config.pressure_ratio_low
            && !low_free_trigger
        {
            self.pressure_active = false;
        }
        self.pressure_active
    }

    /// Processes GPU-readback `(node_id, last_render_frame)` candidates in LRU order,
    /// collapsing oldest safe subtrees until VRAM pressure clears below the low watermark.
    ///
    /// Always synchronizes `manager.set_backpressure_paused(self.pressure_active)`.
    pub fn process_candidates<F>(
        &mut self,
        manager: &mut NodeManager,
        candidates: &[(u32, u32)],
        current_frame: u32,
        mut used_bytes: u64,
        capacity_bytes: u64,
        reclaim_bytes_per_mesh: F,
    ) -> CleanerReport
    where
        F: Fn(u32) -> u64,
    {
        if !self.evaluate_pressure(used_bytes, capacity_bytes) {
            manager.set_backpressure_paused(false);
            return CleanerReport::default();
        }
        manager.set_backpressure_paused(true);

        let mut sorted: Vec<(u32, u32)> = candidates
            .iter()
            .copied()
            .take(self.config.max_candidates_per_pass)
            .filter(|&(node_id, last_frame)| {
                node_id < manager.high_water() as u32
                    && (last_frame == 0
                        || current_frame.saturating_sub(last_frame) >= self.config.min_idle_frames)
            })
            .collect();
        // Oldest `last_render_frame` first; deterministic tie-break by `node_id`.
        sorted.sort_unstable_by_key(|&(node_id, last_frame)| (last_frame, node_id));

        let mut report = CleanerReport {
            pressure_active: true,
            ..Default::default()
        };
        let mut attempted_parents = HashSet::new();

        for (node_id, _last_frame) in sorted {
            if !self.pressure_active {
                break;
            }
            let Some(node) = manager.node(node_id) else {
                continue;
            };
            if node.is_empty_slot() {
                continue;
            }
            // Choose a safe collapsible inner parent: either the node itself (if it has
            // children) or its parent (if the node is a non-root leaf).
            let target_parent = if node.has_children() {
                node_id
            } else if !node.is_root() {
                let Some(pid) = manager.parent_id(node_id) else {
                    continue;
                };
                if pid == NO_PARENT {
                    continue;
                }
                pid
            } else {
                continue;
            };

            if !attempted_parents.insert(target_parent) {
                continue;
            }

            let outcome = manager.collapse_node(target_parent);
            if !outcome.collapsed {
                continue;
            }
            for &mesh_id in &outcome.reclaimed_mesh_ids {
                used_bytes = used_bytes.saturating_sub(reclaim_bytes_per_mesh(mesh_id));
            }
            report.collapsed_parents += 1;
            report.freed_children += outcome.freed_children;
            self.total_collapsed_subtrees += 1;
            self.total_reclaimed_meshes += outcome.reclaimed_mesh_ids.len() as u64;
            report
                .reclaimed_mesh_ids
                .extend_from_slice(&outcome.reclaimed_mesh_ids);

            // Re-check hysteresis threshold after each collapse.
            let ratio = if capacity_bytes > 0 {
                (used_bytes as f64 / capacity_bytes as f64) as f32
            } else {
                0.0
            };
            let free_bytes = capacity_bytes.saturating_sub(used_bytes);
            let low_free = capacity_bytes > self.config.min_free_bytes
                && free_bytes < self.config.min_free_bytes;
            if ratio <= self.config.pressure_ratio_low && !low_free {
                self.pressure_active = false;
            }
        }

        report.pressure_active = self.pressure_active;
        manager.set_backpressure_paused(self.pressure_active);
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG for repeatable stress tests (no external crate needed).
    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 16) as u32
        }
    }

    #[test]
    fn gpu_node_size_and_bitfield_roundtrip() {
        assert_eq!(std::mem::size_of::<GpuNode>(), 16);
        assert_eq!(std::mem::align_of::<GpuNode>(), 16);

        let key = BrickKey::new(3, -12345, 7, 54321);
        let node = GpuNode::new(
            key,
            0x0012_3456,
            0x000A_BCDE,
            8,
            (NODE_FLAG_REQUEST_SUBMITTED | NODE_FLAG_IS_ROOT) as u8,
        );
        assert_eq!(node.brick_key(), key);
        assert_eq!(node.section_key(), key.to_section_key());
        assert_eq!(node.mesh_id(), 0x0012_3456);
        assert!(node.has_mesh());
        assert!(node.has_drawable_mesh());
        assert!(node.is_request_submitted());
        assert!(node.is_root());
        assert!(node.has_children());
        assert_eq!(node.child_ptr(), 0x000A_BCDE);
        assert_eq!(node.child_count(), 8);
        assert_eq!(node.child_range(), Some((0x000A_BCDE, 8)));

        // Toggle flags and sentinels.
        let cleared = node
            .with_request_submitted(false)
            .with_is_root(false)
            .with_mesh_id(EMPTY_MESH)
            .with_children(NO_CHILDREN, 0);
        assert!(!cleared.is_request_submitted());
        assert!(!cleared.is_root());
        assert!(cleared.has_mesh());
        assert!(!cleared.has_drawable_mesh());
        assert!(!cleared.has_children());
        assert_eq!(cleared.child_count(), 0);
        assert_eq!(cleared.brick_key(), key);

        // Verify exact WGSL bit-unpacking parity with Rust `to_section_key()`.
        let [w0, w1, _, _] = node.to_words();
        let x_raw = (w0 >> 4) & 0x00FF_FFFF;
        let z_lo = (w0 >> 28) & 0x0F;
        let z_hi = w1 & 0x000F_FFFF;
        let z_raw = z_lo | (z_hi << 4);
        let y_raw = (w1 >> 20) & 0xFF;
        let lvl = ((w1 >> 28) & 0x0F) as u8;
        let x = ((x_raw as i32) << 8) >> 8;
        let z = ((z_raw as i32) << 8) >> 8;
        let y = ((y_raw as i32) << 24) >> 24;
        assert_eq!(BrickKey::new(lvl, x, y, z), key);
    }

    #[test]
    fn child_block_arena_alloc_free_coalesce_stress() {
        let mut arena = ChildBlockArena::new(4096);
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let mut live: Vec<(u32, u8)> = Vec::new();

        for _ in 0..5000 {
            let do_alloc = live.is_empty() || (rng.next_u32() % 100) < 55;
            if do_alloc {
                let len = (rng.next_u32() % 8) as u8 + 1;
                if let Some(start) = arena.alloc(len) {
                    // Verify no overlap with any live block.
                    let end = start + u32::from(len);
                    for &(ls, ll) in &live {
                        let le = ls + u32::from(ll);
                        assert!(
                            end <= ls || start >= le,
                            "overlapping alloc [{start}..{end}) vs [{ls}..{le})"
                        );
                    }
                    live.push((start, len));
                }
            } else {
                let idx = rng.next_u32() as usize % live.len();
                let (start, len) = live.swap_remove(idx);
                arena.free(start, len);
            }
            arena.verify_invariants().expect("arena invariant");
        }

        // Free all remaining blocks -> zero leaks, high_water back to 0.
        for (start, len) in live {
            arena.free(start, len);
        }
        assert_eq!(arena.allocated(), 0);
        assert_eq!(arena.high_water(), 0);
        assert_eq!(arena.free_span_count(), 0);
        arena.verify_invariants().expect("empty arena invariant");
    }

    #[test]
    fn octree_atomic_zero_hole_leaf_to_inner_transition() {
        let mut mgr = NodeManager::new(1024);
        let root_key = BrickKey::new(MAX_LEVEL, 0, 0, 0);
        let root_id = mgr.insert_root(root_key, 100).unwrap();

        let children = root_key.children().unwrap();
        let req_keys = mgr.begin_split(root_key, &children[..4]);
        assert_eq!(req_keys.len(), 4);
        assert!(mgr.has_pending_split(root_key));

        // While only 3 of 4 children are ready, parent MUST retain its own mesh & NO_CHILDREN.
        for (i, &ck) in req_keys.iter().take(3).enumerate() {
            assert!(!mgr.complete_child_mesh(root_key, ck, 200 + i as u32));
            let pnode = mgr.node(root_id).unwrap();
            assert_eq!(pnode.mesh_id(), 100);
            assert!(!pnode.has_children());
        }

        // Completing the 4th child switches atomically to a contiguous 4-slot block.
        assert!(mgr.complete_child_mesh(root_key, req_keys[3], 203));
        assert!(!mgr.has_pending_split(root_key));
        let pnode = mgr.node(root_id).unwrap();
        assert_eq!(pnode.mesh_id(), 100);
        let (ptr, count) = pnode.child_range().unwrap();
        assert_eq!(count, 4);
        for i in 0..4u32 {
            let cn = mgr.node(ptr + i).unwrap();
            assert_eq!(cn.brick_key(), children[i as usize]);
            assert_eq!(cn.mesh_id(), 200 + i);
            assert_eq!(mgr.parent_id(ptr + i), Some(root_id));
        }

        let batch = mgr.take_update_batch();
        assert!(!batch.is_empty());
        assert!(batch.top_level_roots.is_some());
        mgr.verify_invariants().expect("octree invariants");
    }

    #[test]
    fn request_dedup_and_clear_on_fulfill_and_reject() {
        let mut mgr = NodeManager::new(128);
        let root_key = BrickKey::new(MAX_LEVEL, 1, 0, -1);
        let root_id = mgr.insert_root(root_key, 10).unwrap();

        let accepted = mgr.submit_gpu_requests(&[root_key, root_key]);
        assert_eq!(accepted, vec![root_key]);
        assert_eq!(mgr.in_flight_request_count(), 1);
        assert!(mgr.node(root_id).unwrap().is_request_submitted());

        // Duplicate while in flight is suppressed.
        assert!(mgr.submit_gpu_requests(&[root_key]).is_empty());

        // Reject clears flag so request can be submitted again.
        mgr.reject_request(root_key);
        assert!(!mgr.node(root_id).unwrap().is_request_submitted());
        assert_eq!(mgr.in_flight_request_count(), 0);

        assert_eq!(mgr.submit_gpu_requests(&[root_key]), vec![root_key]);
        mgr.fulfill_request(root_key);
        assert!(!mgr.node(root_id).unwrap().is_request_submitted());
        assert_eq!(mgr.in_flight_request_count(), 0);

        // Dynamic backpressure curve: (1 - fill)^2.
        assert_eq!(NodeManager::dynamic_request_limit(100, 0.0), 100);
        assert_eq!(NodeManager::dynamic_request_limit(100, 0.5), 25);
        assert_eq!(NodeManager::dynamic_request_limit(100, 1.0), 0);
    }

    #[test]
    fn node_cleaner_lru_collapse_protects_roots_and_resumes_requests() {
        let mut mgr = NodeManager::new(1024);
        let r0 = BrickKey::new(MAX_LEVEL, 0, 0, 0);
        let r1 = BrickKey::new(MAX_LEVEL, 1, 0, 0);
        let r_leaf = BrickKey::new(MAX_LEVEL, 2, 0, 0);
        let r0_id = mgr.insert_root(r0, 1).unwrap();
        let r1_id = mgr.insert_root(r1, 2).unwrap();
        let r_leaf_id = mgr.insert_root(r_leaf, 3).unwrap();

        let c0 = r0.children().unwrap();
        let c1 = r1.children().unwrap();
        let ptr0 = mgr
            .set_children(r0, &[(c0[0], 10), (c0[1], 11)])
            .expect("split r0");
        let ptr1 = mgr
            .set_children(r1, &[(c1[0], 20), (c1[1], 21)])
            .expect("split r1");

        let mut cleaner = NodeCleaner::new(NodeCleanerConfig {
            pressure_ratio_high: 0.80,
            pressure_ratio_low: 0.65,
            min_free_bytes: 100,
            min_idle_frames: 2,
            max_candidates_per_pass: 256,
        });

        // Under >80% pressure: r_leaf (frame 1) must NEVER be freed; between r0 (child frame 5)
        // and r1 (child frame 20), oldest subtree r0 collapses first.
        let candidates = vec![(r_leaf_id, 1), (ptr1, 20), (ptr0, 5)];
        // used=900/1000 (90%): collapsing r0 frees 2 meshes * 150B = 300B -> 600/1000 (60% <= 65%).
        let report = cleaner.process_candidates(&mut mgr, &candidates, 30, 900, 1000, |_| 150);

        assert!(!report.pressure_active, "pressure should clear below 65%");
        assert!(!mgr.is_backpressure_paused());
        assert_eq!(report.collapsed_parents, 1);
        assert_eq!(report.freed_children, 2);
        assert_eq!(report.reclaimed_mesh_ids, vec![10, 11]);
        // r_leaf is still resident and untouched.
        assert_eq!(mgr.node_id(r_leaf), Some(r_leaf_id));
        assert!(mgr.node(r_leaf_id).unwrap().is_root());
        assert_eq!(mgr.node(r_leaf_id).unwrap().mesh_id(), 3);
        // r0 collapsed back to a valid leaf (not freed!).
        assert!(mgr.node(r0_id).unwrap().is_root());
        assert!(!mgr.node(r0_id).unwrap().has_children());
        assert_eq!(mgr.node(r0_id).unwrap().mesh_id(), 1);
        // r1 stayed subdivided because pressure cleared after r0.
        assert!(mgr.node(r1_id).unwrap().has_children());

        // Requests resume cleanly after pressure clears.
        assert_eq!(mgr.submit_gpu_requests(&[r0]), vec![r0]);
        mgr.verify_invariants().expect("post-collapse invariants");
    }

    #[test]
    fn randomized_multi_frame_insert_collapse_invariants() {
        let mut mgr = NodeManager::new(2048);
        let mut rng = Rng(0x1234_5678_9ABC_DEF0u64);
        let mut next_mesh = 1u32;
        let mut roots = Vec::new();

        for rx in -2..=2 {
            for rz in -2..=2 {
                let k = BrickKey::new(MAX_LEVEL, rx, 0, rz);
                roots.push(k);
                mgr.insert_root(k, next_mesh).unwrap();
                next_mesh += 1;
            }
        }

        for _frame in 0..400 {
            let op = rng.next_u32() % 100;
            let key = *roots
                .get(rng.next_u32() as usize % roots.len())
                .expect("root");
            if op < 45 {
                // Split leaf root or child.
                let target = if rng.next_u32().is_multiple_of(2) {
                    key
                } else {
                    let Some(id) = mgr.node_id(key) else { continue };
                    let Some((ptr, count)) = mgr.node(id).unwrap().child_range() else {
                        continue;
                    };
                    let cid = ptr + (rng.next_u32() % u32::from(count));
                    mgr.node(cid).unwrap().brick_key()
                };
                if let Some(id) = mgr.node_id(target)
                    && !mgr.node(id).unwrap().has_children()
                    && target.level > 0
                {
                    let all = target.children().unwrap();
                    let n = (rng.next_u32() % 8) as usize + 1;
                    let batch: Vec<(BrickKey, u32)> = all[..n]
                        .iter()
                        .map(|&ck| {
                            let m = next_mesh;
                            next_mesh += 1;
                            (ck, m)
                        })
                        .collect();
                    let _ = mgr.set_children(target, &batch);
                }
            } else if op < 80 {
                // Collapse a node.
                if let Some(id) = mgr.node_id(key)
                    && let Some((ptr, count)) = mgr.node(id).unwrap().child_range()
                {
                    let cid = ptr + (rng.next_u32() % u32::from(count));
                    if mgr.node(cid).unwrap().has_children() {
                        let _ = mgr.collapse_node(cid);
                    } else {
                        let _ = mgr.collapse_node(id);
                    }
                }
            } else {
                // Drain batch occasionally.
                let _ = mgr.take_update_batch();
            }
            mgr.verify_invariants().expect("invariant violation");
        }

        // Remove all roots -> zero leaked nodes or arena slots.
        for k in roots {
            mgr.remove_root(k);
        }
        assert_eq!(mgr.node_count(), 0);
        assert_eq!(mgr.high_water(), 0);
        mgr.verify_invariants().expect("final empty invariants");
    }

    #[test]
    fn rd_border_partial_children_never_expose_air_and_180_turn_recovers_after_collapse() {
        let mut mgr = NodeManager::new(1024);
        let root_l4 = BrickKey::new(4, 0, 0, 0);
        let root_id = mgr.insert_root(root_l4, 10).unwrap();
        assert!(!mgr.node(root_id).unwrap().children_complete());

        // Simulate 1, 2, 3 horizontal quadrants arriving (e.g. live chunks straddling RD border):
        // parent MUST keep children_complete == false so traverse.wgsl keeps drawing parent mesh.
        let l3_quads = [
            BrickKey::new(3, 0, 0, 0),
            BrickKey::new(3, 1, 0, 0),
            BrickKey::new(3, 0, 0, 1),
            BrickKey::new(3, 1, 0, 1),
        ];
        for (i, &ck) in l3_quads[..3].iter().enumerate() {
            mgr.upsert_child(root_l4, ck, 20 + i as u32).unwrap();
            assert!(
                !mgr.node(root_id).unwrap().children_complete(),
                "parent must not mark children_complete with only {} of 4 quadrants",
                i + 1
            );
        }

        // An EMPTY_MESH placeholder in the 4th quadrant MUST NOT mark children_complete.
        mgr.upsert_child(root_l4, l3_quads[3], EMPTY_MESH).unwrap();
        assert!(
            !mgr.node(root_id).unwrap().children_complete(),
            "EMPTY_MESH placeholder must not satisfy 4-quadrant coverage"
        );

        // Once the 4th quadrant gets a real drawable mesh, children_complete flips true.
        assert_eq!(mgr.set_node_mesh(l3_quads[3], 23), None);
        assert!(
            mgr.node(root_id).unwrap().children_complete(),
            "all 4 horizontal quadrants with real meshes must set children_complete"
        );

        // Simulate NodeCleaner collapsing the parent behind the camera, then 180-deg turn:
        // flags must reset cleanly so GPU can immediately re-request refinement.
        let outcome = mgr.collapse_node(root_id);
        assert!(outcome.collapsed);
        let collapsed = mgr.node(root_id).unwrap();
        assert!(!collapsed.has_children());
        assert!(!collapsed.children_complete());
        assert!(!collapsed.is_request_submitted());
        let accepted = mgr.submit_gpu_requests(&[root_l4]);
        assert_eq!(accepted, vec![root_l4]);
    }

    #[test]
    fn partial_children_keep_request_in_flight_until_required_quadrants_complete() {
        let mut mgr = NodeManager::new(256);
        let root_l4 = BrickKey::new(4, 0, 0, 0);
        let root_id = mgr.insert_root(root_l4, 1).unwrap();
        let l3 = [
            BrickKey::new(3, 0, 0, 0),
            BrickKey::new(3, 1, 0, 0),
            BrickKey::new(3, 0, 0, 1),
            BrickKey::new(3, 1, 0, 1),
        ];

        assert_eq!(mgr.submit_gpu_requests(&[root_l4]), vec![root_l4]);
        assert!(mgr.is_request_in_flight(root_l4));

        // Inserting 3 of 4 children must NOT clear `request_submitted` or mark complete.
        for (i, &ck) in l3[..3].iter().enumerate() {
            mgr.upsert_child(root_l4, ck, 10 + i as u32).unwrap();
            assert!(!mgr.is_children_complete(root_l4));
            assert!(
                mgr.is_request_in_flight(root_l4),
                "request must stay in flight while quadrant 3 is still missing"
            );
            assert!(mgr.node(root_id).unwrap().is_request_submitted());
        }

        // Inserting the 4th child completes all 4 quadrants and fulfills the request.
        mgr.upsert_child(root_l4, l3[3], 13).unwrap();
        assert!(mgr.is_children_complete(root_l4));
        assert!(!mgr.is_request_in_flight(root_l4));
        assert!(!mgr.node(root_id).unwrap().is_request_submitted());

        // Sparse mountain-peak parent: only 2 quadrants occupied -> completes once both ready.
        let peak_l4 = BrickKey::new(4, 1, 1, 0);
        mgr.insert_root(peak_l4, 50).unwrap();
        mgr.set_required_quads(peak_l4, 0b0011);
        let peak_c0 = BrickKey::new(3, 2, 2, 0);
        let peak_c1 = BrickKey::new(3, 3, 2, 0);
        mgr.upsert_child(peak_l4, peak_c0, 51).unwrap();
        assert!(!mgr.is_children_complete(peak_l4));
        mgr.upsert_child(peak_l4, peak_c1, 52).unwrap();
        assert!(mgr.is_children_complete(peak_l4));
    }

    #[test]
    fn required_octants_prevents_premature_seabed_descent_and_unblocks_3quadrant_shoreline() {
        let mut mgr = NodeManager::new(512);

        // (a) Ocean L1(0, 0, 0): 4 water octants at by=1 (0b1111_0000) + 2 seabed octants at by=0 (0b0000_0011).
        let root_l4 = BrickKey::new(4, 0, 0, 0);
        mgr.insert_root(root_l4, 1).unwrap();
        let l3 = BrickKey::new(3, 0, 0, 0);
        let l2 = BrickKey::new(2, 0, 0, 0);
        let ocean_l1 = BrickKey::new(1, 0, 0, 0);
        mgr.upsert_child(root_l4, l3, 2).unwrap();
        mgr.upsert_child(l3, l2, 3).unwrap();
        mgr.upsert_child(l2, ocean_l1, 4).unwrap();
        mgr.set_required_octants(ocean_l1, 0b1111_0011);

        // Cover all 4 horizontal quadrants ONLY at by=0 (deep seabed): must NOT mark complete
        // because the 4 by=1 water octants are still missing.
        for (i, &(ox, oz)) in [(0, 0), (1, 0), (0, 1), (1, 1)].iter().enumerate() {
            mgr.upsert_child(ocean_l1, BrickKey::new(0, ox, 0, oz), 10 + i as u32)
                .unwrap();
        }
        assert_eq!(mgr.covered_quad_mask(ocean_l1), 0x0F);
        assert_eq!(mgr.covered_octant_mask(ocean_l1), 0b0000_1111);
        assert!(
            !mgr.is_children_complete(ocean_l1),
            "by=0 seabed alone must not mark ocean L1 complete while by=1 water is missing"
        );

        // Adding 3 of 4 by=1 water octants still leaves octant (1,1,1) missing.
        for (i, &(ox, oz)) in [(0, 0), (1, 0), (0, 1)].iter().enumerate() {
            mgr.upsert_child(ocean_l1, BrickKey::new(0, ox, 1, oz), 20 + i as u32)
                .unwrap();
            assert!(!mgr.is_children_complete(ocean_l1));
        }
        // Adding the 4th by=1 water octant completes all required octants.
        mgr.upsert_child(ocean_l1, BrickKey::new(0, 1, 1, 1), 23)
            .unwrap();
        assert!(mgr.is_children_complete(ocean_l1));

        // (b) Shoreline L1(47, 0, 86): approximate L1 occupied all 4 quadrants (0x0F),
        // but real L0 only has 3 by=1 water/shore octants (inland hill quadrant (1,1) is empty below Y=64).
        let shore_l1 = BrickKey::new(1, 47, 0, 86);
        let shore_l2 = shore_l1.parent().unwrap();
        let shore_l3 = shore_l2.parent().unwrap();
        let shore_l4 = shore_l3.parent().unwrap();
        mgr.insert_root(shore_l4, 100).unwrap();
        mgr.upsert_child(shore_l4, shore_l3, 101).unwrap();
        mgr.upsert_child(shore_l3, shore_l2, 102).unwrap();
        mgr.upsert_child(shore_l2, shore_l1, 103).unwrap();
        mgr.set_required_quads(shore_l1, 0x0F);

        for (i, &(ox, oz)) in [(0, 0), (1, 0), (0, 1)].iter().enumerate() {
            mgr.upsert_child(
                shore_l1,
                BrickKey::new(0, 94 + ox, 1, 172 + oz),
                110 + i as u32,
            )
            .unwrap();
        }
        assert!(!mgr.is_children_complete(shore_l1));
        mgr.set_required_octants(shore_l1, 0b0111_0000);
        assert!(
            mgr.is_children_complete(shore_l1),
            "3-quadrant shoreline L1 must complete once authoritative required_octants is set"
        );

        // (c) collapse_node must refuse to collapse a placeholder parent whose mesh_id == EMPTY_MESH.
        let ph_root = BrickKey::new(4, 2, 0, 0);
        let ph_id = mgr.insert_root(ph_root, EMPTY_MESH).unwrap();
        mgr.upsert_child(ph_root, BrickKey::new(3, 4, 0, 0), 200)
            .unwrap();
        let outcome = mgr.collapse_node(ph_id);
        assert!(
            !outcome.collapsed,
            "placeholder EMPTY_MESH parent must never collapse into an invisible leaf"
        );
        mgr.verify_invariants().expect("octree invariants");
    }
}
