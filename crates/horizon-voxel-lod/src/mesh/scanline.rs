use super::MAX_QUAD_SPAN;
use crate::coords::{BRICK_AREA, BRICK_SIZE};

/// Single merged rectangle emitted by [`ScanMesher2D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanQuad {
    /// Starting U coordinate (`0..=31`).
    pub u: u8,
    /// Starting V coordinate (`0..=31`).
    pub v: u8,
    /// Length along U axis (`1..=16`).
    pub len: u8,
    /// Width/depth along V axis (`1..=16`).
    pub wid: u8,
    /// Non-zero merge key shared by every cell inside this rectangle.
    pub key: u64,
}

/// Zero-allocation `32×32` row-by-row greedy 2D mesher (spec §6.2).
///
/// Maintains a single active row of open rectangles using a 32-bit `active_mask`,
/// extending matching `(key, len)` runs along the second axis up to `16×16`.
/// Empty cells carry `key == 0` and are skipped.
pub struct ScanMesher2D {
    active_mask: u32,
    active_key: [u64; BRICK_SIZE],
    active_len: [u8; BRICK_SIZE],
    active_v0: [u8; BRICK_SIZE],
    active_depth: [u8; BRICK_SIZE],
}

impl Default for ScanMesher2D {
    fn default() -> Self {
        Self::new()
    }
}

impl ScanMesher2D {
    /// Creates an idle mesher with no open rectangles.
    #[inline]
    pub const fn new() -> Self {
        Self {
            active_mask: 0,
            active_key: [0; BRICK_SIZE],
            active_len: [0; BRICK_SIZE],
            active_v0: [0; BRICK_SIZE],
            active_depth: [0; BRICK_SIZE],
        }
    }

    /// Resets active state without clearing backing arrays.
    #[inline]
    pub fn reset(&mut self) {
        self.active_mask = 0;
    }

    /// Feeds one 32-cell row (`v` in `0..32`), flushing completed rectangles via `emit`.
    pub fn push_row<F: FnMut(ScanQuad)>(&mut self, v: usize, row: &[u64; BRICK_SIZE], mut emit: F) {
        let mut u = 0usize;
        while u < BRICK_SIZE {
            let bit = 1u32 << u;
            if (self.active_mask & bit) != 0 {
                let len = self.active_len[u] as usize;
                let key = self.active_key[u];
                let depth = self.active_depth[u] as usize;
                let can_extend = depth < MAX_QUAD_SPAN && row[u..u + len].iter().all(|&k| k == key);
                if can_extend {
                    self.active_depth[u] = (depth + 1) as u8;
                    u += len;
                    continue;
                }
                emit(ScanQuad {
                    u: u as u8,
                    v: self.active_v0[u],
                    len: len as u8,
                    wid: depth as u8,
                    key,
                });
                self.active_mask &= !bit;
                // Fall through so cell `u` can immediately start a new run.
            }

            let key = row[u];
            if key == 0 {
                u += 1;
                continue;
            }

            let max_end = (u + MAX_QUAD_SPAN).min(BRICK_SIZE);
            let mut end = u + 1;
            while end < max_end && (self.active_mask & (1u32 << end)) == 0 && row[end] == key {
                end += 1;
            }
            let len = end - u;
            self.active_key[u] = key;
            self.active_len[u] = len as u8;
            self.active_v0[u] = v as u8;
            self.active_depth[u] = 1;
            self.active_mask |= bit;
            u = end;
        }
    }

    /// Flushes all remaining open rectangles after row 31.
    pub fn finish<F: FnMut(ScanQuad)>(&mut self, mut emit: F) {
        let mut mask = self.active_mask;
        while mask != 0 {
            let u = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            emit(ScanQuad {
                u: u as u8,
                v: self.active_v0[u],
                len: self.active_len[u],
                wid: self.active_depth[u],
                key: self.active_key[u],
            });
        }
        self.active_mask = 0;
    }

    /// Meshes an entire `32×32` row-major slice (`slice[v * 32 + u]`) in one pass.
    pub fn mesh_slice<F: FnMut(ScanQuad)>(&mut self, slice: &[u64; BRICK_AREA], mut emit: F) {
        self.reset();
        for v in 0..BRICK_SIZE {
            let row: &[u64; BRICK_SIZE] = slice[v * BRICK_SIZE..(v + 1) * BRICK_SIZE]
                .try_into()
                .expect("32-wide row");
            self.push_row(v, row, &mut emit);
        }
        self.finish(emit);
    }
}

// -----------------------------------------------------------------------------
// Merge-key packing for ScanMesher2D
// -----------------------------------------------------------------------------

