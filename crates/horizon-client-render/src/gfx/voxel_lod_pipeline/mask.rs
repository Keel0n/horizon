use glam::Mat4;

use super::{HIZ_MAX_MIPS, MAX_QUADS_PER_CMD};

/// Builds the shared static `u16` index buffer (`0, 1, 2, 2, 1, 3` per quad) for
/// up to `quad_count <= MAX_QUADS_PER_CMD` quads (spec §8.3).
pub fn build_static_quad_indices(quad_count: u32) -> Vec<u16> {
    let n = quad_count.min(MAX_QUADS_PER_CMD);
    let mut indices = Vec::with_capacity(n as usize * 6);
    for q in 0..n {
        let base = (q * 4) as u16;
        indices.push(base);
        indices.push(base + 1);
        indices.push(base + 2);
        indices.push(base + 2);
        indices.push(base + 1);
        indices.push(base + 3);
    }
    indices
}

/// Two 1-bit-per-chunk cutout masks for `voxel_lod_draw.wgsl`, sharing `bounds`.
pub struct ChunkCutoutMask {
    /// `[min_cx, min_cz, width, height]`; all zero when there are no columns.
    pub bounds: [i32; 4],
    /// Eroded by one chunk. Opaque LOD is suppressed only in columns whose
    /// four cardinal neighbours are also resident, so outer boundary chunks
    /// cannot carve sky-void chasms behind foreground cliffs, trees, and sand.
    pub solid_words: Vec<u32>,
    /// Every column whose near translucent quads are drawn this frame (not
    /// eroded). Translucent LOD water is suppressed here too: a water surface is
    /// nearer than the real seabed depth that opaque depth testing compares
    /// against, so without it the LOD water blends over real water and leaves a
    /// visible transition frame. Columns merely resident/meshed past the render
    /// distance are absent, so LOD water/ice stays visible there.
    pub translucent_words: Vec<u32>,
}

/// One near-world section listed by the frame's visibility walk, as far as the
/// LOD cutout masks need it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NearDrawnSection {
    /// Chunk column `(cx, cz)` the section belongs to.
    pub column: (i32, i32),
    /// Its near opaque quads are drawn this frame (`SectionGpu::solid > 0`).
    pub opaque: bool,
    /// Its near translucent quads are drawn this frame
    /// (`SectionGpu::translucent > 0`): water, ice, glass.
    pub translucent: bool,
}

/// Columns the near-world passes actually draw this frame; the input of
/// [`build_chunk_mask_for_drawn`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawnNearColumns {
    /// Columns with near opaque quads drawn this frame (eroded into `solid_words`).
    pub opaque: Vec<(i32, i32)>,
    /// Columns with near translucent quads drawn this frame (raw `translucent_words`).
    pub translucent: Vec<(i32, i32)>,
}

/// Selects the near-world columns actually drawn this frame from the visibility
/// walk's `visible` sections and, on GPU-culled frames, from the columns whose
/// opaque sections GPU culling draws without listing (`gpu_opaque_columns`,
/// `SectionGpu::listed`). Pass an empty `gpu_opaque_columns` on CPU frames.
///
/// Columns that are only resident/meshed — held beyond the render distance
/// while streaming keeps them loaded (`Ranges::chunk_kept`) — are in neither
/// list: the near pass does not draw them, so they must not cut LOD out.
pub fn drawn_near_columns(
    drawn: impl IntoIterator<Item = NearDrawnSection>,
    gpu_opaque_columns: impl IntoIterator<Item = (i32, i32)>,
) -> DrawnNearColumns {
    let mut out = DrawnNearColumns::default();
    for section in drawn {
        if section.opaque {
            out.opaque.push(section.column);
        }
        if section.translucent {
            out.translucent.push(section.column);
        }
    }
    out.opaque.extend(gpu_opaque_columns);
    out
}

/// Packs near-world chunk columns `(cx, cz)` into the dual cutout mask.
///
/// Shorthand for [`build_chunk_mask_for_drawn`] with one column list used for
/// both masks (every listed column counts as opaque and translucent).
pub fn build_chunk_mask(columns: impl IntoIterator<Item = (i32, i32)>) -> ChunkCutoutMask {
    let cols: Vec<(i32, i32)> = columns.into_iter().collect();
    build_chunk_mask_impl(
        &DrawnNearColumns {
            opaque: cols.clone(),
            translucent: cols,
        },
        false,
        true,
    )
}

/// Builds the dual cutout mask from the near-world columns actually drawn this
/// frame.
///
/// `opaque` columns are eroded by one column in all four cardinal directions,
/// so only interior opaque columns suppress opaque LOD and it keeps filling
/// behind real silhouettes on the outer boundary. `translucent` columns are
/// used raw only for the translucent mask: LOD water/ice is suppressed where
/// the near pass draws translucent quads. Masking opaque LOD there as well
/// removed legitimate fill behind near ice and exposed ghost 2.5D overlays.
/// `bounds` covers both sets.
pub fn build_chunk_mask_for_drawn(drawn: &DrawnNearColumns) -> ChunkCutoutMask {
    build_chunk_mask_impl(drawn, false, true)
}

fn build_chunk_mask_impl(
    drawn: &DrawnNearColumns,
    translucent_cuts_opaque: bool,
    erode_opaque: bool,
) -> ChunkCutoutMask {
    if drawn.opaque.is_empty() && drawn.translucent.is_empty() {
        return ChunkCutoutMask {
            bounds: [0, 0, 0, 0],
            solid_words: vec![0],
            translucent_words: vec![0],
        };
    }
    let mut min_cx = i32::MAX;
    let mut max_cx = i32::MIN;
    let mut min_cz = i32::MAX;
    let mut max_cz = i32::MIN;
    for &(cx, cz) in drawn.opaque.iter().chain(&drawn.translucent) {
        min_cx = min_cx.min(cx);
        max_cx = max_cx.max(cx);
        min_cz = min_cz.min(cz);
        max_cz = max_cz.max(cz);
    }
    let width_i64 = i64::from(max_cx) - i64::from(min_cx) + 1;
    let height_i64 = i64::from(max_cz) - i64::from(min_cz) + 1;
    // Guard against absurdly scattered columns (e.g. during teleport frame).
    if width_i64 <= 0 || height_i64 <= 0 || width_i64 > 2048 || height_i64 > 2048 {
        return ChunkCutoutMask {
            bounds: [0, 0, 0, 0],
            solid_words: vec![0],
            translucent_words: vec![0],
        };
    }
    let width = width_i64 as usize;
    let height = height_i64 as usize;
    let word_count = (width * height).div_ceil(32);
    let cell = |cx: i32, cz: i32| -> usize {
        let lx = (i64::from(cx) - i64::from(min_cx)) as usize;
        let lz = (i64::from(cz) - i64::from(min_cz)) as usize;
        lz * width + lx
    };
    // Drawn opaque columns. The legacy general-purpose helper erodes these by
    // one column; the frame path masks them raw because its input already is
    // the exact set of visible near sections (not a coarse complete-column
    // superset), and any LOD under real translucent geometry must stay out.
    let mut raw_opaque = vec![false; width * height];
    for &(cx, cz) in &drawn.opaque {
        raw_opaque[cell(cx, cz)] = true;
    }
    // Raw drawn translucent coverage: suppresses LOD translucent fragments
    // (water, ice) in every near column whose translucent quads are drawn.
    let mut translucent_words = vec![0u32; word_count.max(1)];
    for &(cx, cz) in &drawn.translucent {
        let idx = cell(cx, cz);
        translucent_words[idx >> 5] |= 1u32 << (idx & 31);
    }
    // Frame path: raw drawn opaque coverage. Legacy helper: eroded coverage.
    let mut solid_words = vec![0u32; word_count.max(1)];
    if erode_opaque && width >= 3 && height >= 3 {
        for lz in 1..(height - 1) {
            let row = lz * width;
            for lx in 1..(width - 1) {
                let idx = row + lx;
                if raw_opaque[idx]
                    && raw_opaque[idx - 1]
                    && raw_opaque[idx + 1]
                    && raw_opaque[idx - width]
                    && raw_opaque[idx + width]
                {
                    solid_words[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
        }
    } else {
        for &(cx, cz) in &drawn.opaque {
            let idx = cell(cx, cz);
            solid_words[idx >> 5] |= 1u32 << (idx & 31);
        }
    }
    // Opaque LOD must also stay out of columns where the near pass draws
    // translucent geometry (water/ice/glass). The LOD composite runs before
    // real translucent terrain and writes its depth into the shared depth
    // target; an opaque LOD face behind real semi-transparent ice would win
    // that depth test and hide the lit near-world ice, leaving dark patches.
    // Near translucent columns are therefore masked raw for opaque LOD too
    // (no erosion: a translucent silhouette has no opaque depth to rely on).
    if translucent_cuts_opaque {
        for &(cx, cz) in &drawn.translucent {
            let idx = cell(cx, cz);
            solid_words[idx >> 5] |= 1u32 << (idx & 31);
        }
    }
    ChunkCutoutMask {
        bounds: [min_cx, min_cz, width as i32, height as i32],
        solid_words,
        translucent_words,
    }
}

/// Returns whether the camera matrix changed enough since the previous frame
/// that stale previous-frame Hi-Z could falsely occlude newly exposed geometry.
#[inline]
pub fn camera_moved_for_hiz(prev_vp: Option<Mat4>, curr_vp: Mat4) -> bool {
    let Some(prev) = prev_vp else {
        return true;
    };
    let a = prev.to_cols_array();
    let b = curr_vp.to_cols_array();
    let mut max_diff = 0.0_f32;
    for i in 0..16 {
        max_diff = max_diff.max((a[i] - b[i]).abs());
    }
    max_diff > 1e-4
}

/// Returns the clamped number of Hi-Z mip levels (`1..=HIZ_MAX_MIPS`) for `width x height`.
#[inline]
pub fn hiz_mip_count(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (u32::BITS - max_dim.leading_zeros()).clamp(1, HIZ_MAX_MIPS)
}

