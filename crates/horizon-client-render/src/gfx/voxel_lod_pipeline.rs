//! 9-phase temporal occlusion renderer for 3D voxel LOD (spec §8.1).
//!
//! Frame phases (executed between opaque terrain resolve and deferred sky /
//! translucent terrain in `gfx.rs`):
//! - **Phase 0 (`BoundRenderer`):** renders back faces of resident near-chunk
//!   column AABBs into `bound_depth_tex` (Reverse-Z clear `1.0`, `Less`, front
//!   culled) and copies near-world opaque depth into `lod_depth_tex`.
//! - **Phase 1 (Prev-frame opaque):** draws double-buffered `opaque_draws`
//!   generated on the previous frame into `lod_color_tex` + `lod_depth_tex`.
//! - **Phase 2 (Hi-Z pyramid):** builds conservative Reverse-Z `min`-reduction
//!   `R32Float` pyramid (up to 7 mips) over combined near-world + Phase 1 depth
//!   (compute path with automatic render-pass fallback if `R32Float` storage
//!   textures are unavailable).
//! - **Phase 3 (Octree traversal):** calls Stage 3's 5-pass ping-pong compute
//!   traversal feeding Phase 2 Hi-Z → `render_queue` + `request_queue`.
//! - **Phase 4 (Tight AABB visibility):** compute-tests each candidate section's
//!   30-bit `SectionMeta.aabb_packed` (expanded by 1 voxel, near-plane guarded)
//!   against Phase 2 Hi-Z; updates `visibility[sid] = frame_id | (prev << 31)`.
//! - **Phase 5 (`cmdgen` + translucent sort):** directional bucket culling,
//!   `opaque_draws` (next frame), `temporal_draws` (only `was_visible_prev == 0`),
//!   1024-bin Manhattan distance histogram → workgroup exclusive reverse prefix
//!   sum → back-to-front `translucent_draws` (splitting buckets `> 16_380` quads).
//! - **Phase 6 (Temporal catch-up):** draws only `temporal_draws` (zero 1-frame
//!   popping on rapid camera turns).
//! - **Phase 7 (Post-opaque SSAO):** lightweight compute SSAO reading alpha-packed
//!   `(face | lod<<3 | has_ao<<6 | drawn<<7)` + combined depth when enabled.
//!   Phase 7a writes raw AO to scratch; Phase 7b spatially filters it and
//!   multiplies the original LOD colour so per-pixel sampling noise is removed.
//! - **Phase 8 (Translucent back-to-front):** draws sorted `translucent_draws`
//!   with `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` and `depth_write = false`.
//! - **Phase 9 (Composite):** blends LOD into main scene `world_view` +
//!   `world_depth` with `WorldLook` fog and smooth `90%..100%` distance fade.

use std::num::NonZeroU64;
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use horizon_voxel_lod::{AtlasPacking, SectionMeta};

use super::voxel_lod::{
    CleanerUniforms, TraverseUniforms, VoxelLodOctreeGpu, extract_frustum_planes,
    split_camera_position,
};
use super::voxel_lod_models::VoxelLodModelStore;

/// WGSL shader for Phase 0 resident near-chunk shell (`BoundRenderer`).
pub const BOUND_WGSL: &str = include_str!("voxel_lod_bound.wgsl");

/// WGSL compute shader for Phase 2 Reverse-Z Hi-Z pyramid construction.
pub const HIZ_WGSL: &str = include_str!("voxel_lod_hiz.wgsl");

/// WGSL render-pass fallback for Phase 2 Hi-Z when `R32Float` storage is absent.
pub const HIZ_FALLBACK_WGSL: &str = include_str!("voxel_lod_hiz_fallback.wgsl");

/// WGSL compute shader for Phase 4 visibility + Phase 5 cmdgen/prefix-sum/translucent sort.
pub const CMDGEN_WGSL: &str = include_str!("voxel_lod_cmdgen.wgsl");

/// WGSL compute shader for Phase 7 post-opaque SSAO.
pub const SSAO_WGSL: &str = include_str!("voxel_lod_ssao.wgsl");

/// WGSL compute shader for Phase 7b edge-aware SSAO denoise.
pub const SSAO_FILTER_WGSL: &str = include_str!("voxel_lod_ssao_filter.wgsl");

/// WGSL vertex/fragment shader for Phases 1, 6, and 8 (vertex-pulled quads).
pub const DRAW_WGSL: &str = include_str!("voxel_lod_draw.wgsl");

/// WGSL fullscreen shader for Phase 9 composite + fog + `90%..100%` distance fade.
pub const COMPOSITE_WGSL: &str = include_str!("voxel_lod_composite.wgsl");

/// Maximum quads per indexed draw command (`16_380 * 4 = 65_520 <= u16::MAX`).
pub const MAX_QUADS_PER_CMD: u32 = 16_380;

/// Maximum mip levels built in the Phase 2 Hi-Z pyramid (spec §8.1).
pub const HIZ_MAX_MIPS: u32 = 7;

/// Number of Manhattan distance bins used for back-to-front translucent sorting.
pub const TRANSLUCENT_HIST_BINS: u32 = 1024;

/// Size in bytes of a single WebGPU `DrawIndexedIndirectArgs` struct (5 x `u32`).
const DRAW_INDEXED_INDIRECT_BYTES: u64 = 20;

/// Default maximum indexed indirect commands per buffer (opaque, temporal, translucent).
const MAX_DRAW_CMDS: u32 = 131_072;

/// Default maximum translucent section items queued before scattering.
const MAX_TRANSLUCENT_ITEMS: u32 = 65_536;

/// Render-queue capacity matching `VoxelLodOctreeGpu::render_queue_buffer()`.
const RENDER_QUEUE_CAPACITY: u32 = 131_072;

/// Toggle for Phase 7 post-opaque SSAO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxelLodSsaoMode {
    Off,
    #[default]
    On,
}

/// Exact Reverse-Z `BoundRenderer` discard predicate (unit-tested).
///
/// `bound_depth_tex` is cleared to `1.0` and rendered with `CompareFunction::Less`
/// over the **back faces** of resident near-chunk columns, so:
/// - `bound_depth == 1.0`: no resident chunk covers this pixel -> keep LOD.
/// - `bound_depth < 1.0`: farthest resident back-face along ray in Reverse-Z.
///   Any LOD fragment with `frag_z > bound_depth` lies inside or in front of the
///   resident shell -> discard; any distant LOD with `frag_z <= bound_depth` lies
///   behind the resident shell -> keep.
#[inline]
pub const fn bound_discards_lod(frag_z: f32, bound_depth: f32) -> bool {
    bound_depth < 1.0 && frag_z > bound_depth
}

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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BoundUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cam_sec: [i32; 4],
    pub cam_sub: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CmdGenUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cam_sec: [i32; 4],
    pub cam_sub: [f32; 4],
    pub viewport: [f32; 4],
    pub frame_params: [u32; 4],
    pub caps: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DrawStageUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub cam_sec_bias: [i32; 4],
    pub atlas_params: [f32; 4],
    pub render_params: [f32; 4],
    /// `[min_cx, min_cz, width_chunks, height_chunks]` (`0` when empty).
    pub mask_bounds: [i32; 4],
    /// x: `1` when flat per-level debug colours are enabled; other lanes reserved.
    pub debug_params: [u32; 4],
    /// Runtime ice tone recovery: opaque gain/saturation, translucent gain/saturation.
    pub ice_tuning: [f32; 4],
}

/// Defaults for the ice-family color recovery. These are overridable without a
/// rebuild through `voxel-lod-ice-tune.txt` beside the executable; the file is
/// re-read whenever its modification time changes.
const ICE_TUNING_DEFAULTS: [f32; 4] = [1.05, 1.15, 1.115, 0.974];

fn ice_tuning_runtime() -> [f32; 4] {
    static CACHE: OnceLock<Mutex<(Option<SystemTime>, [f32; 4])>> = OnceLock::new();
    let path = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("voxel-lod-ice-tune.txt")));
    let modified = path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .and_then(|m| m.modified().ok());
    let cache = CACHE.get_or_init(|| Mutex::new((None, ICE_TUNING_DEFAULTS)));
    let Ok(mut guard) = cache.lock() else {
        return ICE_TUNING_DEFAULTS;
    };
    if modified.is_none() {
        guard.0 = None;
        guard.1 = ICE_TUNING_DEFAULTS;
        return guard.1;
    }
    if guard.0 == modified {
        return guard.1;
    }
    let mut values = ICE_TUNING_DEFAULTS;
    if let Some(path) = path
        && let Ok(text) = std::fs::read_to_string(path)
    {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, raw)) = line.split_once('=') else {
                continue;
            };
            let Ok(value) = raw.trim().parse::<f32>() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            let slot = match key.trim() {
                "opaque_gain" => Some(0),
                "opaque_saturation" => Some(1),
                "translucent_gain" => Some(2),
                "translucent_saturation" => Some(3),
                _ => None,
            };
            if let Some(slot) = slot {
                values[slot] = value.clamp(0.25, 3.0);
            }
        }
    }
    guard.0 = modified;
    guard.1 = values;
    values
}

/// Defaults for the 3D-localized ice-ground and vertical wall-base contact AO.
/// Overridable without a rebuild through `voxel-lod-shadow-tune.txt` beside the
/// executable; the file is re-read whenever its modification time changes.
///
/// Indices:
/// 0: radius_blocks, 1: strength, 2: min_factor, 3: soft_lead_blocks,
/// 4: min_alpha, 5: tap_pairs, 6: max_height_blocks, 7: reach_scale,
/// 8: wall_strength, 9: wall_height_blocks.
const ICE_CONTACT_DEFAULTS: [f32; 10] = [
    1.05,  // radius_blocks
    0.50,  // strength
    0.55,  // min_factor
    0.08,  // soft_lead_blocks
    0.962, // min_alpha (admits single-layer ice 247/255 and ice+water 253/255)
    128.0, // tap_pairs (256 antipodal sunflower probes)
    1.75,  // max_height_blocks
    1.25,  // reach_scale
    0.32,  // wall_strength
    1.05,  // wall_height_blocks
];

fn ice_contact_tuning_runtime() -> [f32; 10] {
    static CACHE: OnceLock<Mutex<(Option<SystemTime>, [f32; 10])>> = OnceLock::new();
    let path = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("voxel-lod-shadow-tune.txt")));
    let modified = path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .and_then(|m| m.modified().ok());
    let cache = CACHE.get_or_init(|| Mutex::new((None, ICE_CONTACT_DEFAULTS)));
    let Ok(mut guard) = cache.lock() else {
        return ICE_CONTACT_DEFAULTS;
    };
    if modified.is_none() {
        guard.0 = None;
        guard.1 = ICE_CONTACT_DEFAULTS;
        return guard.1;
    }
    if guard.0 == modified {
        return guard.1;
    }
    let mut values = ICE_CONTACT_DEFAULTS;
    if let Some(path) = path
        && let Ok(text) = std::fs::read_to_string(path)
    {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, raw)) = line.split_once('=') else {
                continue;
            };
            let Ok(value) = raw.trim().parse::<f32>() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            match key.trim() {
                "radius_blocks" => values[0] = value.clamp(0.0, 4.0),
                "strength" => values[1] = value.clamp(0.0, 2.0),
                "min_factor" => values[2] = value.clamp(0.1, 1.0),
                "soft_lead_blocks" => values[3] = value.clamp(0.005, 1.0),
                "min_alpha" => values[4] = value.clamp(0.5, 0.999),
                "tap_pairs" => values[5] = value.clamp(1.0, 128.0),
                "max_height_blocks" => values[6] = value.clamp(0.3, 8.0),
                "reach_scale" => values[7] = value.clamp(0.8, 4.0),
                "wall_strength" => values[8] = value.clamp(0.0, 1.5),
                "wall_height_blocks" => values[9] = value.clamp(0.1, 3.0),
                _ => {}
            }
        }
    }
    guard.0 = modified;
    guard.1 = values;
    values
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SsaoUniforms {
    pub inv_proj: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub params: [f32; 4],
    pub tuning: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CompositeUniforms {
    /// Inverse of camera-relative Reverse-Z `view_proj` (no absolute world translation).
    pub inv_view_proj: [[f32; 4]; 4],
    pub fog_color: [f32; 4],
    pub fog_params: [f32; 4],
    pub misc: [f32; 4],
    /// x: `1` when LOD-level debug colours bypass fog/fade; other lanes reserved.
    pub debug_params: [u32; 4],
    /// Forward camera-relative Reverse-Z view-projection. Projects world-space
    /// ice-ground footprint probes back into the opaque depth map.
    pub view_proj: [[f32; 4]; 4],
    /// Ice-ground contact AO tuning: x = footprint radius (blocks),
    /// y = darkening strength, z = minimum factor, w = vertical focal length.
    pub ice_contact: [f32; 4],
    /// x = soft occlusion lead (blocks), y = camera-relative Y of the sea-level
    /// ice plane, z = minimum near-opaque ice alpha, w = active tap pairs.
    pub ice_contact_shape: [f32; 4],
    /// x = max occluder height above Y=63 (blocks), y = horizontal 3D reach
    /// scale (multiple of radius), z = vertical wall-base AO strength,
    /// w = vertical wall-base AO height above Y=63 (blocks).
    pub ice_contact_wall: [f32; 4],
}

/// Per-frame parameters passed into [`VoxelLodNinePhase::execute`].
pub struct NinePhaseFrame<'a> {
    /// Camera-relative Reverse-Z view-projection matrix (matches Horizon's world pass).
    pub view_proj: Mat4,
    /// Projection matrix used to reconstruct view-space depth in SSAO and Composite.
    pub proj: Mat4,
    /// Exact double-precision world camera position.
    pub cam_world: [f64; 3],
    /// Resident near-chunk column boxes `[chunk_x, min_y_blocks, chunk_z, max_y_blocks]`.
    pub resident_columns: &'a [[i32; 4]],
    /// Exact 2D rendered-chunk bitmask bounds `[min_cx, min_cz, width, height]`.
    pub resident_mask_bounds: [i32; 4],
    /// Eroded 1-bit-per-chunk words for opaque LOD, matching `resident_mask_bounds`.
    pub resident_mask_words: &'a [u32],
    /// Un-eroded 1-bit-per-chunk resident-column words for translucent LOD water.
    pub resident_translucent_words: &'a [u32],
    /// Resolved single-sampled near-world opaque depth buffer (`Depth32Float`).
    pub near_depth_view: &'a wgpu::TextureView,
    pub near_depth_texture: &'a wgpu::Texture,
    /// Main scene single-sampled color target (composited in Phase 9).
    pub scene_color_view: &'a wgpu::TextureView,
    /// Main scene single-sampled depth target (written with `GreaterEqual` in Phase 9).
    pub scene_depth_view: &'a wgpu::TextureView,
    /// Horizon lightmap texture view and sampler.
    pub lightmap_view: &'a wgpu::TextureView,
    pub lightmap_sampler: &'a wgpu::Sampler,
    /// Fog color `[r, g, b, strength]` and `[env_start, env_end]` from `fog_uniform(frame)`.
    pub fog_color: [f32; 4],
    pub fog_env: [f32; 2],
    pub fog_enabled: bool,
    /// Maximum LOD render distance in blocks (drives circular cull + `90%..100%` fade).
    pub lod_distance_blocks: f32,
    /// Screen-space subdivision pixel threshold for Stage 3 traversal.
    pub subdivision_px: f32,
    /// Backpressure request-queue limit for Stage 3 traversal.
    pub request_queue_limit: u32,
    /// Whether 2.5D far LODs are drawn beyond the 3D Voxel LOD radius.
    pub has_far_2d_lod: bool,
    /// Whether 3D LOD geometry is drawn in flat colours keyed by level.
    pub debug_level_colors: bool,
    /// Optional LRU cleaner scan parameters for Stage 3 traversal.
    pub cleaner: Option<CleanerUniforms>,
}

struct ScreenTargets {
    width: u32,
    height: u32,
    _bound_depth_tex: wgpu::Texture,
    bound_depth_view: wgpu::TextureView,
    _lod_color_tex: wgpu::Texture,
    lod_color_view: wgpu::TextureView,
    _lod_ssao_tex: wgpu::Texture,
    lod_ssao_view: wgpu::TextureView,
    _lod_trans_tex: wgpu::Texture,
    lod_trans_view: wgpu::TextureView,
    lod_depth_tex: wgpu::Texture,
    lod_depth_view: wgpu::TextureView,
    _hiz_tex: wgpu::Texture,
    hiz_full_view: wgpu::TextureView,
    hiz_mip_views: Vec<wgpu::TextureView>,
    hiz_mips: u32,
}

impl ScreenTargets {
    fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        r32float_storage: bool,
        rgba8_storage: bool,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let bound_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_bound_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bound_depth_view = bound_depth_tex.create_view(&Default::default());

        let lod_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_color_view = lod_color_tex.create_view(&Default::default());

        let mut ssao_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if rgba8_storage {
            ssao_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let lod_ssao_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_ssao_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: ssao_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_ssao_view = lod_ssao_tex.create_view(&Default::default());

        // Phase 7a temporarily stores raw SSAO here (storage binding) until
        // Phase 7b denoises it into lod_ssao; Phase 8 then clears and renders
        // translucent LOD into the same target as before.
        let mut trans_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if rgba8_storage {
            trans_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let lod_trans_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_trans_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: trans_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_trans_view = lod_trans_tex.create_view(&Default::default());

        let lod_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let lod_depth_view = lod_depth_tex.create_view(&Default::default());

        let hiz_mips = hiz_mip_count(width, height);
        let mut hiz_usage = wgpu::TextureUsages::TEXTURE_BINDING;
        if r32float_storage {
            hiz_usage |= wgpu::TextureUsages::STORAGE_BINDING;
        } else {
            hiz_usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        let hiz_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxel_lod_hiz"),
            size,
            mip_level_count: hiz_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: hiz_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hiz_full_view = hiz_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("voxel_lod_hiz_full"),
            base_mip_level: 0,
            mip_level_count: Some(hiz_mips),
            ..Default::default()
        });
        let hiz_mip_views = (0..hiz_mips)
            .map(|mip| {
                hiz_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(&format!("voxel_lod_hiz_mip_{mip}")),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        Self {
            width,
            height,
            _bound_depth_tex: bound_depth_tex,
            bound_depth_view,
            _lod_color_tex: lod_color_tex,
            lod_color_view,
            _lod_ssao_tex: lod_ssao_tex,
            lod_ssao_view,
            _lod_trans_tex: lod_trans_tex,
            lod_trans_view,
            lod_depth_tex,
            lod_depth_view,
            _hiz_tex: hiz_tex,
            hiz_full_view,
            hiz_mip_views,
            hiz_mips,
        }
    }
}

/// Self-contained 9-phase temporal occlusion + SSAO + composite pipeline.
pub struct VoxelLodNinePhase {
    // Phase 0: Resident shell (BoundRenderer)
    bound_pipeline: wgpu::RenderPipeline,
    bound_layout: wgpu::BindGroupLayout,
    bound_uniform_buf: wgpu::Buffer,
    bound_columns_buf: wgpu::Buffer,
    bound_columns_cap: u32,
    bound_group: wgpu::BindGroup,

    // Phase 2: Hi-Z pyramid (compute or render-pass fallback)
    hiz_seed_pipeline: Option<wgpu::ComputePipeline>,
    hiz_seed_layout: Option<wgpu::BindGroupLayout>,
    hiz_reduce_pipeline: Option<wgpu::ComputePipeline>,
    hiz_reduce_layout: Option<wgpu::BindGroupLayout>,
    hiz_fb_seed_pipeline: Option<wgpu::RenderPipeline>,
    hiz_fb_seed_layout: Option<wgpu::BindGroupLayout>,
    hiz_fb_reduce_pipeline: Option<wgpu::RenderPipeline>,
    hiz_fb_reduce_layout: Option<wgpu::BindGroupLayout>,

    // Phases 4 & 5: Tight AABB visibility + cmdgen + translucent prefix-sum sort
    vis_pipeline: wgpu::ComputePipeline,
    cmdgen_pipeline: wgpu::ComputePipeline,
    prefix_pipeline: wgpu::ComputePipeline,
    trans_pipeline: wgpu::ComputePipeline,
    cmdgen_layout: wgpu::BindGroupLayout,
    cmdgen_uniform_buf: wgpu::Buffer,
    section_meta_buf: wgpu::Buffer,
    section_meta_cap: u32,
    visibility_buf: wgpu::Buffer,
    visible_sections_buf: wgpu::Buffer,
    cmd_counters_buf: wgpu::Buffer,
    opaque_draws_buf: [wgpu::Buffer; 2],
    opaque_meta_buf: [wgpu::Buffer; 2],
    opaque_count_buf: [wgpu::Buffer; 2],
    temporal_draws_buf: wgpu::Buffer,
    temporal_meta_buf: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    translucent_items_buf: wgpu::Buffer,
    translucent_draws_buf: wgpu::Buffer,
    translucent_meta_buf: wgpu::Buffer,

    // Phases 1, 6, 8: Shared static u16 index buffer + vertex-pulled quad pipelines
    static_index_buf: wgpu::Buffer,
    draw_solid_pipeline: wgpu::RenderPipeline,
    draw_translucent_pipeline: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    draw_uniform_buf: wgpu::Buffer,
    chunk_mask_buf: wgpu::Buffer,
    chunk_mask_cap_words: u32,
    resident_mask_buf: wgpu::Buffer,
    resident_mask_cap_words: u32,
    model_sampler: wgpu::Sampler,

    // Phase 7: Post-opaque SSAO
    ssao_pipeline: Option<wgpu::ComputePipeline>,
    ssao_layout: Option<wgpu::BindGroupLayout>,
    ssao_filter_pipeline: Option<wgpu::ComputePipeline>,
    ssao_filter_layout: Option<wgpu::BindGroupLayout>,
    ssao_uniform_buf: wgpu::Buffer,

    // Phase 9: Composite
    composite_pipeline: wgpu::RenderPipeline,
    composite_layout: wgpu::BindGroupLayout,
    composite_uniform_buf: wgpu::Buffer,

    // Screen-sized targets
    targets: Option<ScreenTargets>,

    // State & capability flags
    frame_id: u32,
    prev_frame_id: u32,
    write_parity: usize,
    prev_opaque_valid: bool,
    prev_view_proj: Option<Mat4>,
    multi_draw_indirect_count: bool,
    r32float_storage: bool,
    rgba8_storage: bool,
    ssao_mode: VoxelLodSsaoMode,
}

impl VoxelLodNinePhase {
    pub fn new(
        device: &wgpu::Device,
        scene_color_format: wgpu::TextureFormat,
        multi_draw_indirect_count: bool,
        r32float_storage: bool,
        rgba8_storage: bool,
    ) -> Self {
        // Phase 0: BoundRenderer
        let bound_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_bound_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    size_of_u64::<BoundUniforms>(),
                ),
                storage_ro_entry(1, wgpu::ShaderStages::VERTEX),
            ],
        });
        let bound_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_bound_wgsl"),
            source: wgpu::ShaderSource::Wgsl(BOUND_WGSL.into()),
        });
        let bound_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_bound_pl"),
            bind_group_layouts: &[Some(&bound_layout)],
            immediate_size: 0,
        });
        let bound_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel_lod_bound_pipeline"),
            layout: Some(&bound_pl),
            vertex: wgpu::VertexState {
                module: &bound_mod,
                entry_point: Some("vs_bound"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // Keep ONLY back faces of resident near-chunk columns!
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                // Cleared to 1.0: keep smallest positive back-face z (farthest boundary).
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let bound_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_bound_uniforms",
            size_of_u64::<BoundUniforms>(),
        );
        let bound_columns_cap = 4096u32;
        let bound_columns_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_bound_columns"),
            size: u64::from(bound_columns_cap) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bound_group = make_bound_group(
            device,
            &bound_layout,
            &bound_uniform_buf,
            &bound_columns_buf,
        );

        // Phase 2: Hi-Z compute OR render-pass fallback
        let (
            hiz_seed_pipeline,
            hiz_seed_layout,
            hiz_reduce_pipeline,
            hiz_reduce_layout,
            hiz_fb_seed_pipeline,
            hiz_fb_seed_layout,
            hiz_fb_reduce_pipeline,
            hiz_fb_reduce_layout,
        ) = if r32float_storage {
            let hiz_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("voxel_lod_hiz_wgsl"),
                source: wgpu::ShaderSource::Wgsl(HIZ_WGSL.into()),
            });
            let seed_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_seed_layout"),
                entries: &[
                    depth_tex_entry(0, wgpu::ShaderStages::COMPUTE),
                    depth_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                    storage_tex_w_entry(2, wgpu::TextureFormat::R32Float),
                ],
            });
            let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_reduce_layout"),
                entries: &[
                    float_tex_entry(3, wgpu::ShaderStages::COMPUTE),
                    storage_tex_w_entry(4, wgpu::TextureFormat::R32Float),
                ],
            });
            let seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_seed_pl"),
                bind_group_layouts: &[Some(&seed_layout)],
                immediate_size: 0,
            });
            let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_reduce_pl"),
                bind_group_layouts: &[Some(&reduce_layout)],
                immediate_size: 0,
            });
            let seed_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("voxel_lod_hiz_seed"),
                layout: Some(&seed_pl),
                module: &hiz_mod,
                entry_point: Some("cs_hiz_seed"),
                compilation_options: Default::default(),
                cache: None,
            });
            let reduce_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("voxel_lod_hiz_reduce"),
                layout: Some(&reduce_pl),
                module: &hiz_mod,
                entry_point: Some("cs_hiz_reduce"),
                compilation_options: Default::default(),
                cache: None,
            });
            (
                Some(seed_pipe),
                Some(seed_layout),
                Some(reduce_pipe),
                Some(reduce_layout),
                None,
                None,
                None,
                None,
            )
        } else {
            let fb_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("voxel_lod_hiz_fb_wgsl"),
                source: wgpu::ShaderSource::Wgsl(HIZ_FALLBACK_WGSL.into()),
            });
            let seed_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_seed_layout"),
                entries: &[
                    depth_tex_entry(0, wgpu::ShaderStages::FRAGMENT),
                    depth_tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                ],
            });
            let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_reduce_layout"),
                entries: &[float_tex_entry(2, wgpu::ShaderStages::FRAGMENT)],
            });
            let seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_seed_pl"),
                bind_group_layouts: &[Some(&seed_layout)],
                immediate_size: 0,
            });
            let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel_lod_hiz_fb_reduce_pl"),
                bind_group_layouts: &[Some(&reduce_layout)],
                immediate_size: 0,
            });
            let make_fb = |label, pl, entry| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(pl),
                    vertex: wgpu::VertexState {
                        module: &fb_mod,
                        entry_point: Some("vs_fullscreen"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &fb_mod,
                        entry_point: Some(entry),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::R32Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let seed_pipe = make_fb("voxel_lod_hiz_fb_seed", &seed_pl, "fs_hiz_seed");
            let reduce_pipe = make_fb("voxel_lod_hiz_fb_reduce", &reduce_pl, "fs_hiz_reduce");
            (
                None,
                None,
                None,
                None,
                Some(seed_pipe),
                Some(seed_layout),
                Some(reduce_pipe),
                Some(reduce_layout),
            )
        };

        // Phases 4 & 5: Visibility + CmdGen + PrefixSum + Translucent scatter
        let cmdgen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_cmdgen_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    size_of_u64::<CmdGenUniforms>(),
                ),
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE), // sections
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE), // render_queue
                storage_ro_entry(3, wgpu::ShaderStages::COMPUTE), // traverse_counters
                storage_rw_entry(4, wgpu::ShaderStages::COMPUTE), // visibility
                storage_rw_entry(5, wgpu::ShaderStages::COMPUTE), // visible_sections
                storage_rw_entry(6, wgpu::ShaderStages::COMPUTE), // cmd_counters
                storage_rw_entry(7, wgpu::ShaderStages::COMPUTE), // opaque_draws
                storage_rw_entry(8, wgpu::ShaderStages::COMPUTE), // opaque_draw_meta
                storage_rw_entry(9, wgpu::ShaderStages::COMPUTE), // temporal_draws
                storage_rw_entry(10, wgpu::ShaderStages::COMPUTE), // temporal_draw_meta
                storage_rw_entry(11, wgpu::ShaderStages::COMPUTE), // hist
                storage_rw_entry(12, wgpu::ShaderStages::COMPUTE), // translucent_items
                storage_rw_entry(13, wgpu::ShaderStages::COMPUTE), // translucent_draws
                storage_rw_entry(14, wgpu::ShaderStages::COMPUTE), // translucent_draw_meta
                float_tex_entry(15, wgpu::ShaderStages::COMPUTE), // hiz_tex
            ],
        });
        let cmdgen_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_cmdgen_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CMDGEN_WGSL.into()),
        });
        let cmdgen_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_cmdgen_pl"),
            bind_group_layouts: &[Some(&cmdgen_layout)],
            immediate_size: 0,
        });
        let make_cs = |label, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&cmdgen_pl),
                module: &cmdgen_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let vis_pipeline = make_cs("voxel_lod_vis_test", "cs_visibility_test");
        let cmdgen_pipeline = make_cs("voxel_lod_cmdgen", "cs_cmdgen");
        let prefix_pipeline = make_cs("voxel_lod_prefix_sum", "cs_prefix_sum");
        let trans_pipeline = make_cs("voxel_lod_build_translucents", "cs_build_translucents");

        let cmdgen_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_cmdgen_uniforms",
            size_of_u64::<CmdGenUniforms>(),
        );
        let section_meta_cap = 16_384u32;
        let section_meta_buf = storage_buf(
            device,
            "voxel_lod_section_meta",
            u64::from(section_meta_cap) * std::mem::size_of::<SectionMeta>() as u64,
        );
        let visibility_buf = storage_buf(
            device,
            "voxel_lod_visibility",
            u64::from(section_meta_cap) * 4,
        );
        let visible_sections_buf = storage_buf(
            device,
            "voxel_lod_visible_sections",
            u64::from(section_meta_cap) * 4,
        );
        let cmd_counters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_cmd_counters"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_buf_bytes = u64::from(MAX_DRAW_CMDS) * DRAW_INDEXED_INDIRECT_BYTES;
        let draw_meta_bytes = u64::from(MAX_DRAW_CMDS) * 16;
        let make_indirect_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: draw_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let make_count_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let opaque_draws_buf = [
            make_indirect_buf("voxel_lod_opaque_draws_0"),
            make_indirect_buf("voxel_lod_opaque_draws_1"),
        ];
        let opaque_meta_buf = [
            storage_buf(device, "voxel_lod_opaque_meta_0", draw_meta_bytes),
            storage_buf(device, "voxel_lod_opaque_meta_1", draw_meta_bytes),
        ];
        let opaque_count_buf = [
            make_count_buf("voxel_lod_opaque_count_0"),
            make_count_buf("voxel_lod_opaque_count_1"),
        ];
        let temporal_draws_buf = make_indirect_buf("voxel_lod_temporal_draws");
        let temporal_meta_buf = storage_buf(device, "voxel_lod_temporal_meta", draw_meta_bytes);
        let hist_buf = storage_buf(
            device,
            "voxel_lod_trans_hist",
            u64::from(TRANSLUCENT_HIST_BINS) * 4,
        );
        let translucent_items_buf = storage_buf(
            device,
            "voxel_lod_trans_items",
            u64::from(MAX_TRANSLUCENT_ITEMS) * 8,
        );
        let translucent_draws_buf = make_indirect_buf("voxel_lod_trans_draws");
        let translucent_meta_buf = storage_buf(device, "voxel_lod_trans_meta", draw_meta_bytes);

        // Shared static u16 index buffer (0,1,2, 2,1,3).
        let idx_data = build_static_quad_indices(MAX_QUADS_PER_CMD);
        let static_index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_static_indices"),
            size: std::mem::size_of_val(idx_data.as_slice()) as u64,
            usage: wgpu::BufferUsages::INDEX,
            mapped_at_creation: true,
        });
        static_index_buf
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped static indices")
            .copy_from_slice(bytemuck::cast_slice(&idx_data));
        static_index_buf.unmap();

        // Phases 1, 6, 8: Vertex-pulled draw pipelines
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_stage4_draw_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    size_of_u64::<DrawStageUniforms>(),
                ),
                storage_ro_entry(1, wgpu::ShaderStages::VERTEX), // quads
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX), // sections
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX), // draw_meta
                storage_ro_entry(4, wgpu::ShaderStages::VERTEX), // models
                storage_ro_entry(5, wgpu::ShaderStages::VERTEX), // biome_colors
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                depth_tex_entry(8, wgpu::ShaderStages::FRAGMENT), // bound_depth_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_ro_entry(11, wgpu::ShaderStages::FRAGMENT), // chunk_mask
                storage_ro_entry(12, wgpu::ShaderStages::FRAGMENT), // resident_mask
            ],
        });
        let draw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_stage4_draw_wgsl"),
            source: wgpu::ShaderSource::Wgsl(DRAW_WGSL.into()),
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_stage4_draw_pl"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let make_draw = |label, cull_mode, blend, depth_write| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_pl),
                vertex: wgpu::VertexState {
                    module: &draw_mod,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &draw_mod,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    // Reverse-Z (GreaterEqual): negative bias pushes LOD fragments
                    // strictly behind coplanar/sloped near-world faces at any slope.
                    bias: wgpu::DepthBiasState {
                        constant: -2,
                        slope_scale: -2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        // Disable back-face culling here because bucket 1 (DoubleSided cross quads)
        // shares this indirect stream; directional buckets 2..7 are already camera-facing
        // culled in `cs_cmdgen`.
        let draw_solid_pipeline = make_draw("voxel_lod_stage4_solid", None, None, true);
        let draw_translucent_pipeline = make_draw(
            "voxel_lod_stage4_trans",
            Some(wgpu::Face::Back),
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            false,
        );
        let draw_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_stage4_draw_uniforms",
            size_of_u64::<DrawStageUniforms>(),
        );
        let chunk_mask_cap_words = 256u32;
        let chunk_mask_buf = storage_buf(
            device,
            "voxel_lod_chunk_mask",
            u64::from(chunk_mask_cap_words) * 4,
        );
        let resident_mask_cap_words = 256u32;
        let resident_mask_buf = storage_buf(
            device,
            "voxel_lod_resident_mask",
            u64::from(resident_mask_cap_words) * 4,
        );
        let model_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("voxel_lod_model_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // Phase 7a: Post-opaque SSAO (raw AO) + Phase 7b: edge-aware denoise.
        let (ssao_pipeline, ssao_layout, ssao_filter_pipeline, ssao_filter_layout) =
            if rgba8_storage {
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("voxel_lod_ssao_layout"),
                    entries: &[
                        uniform_entry(
                            0,
                            wgpu::ShaderStages::COMPUTE,
                            size_of_u64::<SsaoUniforms>(),
                        ),
                        float_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                        depth_tex_entry(2, wgpu::ShaderStages::COMPUTE),
                        storage_tex_w_entry(3, wgpu::TextureFormat::Rgba8Unorm),
                    ],
                });
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("voxel_lod_ssao_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(SSAO_WGSL.into()),
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("voxel_lod_ssao_pl"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                });
                let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("voxel_lod_ssao_pipeline"),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("cs_ssao"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let filter_layout =
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("voxel_lod_ssao_filter_layout"),
                        entries: &[
                            uniform_entry(
                                0,
                                wgpu::ShaderStages::COMPUTE,
                                size_of_u64::<SsaoUniforms>(),
                            ),
                            // Original opaque LOD colour (not the raw-AO scratch target).
                            float_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                            // Phase 7a raw AO + metadata + coverage.
                            float_tex_entry(2, wgpu::ShaderStages::COMPUTE),
                            depth_tex_entry(3, wgpu::ShaderStages::COMPUTE),
                            storage_tex_w_entry(4, wgpu::TextureFormat::Rgba8Unorm),
                        ],
                    });
                let filter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("voxel_lod_ssao_filter_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(SSAO_FILTER_WGSL.into()),
                });
                let filter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("voxel_lod_ssao_filter_pl"),
                    bind_group_layouts: &[Some(&filter_layout)],
                    immediate_size: 0,
                });
                let filter_pipe =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("voxel_lod_ssao_filter_pipeline"),
                        layout: Some(&filter_pl),
                        module: &filter_module,
                        entry_point: Some("cs_ssao_filter"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                (
                    Some(pipe),
                    Some(layout),
                    Some(filter_pipe),
                    Some(filter_layout),
                )
            } else {
                (None, None, None, None)
            };
        let ssao_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_ssao_uniforms",
            size_of_u64::<SsaoUniforms>(),
        );

        // Phase 9: Composite into main scene color + depth
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel_lod_composite_layout"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    size_of_u64::<CompositeUniforms>(),
                ),
                float_tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                depth_tex_entry(2, wgpu::ShaderStages::FRAGMENT),
                depth_tex_entry(3, wgpu::ShaderStages::FRAGMENT),
                float_tex_entry(4, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let comp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel_lod_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel_lod_composite_pl"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel_lod_composite_pipeline"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &comp_mod,
                entry_point: Some("vs_composite"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_mod,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: scene_color_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let composite_uniform_buf = uniform_buffer(
            device,
            "voxel_lod_composite_uniforms",
            size_of_u64::<CompositeUniforms>(),
        );

        Self {
            bound_pipeline,
            bound_layout,
            bound_uniform_buf,
            bound_columns_buf,
            bound_columns_cap,
            bound_group,
            hiz_seed_pipeline,
            hiz_seed_layout,
            hiz_reduce_pipeline,
            hiz_reduce_layout,
            hiz_fb_seed_pipeline,
            hiz_fb_seed_layout,
            hiz_fb_reduce_pipeline,
            hiz_fb_reduce_layout,
            vis_pipeline,
            cmdgen_pipeline,
            prefix_pipeline,
            trans_pipeline,
            cmdgen_layout,
            cmdgen_uniform_buf,
            section_meta_buf,
            section_meta_cap,
            visibility_buf,
            visible_sections_buf,
            cmd_counters_buf,
            opaque_draws_buf,
            opaque_meta_buf,
            opaque_count_buf,
            temporal_draws_buf,
            temporal_meta_buf,
            hist_buf,
            translucent_items_buf,
            translucent_draws_buf,
            translucent_meta_buf,
            static_index_buf,
            draw_solid_pipeline,
            draw_translucent_pipeline,
            draw_layout,
            draw_uniform_buf,
            chunk_mask_buf,
            chunk_mask_cap_words,
            resident_mask_buf,
            resident_mask_cap_words,
            model_sampler,
            ssao_pipeline,
            ssao_layout,
            ssao_filter_pipeline,
            ssao_filter_layout,
            ssao_uniform_buf,
            composite_pipeline,
            composite_layout,
            composite_uniform_buf,
            targets: None,
            frame_id: 1,
            prev_frame_id: 0,
            write_parity: 0,
            prev_opaque_valid: false,
            prev_view_proj: None,
            multi_draw_indirect_count,
            r32float_storage,
            rgba8_storage,
            ssao_mode: VoxelLodSsaoMode::On,
        }
    }

    pub fn set_ssao_mode(&mut self, mode: VoxelLodSsaoMode) {
        self.ssao_mode = mode;
    }

    pub fn ssao_mode(&self) -> VoxelLodSsaoMode {
        self.ssao_mode
    }

    /// Estimated GPU memory used by indirect buffers, section metadata, and screen targets.
    pub fn estimated_vram_bytes(&self) -> u64 {
        let mut bytes = self.section_meta_buf.size()
            + self.visibility_buf.size()
            + self.visible_sections_buf.size()
            + self.cmd_counters_buf.size()
            + self.opaque_draws_buf[0].size()
            + self.opaque_draws_buf[1].size()
            + self.opaque_meta_buf[0].size()
            + self.opaque_meta_buf[1].size()
            + self.opaque_count_buf[0].size()
            + self.opaque_count_buf[1].size()
            + self.temporal_draws_buf.size()
            + self.temporal_meta_buf.size()
            + self.hist_buf.size()
            + self.translucent_items_buf.size()
            + self.translucent_draws_buf.size()
            + self.translucent_meta_buf.size()
            + self.static_index_buf.size();
        if let Some(t) = &self.targets {
            let px = u64::from(t.width) * u64::from(t.height);
            // bound_depth (4) + lod_depth (4) + lod_color (8) + lod_trans (8)
            // + lod_ssao (1) + hiz chain (~5.33).
            bytes += px * 31;
        }
        bytes
    }

    /// Writes a single 32-byte [`SectionMeta`] record at `mesh_id` and resets its visibility slot.
    pub fn write_section_meta(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        mesh_id: u32,
        meta: SectionMeta,
    ) {
        if mesh_id >= self.section_meta_cap {
            let new_cap = (mesh_id + 1).next_power_of_two();
            let old_meta_bytes = self.section_meta_buf.size();
            let new_meta = storage_buf(
                device,
                "voxel_lod_section_meta",
                u64::from(new_cap) * std::mem::size_of::<SectionMeta>() as u64,
            );
            let old_vis_bytes = self.visibility_buf.size();
            let new_vis = storage_buf(device, "voxel_lod_visibility", u64::from(new_cap) * 4);
            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("voxel_lod_section_meta_grow"),
            });
            copy_enc.copy_buffer_to_buffer(&self.section_meta_buf, 0, &new_meta, 0, old_meta_bytes);
            copy_enc.copy_buffer_to_buffer(&self.visibility_buf, 0, &new_vis, 0, old_vis_bytes);
            queue.submit(std::iter::once(copy_enc.finish()));
            self.section_meta_buf = new_meta;
            self.visibility_buf = new_vis;

            self.visible_sections_buf =
                storage_buf(device, "voxel_lod_visible_sections", u64::from(new_cap) * 4);
            self.section_meta_cap = new_cap;
            let _ = encoder;
        }
        let off = u64::from(mesh_id) * std::mem::size_of::<SectionMeta>() as u64;
        queue.write_buffer(&self.section_meta_buf, off, bytemuck::bytes_of(&meta));
        queue.write_buffer(&self.visibility_buf, u64::from(mesh_id) * 4, &[0u8; 4]);
    }

    /// Marks `mesh_id`'s [`SectionMeta`] as empty (`EMPTY_AABB_PACKED`) so Phase 4 skips it.
    pub fn clear_section_meta(&mut self, queue: &wgpu::Queue, mesh_id: u32) {
        if mesh_id >= self.section_meta_cap {
            return;
        }
        let empty = SectionMeta::default();
        let off = u64::from(mesh_id) * std::mem::size_of::<SectionMeta>() as u64;
        queue.write_buffer(&self.section_meta_buf, off, bytemuck::bytes_of(&empty));
        queue.write_buffer(&self.visibility_buf, u64::from(mesh_id) * 4, &[0u8; 4]);
    }

    /// Current Phase 3..9 frame ID (next frame to be executed).
    #[inline]
    pub fn current_frame_id(&self) -> u32 {
        self.frame_id
    }

    /// Invalidates screen-sized targets so they are recreated cleanly at the new size.
    pub fn resize(&mut self, _width: u32, _height: u32) {
        self.targets = None;
        self.prev_opaque_valid = false;
    }

    /// Resets frame history and visibility state (e.g. world exit / dimension change).
    pub fn clear(&mut self, queue: &wgpu::Queue) {
        self.prev_opaque_valid = false;
        self.prev_view_proj = None;
        self.prev_frame_id = 0;
        self.write_parity = 0;
        queue.write_buffer(&self.opaque_count_buf[0], 0, &[0u8; 16]);
        queue.write_buffer(&self.opaque_count_buf[1], 0, &[0u8; 16]);
    }

    /// Executes all 9 phases into `frame.scene_color_view` + `frame.scene_depth_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        quad_buffer: &wgpu::Buffer,
        model_store: &VoxelLodModelStore,
        octree_gpu: &mut VoxelLodOctreeGpu,
        dummy_hiz_view: &wgpu::TextureView,
        frame: NinePhaseFrame<'_>,
    ) {
        // Safely skip when no octree roots or baked models are uploaded yet.
        if octree_gpu.root_count() == 0 || model_store.model_count() <= 1 {
            return;
        }
        let w = frame.near_depth_texture.width();
        let h = frame.near_depth_texture.height();
        if w == 0 || h == 0 {
            return;
        }

        // Ensure screen-sized render targets match current depth dimensions.
        let needs_alloc = self
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h);
        if needs_alloc {
            self.targets = Some(ScreenTargets::new(
                device,
                w,
                h,
                self.r32float_storage,
                self.rgba8_storage,
            ));
            self.prev_opaque_valid = false;
        }
        let targets = self.targets.as_ref().expect("targets initialized");

        let (cam_sec, cam_sub) = split_camera_position(frame.cam_world);
        let view_proj_sec = frame.view_proj * Mat4::from_translation(-Vec3::from(cam_sub));
        let inv_proj = frame.proj.inverse();
        let frame_id = self.frame_id;
        let prev_frame_id = self.prev_frame_id;
        let write_idx = self.write_parity;
        let read_idx = write_idx ^ 1;

        // ---------------------------------------------------------------------
        // Phase 0: BoundRenderer (resident shell back faces) + copy near depth.
        // ---------------------------------------------------------------------
        if !frame.resident_columns.is_empty() {
            let needed = frame.resident_columns.len() as u32;
            if needed > self.bound_columns_cap {
                let new_cap = needed.next_power_of_two();
                self.bound_columns_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("voxel_lod_bound_columns"),
                    size: u64::from(new_cap) * 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.bound_columns_cap = new_cap;
                self.bound_group = make_bound_group(
                    device,
                    &self.bound_layout,
                    &self.bound_uniform_buf,
                    &self.bound_columns_buf,
                );
            }
            let bu = BoundUniforms {
                view_proj: view_proj_sec.to_cols_array_2d(),
                cam_sec: [cam_sec[0], cam_sec[1], cam_sec[2], 0],
                cam_sub: [cam_sub[0], cam_sub[1], cam_sub[2], 0.0],
            };
            queue.write_buffer(&self.bound_uniform_buf, 0, bytemuck::bytes_of(&bu));
            queue.write_buffer(
                &self.bound_columns_buf,
                0,
                bytemuck::cast_slice(frame.resident_columns),
            );
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase0_bound"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.bound_depth_view,
                    // Clear to 1.0 so Less keeps smallest positive back-face depth.
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !frame.resident_columns.is_empty() {
                pass.set_pipeline(&self.bound_pipeline);
                pass.set_bind_group(0, &self.bound_group, &[]);
                pass.draw(0..36, 0..frame.resident_columns.len() as u32);
            }
        }
        // Seed LOD depth with near-world opaque depth so Phase 1/6 reject occluded LOD.
        encoder.copy_texture_to_texture(
            frame.near_depth_texture.as_image_copy(),
            targets.lod_depth_tex.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        // Upload both 2D rendered-chunk bitmasks for fragment cutout in Phases 1, 6, 8.
        let mask_words = if frame.resident_mask_words.is_empty() {
            &[0u32][..]
        } else {
            frame.resident_mask_words
        };
        if mask_words.len() as u32 > self.chunk_mask_cap_words {
            let new_cap = (mask_words.len() as u32).next_power_of_two();
            self.chunk_mask_buf =
                storage_buf(device, "voxel_lod_chunk_mask", u64::from(new_cap) * 4);
            self.chunk_mask_cap_words = new_cap;
        }
        queue.write_buffer(&self.chunk_mask_buf, 0, bytemuck::cast_slice(mask_words));
        let resident_words = if frame.resident_translucent_words.is_empty() {
            &[0u32][..]
        } else {
            frame.resident_translucent_words
        };
        if resident_words.len() as u32 > self.resident_mask_cap_words {
            let new_cap = (resident_words.len() as u32).next_power_of_two();
            self.resident_mask_buf =
                storage_buf(device, "voxel_lod_resident_mask", u64::from(new_cap) * 4);
            self.resident_mask_cap_words = new_cap;
        }
        queue.write_buffer(
            &self.resident_mask_buf,
            0,
            bytemuck::cast_slice(resident_words),
        );

        // Prepare shared draw uniforms for Phases 1, 6, and 8.
        let packing = model_store.packing();
        let (atlas_w, atlas_h) = packing.layer_size(0);
        let draw_u = DrawStageUniforms {
            view_proj: view_proj_sec.to_cols_array_2d(),
            cam_sec_bias: [cam_sec[0], cam_sec[1], cam_sec[2], 0],
            atlas_params: [
                if matches!(packing, AtlasPacking::Grid8x4) {
                    1.0
                } else {
                    0.0
                },
                model_store.model_count() as f32,
                1.0 / atlas_w.max(1) as f32,
                1.0 / atlas_h.max(1) as f32,
            ],
            render_params: [
                16.0 / atlas_w.max(1) as f32,
                16.0 / atlas_h.max(1) as f32,
                0.5,
                -5e-7,
            ],
            mask_bounds: frame.resident_mask_bounds,
            debug_params: [u32::from(frame.debug_level_colors), 0, 0, 0],
            ice_tuning: ice_tuning_runtime(),
        };
        queue.write_buffer(&self.draw_uniform_buf, 0, bytemuck::bytes_of(&draw_u));

        // ---------------------------------------------------------------------
        // Phase 1: Draw previous frame's opaque_draws into LOD color + depth.
        // ---------------------------------------------------------------------
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase1_prev_opaque"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.lod_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.lod_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if self.prev_opaque_valid {
                let dg = self.make_draw_group(
                    device,
                    quad_buffer,
                    &self.opaque_meta_buf[read_idx],
                    model_store,
                    &targets.bound_depth_view,
                    frame.lightmap_view,
                    frame.lightmap_sampler,
                );
                pass.set_pipeline(&self.draw_solid_pipeline);
                pass.set_bind_group(0, &dg, &[]);
                pass.set_index_buffer(self.static_index_buf.slice(..), wgpu::IndexFormat::Uint16);
                self.issue_indirect(
                    &mut pass,
                    &self.opaque_draws_buf[read_idx],
                    &self.opaque_count_buf[read_idx],
                    0,
                    MAX_DRAW_CMDS,
                );
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2: Build Reverse-Z min-reduction Hi-Z pyramid (near + Phase 1).
        // ---------------------------------------------------------------------
        self.build_hiz(device, encoder, frame.near_depth_view, targets);

        // ---------------------------------------------------------------------
        // Phase 3: 5-pass ping-pong octree traversal feeding Phase 2 Hi-Z.
        // ---------------------------------------------------------------------
        let vp_cols = frame.view_proj.to_cols_array_2d();
        let min_sss = (frame.subdivision_px.max(1.0).powi(2)) / (w as f32 * h as f32).max(1.0);
        let trav_u = TraverseUniforms {
            view_proj: vp_cols,
            frustum_planes: extract_frustum_planes(vp_cols),
            cam_sec: [cam_sec[0], cam_sec[1], cam_sec[2], 0],
            cam_sub: [
                cam_sub[0],
                cam_sub[1],
                cam_sub[2],
                frame.lod_distance_blocks,
            ],
            viewport: [w as f32, h as f32, min_sss, targets.hiz_mips as f32],
            frame_params: [
                frame_id,
                0,
                frame.request_queue_limit,
                RENDER_QUEUE_CAPACITY,
            ],
            misc_params: [0; 4],
        };
        // Guard against stale previous-frame Hi-Z falsely occluding newly exposed
        // islands during camera panning or rotation.
        let use_hiz = !camera_moved_for_hiz(self.prev_view_proj, frame.view_proj);
        octree_gpu.dispatch_traversal(
            device,
            encoder,
            queue,
            trav_u,
            use_hiz.then_some(&targets.hiz_full_view),
            dummy_hiz_view,
            frame.cleaner,
        );

        // ---------------------------------------------------------------------
        // Phase 4 + Phase 5: Tight AABB visibility test, cmdgen, prefix-sum,
        // and back-to-front translucent scatter.
        // ---------------------------------------------------------------------
        let cmd_u = CmdGenUniforms {
            view_proj: vp_cols,
            cam_sec: [cam_sec[0], cam_sec[1], cam_sec[2], i32::from(use_hiz)],
            cam_sub: [
                cam_sub[0],
                cam_sub[1],
                cam_sub[2],
                frame.lod_distance_blocks * 1.75,
            ],
            viewport: [w as f32, h as f32, targets.hiz_mips as f32, 0.0],
            frame_params: [
                frame_id,
                prev_frame_id,
                self.section_meta_cap,
                MAX_DRAW_CMDS,
            ],
            caps: [
                MAX_TRANSLUCENT_ITEMS,
                MAX_DRAW_CMDS,
                RENDER_QUEUE_CAPACITY,
                0,
            ],
        };
        queue.write_buffer(&self.cmdgen_uniform_buf, 0, bytemuck::bytes_of(&cmd_u));

        encoder.clear_buffer(&self.cmd_counters_buf, 0, None);
        encoder.clear_buffer(&self.hist_buf, 0, None);
        if !self.multi_draw_indirect_count {
            // Ensure inactive slots have instance_count == 0 when count draws are absent.
            encoder.clear_buffer(&self.opaque_draws_buf[write_idx], 0, None);
            encoder.clear_buffer(&self.temporal_draws_buf, 0, None);
            encoder.clear_buffer(&self.translucent_draws_buf, 0, None);
        }

        let cmd_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_cmdgen_group"),
            layout: &self.cmdgen_layout,
            entries: &[
                buf_entry(0, &self.cmdgen_uniform_buf),
                buf_entry(1, &self.section_meta_buf),
                buf_entry(2, octree_gpu.render_queue_buffer()),
                buf_entry(3, octree_gpu.counters_buffer()),
                buf_entry(4, &self.visibility_buf),
                buf_entry(5, &self.visible_sections_buf),
                buf_entry(6, &self.cmd_counters_buf),
                buf_entry(7, &self.opaque_draws_buf[write_idx]),
                buf_entry(8, &self.opaque_meta_buf[write_idx]),
                buf_entry(9, &self.temporal_draws_buf),
                buf_entry(10, &self.temporal_meta_buf),
                buf_entry(11, &self.hist_buf),
                buf_entry(12, &self.translucent_items_buf),
                buf_entry(13, &self.translucent_draws_buf),
                buf_entry(14, &self.translucent_meta_buf),
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&targets.hiz_full_view),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel_lod_phase4_5_cmdgen"),
                timestamp_writes: None,
            });
            // Phase 4: Tight 30-bit AABB Hi-Z visibility test.
            cpass.set_pipeline(&self.vis_pipeline);
            cpass.set_bind_group(0, &cmd_group, &[]);
            cpass.dispatch_workgroups(RENDER_QUEUE_CAPACITY.div_ceil(64), 1, 1);

            // Phase 5a: Emit opaque_draws[write_idx], temporal_draws, histogram.
            cpass.set_pipeline(&self.cmdgen_pipeline);
            cpass.dispatch_workgroups(self.section_meta_cap.div_ceil(64), 1, 1);

            // Phase 5b: Exclusive reverse prefix sum over 1024 bins.
            cpass.set_pipeline(&self.prefix_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);

            // Phase 5c: Back-to-front translucent draw scatter.
            cpass.set_pipeline(&self.trans_pipeline);
            cpass.dispatch_workgroups(MAX_TRANSLUCENT_ITEMS.div_ceil(64), 1, 1);
        }
        // Snapshot current frame's opaque_count (offset 4 in CmdGenCounters) for next frame Phase 1.
        encoder.copy_buffer_to_buffer(
            &self.cmd_counters_buf,
            4,
            &self.opaque_count_buf[write_idx],
            0,
            4,
        );

        // ---------------------------------------------------------------------
        // Phase 6: Temporal catch-up opaque pass (only was_visible_prev == 0).
        // ---------------------------------------------------------------------
        {
            let dg = self.make_draw_group(
                device,
                quad_buffer,
                &self.temporal_meta_buf,
                model_store,
                &targets.bound_depth_view,
                frame.lightmap_view,
                frame.lightmap_sampler,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase6_temporal"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.lod_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.lod_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw_solid_pipeline);
            pass.set_bind_group(0, &dg, &[]);
            pass.set_index_buffer(self.static_index_buf.slice(..), wgpu::IndexFormat::Uint16);
            self.issue_indirect(
                &mut pass,
                &self.temporal_draws_buf,
                &self.cmd_counters_buf,
                8,
                MAX_DRAW_CMDS,
            );
        }

        // ---------------------------------------------------------------------
        // Phase 7a/7b: Post-opaque SSAO + edge-aware denoise. Always runs when
        // supported so the final alpha is clean 1.0/0.0 coverage even when AO
        // shading itself is disabled (raw AO is then flat 1.0).
        // ---------------------------------------------------------------------
        let active_color_view =
            if let (Some(pipe), Some(layout), Some(filter_pipe), Some(filter_layout)) = (
                &self.ssao_pipeline,
                &self.ssao_layout,
                &self.ssao_filter_pipeline,
                &self.ssao_filter_layout,
            ) {
                let view_mat = inv_proj * frame.view_proj;
                let enabled = f32::from(u8::from(self.ssao_mode == VoxelLodSsaoMode::On));
                let su = SsaoUniforms {
                    inv_proj: inv_proj.to_cols_array_2d(),
                    proj: view_mat.to_cols_array_2d(),
                    params: [w as f32, h as f32, 1.65, enabled],
                    tuning: [1.15, 0.18, 0.0, 0.0],
                };
                queue.write_buffer(&self.ssao_uniform_buf, 0, bytemuck::bytes_of(&su));
                let sg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_ssao_group"),
                    layout,
                    entries: &[
                        buf_entry(0, &self.ssao_uniform_buf),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            // Raw AO scratch; Phase 7b reads it and writes lod_ssao.
                            resource: wgpu::BindingResource::TextureView(&targets.lod_trans_view),
                        },
                    ],
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("voxel_lod_phase7a_ssao_raw"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(pipe);
                    cpass.set_bind_group(0, &sg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }

                // Phase 7b: average raw AO over the same coplanar face pixels
                // (9x9 Gaussian), removing the 12-tap per-pixel sampling grain
                // without blurring snow texels, lighting, or neighbouring faces.
                let fg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_ssao_filter_group"),
                    layout: filter_layout,
                    entries: &[
                        buf_entry(0, &self.ssao_uniform_buf),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_trans_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&targets.lod_ssao_view),
                        },
                    ],
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("voxel_lod_phase7b_ssao_denoise"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(filter_pipe);
                    cpass.set_bind_group(0, &fg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }
                &targets.lod_ssao_view
            } else {
                &targets.lod_color_view
            };

        // ---------------------------------------------------------------------
        // Phase 8: Translucent back-to-front pass (depth_write = false).
        // ---------------------------------------------------------------------
        {
            let dg = self.make_draw_group(
                device,
                quad_buffer,
                &self.translucent_meta_buf,
                model_store,
                &targets.bound_depth_view,
                frame.lightmap_view,
                frame.lightmap_sampler,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase8_translucent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.lod_trans_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.lod_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw_translucent_pipeline);
            pass.set_bind_group(0, &dg, &[]);
            pass.set_index_buffer(self.static_index_buf.slice(..), wgpu::IndexFormat::Uint16);
            self.issue_indirect(
                &mut pass,
                &self.translucent_draws_buf,
                &self.cmd_counters_buf,
                16,
                MAX_DRAW_CMDS,
            );
        }

        // ---------------------------------------------------------------------
        // Phase 9: Composite into main scene color + depth (fog + 85%..98% fade).
        // ---------------------------------------------------------------------
        {
            let fade_start = frame.lod_distance_blocks * 0.85;
            let fade_end = (frame.lod_distance_blocks * 0.98).max(fade_start + 1.0);
            let inv_view_proj = frame.view_proj.inverse();
            // Vertical focal length in pixels for the unjittered projection.
            let focal_px = 0.5 * h as f32 * frame.proj.y_axis.y;
            // Camera-relative height of the sea-level ice plane (Y=63). Worked
            // out in f64 before narrowing so high-altitude cameras keep precision.
            let contact_plane_y = (63.0 - frame.cam_world[1]) as f32;
            let shadow_tune = ice_contact_tuning_runtime();
            let ao_on = self.ssao_mode == VoxelLodSsaoMode::On;
            let cu = CompositeUniforms {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                fog_color: frame.fog_color,
                fog_params: [frame.fog_env[0], frame.fog_env[1], fade_start, fade_end],
                misc: [
                    f32::from(u8::from(frame.fog_enabled)),
                    w as f32,
                    h as f32,
                    f32::from(u8::from(frame.has_far_2d_lod)),
                ],
                debug_params: [u32::from(frame.debug_level_colors), 0, 0, 0],
                view_proj: frame.view_proj.to_cols_array_2d(),
                ice_contact: [
                    shadow_tune[0],
                    if ao_on { shadow_tune[1] } else { 0.0 },
                    shadow_tune[2],
                    focal_px,
                ],
                ice_contact_shape: [
                    shadow_tune[3],
                    contact_plane_y,
                    shadow_tune[4],
                    shadow_tune[5],
                ],
                ice_contact_wall: [
                    shadow_tune[6],
                    shadow_tune[7],
                    if ao_on { shadow_tune[8] } else { 0.0 },
                    shadow_tune[9],
                ],
            };
            queue.write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&cu));
            let cg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel_lod_composite_group"),
                layout: &self.composite_layout,
                entries: &[
                    buf_entry(0, &self.composite_uniform_buf),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(active_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&targets.bound_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_trans_view),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel_lod_phase9_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.scene_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: frame.scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &cg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Advance double-buffered temporal state (keep frame_id strictly in 1..=0x7FFF_FFFF).
        self.prev_opaque_valid = true;
        self.prev_view_proj = Some(frame.view_proj);
        self.prev_frame_id = frame_id;
        self.frame_id = (frame_id & 0x7FFF_FFFF) + 1;
        if self.frame_id == 0 || self.frame_id > 0x7FFF_FFFF {
            self.frame_id = 1;
        }
        self.write_parity ^= 1;
    }

    fn build_hiz(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        near_depth_view: &wgpu::TextureView,
        targets: &ScreenTargets,
    ) {
        if let (Some(seed_pipe), Some(seed_layout), Some(reduce_pipe), Some(reduce_layout)) = (
            &self.hiz_seed_pipeline,
            &self.hiz_seed_layout,
            &self.hiz_reduce_pipeline,
            &self.hiz_reduce_layout,
        ) {
            let sg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel_lod_hiz_seed_group"),
                layout: seed_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(near_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.hiz_mip_views[0]),
                    },
                ],
            });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("voxel_lod_hiz_seed_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(seed_pipe);
                cpass.set_bind_group(0, &sg, &[]);
                cpass.dispatch_workgroups(targets.width.div_ceil(8), targets.height.div_ceil(8), 1);
            }
            let mut mw = targets.width;
            let mut mh = targets.height;
            for mip in 1..targets.hiz_mips {
                mw = (mw >> 1).max(1);
                mh = (mh >> 1).max(1);
                let rg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_hiz_reduce_group"),
                    layout: reduce_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &targets.hiz_mip_views[mip as usize - 1],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                &targets.hiz_mip_views[mip as usize],
                            ),
                        },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("voxel_lod_hiz_reduce_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(reduce_pipe);
                cpass.set_bind_group(0, &rg, &[]);
                cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            }
        } else if let (Some(seed_pipe), Some(seed_layout), Some(reduce_pipe), Some(reduce_layout)) = (
            &self.hiz_fb_seed_pipeline,
            &self.hiz_fb_seed_layout,
            &self.hiz_fb_reduce_pipeline,
            &self.hiz_fb_reduce_layout,
        ) {
            let sg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel_lod_hiz_fb_seed_group"),
                layout: seed_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(near_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&targets.lod_depth_view),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("voxel_lod_hiz_fb_seed_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hiz_mip_views[0],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(seed_pipe);
                pass.set_bind_group(0, &sg, &[]);
                pass.draw(0..3, 0..1);
            }
            for mip in 1..targets.hiz_mips {
                let rg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_lod_hiz_fb_reduce_group"),
                    layout: reduce_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &targets.hiz_mip_views[mip as usize - 1],
                        ),
                    }],
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("voxel_lod_hiz_fb_reduce_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hiz_mip_views[mip as usize],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(reduce_pipe);
                pass.set_bind_group(0, &rg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_draw_group(
        &self,
        device: &wgpu::Device,
        quad_buffer: &wgpu::Buffer,
        draw_meta_buf: &wgpu::Buffer,
        model_store: &VoxelLodModelStore,
        bound_depth_view: &wgpu::TextureView,
        lightmap_view: &wgpu::TextureView,
        lightmap_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_lod_stage4_draw_group"),
            layout: &self.draw_layout,
            entries: &[
                buf_entry(0, &self.draw_uniform_buf),
                buf_entry(1, quad_buffer),
                buf_entry(2, &self.section_meta_buf),
                buf_entry(3, draw_meta_buf),
                buf_entry(4, model_store.model_buffer()),
                buf_entry(5, model_store.biome_color_buffer()),
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(model_store.atlas_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&self.model_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(bound_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(lightmap_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(lightmap_sampler),
                },
                buf_entry(11, &self.chunk_mask_buf),
                buf_entry(12, &self.resident_mask_buf),
            ],
        })
    }

    fn issue_indirect<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'a>,
        indirect_buf: &'a wgpu::Buffer,
        count_buf: &'a wgpu::Buffer,
        count_offset: u64,
        max_count: u32,
    ) {
        if self.multi_draw_indirect_count {
            pass.multi_draw_indexed_indirect_count(
                indirect_buf,
                0,
                count_buf,
                count_offset,
                max_count,
            );
        } else {
            // Portable fallback: inactive commands are cleared (instance_count = 0).
            let safe_cap = max_count.min(2048);
            for i in 0..u64::from(safe_cap) {
                pass.draw_indexed_indirect(indirect_buf, i * DRAW_INDEXED_INDIRECT_BYTES);
            }
        }
    }
}

#[inline]
const fn size_of_u64<T>() -> u64 {
    std::mem::size_of::<T>() as u64
}

fn uniform_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn storage_buf(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_bytes: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_bytes),
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn depth_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn float_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex_w_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn make_bound_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    columns: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("voxel_lod_bound_group"),
        layout,
        entries: &[buf_entry(0, uniforms), buf_entry(1, columns)],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_voxel_lod::GpuBlockModel;

    fn validate_wgsl(name: &str, source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name} failed to parse: {}", e.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));

        // Enforce zero 64-bit integer usage across all backends.
        for (_, ty) in module.types.iter() {
            if let naga::TypeInner::Scalar(s) | naga::TypeInner::Vector { scalar: s, .. } = ty.inner
            {
                assert!(
                    !(matches!(s.kind, naga::ScalarKind::Sint | naga::ScalarKind::Uint)
                        && s.width == 8),
                    "{name} must not use 64-bit integers"
                );
            }
        }

        // Cross-check SPIR-V emission via naga.
        let mut spv = Vec::new();
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .map(|w| spv = w)
            .unwrap_or_else(|e| panic!("{name} failed SPIR-V emission: {e:?}"));
        assert!(!spv.is_empty(), "{name} emitted empty SPIR-V");
    }

    #[test]
    fn all_stage4_wgsl_shaders_validate() {
        validate_wgsl("voxel_lod_bound.wgsl", BOUND_WGSL);
        validate_wgsl("voxel_lod_hiz.wgsl", HIZ_WGSL);
        validate_wgsl("voxel_lod_hiz_fallback.wgsl", HIZ_FALLBACK_WGSL);
        validate_wgsl("voxel_lod_cmdgen.wgsl", CMDGEN_WGSL);
        validate_wgsl("voxel_lod_ssao.wgsl", SSAO_WGSL);
        validate_wgsl("voxel_lod_ssao_filter.wgsl", SSAO_FILTER_WGSL);
        validate_wgsl("voxel_lod_draw.wgsl", DRAW_WGSL);
        validate_wgsl("voxel_lod_composite.wgsl", COMPOSITE_WGSL);
    }

    #[test]
    fn stage4_struct_sizes_match_wgsl() {
        assert_eq!(std::mem::size_of::<SectionMeta>(), 32);
        assert_eq!(std::mem::size_of::<GpuBlockModel>(), 64);
        assert_eq!(std::mem::size_of::<BoundUniforms>(), 96);
        assert_eq!(std::mem::size_of::<CmdGenUniforms>(), 144);
        assert_eq!(std::mem::size_of::<DrawStageUniforms>(), 160);
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 160);
        assert_eq!(std::mem::size_of::<CompositeUniforms>(), 240);
    }

    #[test]
    fn static_quad_index_pattern_matches_spec() {
        let indices = build_static_quad_indices(3);
        assert_eq!(
            indices,
            vec![0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7, 8, 9, 10, 10, 9, 11]
        );
        let max_indices = build_static_quad_indices(MAX_QUADS_PER_CMD);
        assert_eq!(max_indices.len(), MAX_QUADS_PER_CMD as usize * 6);
        assert_eq!(
            *max_indices.last().unwrap(),
            (MAX_QUADS_PER_CMD * 4 - 1) as u16
        );
    }

    #[test]
    fn reverse_z_bound_cutout_keeps_distant_mountain_and_discards_overlap() {
        // Two stacked resident chunks along a camera ray:
        // Chunk A covers [0.5, 1.0], Chunk B covers [0.2, 0.5].
        // BoundRenderer clears to 1.0 and uses CompareFunction::Less -> stores min back-face = 0.2.
        let chunk_a_back = 0.5_f32;
        let chunk_b_back = 0.2_f32;
        let bound_depth = 1.0_f32.min(chunk_a_back).min(chunk_b_back);
        assert!((bound_depth - 0.2).abs() < 1e-6);

        // Distant mountain behind air-filled Chunk B (Reverse-Z z=0.08 < 0.2) MUST survive!
        assert!(!bound_discards_lod(0.08, bound_depth));
        // Distant mountain right at the shell boundary (z=0.2) MUST survive!
        assert!(!bound_discards_lod(0.2, bound_depth));
        // Overlapping LOD voxel inside air-filled Chunk B (z=0.35 > 0.2) MUST be discarded!
        assert!(bound_discards_lod(0.35, bound_depth));
        // Overlapping LOD voxel inside Chunk A (z=0.75 > 0.2) MUST be discarded!
        assert!(bound_discards_lod(0.75, bound_depth));
        // Uncovered sky pixel (clear value 1.0) MUST never discard LOD!
        assert!(!bound_discards_lod(0.5, 1.0));
        assert!(!bound_discards_lod(0.01, 1.0));
    }

    #[test]
    fn quad_face_normals_are_outward_ccw() {
        let corner = |face: u32, cid: u32| -> [f32; 3] {
            let cu = ((cid >> 1) & 1) as f32;
            let cv = (cid & 1) as f32;
            match face {
                0 => [cu, 0.0, 1.0 - cv],       // -Y
                1 => [cu, 1.0, cv],             // +Y
                2 => [1.0 - cu, 1.0 - cv, 0.0], // -Z
                3 => [cu, 1.0 - cv, 1.0],       // +Z
                4 => [0.0, 1.0 - cv, cu],       // -X
                _ => [1.0, 1.0 - cv, 1.0 - cu], // +X
            }
        };
        let expected = [
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        for (face, exp) in expected.iter().enumerate() {
            let p0 = corner(face as u32, 0);
            let p1 = corner(face as u32, 1);
            let p2 = corner(face as u32, 2);
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let dot = n[0] * exp[0] + n[1] * exp[1] + n[2] * exp[2];
            assert!(
                dot > 0.99,
                "face {face} winding is inverted: normal={n:?}, expected={exp:?}"
            );
        }
    }

    #[test]
    fn hiz_mip_count_clamps_to_seven() {
        assert_eq!(hiz_mip_count(1, 1), 1);
        assert_eq!(hiz_mip_count(1920, 1080), 7);
        assert_eq!(hiz_mip_count(64, 64), 7);
        assert_eq!(hiz_mip_count(16, 8), 5);
    }

    #[test]
    fn composite_inv_view_proj_xz_distance_and_depth_bias_safe_at_y10000() {
        // Finite Reverse-Z projection with far = 65536.0 (matching game.rs when voxel_lod is on).
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), 16.0 / 9.0, 65536.0, 0.05);
        // Camera looking straight down (-Y) from Y = 10000 toward terrain at Y = 70 (dy = -9930).
        let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Y, Vec3::NEG_Z);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let world_rel = Vec3::new(0.0, -9930.0, 0.0);
        let clip = view_proj * world_rel.extend(1.0);
        assert!(
            clip.w > 0.0 && clip.z > 0.0,
            "terrain at Y=10000 must not clip"
        );

        // Mirror the guarded bias in voxel_lod_draw.wgsl (`bias = -2e-6`).
        let biased_z = clip.z + (-2e-6_f32) * clip.w;
        let guarded_z = biased_z.max(clip.z * 0.99);
        let ndc_z = guarded_z / clip.w;
        assert!(
            ndc_z > 0.0,
            "guarded Reverse-Z depth must stay strictly positive: {ndc_z}"
        );

        // Reconstruct world_rel from NDC via inv_view_proj (matching voxel_lod_composite.wgsl).
        let ndc = glam::Vec4::new(clip.x / clip.w, clip.y / clip.w, ndc_z, 1.0);
        let recon_h = inv_view_proj * ndc;
        let recon = recon_h.truncate() / recon_h.w;
        let dist_xz = (recon.x * recon.x + recon.z * recon.z).sqrt();
        assert!(
            dist_xz < 1.0,
            "straight-down dist_xz must be near 0 (not ~9930): {dist_xz}"
        );

        // Also check max LOD distance (16384 blocks) stays strictly positive after guarded bias.
        let far_clip = view_proj * Vec3::new(0.0, -16384.0, 0.0).extend(1.0);
        let far_biased = far_clip.z + (-2e-6_f32) * far_clip.w;
        let far_guarded = far_biased.max(far_clip.z * 0.99);
        assert!(
            far_guarded / far_clip.w > 0.0,
            "16384-block depth must remain strictly positive"
        );
    }

    #[test]
    fn chunk_mask_handles_negative_and_empty_coords() {
        let empty = build_chunk_mask(std::iter::empty());
        assert_eq!(empty.bounds, [0, 0, 0, 0]);
        assert_eq!(empty.solid_words, vec![0]);
        assert_eq!(empty.translucent_words, vec![0]);

        // Isolated sparse columns have no interior cells after 1-chunk erosion,
        // but remain resident for translucent-water cutout.
        let sparse = [(-5, -3), (-5, 0), (0, 0), (3, -2), (3, 1)];
        let sparse_mask = build_chunk_mask(sparse.iter().copied());
        assert_eq!(sparse_mask.bounds, [-5, -3, 9, 5]);
        assert_eq!(sparse_mask.solid_words, vec![0, 0]);
        let set_bits: u32 = sparse_mask.translucent_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set_bits, sparse.len() as u32);
    }

    #[test]
    fn chunk_mask_cuts_water_on_outer_ring_but_only_interior_opaque() {
        let mut present = Vec::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                present.push((cx, cz));
            }
        }
        let mask = build_chunk_mask(present.iter().copied());
        assert_eq!(mask.bounds, [-2, -2, 5, 5]);
        let is_set = |words: &[u32], cx: i32, cz: i32| -> bool {
            let bounds = mask.bounds;
            let lx = cx - bounds[0];
            let lz = cz - bounds[1];
            if lx < 0 || lz < 0 || lx >= bounds[2] || lz >= bounds[3] {
                return false;
            }
            let bit = (lz * bounds[2] + lx) as usize;
            (words[bit >> 5] & (1u32 << (bit & 31))) != 0
        };
        for cz in -2..=2 {
            for cx in -2..=2 {
                let interior = (-1..=1).contains(&cx) && (-1..=1).contains(&cz);
                assert_eq!(
                    is_set(&mask.solid_words, cx, cz),
                    interior,
                    "unexpected opaque mask bit for ({cx},{cz}) in 5x5 block"
                );
                assert!(
                    is_set(&mask.translucent_words, cx, cz),
                    "outer-ring column ({cx},{cz}) must cut out translucent LOD water"
                );
            }
        }

        // Cross/plus shape: only center has all 4 cardinal neighbors.
        let plus = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
        let plus_mask = build_chunk_mask(plus.iter().copied());
        assert_eq!(plus_mask.bounds, [-1, -1, 3, 3]);
        assert_eq!(plus_mask.solid_words, vec![1u32 << 4]);
        let set_bits: u32 = plus_mask.translucent_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set_bits, plus.len() as u32);
    }

    /// RD=2 regression: columns that were real and meshed, then left the render
    /// distance while the streamer still holds them, are not drawn by the near
    /// pass. They must not cut out translucent LOD water/ice (or opaque LOD), or
    /// the held ring behind the player loses its water and ice until unloaded.
    #[test]
    fn drawn_near_columns_exclude_held_ring_but_keep_visible_layers() {
        let from = (0, 0);
        let radius = 2;
        // The near view at RD=2 is the 5x5 block [-2..=2]^2 (one column of slack
        // per axis, `in_view_distance`). Interior columns carry opaque and
        // translucent quads; the outer ring is opaque only.
        let mut visible = Vec::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    crate::streaming::in_view_distance(from, radius, cx, cz),
                    "({cx},{cz}) must be in the RD=2 view"
                );
                visible.push(NearDrawnSection {
                    column: (cx, cz),
                    opaque: true,
                    translucent: cx.abs() < 2 && cz.abs() < 2,
                });
            }
        }
        // Held columns: they were in view and stay resident/meshed out to
        // radius+3 (`Ranges::chunk_kept`), but the near pass no longer draws
        // them, so the walk does not list them. (3,-2)..(3,2) are inside the
        // mask bounds below, so their absent bits are actually checked.
        let held = [(3, -2), (3, -1), (3, 0), (3, 1), (3, 2), (0, 3), (-3, 0)];
        for &(cx, cz) in &held {
            assert!(
                !crate::streaming::in_view_distance(from, radius, cx, cz),
                "({cx},{cz}) must be outside the near view"
            );
        }
        // A column leaving over far terrain (`beyond`: lod_cutout / lod_leaving)
        // IS drawn faded by the near pass, so its translucent LOD must be cut.
        let beyond = (4, 0);
        visible.push(NearDrawnSection {
            column: beyond,
            opaque: true,
            translucent: true,
        });
        // Empty sections (both flags false) select no column.
        visible.push(NearDrawnSection {
            column: (-4, -4),
            opaque: false,
            translucent: false,
        });

        // CPU frame: `visible` is the whole near draw list.
        let cpu = drawn_near_columns(visible.iter().copied(), std::iter::empty());
        assert_eq!(cpu.translucent.len(), 3 * 3 + 1, "interior 3x3 + beyond");
        assert!(cpu.translucent.contains(&beyond));
        for &col in &held {
            assert!(
                !cpu.translucent.contains(&col),
                "held {col:?} cuts translucent LOD"
            );
            assert!(!cpu.opaque.contains(&col), "held {col:?} cuts opaque LOD");
        }
        assert!(!cpu.opaque.contains(&(-4, -4)));
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(cpu.opaque.contains(&(cx, cz)));
            }
        }

        // GPU-culled frame: pure-solid near sections are drawn from GPU records
        // and omitted from `visible`; the walk lists only sections with
        // translucent quads or without a GPU record. The in-view complete near
        // columns are supplied separately so opaque LOD stays cut under them.
        let mut gpu_visible: Vec<NearDrawnSection> =
            visible.iter().copied().filter(|s| s.translucent).collect();
        gpu_visible.push(NearDrawnSection {
            column: (2, 0),
            opaque: true,
            translucent: false,
        });
        let gpu_opaque: Vec<(i32, i32)> = (-2..=2)
            .flat_map(|cz| (-2..=2).map(move |cx| (cx, cz)))
            .collect();
        let gpu = drawn_near_columns(gpu_visible, gpu_opaque);
        assert_eq!(gpu.translucent, cpu.translucent);
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    gpu.opaque.contains(&(cx, cz)),
                    "({cx},{cz}) opaque near must cut LOD"
                );
            }
        }
        for &col in &held {
            assert!(
                !gpu.opaque.contains(&col),
                "held {col:?} cuts opaque LOD on GPU frames"
            );
            assert!(!gpu.translucent.contains(&col));
        }
        assert!(
            gpu.opaque.contains(&beyond),
            "past-distance fading section is still drawn"
        );

        // Masks: translucent bits are raw drawn coverage; opaque bits are the
        // eroded interior of the drawn opaque set.
        for cols in [&cpu, &gpu] {
            let mask = build_chunk_mask_for_drawn(cols);
            let is_set = |words: &[u32], cx: i32, cz: i32| -> bool {
                let [min_cx, min_cz, w, h] = mask.bounds;
                let lx = cx - min_cx;
                let lz = cz - min_cz;
                if lx < 0 || lz < 0 || lx >= w || lz >= h {
                    return false;
                }
                let bit = (lz * w + lx) as usize;
                (words[bit >> 5] & (1u32 << (bit & 31))) != 0
            };
            for cz in -2..=2 {
                for cx in -2..=2 {
                    assert_eq!(
                        is_set(&mask.translucent_words, cx, cz),
                        cx.abs() < 2 && cz.abs() < 2,
                        "translucent bits for ({cx},{cz}) must be exactly the drawn translucent columns"
                    );
                    assert_eq!(
                        is_set(&mask.solid_words, cx, cz),
                        cx.abs() < 2 && cz.abs() < 2,
                        "solid bits for ({cx},{cz}) must be the eroded interior of the drawn opaque columns"
                    );
                }
            }
            // The fading column at (4,0) is drawn translucent, so its LOD
            // translucent is cut; it has no opaque neighbours inside the drawn
            // set, so erosion leaves opaque LOD filling behind it.
            assert!(is_set(&mask.translucent_words, beyond.0, beyond.1));
            assert!(!is_set(&mask.solid_words, beyond.0, beyond.1));
            for &(cx, cz) in &held {
                assert!(
                    !is_set(&mask.translucent_words, cx, cz),
                    "held column ({cx},{cz}) must not suppress LOD water/ice"
                );
                assert!(
                    !is_set(&mask.solid_words, cx, cz),
                    "held column ({cx},{cz}) must not suppress opaque LOD"
                );
            }
        }

        // No drawn columns: both masks stay empty and cut nothing.
        let none = build_chunk_mask_for_drawn(&DrawnNearColumns::default());
        assert_eq!(none.bounds, [0, 0, 0, 0]);
        assert_eq!(none.solid_words, vec![0]);
        assert_eq!(none.translucent_words, vec![0]);
    }

    /// GPU-only opaque columns (no translucent near geometry at all) still
    /// produce an eroded opaque mask and an empty translucent mask.
    #[test]
    fn drawn_mask_handles_gpu_only_opaque_columns() {
        let gpu_opaque: Vec<(i32, i32)> = (-2..=2)
            .flat_map(|cz| (-2..=2).map(move |cx| (cx, cz)))
            .collect();
        let cols = drawn_near_columns(std::iter::empty(), gpu_opaque);
        assert!(cols.translucent.is_empty());
        let mask = build_chunk_mask_for_drawn(&cols);
        assert_eq!(mask.bounds, [-2, -2, 5, 5]);
        assert!(mask.translucent_words.iter().all(|&w| w == 0));
        // The interior 3x3 of the 5x5 block has all four cardinal neighbours.
        let set_bits: u32 = mask.solid_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set_bits, 9);
        let expected: u32 = [6, 7, 8, 11, 12, 13, 16, 17, 18]
            .iter()
            .map(|&b| 1u32 << b)
            .sum();
        assert_eq!(mask.solid_words, vec![expected]);
    }

    #[test]
    fn camera_moved_for_hiz_guards_panning_and_allows_steady() {
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), 16.0 / 9.0, 65536.0, 0.05);
        let v1 = proj * Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let v2 =
            proj * Mat4::look_to_rh(Vec3::ZERO, Vec3::new(0.02, 0.0, -1.0).normalize(), Vec3::Y);
        assert!(camera_moved_for_hiz(None, v1));
        assert!(!camera_moved_for_hiz(Some(v1), v1));
        assert!(camera_moved_for_hiz(Some(v1), v2));
    }

    #[test]
    fn flythrough_360_turn_at_y1000_and_spyglass_zoom_subdivision() {
        // Mirror exact s_screen + 6-plane frustum math from voxel_lod_traverse.wgsl.
        let project_s_screen = |vp: Mat4, bmin: Vec3, bmax: Vec3| -> (bool, f32) {
            let planes = extract_frustum_planes(vp.to_cols_array_2d());
            let size = (bmax.x - bmin.x).max(32.0);
            let margin = (size * 0.05).max(2.0);
            for p in planes {
                let pv = Vec3::new(
                    if p[0] >= 0.0 { bmax.x } else { bmin.x },
                    if p[1] >= 0.0 { bmax.y } else { bmin.y },
                    if p[2] >= 0.0 { bmax.z } else { bmin.z },
                );
                if p[0] * pv.x + p[1] * pv.y + p[2] * pv.z + p[3] < -margin {
                    return (false, 0.0);
                }
            }
            let mut pts = [Vec3::ZERO; 8];
            for (i, pt) in pts.iter_mut().enumerate() {
                let c = Vec3::new(
                    if (i & 1) != 0 { bmax.x } else { bmin.x },
                    if (i & 2) != 0 { bmax.y } else { bmin.y },
                    if (i & 4) != 0 { bmax.z } else { bmin.z },
                );
                let clip = vp * c.extend(1.0);
                if clip.w <= 0.0 {
                    return (true, 1.0);
                }
                let ndc = clip.truncate() / clip.w;
                *pt = Vec3::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
            }
            let cross2 = |a: Vec3, b: Vec3| (a.x * b.y - a.y * b.x).abs();
            let s = 0.5
                * (cross2(pts[1] - pts[0], pts[2] - pts[0])
                    + cross2(pts[1] - pts[0], pts[4] - pts[0])
                    + cross2(pts[4] - pts[0], pts[2] - pts[0])
                    + cross2(pts[6] - pts[7], pts[5] - pts[7])
                    + cross2(pts[6] - pts[7], pts[3] - pts[7])
                    + cross2(pts[3] - pts[7], pts[5] - pts[7]));
            (true, s)
        };

        let (w, h) = (2560.0f32, 1369.0f32);
        let min_sss = (96.0_f32.powi(2)) / (w * h);

        // 1. Spyglass zoom (70 deg -> 7 deg FOV) on a distant L1 brick (64x64 at 2000 blocks):
        // must NOT trigger L0 at normal 70 deg FOV (avoiding 300k+ distant L0 bricks),
        // but MUST increase s_screen dramatically and cross min_sss under spyglass zoom.
        let bmin = Vec3::new(-32.0, -32.0, -2032.0);
        let bmax = Vec3::new(32.0, 32.0, -1968.0);
        let normal_vp = Mat4::perspective_rh(70.0_f32.to_radians(), w / h, 65536.0, 0.05)
            * Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let spyglass_vp = Mat4::perspective_rh(7.0_f32.to_radians(), w / h, 65536.0, 0.05)
            * Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let (vis_n, s_normal) = project_s_screen(normal_vp, bmin, bmax);
        let (vis_s, s_spyglass) = project_s_screen(spyglass_vp, bmin, bmax);
        assert!(vis_n && vis_s);
        assert!(
            s_normal < min_sss,
            "normal FOV at 2000 blocks must NOT subdivide L1->L0: s_normal={s_normal}, min_sss={min_sss}"
        );
        assert!(
            s_spyglass > s_normal * 50.0,
            "spyglass must boost s_screen by >50x: normal={s_normal}, spyglass={s_spyglass}"
        );
        assert!(
            s_spyglass > min_sss,
            "spyglass s_screen ({s_spyglass}) must exceed min_sss ({min_sss}) to refine L1->L0"
        );

        // 2. Full 360-degree turn at Y=1000 looking slightly downward (-25 deg pitch):
        // every 45-deg heading must see ground L4 bricks and trigger Hi-Z reset on turn.
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), w / h, 65536.0, 0.05);
        let pitch = (-25.0_f32).to_radians();
        let mut prev_vp = None;
        for step in 0..8 {
            let yaw = (step as f32 * 45.0).to_radians();
            let dir = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                -yaw.cos() * pitch.cos(),
            )
            .normalize();
            let vp = proj * Mat4::look_to_rh(Vec3::ZERO, dir, Vec3::Y);
            assert!(
                camera_moved_for_hiz(prev_vp, vp),
                "45-deg turn step {step} must invalidate stale Hi-Z"
            );
            prev_vp = Some(vp);

            // Ground L4 brick at 2000 blocks ahead along yaw, Y=0..512 (cam at Y=1000 -> -1000..-488).
            let gx = yaw.sin() * 2000.0;
            let gz = -yaw.cos() * 2000.0;
            let (vis, _) = project_s_screen(
                vp,
                Vec3::new(gx - 256.0, -1000.0, gz - 256.0),
                Vec3::new(gx + 256.0, -488.0, gz + 256.0),
            );
            assert!(
                vis,
                "ground L4 brick must remain visible at Y=1000 on heading {} deg",
                step * 45
            );
        }

        // 3. Fly-through chunk_mask pacing check (64 steps across moving 32-chunk RD):
        // must complete well under micro-stutter budget (< 100 ms total for 64 frames).
        let t0 = std::time::Instant::now();
        for step in 0..64 {
            let cols = (-16..=16)
                .flat_map(move |dz| (-16..=16).map(move |dx| (step + dx, dz)));
            let mask = build_chunk_mask(cols);
            assert_eq!(mask.bounds[2], 33);
            assert!(!mask.solid_words.is_empty());
            assert!(!mask.translucent_words.is_empty());
        }
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(100),
            "64-frame fly-through chunk_mask build exceeded pacing budget: {:?}",
            t0.elapsed()
        );
    }
}
