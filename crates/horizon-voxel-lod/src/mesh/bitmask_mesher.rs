use super::meta::{ModelMetaEntry, ModelMetadataTable};
use super::quad::{
    BIOME_MASK, BUCKET_COUNT, BrickMesh, BrickNeighbors, FaceDir, LIGHT_MASK, MeshBucket,
    PackedAabb, PackedQuad, quad_voxel_bounds,
};
use super::scanline::ScanMesher2D;
use crate::brick::Brick32;
use crate::coords::{BRICK_AREA, BRICK_SIZE};
use crate::model_bakery::{AIR_MODEL_ID, MODEL_FACE_COUNT};
use crate::voxel::PackedVoxel;

pub(super) const KEY_NON_EMPTY: u64 = 1;
pub(super) const KEY_MODEL_SHIFT: u32 = 1;
pub(super) const KEY_BIOME_SHIFT: u32 = 17;
pub(super) const KEY_SKY_SHIFT: u32 = 26;
pub(super) const KEY_BLK_SHIFT: u32 = 30;
pub(super) const KEY_TRANSLUCENT_BIT: u64 = 1u64 << 34;
pub(super) const KEY_CUTOUT_IF_MERGED_BIT: u64 = 1u64 << 35;

#[inline]
pub(super) const fn pack_face_key(
    model_id: u16,
    biome_id: u16,
    sky_light: u8,
    block_light: u8,
    is_translucent: bool,
    cutout_if_merged: bool,
) -> u64 {
    let mut k = KEY_NON_EMPTY
        | ((model_id as u64) << KEY_MODEL_SHIFT)
        | (((biome_id & BIOME_MASK as u16) as u64) << KEY_BIOME_SHIFT)
        | (((sky_light & LIGHT_MASK as u8) as u64) << KEY_SKY_SHIFT)
        | (((block_light & LIGHT_MASK as u8) as u64) << KEY_BLK_SHIFT);
    if is_translucent {
        k |= KEY_TRANSLUCENT_BIT;
    }
    if cutout_if_merged {
        k |= KEY_CUTOUT_IF_MERGED_BIT;
    }
    k
}

#[inline]
pub(super) const fn unpack_face_key(k: u64) -> (u16, u16, u8, u8, bool) {
    let model_id = ((k >> KEY_MODEL_SHIFT) & 0xFFFF) as u16;
    let biome_id = ((k >> KEY_BIOME_SHIFT) & BIOME_MASK as u64) as u16;
    let sky_light = ((k >> KEY_SKY_SHIFT) & LIGHT_MASK as u64) as u8;
    let block_light = ((k >> KEY_BLK_SHIFT) & LIGHT_MASK as u64) as u8;
    let is_translucent = (k & KEY_TRANSLUCENT_BIT) != 0;
    (model_id, biome_id, sky_light, block_light, is_translucent)
}

#[inline]
pub(super) const fn compact_biome(biome_id: u16, uses_biome_lut: bool) -> u16 {
    if uses_biome_lut {
        biome_id & (BIOME_MASK as u16)
    } else {
        0
    }
}

/// Converts `(face, slice, u, v)` into brick-local `(x, y, z)`.
#[inline]
pub(super) const fn slice_uv_to_xyz(face: FaceDir, slice: usize, u: usize, v: usize) -> (usize, usize, usize) {
    match face {
        FaceDir::NegY | FaceDir::PosY => (u, slice, v),
        FaceDir::NegZ | FaceDir::PosZ => (u, v, slice),
        FaceDir::NegX | FaceDir::PosX => (slice, v, u),
        FaceDir::CrossA | FaceDir::CrossB => (0, 0, 0),
    }
}

/// Returns the `(u, v)` row-major index inside a `32×32` slice buffer.
#[inline]
pub(super) const fn slice_idx(u: usize, v: usize) -> usize {
    (v << 5) | u
}

/// Row index inside a `32×32` `u32` bitmask layer (bit `x` = voxel `(x, y, z)`).
#[inline]
pub(super) const fn mask_row_idx(y: usize, z: usize) -> usize {
    (y << 5) | z
}

/// Looks up the voxel one step outside `(x, y, z)` along `face`.
#[inline]
pub(super) fn sample_neighbor(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    face: FaceDir,
    x: usize,
    y: usize,
    z: usize,
) -> Option<PackedVoxel> {
    let last = BRICK_SIZE - 1;
    match face {
        FaceDir::NegY => {
            if y > 0 {
                Some(brick.get(x, y - 1, z))
            } else {
                neighbors.neg_y.map(|n| n.get(x, last, z))
            }
        }
        FaceDir::PosY => {
            if y < last {
                Some(brick.get(x, y + 1, z))
            } else {
                neighbors.pos_y.map(|n| n.get(x, 0, z))
            }
        }
        FaceDir::NegZ => {
            if z > 0 {
                Some(brick.get(x, y, z - 1))
            } else {
                neighbors.neg_z.map(|n| n.get(x, y, last))
            }
        }
        FaceDir::PosZ => {
            if z < last {
                Some(brick.get(x, y, z + 1))
            } else {
                neighbors.pos_z.map(|n| n.get(x, y, 0))
            }
        }
        FaceDir::NegX => {
            if x > 0 {
                Some(brick.get(x - 1, y, z))
            } else {
                neighbors.neg_x.map(|n| n.get(last, y, z))
            }
        }
        FaceDir::PosX => {
            if x < last {
                Some(brick.get(x + 1, y, z))
            } else {
                neighbors.pos_x.map(|n| n.get(0, y, z))
            }
        }
        FaceDir::CrossA | FaceDir::CrossB => None,
    }
}

/// 3-layer `32×32` `u32` bitmasks (4 KiB per layer, L1-cache resident) plus 6-face border aprons.
pub(super) struct BrickBitmasks {
    opaque: [u32; BRICK_AREA],
    non_opaque: [u32; BRICK_AREA],
    fluid: [u32; BRICK_AREA],
    apron_opaque: [[u32; BRICK_SIZE]; MODEL_FACE_COUNT],
    apron_non_opaque: [[u32; BRICK_SIZE]; MODEL_FACE_COUNT],
    apron_fluid: [[u32; BRICK_SIZE]; MODEL_FACE_COUNT],
    neighbor_acquire_mask: u8,
    has_non_opaque: bool,
    has_fluid: bool,
    has_proxy: bool,
}

#[inline]
pub(super) fn resolve_entry(v: PackedVoxel, models: Option<&ModelMetadataTable>) -> (u16, ModelMetaEntry) {
    if v.is_air() {
        return (AIR_MODEL_ID, ModelMetaEntry::AIR);
    }
    match models {
        Some(table) => {
            let id = table.resolve_model_id(v.block_id());
            (id, table.entry(id))
        }
        None => (
            v.block_id().min(u16::MAX as u32) as u16,
            ModelMetaEntry::from_voxel(v),
        ),
    }
}

#[inline]
pub(super) fn fluid_model_id_of(id: u16, entry: ModelMetaEntry) -> u16 {
    if entry.is_fluid() {
        id
    } else {
        entry.fluid_model_id
    }
}

/// `true` for voxels whose faces are emitted as multi-box proxy components.
#[inline]
pub(super) fn is_proxy_voxel(v: PackedVoxel, models: Option<&ModelMetadataTable>) -> bool {
    models.is_some_and(|t| !t.proxy_parts(v.block_id()).is_empty())
}

pub(super) fn build_bitmasks(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    models: Option<&ModelMetadataTable>,
) -> BrickBitmasks {
    let mut opaque = [0u32; BRICK_AREA];
    let mut non_opaque = [0u32; BRICK_AREA];
    let mut fluid = [0u32; BRICK_AREA];
    let mut acquire_mask = 0u8;
    let mut has_non_opaque = false;
    let mut has_fluid = false;
    let mut has_proxy = false;
    let check_proxy = models.is_some_and(|t| !t.proxy_parts.is_empty());
    let last = BRICK_SIZE - 1;

    for y in 0..BRICK_SIZE {
        for z in 0..BRICK_SIZE {
            let ridx = mask_row_idx(y, z);
            let mut op_row = 0u32;
            let mut nop_row = 0u32;
            let mut fl_row = 0u32;
            let base_idx = (y << 10) | (z << 5);
            for x in 0..BRICK_SIZE {
                let v = brick.get_index(base_idx | x);
                if v.is_air() {
                    continue;
                }
                if check_proxy && !has_proxy && is_proxy_voxel(v, models) {
                    has_proxy = true;
                }
                let (_, meta) = resolve_entry(v, models);
                if meta.is_empty() {
                    continue;
                }
                let bit = 1u32 << x;
                if y == 0 {
                    acquire_mask |= 1u8 << (FaceDir::NegY as u8);
                } else if y == last {
                    acquire_mask |= 1u8 << (FaceDir::PosY as u8);
                }
                if z == 0 {
                    acquire_mask |= 1u8 << (FaceDir::NegZ as u8);
                } else if z == last {
                    acquire_mask |= 1u8 << (FaceDir::PosZ as u8);
                }
                if x == 0 {
                    acquire_mask |= 1u8 << (FaceDir::NegX as u8);
                } else if x == last {
                    acquire_mask |= 1u8 << (FaceDir::PosX as u8);
                }

                if meta.is_fluid() {
                    fl_row |= bit;
                    has_fluid = true;
                } else if meta.is_full_occluding() {
                    op_row |= bit;
                    if meta.fluid_model_id != AIR_MODEL_ID {
                        fl_row |= bit;
                        has_fluid = true;
                    }
                } else {
                    nop_row |= bit;
                    has_non_opaque = true;
                    if meta.fluid_model_id != AIR_MODEL_ID {
                        fl_row |= bit;
                        has_fluid = true;
                    }
                }
            }
            opaque[ridx] = op_row;
            non_opaque[ridx] = nop_row;
            fluid[ridx] = fl_row;
        }
    }

    let mut apron_opaque = [[0u32; BRICK_SIZE]; MODEL_FACE_COUNT];
    let mut apron_non_opaque = [[0u32; BRICK_SIZE]; MODEL_FACE_COUNT];
    let mut apron_fluid = [[0u32; BRICK_SIZE]; MODEL_FACE_COUNT];

    let classify = |v: PackedVoxel| -> (bool, bool, bool) {
        if v.is_air() {
            return (false, false, false);
        }
        let (_, meta) = resolve_entry(v, models);
        if meta.is_empty() {
            return (false, false, false);
        }
        if meta.is_fluid() {
            (false, false, true)
        } else if meta.is_full_occluding() {
            (true, false, meta.fluid_model_id != AIR_MODEL_ID)
        } else {
            (false, true, meta.fluid_model_id != AIR_MODEL_ID)
        }
    };

    // Populate 1-voxel neighbor border aprons ONLY when the matching border bit is set.
    for face in FaceDir::CARDINALS {
        let fi = face as usize;
        if (acquire_mask & (1u8 << fi)) == 0 {
            continue;
        }
        let Some(nb) = neighbors.get(face) else {
            continue;
        };
        if nb.is_empty() {
            continue;
        }
        match face {
            FaceDir::NegY | FaceDir::PosY => {
                let ny = if matches!(face, FaceDir::NegY) {
                    last
                } else {
                    0
                };
                for z in 0..BRICK_SIZE {
                    for x in 0..BRICK_SIZE {
                        let (op, nop, fl) = classify(nb.get(x, ny, z));
                        let b = 1u32 << x;
                        if op {
                            apron_opaque[fi][z] |= b;
                        }
                        if nop {
                            apron_non_opaque[fi][z] |= b;
                        }
                        if fl {
                            apron_fluid[fi][z] |= b;
                        }
                    }
                }
            }
            FaceDir::NegZ | FaceDir::PosZ => {
                let nz = if matches!(face, FaceDir::NegZ) {
                    last
                } else {
                    0
                };
                for y in 0..BRICK_SIZE {
                    for x in 0..BRICK_SIZE {
                        let (op, nop, fl) = classify(nb.get(x, y, nz));
                        let b = 1u32 << x;
                        if op {
                            apron_opaque[fi][y] |= b;
                        }
                        if nop {
                            apron_non_opaque[fi][y] |= b;
                        }
                        if fl {
                            apron_fluid[fi][y] |= b;
                        }
                    }
                }
            }
            FaceDir::NegX | FaceDir::PosX => {
                let nx = if matches!(face, FaceDir::NegX) {
                    last
                } else {
                    0
                };
                for y in 0..BRICK_SIZE {
                    for z in 0..BRICK_SIZE {
                        let (op, nop, fl) = classify(nb.get(nx, y, z));
                        let b = 1u32 << z;
                        if op {
                            apron_opaque[fi][y] |= b;
                        }
                        if nop {
                            apron_non_opaque[fi][y] |= b;
                        }
                        if fl {
                            apron_fluid[fi][y] |= b;
                        }
                    }
                }
            }
            FaceDir::CrossA | FaceDir::CrossB => {}
        }
    }

    BrickBitmasks {
        opaque,
        non_opaque,
        fluid,
        apron_opaque,
        apron_non_opaque,
        apron_fluid,
        neighbor_acquire_mask: acquire_mask,
        has_non_opaque,
        has_fluid,
        has_proxy,
    }
}

/// Computes `(sky_light, block_light)` for a face of `voxel` with `meta`.
#[inline]
pub(super) fn face_light(
    voxel: PackedVoxel,
    neighbor: Option<PackedVoxel>,
    meta: ModelMetaEntry,
    face: FaceDir,
) -> (u8, u8) {
    let (mut sky, mut blk) = if meta.face_self_light(face) {
        (voxel.sky_light(), voxel.block_light())
    } else if let Some(n) = neighbor {
        if n.raw() == 0 {
            // Stripped/unlit neighbor (raw == 0) carries no explicit light data;
            // fall back to the voxel's own stored sky/block light so Anvil-scanned
            // foliage, mushrooms, and cliffs stay properly sunlit.
            (voxel.sky_light(), voxel.block_light())
        } else {
            // `is_empty()` means "air by block id", not "unlit". Air cells carry
            // their sky/block light in raw bits (e.g. `air_with_light(15, 0)`),
            // and are the normal source of light for an opaque surface face.
            // Checking `is_empty()` here discarded that light and sampled the
            // solid voxel's own value instead, which is often zero for opaque
            // interior blocks (iceberg walls, stone under overhangs), turning
            // exposed LOD faces almost black.
            // A stored neighboring block may itself have no recorded light
            // (opaque ice/stone cells in a live section, or a dark solid next
            // to a partially exposed face). A zero channel is missing data,
            // not a command to discard the voxel's positive fallback exposure.
            (
                if n.sky_light() > 0 {
                    n.sky_light()
                } else {
                    voxel.sky_light()
                },
                if n.block_light() > 0 {
                    n.block_light()
                } else {
                    voxel.block_light()
                },
            )
        }
    } else {
        (voxel.sky_light(), voxel.block_light())
    };
    if meta.light_emission > blk {
        blk = meta.light_emission;
    }
    // Exposed *opaque* ice-family faces (packed/blue ice) whose neighboring air
    // was stripped (AIR sentinel or missing brick) have no usable neighbor
    // light. Opaque ice cells store zero internally, so sampling the stripped
    // neighbor would render large L0 faces nearly black. Sample open-sky light
    // instead (still dimmed at night).
    //
    // Translucent regular/frosted ice keeps its own stored/aerial value: it is
    // rendered with alpha over the water it borders, and forcing every such
    // face to sky=15 made shoreline ice read as flat over-bright cyan slabs.
    // Retained non-empty neighbors still supply direct light above.
    if meta.is_ice_family() && !meta.is_translucent() && neighbor.is_none_or(|n| n.raw() == 0) {
        sky = 15;
    }
    (sky, blk)
}

/// Flushes a `ScanMesher2D` pass into the destination buckets and tight AABB.
#[inline]
pub(super) fn emit_scan_slice(
    mesher: &mut ScanMesher2D,
    slice_buf: &[u64; BRICK_AREA],
    face: FaceDir,
    slice_coord: usize,
    buckets: &mut [Vec<PackedQuad>; BUCKET_COUNT],
    aabb: &mut PackedAabb,
) {
    let solid_bucket = face.solid_bucket() as usize;
    mesher.mesh_slice(slice_buf, |sq| {
        let (model_id, biome_id, sky, blk, is_trans) = unpack_face_key(sq.key);
        let (ox, oy, oz) = slice_uv_to_xyz(face, slice_coord, sq.u as usize, sq.v as usize);
        let quad = PackedQuad::new(
            ox as u8, oy as u8, oz as u8, sq.len, sq.wid, face, model_id, biome_id, sky, blk,
        );
        let (qmin, qmax) = quad_voxel_bounds(ox as u8, oy as u8, oz as u8, sq.len, sq.wid, face);
        aabb.expand(qmin, qmax);
        let dst = if is_trans {
            MeshBucket::Translucent as usize
        } else {
            solid_bucket
        };
        buckets[dst].push(quad);
    });
}

/// Runs the 3-layer bitmask + `ScanMesher2D` mesher over `brick` using fallback
/// [`PackedVoxel`] classification (no `ModelBakery` required).
pub fn mesh_brick(brick: &Brick32, neighbors: BrickNeighbors<'_>) -> BrickMesh {
    mesh_brick_inner(brick, neighbors, None)
}

/// Runs the 3-layer bitmask + `ScanMesher2D` mesher over `brick` using baked
/// Stage 1 [`ModelMetadataTable`] metadata (supports waterlogged dual-pass,
/// per-face occlusion, self-lighting, `culls_same`, `light_emission`, and
/// biome-key zeroing for non-biome models).
pub fn mesh_brick_with_models(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    models: &ModelMetadataTable,
) -> BrickMesh {
    mesh_brick_inner(brick, neighbors, Some(models))
}

pub(super) fn mesh_brick_inner(
    brick: &Brick32,
    neighbors: BrickNeighbors<'_>,
    models: Option<&ModelMetadataTable>,
) -> BrickMesh {
    if brick.is_empty() {
        return BrickMesh::empty();
    }

    let masks = build_bitmasks(brick, neighbors, models);
    let mut buckets: [Vec<PackedQuad>; BUCKET_COUNT] = Default::default();
    let mut aabb = PackedAabb::EMPTY;
    let mut mesher = ScanMesher2D::new();
    let mut slice_buf = [0u64; BRICK_AREA];
    let mut fluid_slice_buf = [0u64; BRICK_AREA];

    let last = BRICK_SIZE - 1;

    // -------------------------------------------------------------------------
    // 1. Cardinal faces across all 3 layers (opaque, non-opaque, fluid/waterlogged)
    // -------------------------------------------------------------------------
    // Translucent bucket order is also draw order (no per-quad sort): draw
    // vertical/bottom faces first, then the +Y water/ice tops, so water surfaces
    // blend in front of submerged ice/water walls instead of the walls standing
    // on top of the water. Opaque/directional buckets are unaffected (each holds
    // a single face direction).
    for face in [
        FaceDir::NegY,
        FaceDir::NegZ,
        FaceDir::PosZ,
        FaceDir::NegX,
        FaceDir::PosX,
        FaceDir::PosY,
    ] {
        let fi = face as usize;
        let opp = face.opposite();

        // For Y and Z faces, each `slice` maps directly to a contiguous pass over rows.
        // For X faces, rows store X across bits `0..32`, so we collect per-X slices in a
        // reusable scratch array only for active X slices.
        if matches!(
            face,
            FaceDir::NegY | FaceDir::PosY | FaceDir::NegZ | FaceDir::PosZ
        ) {
            for slice in 0..BRICK_SIZE {
                let mut solid_touched = false;
                let mut fluid_touched = false;
                for v in 0..BRICK_SIZE {
                    let (y, z) = match face {
                        FaceDir::NegY | FaceDir::PosY => (slice, v),
                        _ => (v, slice),
                    };
                    let ridx = mask_row_idx(y, z);
                    let op_cur = masks.opaque[ridx];
                    let nop_cur = masks.non_opaque[ridx];
                    let fl_cur = masks.fluid[ridx];
                    let row_off = v * BRICK_SIZE;
                    if (op_cur | nop_cur | fl_cur) == 0 {
                        if solid_touched {
                            slice_buf[row_off..row_off + BRICK_SIZE].fill(0);
                        }
                        if fluid_touched {
                            fluid_slice_buf[row_off..row_off + BRICK_SIZE].fill(0);
                        }
                        continue;
                    }

                    let (op_adj, nop_adj, fl_adj) = match face {
                        FaceDir::NegY => {
                            if slice > 0 {
                                let ni = mask_row_idx(slice - 1, z);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][z],
                                    masks.apron_non_opaque[fi][z],
                                    masks.apron_fluid[fi][z],
                                )
                            }
                        }
                        FaceDir::PosY => {
                            if slice < last {
                                let ni = mask_row_idx(slice + 1, z);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][z],
                                    masks.apron_non_opaque[fi][z],
                                    masks.apron_fluid[fi][z],
                                )
                            }
                        }
                        FaceDir::NegZ => {
                            if slice > 0 {
                                let ni = mask_row_idx(y, slice - 1);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][y],
                                    masks.apron_non_opaque[fi][y],
                                    masks.apron_fluid[fi][y],
                                )
                            }
                        }
                        _ => {
                            if slice < last {
                                let ni = mask_row_idx(y, slice + 1);
                                (masks.opaque[ni], masks.non_opaque[ni], masks.fluid[ni])
                            } else {
                                (
                                    masks.apron_opaque[fi][y],
                                    masks.apron_non_opaque[fi][y],
                                    masks.apron_fluid[fi][y],
                                )
                            }
                        }
                    };

                    // A. Opaque layer (fast bitmask reject).
                    let mut op_bits = op_cur & !op_adj;
                    if op_bits != 0 && !solid_touched {
                        slice_buf.fill(0);
                        solid_touched = true;
                    }
                    while op_bits != 0 {
                        let x = op_bits.trailing_zeros() as usize;
                        op_bits &= op_bits - 1;
                        let voxel = brick.get(x, y, z);
                        if is_proxy_voxel(voxel, models) {
                            continue;
                        }
                        let (model_id, meta) = resolve_entry(voxel, models);
                        let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                        if (nop_adj & (1u32 << x)) != 0
                            && let Some(nv) = nb
                        {
                            let (_, nmeta) = resolve_entry(nv, models);
                            if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                continue;
                            }
                        }
                        let (sky, blk) = face_light(voxel, nb, meta, face);
                        let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                        slice_buf[row_off + x] = pack_face_key(
                            model_id,
                            biome,
                            sky,
                            blk,
                            false,
                            meta.face_cutout_if_merged(face),
                        );
                    }

                    // B. Non-opaque layer (slabs, stairs, leaves, glass, cross).
                    if masks.has_non_opaque && nop_cur != 0 {
                        if !solid_touched {
                            slice_buf.fill(0);
                            solid_touched = true;
                        }
                        let mut nop_bits = nop_cur;
                        while nop_bits != 0 {
                            let x = nop_bits.trailing_zeros() as usize;
                            nop_bits &= nop_bits - 1;
                            let voxel = brick.get(x, y, z);
                            if is_proxy_voxel(voxel, models) {
                                continue;
                            }
                            let (model_id, meta) = resolve_entry(voxel, models);
                            if meta.is_double_sided() {
                                continue;
                            }
                            if !meta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // Suppress vertical/bottom translucent ice/glass walls against
                            // unloaded neighbor bricks, like the fluid pass below: a missing
                            // neighbor is unknown data, not an exposed face, and emitting it
                            // turns every streaming brick seam into a floating glass pane.
                            if nb.is_none() && meta.is_translucent() && face != FaceDir::PosY {
                                continue;
                            }
                            if let Some(nv) = nb {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                    continue;
                                }
                                if meta.culls_same()
                                    && (nid == model_id
                                        || (meta.is_ice_family()
                                            && nmeta.is_ice_family()
                                            && meta.is_translucent()
                                            && nmeta.is_translucent()))
                                {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, meta, face);
                            let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                            slice_buf[row_off + x] = pack_face_key(
                                model_id,
                                biome,
                                sky,
                                blk,
                                meta.is_translucent(),
                                meta.face_cutout_if_merged(face),
                            );
                        }
                    }

                    // C. Fluid layer (pure fluids + waterlogged blocks, separate slice buffer
                    // so submerged solid/cutout faces are never overwritten).
                    if masks.has_fluid {
                        let mut fl_bits = fl_cur & !op_adj;
                        if fl_bits != 0 && !fluid_touched {
                            fluid_slice_buf.fill(0);
                            fluid_touched = true;
                        }
                        while fl_bits != 0 {
                            let x = fl_bits.trailing_zeros() as usize;
                            fl_bits &= fl_bits - 1;
                            let voxel = brick.get(x, y, z);
                            let (vid, vmeta) = resolve_entry(voxel, models);
                            let fid = fluid_model_id_of(vid, vmeta);
                            if fid == AIR_MODEL_ID {
                                continue;
                            }
                            let fmeta = match models {
                                Some(table) => table.entry(fid),
                                None => vmeta,
                            };
                            if !fmeta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // Suppress vertical/bottom fluid walls against unloaded neighbor bricks
                            // so oceans do not break into "glass aquarium" boxes at streaming edges.
                            if nb.is_none() && face != FaceDir::PosY {
                                continue;
                            }
                            // A water side wall pressed against translucent ice is
                            // the "dark purple wall at the ice edge": from the ice
                            // side it faces the camera while the ice's own outer face
                            // is back-facing, so the pool wall reads as the sheet's
                            // only visible side. The ice face already describes that
                            // boundary; do not stand a water-textured panel on it.
                            if matches!(
                                face,
                                FaceDir::NegZ | FaceDir::PosZ | FaceDir::NegX | FaceDir::PosX
                            ) && let Some(nv) = nb
                            {
                                let (_, nmeta) = resolve_entry(nv, models);
                                if nmeta.is_translucent() && nmeta.is_ice_family() {
                                    continue;
                                }
                            }
                            if (fl_adj & (1u32 << x)) != 0
                                && let Some(nv) = nb
                            {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                let nfid = fluid_model_id_of(nid, nmeta);
                                if fmeta.culls_same() && nfid == fid {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, fmeta, face);
                            let biome = compact_biome(voxel.biome_id(), fmeta.uses_biome_lut());
                            fluid_slice_buf[row_off + x] = pack_face_key(
                                fid,
                                biome,
                                sky,
                                blk,
                                true,
                                fmeta.face_cutout_if_merged(face),
                            );
                        }
                    }
                }
                // On +Y, water surface draws before the higher ice top at the
                // same slice, so an adjacent ice top occludes the water edge
                // rather than being tinted over by it.
                if fluid_touched && face == FaceDir::PosY {
                    emit_scan_slice(
                        &mut mesher,
                        &fluid_slice_buf,
                        face,
                        slice,
                        &mut buckets,
                        &mut aabb,
                    );
                }
                if solid_touched {
                    emit_scan_slice(
                        &mut mesher,
                        &slice_buf,
                        face,
                        slice,
                        &mut buckets,
                        &mut aabb,
                    );
                }
                if fluid_touched && face != FaceDir::PosY {
                    emit_scan_slice(
                        &mut mesher,
                        &fluid_slice_buf,
                        face,
                        slice,
                        &mut buckets,
                        &mut aabb,
                    );
                }
            }
        } else {
            // X-axis faces (`NegX` / `PosX`): build per-X slice keys directly from horizontal bit shifts.
            let is_neg = matches!(face, FaceDir::NegX);
            let mut per_x: Vec<Box<[u64; BRICK_AREA]>> = Vec::new();
            let mut fluid_per_x: Vec<Box<[u64; BRICK_AREA]>> = Vec::new();
            let mut active_x = 0u32;
            let mut active_fluid_x = 0u32;

            let ensure_slice =
                |slices: &mut Vec<Box<[u64; BRICK_AREA]>>, active: &mut u32, x: usize| {
                    if slices.is_empty() {
                        slices.resize_with(BRICK_SIZE, || Box::new([0u64; BRICK_AREA]));
                    }
                    *active |= 1u32 << x;
                };

            for y in 0..BRICK_SIZE {
                for z in 0..BRICK_SIZE {
                    let ridx = mask_row_idx(y, z);
                    let op_cur = masks.opaque[ridx];
                    let nop_cur = masks.non_opaque[ridx];
                    let fl_cur = masks.fluid[ridx];
                    if (op_cur | nop_cur | fl_cur) == 0 {
                        continue;
                    }

                    let op_border = (masks.apron_opaque[fi][y] >> z) & 1;
                    let fl_border = (masks.apron_fluid[fi][y] >> z) & 1;
                    let nop_border = (masks.apron_non_opaque[fi][y] >> z) & 1;

                    let (op_adj, nop_adj, fl_adj) = if is_neg {
                        (
                            (op_cur << 1) | op_border,
                            (nop_cur << 1) | nop_border,
                            (fl_cur << 1) | fl_border,
                        )
                    } else {
                        (
                            (op_cur >> 1) | (op_border << 31),
                            (nop_cur >> 1) | (nop_border << 31),
                            (fl_cur >> 1) | (fl_border << 31),
                        )
                    };

                    // A. Opaque layer.
                    let mut op_bits = op_cur & !op_adj;
                    while op_bits != 0 {
                        let x = op_bits.trailing_zeros() as usize;
                        op_bits &= op_bits - 1;
                        let voxel = brick.get(x, y, z);
                        if is_proxy_voxel(voxel, models) {
                            continue;
                        }
                        let (model_id, meta) = resolve_entry(voxel, models);
                        let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                        if (nop_adj & (1u32 << x)) != 0
                            && let Some(nv) = nb
                        {
                            let (_, nmeta) = resolve_entry(nv, models);
                            if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                continue;
                            }
                        }
                        let (sky, blk) = face_light(voxel, nb, meta, face);
                        let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                        ensure_slice(&mut per_x, &mut active_x, x);
                        per_x[x][slice_idx(z, y)] = pack_face_key(
                            model_id,
                            biome,
                            sky,
                            blk,
                            false,
                            meta.face_cutout_if_merged(face),
                        );
                    }

                    // B. Non-opaque layer.
                    if masks.has_non_opaque {
                        let mut nop_bits = nop_cur;
                        while nop_bits != 0 {
                            let x = nop_bits.trailing_zeros() as usize;
                            nop_bits &= nop_bits - 1;
                            let voxel = brick.get(x, y, z);
                            if is_proxy_voxel(voxel, models) {
                                continue;
                            }
                            let (model_id, meta) = resolve_entry(voxel, models);
                            if meta.is_double_sided() {
                                continue;
                            }
                            if !meta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // See the Y/Z non-opaque branch: a missing neighbor brick is
                            // unknown, not an exposed translucent wall.
                            if nb.is_none() && meta.is_translucent() && face != FaceDir::PosY {
                                continue;
                            }
                            if let Some(nv) = nb {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                if meta.face_can_be_occluded(face) && nmeta.face_occludes(opp) {
                                    continue;
                                }
                                if meta.culls_same()
                                    && (nid == model_id
                                        || (meta.is_ice_family()
                                            && nmeta.is_ice_family()
                                            && meta.is_translucent()
                                            && nmeta.is_translucent()))
                                {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, meta, face);
                            let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                            ensure_slice(&mut per_x, &mut active_x, x);
                            per_x[x][slice_idx(z, y)] = pack_face_key(
                                model_id,
                                biome,
                                sky,
                                blk,
                                meta.is_translucent(),
                                meta.face_cutout_if_merged(face),
                            );
                        }
                    }

                    // C. Fluid layer (pure fluids + waterlogged blocks, separate slice buffer).
                    if masks.has_fluid {
                        let mut fl_bits = fl_cur & !op_adj;
                        while fl_bits != 0 {
                            let x = fl_bits.trailing_zeros() as usize;
                            fl_bits &= fl_bits - 1;
                            let voxel = brick.get(x, y, z);
                            let (vid, vmeta) = resolve_entry(voxel, models);
                            let fid = fluid_model_id_of(vid, vmeta);
                            if fid == AIR_MODEL_ID {
                                continue;
                            }
                            let fmeta = match models {
                                Some(table) => table.entry(fid),
                                None => vmeta,
                            };
                            if !fmeta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            // Suppress vertical fluid walls against unloaded neighbor bricks.
                            if nb.is_none() {
                                continue;
                            }
                            if matches!(
                                face,
                                FaceDir::NegZ | FaceDir::PosZ | FaceDir::NegX | FaceDir::PosX
                            ) && let Some(nv) = nb
                            {
                                let (_, nmeta) = resolve_entry(nv, models);
                                if nmeta.is_translucent() && nmeta.is_ice_family() {
                                    continue;
                                }
                            }
                            if (fl_adj & (1u32 << x)) != 0
                                && let Some(nv) = nb
                            {
                                let (nid, nmeta) = resolve_entry(nv, models);
                                let nfid = fluid_model_id_of(nid, nmeta);
                                if fmeta.culls_same() && nfid == fid {
                                    continue;
                                }
                            }
                            let (sky, blk) = face_light(voxel, nb, fmeta, face);
                            let biome = compact_biome(voxel.biome_id(), fmeta.uses_biome_lut());
                            ensure_slice(&mut fluid_per_x, &mut active_fluid_x, x);
                            fluid_per_x[x][slice_idx(z, y)] = pack_face_key(
                                fid,
                                biome,
                                sky,
                                blk,
                                true,
                                fmeta.face_cutout_if_merged(face),
                            );
                        }
                    }
                }
            }

            let mut mask = active_x;
            while mask != 0 {
                let x = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                emit_scan_slice(&mut mesher, &per_x[x], face, x, &mut buckets, &mut aabb);
            }
            let mut fmask = active_fluid_x;
            while fmask != 0 {
                let x = fmask.trailing_zeros() as usize;
                fmask &= fmask - 1;
                emit_scan_slice(
                    &mut mesher,
                    &fluid_per_x[x],
                    face,
                    x,
                    &mut buckets,
                    &mut aabb,
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Double-sided cross / vegetation geometry (never greedy-merged!)
    // -------------------------------------------------------------------------
    if masks.has_non_opaque {
        let ds_bucket = &mut buckets[MeshBucket::DoubleSided as usize];
        for y in 0..BRICK_SIZE {
            for z in 0..BRICK_SIZE {
                let mut nop_bits = masks.non_opaque[mask_row_idx(y, z)];
                while nop_bits != 0 {
                    let x = nop_bits.trailing_zeros() as usize;
                    nop_bits &= nop_bits - 1;
                    let voxel = brick.get(x, y, z);
                    let (model_id, meta) = resolve_entry(voxel, models);
                    if !meta.is_double_sided() {
                        continue;
                    }
                    let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                    let sky = voxel.sky_light();
                    let blk = voxel.block_light().max(meta.light_emission);
                    ds_bucket.push(PackedQuad::new(
                        x as u8,
                        y as u8,
                        z as u8,
                        1,
                        1,
                        FaceDir::CrossA,
                        model_id,
                        biome,
                        sky,
                        blk,
                    ));
                    ds_bucket.push(PackedQuad::new(
                        x as u8,
                        y as u8,
                        z as u8,
                        1,
                        1,
                        FaceDir::CrossB,
                        model_id,
                        biome,
                        sky,
                        blk,
                    ));
                    aabb.expand([x as u8, y as u8, z as u8], [x as u8, y as u8, z as u8]);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2b. Multi-box proxy components (stairs)
    //
    // A stair is baked as a base half-slab plus one or two step boxes. Every
    // component is an ordinary closed axis-aligned cuboid impostor; emit all of
    // its faces at unit span (no greedy merging). Interfaces between touching
    // boxes have opposite normals and are hidden by the outer faces of the
    // neighbouring box, while a face exposed through a neighbour's missing
    // quadrant stays visible.
    // -------------------------------------------------------------------------
    if masks.has_proxy
        && let Some(table) = models
    {
        for y in 0..BRICK_SIZE {
            for z in 0..BRICK_SIZE {
                for x in 0..BRICK_SIZE {
                    let voxel = brick.get(x, y, z);
                    if voxel.is_air() {
                        continue;
                    }
                    let parts = table.proxy_parts(voxel.block_id());
                    if parts.is_empty() {
                        continue;
                    }
                    let primary = table.resolve_model_id(voxel.block_id());
                    aabb.expand([x as u8, y as u8, z as u8], [x as u8, y as u8, z as u8]);
                    for model_id in std::iter::once(primary).chain(parts.ids()) {
                        let meta = table.entry(model_id);
                        if meta.is_empty() {
                            continue;
                        }
                        for face in FaceDir::CARDINALS {
                            if !meta.face_exists(face) {
                                continue;
                            }
                            let nb = sample_neighbor(brick, neighbors, face, x, y, z);
                            let (sky, blk) = face_light(voxel, nb, meta, face);
                            let biome = compact_biome(voxel.biome_id(), meta.uses_biome_lut());
                            let quad = PackedQuad::new(
                                x as u8, y as u8, z as u8, 1, 1, face, model_id, biome, sky, blk,
                            );
                            buckets[face.solid_bucket() as usize].push(quad);
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Pack all 8 directional buckets contiguously
    // -------------------------------------------------------------------------
    let total: usize = buckets.iter().map(Vec::len).sum();
    let mut quads = Vec::with_capacity(total);
    let mut bucket_offsets = [0u32; BUCKET_COUNT];
    let mut bucket_counts = [0u32; BUCKET_COUNT];

    for (i, b) in buckets.iter().enumerate() {
        bucket_offsets[i] = quads.len() as u32;
        bucket_counts[i] = b.len() as u32;
        quads.extend_from_slice(b);
    }

    BrickMesh {
        quads,
        bucket_offsets,
        bucket_counts,
        tight_aabb: aabb,
        neighbor_acquire_mask: masks.neighbor_acquire_mask,
    }
}

