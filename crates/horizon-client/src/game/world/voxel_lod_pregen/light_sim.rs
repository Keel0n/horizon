use horizon_voxel_lod::{DenseSection, OpacityClass, PackedVoxel, SECTION_SIZE, ShapeHint};
use horizon_world::worldgen::generator::ProtoChunk;

use super::config::PregenContext;
use crate::game::voxel_lod_bridge::BlockLodClass;

/// Reusable scratch buffers for `6x6`-chunk 3D BFS sky/block light simulation.
///
/// Owned once per pregen worker thread so each real L0 task reuses the ~10.6 MiB
/// light grids and 16 BFS bucket vectors instead of allocating and freeing them
/// on every task.
#[derive(Default)]
pub(super) struct LightSimScratch {
    pub(super) open: Vec<u8>,
    pub(super) sky: Vec<u8>,
    pub(super) block_light: Vec<u8>,
    pub(super) buckets: [Vec<(u8, u16, u8)>; 16],
}

impl LightSimScratch {
    fn reset(&mut self, total: usize) {
        self.open.clear();
        self.open.resize(total, 1u8);
        self.sky.clear();
        self.sky.resize(total, 0u8);
        self.block_light.clear();
        self.block_light.resize(total, 0u8);
        for b in &mut self.buckets {
            b.clear();
        }
    }
}

/// Computes exact vanilla-style 3D BFS skylight across the entire `6x6` chunk grid
/// (`96 x H x 96`, i.e. the `4x4` target block PLUS its 1-chunk halo) in one pass
/// so vertical section boundaries, outer `4x4` chunk boundaries, overhangs, arches,
/// cliffs, cave entrances, and underwater seabeds receive physically accurate
/// `15 -> 14 -> ... -> 0` skylight with zero magic-number floors.
pub(super) fn compute_block_6x6_skylight(
    chunks: &[Option<ProtoChunk>],
    grid_stride: usize,
    ctx: &PregenContext,
    scratch: &mut LightSimScratch,
) -> Option<(i32, usize)> {
    const W: usize = 6 * SECTION_SIZE; // 96 blocks
    let first = chunks.iter().find_map(|c| c.as_ref())?;
    let min_y = first.terrain.min_y();
    let height = first.terrain.height().max(0) as usize;
    let section_count = height / SECTION_SIZE;
    if height == 0 || section_count == 0 {
        return None;
    }

    let plane = W * W;
    let total = plane * height;
    // open: 0 = opaque, 1 = air, 2 = water, 3 = transparent (foliage), 4 = translucent
    scratch.reset(total);
    let open = &mut scratch.open;
    let sky = &mut scratch.sky;
    let block_light = &mut scratch.block_light;
    let buckets = &mut scratch.buckets;
    let mut any_emissive = false;
    // Vanilla snow layers (1..7) have zero light dampening and propagate sky
    // straight down, but MaterialLut's geometry-only OpacityClass marks them
    // Opaque. Pass them through the light grid as air-like; geometry conversion
    // below still sees their real block class/state and emits them normally.
    let snow_layer_mat = (ctx.winter.snow_layer.mat_id != 0
        && ctx.winter.snow_layer.mat_id != ctx.winter.snow_block.mat_id)
        .then_some(ctx.winter.snow_layer.mat_id);

    #[inline(always)]
    fn idx3(x: usize, y: usize, z: usize) -> usize {
        (y * (6 * SECTION_SIZE) + z) * (6 * SECTION_SIZE) + x
    }

    // 1. Populate opacity classification across the full 96 x H x 96 volume.
    for gz in 0..6usize {
        for gx in 0..6usize {
            let Some(chunk) = chunks[gz * grid_stride + gx].as_ref() else {
                continue;
            };
            let ox = gx * SECTION_SIZE;
            let oz = gz * SECTION_SIZE;
            for sy_idx in 0..section_count {
                let Some(sec) = chunk.terrain.section(sy_idx) else {
                    continue;
                };
                let oy = sy_idx * SECTION_SIZE;
                for ly in 0..SECTION_SIZE {
                    let y = oy + ly;
                    let ly_off = ly << 8;
                    for lz in 0..SECTION_SIZE {
                        let z = oz + lz;
                        let lz_off = ly_off | (lz << 4);
                        for lx in 0..SECTION_SIZE {
                            let state_id = sec.get(lz_off | lx).map_or(0, |s| s.0 as usize);
                            let class = ctx
                                .state_to_class
                                .get(state_id)
                                .copied()
                                .unwrap_or_default();
                            let code = pregen_skylight_open_code(
                                class,
                                ctx.lut.is_water_mat(u32::from(class.mat_id)),
                                snow_layer_mat,
                            );
                            let gi = idx3(ox + lx, y, z);
                            open[gi] = code;
                            let em = ctx.lut.emission_for_mat(class.mat_id);
                            if em > 0 {
                                block_light[gi] = em;
                                any_emissive = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Top-down vertical columns, then 3D BFS sideways/downward into overhangs,
    //    arches, cliffs, and cave entrances across section & chunk boundaries.
    seed_vertical_skylight(open, sky, W, height);
    flood_skylight_3d_with_buckets(open, sky, W, height, buckets);

    // 3. Propagate underground/cave block light (lava lakes, glow lichen, magma,
    //    amethyst clusters, etc.) into neighboring open cells when emissive blocks exist.
    if any_emissive {
        for y in 0..height {
            for z in 0..W {
                for x in 0..W {
                    let i = idx3(x, y, z);
                    let em = block_light[i];
                    if em < 2 || open[i] != 0 {
                        continue;
                    }
                    let spill = em - 1;
                    if x > 0 && open[i - 1] != 0 && block_light[i - 1] < spill {
                        block_light[i - 1] = spill;
                    }
                    if x + 1 < W && open[i + 1] != 0 && block_light[i + 1] < spill {
                        block_light[i + 1] = spill;
                    }
                    if z > 0 && open[i - W] != 0 && block_light[i - W] < spill {
                        block_light[i - W] = spill;
                    }
                    if z + 1 < W && open[i + W] != 0 && block_light[i + W] < spill {
                        block_light[i + W] = spill;
                    }
                    if y > 0 && open[i - plane] != 0 && block_light[i - plane] < spill {
                        block_light[i - plane] = spill;
                    }
                    if y + 1 < height && open[i + plane] != 0 && block_light[i + plane] < spill {
                        block_light[i + plane] = spill;
                    }
                }
            }
        }
        flood_skylight_3d_with_buckets(open, block_light, W, height, buckets);
    }

    Some((min_y, height))
}

/// Light-grid opacity code for one pregen block state: `1` air-like, `2` water,
/// `3` foliage/cutout, `4` translucent glass/ice, `0` opaque.
///
/// Snow layers are thin `Transparent`/`Slab` overlays in the material LUT: their
/// real dampening is 0 and skylight passes straight through, so they must not
/// reset the sky column or attenuate it. Older synthetic/test classes may still
/// mark the layer `Opaque`; `snow_layer_mat` keeps those air-like too.
#[inline]
pub(super) fn pregen_skylight_open_code(
    class: BlockLodClass,
    is_water: bool,
    snow_layer_mat: Option<u16>,
) -> u8 {
    if class.mat_id == 0 || class.opacity == OpacityClass::Air {
        1
    } else if is_water {
        2
    } else if snow_layer_mat == Some(class.mat_id)
        || (class.opacity == OpacityClass::Transparent && class.shape == ShapeHint::Slab)
    {
        1
    } else if class.opacity == OpacityClass::Transparent {
        3
    } else if class.opacity == OpacityClass::Translucent {
        4
    } else {
        0
    }
}

/// Seeds direct vertical sky columns: open air preserves the current level,
/// water/foliage/translucent blocks lose one per block, and opaque blocks stop
/// the beam (`0`). Sideways spill from neighbouring columns is added by
/// [`flood_skylight_3d`].
pub(super) fn seed_vertical_skylight(open: &[u8], sky: &mut [u8], width: usize, height: usize) {
    debug_assert_eq!(open.len(), width * width * height);
    debug_assert_eq!(sky.len(), open.len());
    for z in 0..width {
        for x in 0..width {
            let mut cur = 15u8;
            for y in (0..height).rev() {
                let i = (y * width + z) * width + x;
                match open[i] {
                    1 => {
                        sky[i] = cur;
                    }
                    2 | 3 | 4 => {
                        cur = cur.saturating_sub(1);
                        sky[i] = cur;
                    }
                    _ => {
                        cur = 0;
                    }
                }
            }
        }
    }
}

/// Exact 16-bucket 3D BFS skylight propagation over an arbitrary `width × height ×
/// width` volume. Open cells only (`open != 0`); each step loses one level.
#[cfg(test)]
pub(super) fn flood_skylight_3d(open: &[u8], sky: &mut [u8], width: usize, height: usize) {
    let mut buckets: [Vec<(u8, u16, u8)>; 16] = Default::default();
    flood_skylight_3d_with_buckets(open, sky, width, height, &mut buckets);
}

pub(super) fn flood_skylight_3d_with_buckets(
    open: &[u8],
    sky: &mut [u8],
    width: usize,
    height: usize,
    buckets: &mut [Vec<(u8, u16, u8)>; 16],
) {
    debug_assert_eq!(open.len(), width * width * height);
    debug_assert_eq!(sky.len(), open.len());
    for b in buckets.iter_mut() {
        b.clear();
    }
    for y in 0..height {
        for z in 0..width {
            for x in 0..width {
                let i = (y * width + z) * width + x;
                let s = sky[i];
                if s < 2 || open[i] == 0 {
                    continue;
                }
                let next_s = s - 1;
                let needs_prop = (x > 0 && open[i - 1] != 0 && sky[i - 1] < next_s)
                    || (x + 1 < width && open[i + 1] != 0 && sky[i + 1] < next_s)
                    || (z > 0 && open[i - width] != 0 && sky[i - width] < next_s)
                    || (z + 1 < width && open[i + width] != 0 && sky[i + width] < next_s)
                    || (y > 0 && open[i - width * width] != 0 && sky[i - width * width] < next_s)
                    || (y + 1 < height
                        && open[i + width * width] != 0
                        && sky[i + width * width] < next_s);
                if needs_prop {
                    buckets[s as usize].push((x as u8, y as u16, z as u8));
                }
            }
        }
    }

    for level in (2..=15usize).rev() {
        let next_s = (level - 1) as u8;
        while let Some((xb, yb, zb)) = buckets[level].pop() {
            let x = xb as usize;
            let y = yb as usize;
            let z = zb as usize;
            let i = (y * width + z) * width + x;
            if sky[i] != level as u8 {
                continue;
            }
            let nbrs: [(usize, usize, usize, bool); 6] = [
                (x.wrapping_sub(1), y, z, x > 0),
                (x + 1, y, z, x + 1 < width),
                (x, y, z.wrapping_sub(1), z > 0),
                (x, y, z + 1, z + 1 < width),
                (x, y.wrapping_sub(1), z, y > 0),
                (x, y + 1, z, y + 1 < height),
            ];
            for (nx, ny, nz, ok) in nbrs {
                if !ok {
                    continue;
                }
                let ni = (ny * width + nz) * width + nx;
                if open[ni] == 0 {
                    continue;
                }
                if sky[ni] < next_s {
                    sky[ni] = next_s;
                    if next_s >= 2 {
                        buckets[next_s as usize].push((nx as u8, ny as u16, nz as u8));
                    }
                }
            }
        }
    }
}

/// Effective baked sky light for a non-air voxel. Opaque blocks inherit the
/// brightest 6-adjacent open-cell skylight (their own column is blocked).
/// Translucent glass/ice additionally take adjacent sunlit air/water light:
/// their baked models use self-lighting, so relying only on the attenuated
/// column value turned exposed ice walls black deep below a snow layer. Water
/// and foliage keep their own BFS light (crown interiors retain their shading).
#[inline]
pub(super) fn effective_non_air_sky(
    open: &[u8],
    sky: &[u8],
    width: usize,
    x: usize,
    y: usize,
    z: usize,
) -> u8 {
    let i = (y * width + z) * width + x;
    let code = open[i];
    let mut eff_sky = sky[i];
    // Water keeps depth attenuation; foliage keeps its own BFS shading from (a).
    if code == 2 || code == 3 || code == 1 {
        return eff_sky;
    }
    let opaque = code == 0;
    let plane = width * width;
    let height = open.len() / plane;
    // Opaque blocks inherit any open neighbour. Translucent ice/glass only
    // inherit *air or water* light, not the +1 internal step of an adjacent
    // translucent cell (which BFS already accounts for).
    let inherits = |neighbor: usize| {
        let ncode = open[neighbor];
        if opaque {
            ncode != 0
        } else {
            ncode == 1 || ncode == 2
        }
    };
    if x > 0 && inherits(i - 1) {
        eff_sky = eff_sky.max(sky[i - 1]);
    }
    if x + 1 < width && inherits(i + 1) {
        eff_sky = eff_sky.max(sky[i + 1]);
    }
    if z > 0 && inherits(i - width) {
        eff_sky = eff_sky.max(sky[i - width]);
    }
    if z + 1 < width && inherits(i + width) {
        eff_sky = eff_sky.max(sky[i + width]);
    }
    if y + 1 < height && inherits(i + plane) {
        eff_sky = eff_sky.max(sky[i + plane]);
    }
    if y > 0 && inherits(i - plane) {
        eff_sky = eff_sky.max(sky[i - plane]);
    }
    eff_sky
}

/// Converts one decorated real [`ProtoChunk`] inside the `6x6` grid (`gx, gz in 1..=4`)
/// into compact [`DenseSection`]s using the exact precomputed `96 x H x 96` 3D BFS skylight.
pub(super) fn proto_chunk_to_dense_sections_bfs(
    chunk: &ProtoChunk,
    gx: usize,
    gz: usize,
    min_y: i32,
    height: usize,
    open: &[u8],
    sky: &[u8],
    block_light: &[u8],
    ctx: &PregenContext,
) -> Vec<(i32, DenseSection)> {
    const W: usize = 6 * SECTION_SIZE;
    let section_count = height / SECTION_SIZE;
    let base_sy = min_y.div_euclid(SECTION_SIZE as i32);
    let biomes = chunk.biomes();
    let ox = gx * SECTION_SIZE;
    let oz = gz * SECTION_SIZE;

    #[inline(always)]
    fn idx3(x: usize, y: usize, z: usize) -> usize {
        (y * (6 * SECTION_SIZE) + z) * (6 * SECTION_SIZE) + x
    }

    let mut out = Vec::with_capacity(section_count);
    for sy_idx in 0..section_count {
        let Some(sec) = chunk.terrain.section(sy_idx) else {
            continue;
        };
        let biome_sec = biomes.section(sy_idx);
        let oy = sy_idx * SECTION_SIZE;
        let mut dense = DenseSection::empty();
        let mut any_non_air = false;

        for ly in 0..SECTION_SIZE {
            let y = oy + ly;
            let by_q = (ly >> 2) << 4;
            let ly_off = ly << 8;
            for lz in 0..SECTION_SIZE {
                let z = oz + lz;
                let bz_q = by_q | ((lz >> 2) << 2);
                let lz_off = ly_off | (lz << 4);
                for lx in 0..SECTION_SIZE {
                    let x = ox + lx;
                    let gi = idx3(x, y, z);
                    let state_id = sec.get(lz_off | lx).map_or(0, |s| s.0 as usize);
                    let class = ctx
                        .state_to_class
                        .get(state_id)
                        .copied()
                        .unwrap_or_default();

                    if class.mat_id == 0 || class.opacity == OpacityClass::Air {
                        let s = sky[gi];
                        let b = block_light[gi];
                        if s > 0 || b > 0 {
                            dense.set(lx, ly, lz, PackedVoxel::air_with_light(s, b));
                        }
                        continue;
                    }

                    any_non_air = true;
                    // Opaque blocks inherit the brightest adjacent open-cell skylight;
                    // foliage keeps its own BFS value so inner/lower canopy layers
                    // stay darker instead of flattening to the sunlit exterior.
                    let eff_sky = effective_non_air_sky(open, sky, W, x, y, z);
                    let eff_block = effective_non_air_sky(open, block_light, W, x, y, z)
                        .max(ctx.lut.emission_for_mat(class.mat_id));

                    let biome = biome_sec
                        .and_then(|bs| {
                            let raw = bs[bz_q | (lx >> 2)].0 as usize;
                            ctx.biome_map.get(raw).copied()
                        })
                        .unwrap_or(ctx.default_biome_id)
                        .min(511);

                    dense.set(
                        lx,
                        ly,
                        lz,
                        PackedVoxel::new(
                            u32::from(class.mat_id),
                            biome,
                            eff_sky,
                            eff_block,
                            class.opacity,
                            class.shape,
                        ),
                    );
                }
            }
        }

        if any_non_air {
            out.push((base_sy + sy_idx as i32, dense));
        }
    }
    out
}

