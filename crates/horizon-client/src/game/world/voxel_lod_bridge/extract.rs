use horizon_voxel_lod::{DenseSection, OpacityClass, PackedVoxel, SECTION_SIZE};

use super::materials::BlockLodClass;

pub(super) fn extract_chunk_sections(
    chunk: &horizon_client::chunk::Chunk,
    bottom_section_y: i32,
    classes: &[BlockLodClass],
) -> Vec<(i32, DenseSection)> {
    let mut above_sky = [15u8; SECTION_SIZE * SECTION_SIZE];
    let mut section_has_sky = vec![false; chunk.sections.len()];
    for (sy_idx, section) in chunk.sections.iter().enumerate() {
        let mut any_sky = false;
        for idx in 0..(SECTION_SIZE * SECTION_SIZE * SECTION_SIZE) {
            if (section.light.get(idx) >> 4) != 0 {
                any_sky = true;
                break;
            }
        }
        section_has_sky[sy_idx] = any_sky;
    }

    let top_sky = section_has_sky.iter().rposition(|&has| has);
    let mut out = Vec::with_capacity(chunk.sections.len());

    for (sy_idx, section) in chunk.sections.iter().enumerate().rev() {
        let use_section_sky = section_has_sky[sy_idx] && top_sky.is_some_and(|top| sy_idx <= top);
        let mut dense = DenseSection::empty();
        let mut any_non_air = false;
        let mut next_above = [15u8; SECTION_SIZE * SECTION_SIZE];

        for ly in (0..SECTION_SIZE).rev() {
            for lz in 0..SECTION_SIZE {
                for lx in 0..SECTION_SIZE {
                    let col = (lz << 4) | lx;
                    let idx = (ly << 8) | col;
                    let state = section.blocks.get(idx) as usize;
                    let class = classes.get(state).copied().unwrap_or_default();
                    let raw_light = section.light.get(idx);
                    let block_light = raw_light & 0x0F;
                    let sky_light = if use_section_sky {
                        raw_light >> 4
                    } else {
                        above_sky[col]
                    };
                    if ly == 0 {
                        next_above[col] = sky_light;
                    }
                    if class.mat_id == 0 || class.opacity == OpacityClass::Air {
                        if sky_light != 0 || block_light != 0 {
                            dense.set(
                                lx,
                                ly,
                                lz,
                                PackedVoxel::air_with_light(sky_light, block_light),
                            );
                        }
                        continue;
                    }
                    any_non_air = true;
                    // Opaque blocks in Minecraft store 0 light (light lives in adjacent air).
                    // Propagate the brightest adjacent air/column skylight into non-air voxels
                    // so cliffs, trunks, red mushrooms, mountains, and seabed stay properly lit
                    // after surface-shell stripping removes side/interior air voxels.
                    let (mut eff_sky, mut eff_blk) = (sky_light, block_light);
                    if eff_sky == 0 || eff_blk == 0 {
                        let mut nbr_sky = 0u8;
                        let mut nbr_blk = 0u8;
                        if lx > 0 {
                            let l = section.light.get(idx - 1);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if lx + 1 < SECTION_SIZE {
                            let l = section.light.get(idx + 1);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if lz > 0 {
                            let l = section.light.get(idx - SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if lz + 1 < SECTION_SIZE {
                            let l = section.light.get(idx + SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if ly > 0 {
                            let l = section.light.get(idx - SECTION_SIZE * SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        }
                        if ly + 1 < SECTION_SIZE {
                            let l = section.light.get(idx + SECTION_SIZE * SECTION_SIZE);
                            nbr_sky = nbr_sky.max(l >> 4);
                            nbr_blk = nbr_blk.max(l & 0x0F);
                        } else {
                            // Top row of section (`ly == 15`) directly touches `ly == 0`
                            // of the section above, whose skylight is `above_sky[col]`.
                            nbr_sky = nbr_sky.max(above_sky[col]);
                        }
                        if eff_sky == 0 {
                            eff_sky = if use_section_sky {
                                nbr_sky
                            } else {
                                nbr_sky.max(above_sky[col])
                            };
                        }
                        if eff_blk == 0 {
                            eff_blk = nbr_blk;
                        }
                    }
                    let biome = section.biome_at_block(idx).min(511) as u16;
                    dense.set(
                        lx,
                        ly,
                        lz,
                        PackedVoxel::new(
                            u32::from(class.mat_id),
                            biome,
                            eff_sky,
                            eff_blk,
                            class.opacity,
                            class.shape,
                        ),
                    );
                }
            }
        }
        above_sky = next_above;
        if any_non_air {
            out.push((bottom_section_y + sy_idx as i32, dense));
        }
    }
    out.reverse();
    out
}

