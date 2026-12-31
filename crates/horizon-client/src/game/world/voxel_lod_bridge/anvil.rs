use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use horizon_core::nbt::Tag;
use horizon_core::position::ChunkPos;
use horizon_voxel_lod::{DenseSection, OpacityClass, PackedVoxel, SECTION_SIZE, ShapeHint};
use horizon_world::region::RegionFile;

use super::materials::{BlockLodClass, MaterialLut};

/// Read-only throttled scanner for existing `region/r.*.mca` files in SP worlds.
pub(super) struct AnvilScanner {
    pub(super) pending_files: VecDeque<(i32, i32, PathBuf)>,
    pub(super) current: Option<OpenRegionCursor>,
    pub(super) regions_done: u64,
    pub(super) regions_total: u64,
}

pub(super) struct OpenRegionCursor {
    pub(super) rx: i32,
    pub(super) rz: i32,
    pub(super) file: RegionFile,
    pub(super) slot_idx: usize,
}

impl AnvilScanner {
    pub(super) fn discover(world_dir: &Path, center_chunk: (i32, i32)) -> Option<Self> {
        let candidates = [
            world_dir.join("region"),
            world_dir.join("dimensions/minecraft/overworld/region"),
        ];
        let mut region_dir = None;
        let mut files = Vec::new();
        for candidate in candidates {
            let Ok(entries) = std::fs::read_dir(&candidate) else {
                continue;
            };
            let mut found = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("mca") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some((rx, rz)) = parse_mca_coords(stem) else {
                    continue;
                };
                found.push((rx, rz, path));
            }
            if !found.is_empty() {
                region_dir = Some(candidate);
                files = found;
                break;
            }
        }
        let region_dir = region_dir?;
        if files.is_empty() {
            return None;
        }
        let crx = center_chunk.0.div_euclid(32);
        let crz = center_chunk.1.div_euclid(32);
        files.sort_by_key(|(rx, rz, _)| {
            let dx = (*rx - crx) as i64;
            let dz = (*rz - crz) as i64;
            (dx * dx + dz * dz, *rx, *rz)
        });
        let total = files.len() as u64;
        log::info!(
            "voxel-lod: discovered {total} Anvil region file(s) in {} for background ingest",
            region_dir.display()
        );
        Some(Self {
            pending_files: files.into(),
            current: None,
            regions_done: 0,
            regions_total: total,
        })
    }

    pub(super) fn recenter(&mut self, center_chunk: (i32, i32)) {
        if self.pending_files.is_empty() {
            return;
        }
        let crx = center_chunk.0.div_euclid(32);
        let crz = center_chunk.1.div_euclid(32);
        let mut files: Vec<_> = self.pending_files.drain(..).collect();
        files.sort_by_key(|(rx, rz, _)| {
            let dx = (*rx - crx) as i64;
            let dz = (*rz - crz) as i64;
            (dx * dx + dz * dz, *rx, *rz)
        });
        self.pending_files = files.into();
    }

    pub(super) fn is_finished(&self) -> bool {
        self.current.is_none() && self.pending_files.is_empty()
    }

    pub(super) fn next_chunk(
        &mut self,
        lut: &MaterialLut,
        already_ingested: &HashSet<(i32, i32)>,
        stop: &AtomicBool,
        clear_pending: &AtomicBool,
    ) -> Option<(i32, i32, Vec<(i32, DenseSection)>)> {
        loop {
            if stop.load(Ordering::Acquire) || clear_pending.load(Ordering::Acquire) {
                return None;
            }
            if self.current.is_none() {
                let (rx, rz, path) = self.pending_files.pop_front()?;
                match RegionFile::open(&path) {
                    Ok(file) => {
                        self.current = Some(OpenRegionCursor {
                            rx,
                            rz,
                            file,
                            slot_idx: 0,
                        });
                    }
                    Err(_) => {
                        self.regions_done = self.regions_done.saturating_add(1);
                        continue;
                    }
                }
            }

            let cur = self.current.as_mut()?;
            while cur.slot_idx < 1024 {
                if stop.load(Ordering::Acquire) || clear_pending.load(Ordering::Acquire) {
                    return None;
                }
                let slot = cur.slot_idx;
                cur.slot_idx += 1;
                // Iterate in 2x2 brick-grouped order so all 4 horizontal quadrants of each
                // 32x32 L0 brick are ingested together without checkerboard gaps.
                let brick_idx = slot >> 2;
                let quad = slot & 3;
                let bx = (brick_idx & 15) as i32;
                let bz = (brick_idx >> 4) as i32;
                let lx = (bx << 1) | ((quad & 1) as i32);
                let lz = (bz << 1) | (((quad >> 1) & 1) as i32);
                let cx = cur.rx * 32 + lx;
                let cz = cur.rz * 32 + lz;
                if already_ingested.contains(&(cx, cz)) {
                    continue;
                }
                let Ok(Some(root)) = cur.file.read_nbt(ChunkPos::new(cx, cz)) else {
                    continue;
                };
                let sections = decode_anvil_sections(&root.tag, lut);
                if !sections.is_empty() {
                    return Some((cx, cz, sections));
                }
            }

            // Finished this region file.
            self.current = None;
            self.regions_done = self.regions_done.saturating_add(1);
        }
    }
}

pub(super) fn parse_mca_coords(stem: &str) -> Option<(i32, i32)> {
    let mut parts = stem.split('.');
    if parts.next()? != "r" {
        return None;
    }
    let rx = parts.next()?.parse::<i32>().ok()?;
    let rz = parts.next()?.parse::<i32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((rx, rz))
}

/// Decodes `sections[*].block_states` from a chunk root NBT compound without
/// allocating a full gameplay `Chunk` or touching world state.
///
/// Traverses sections top-down carrying `above_sky` across `16x16x16` section
/// boundaries (matching [`extract_chunk_sections`]) so underwater seabeds at
/// `Y = 46..47`, single-palette deep-water sections, and sections with omitted
/// `"SkyLight"` stay properly attenuated instead of glowing at sky light `15`.
pub(super) fn decode_anvil_sections(root: &Tag, lut: &MaterialLut) -> Vec<(i32, DenseSection)> {
    static ZERO_LIGHT: [u8; 2048] = [0u8; 2048];

    #[inline]
    fn read_nibble(bytes: &[u8], idx: usize) -> u8 {
        let raw_b = bytes[idx >> 1];
        if (idx & 1) == 0 {
            raw_b & 0x0F
        } else {
            raw_b >> 4
        }
    }

    struct RawAnvilSection<'a> {
        sy: i32,
        tag: &'a Tag,
        sky_bytes: Option<&'a [u8]>,
        block_bytes: Option<&'a [u8]>,
        has_nonzero_sky: bool,
    }

    // Skip unfinished proto-chunks (`minecraft:terrain`, `minecraft:features`,
    // `minecraft:noise`, etc.) saved by the integrated server at the outer
    // ticket border: they lack final trees/decoration and/or baked skylight.
    if let Some(Tag::String(status)) = root.get("status").or_else(|| root.get("Status")) {
        let s = status.to_string_lossy();
        if !matches!(
            s.as_str(),
            "minecraft:full" | "full" | "postprocessed" | "mobs_spawned"
        ) {
            return Vec::new();
        }
    }

    let Some(Tag::List(sec_list)) = root.get("sections") else {
        return Vec::new();
    };
    let is_light_on = match root.get("isLightOn") {
        Some(Tag::Byte(b)) => *b != 0,
        _ => true,
    };

    let mut raw_sections = Vec::with_capacity(sec_list.len());
    for sec_tag in sec_list {
        let Some(Tag::Byte(sy_b)) = sec_tag.get("Y") else {
            continue;
        };
        let sky_bytes = match sec_tag.get("SkyLight") {
            Some(Tag::ByteArray(b)) if b.len() >= 2048 => Some(b.as_slice()),
            _ => None,
        };
        let block_bytes = match sec_tag.get("BlockLight") {
            Some(Tag::ByteArray(b)) if b.len() >= 2048 => Some(b.as_slice()),
            _ => None,
        };
        let has_nonzero_sky =
            sky_bytes.is_some_and(|b| b[..2048].iter().any(|&byte| byte != 0));
        raw_sections.push(RawAnvilSection {
            sy: i32::from(*sy_b),
            tag: sec_tag,
            sky_bytes,
            block_bytes,
            has_nonzero_sky,
        });
    }
    raw_sections.sort_by_key(|s| s.sy);

    let top_sky_sy = if is_light_on {
        raw_sections
            .iter()
            .rev()
            .find(|s| s.has_nonzero_sky)
            .map(|s| s.sy)
    } else {
        None
    };

    let mut above_sky = [15u8; SECTION_SIZE * SECTION_SIZE];
    let mut above_blk = [0u8; SECTION_SIZE * SECTION_SIZE];
    let mut in_water_col = [false; SECTION_SIZE * SECTION_SIZE];
    let mut out = Vec::with_capacity(raw_sections.len());

    for sec_idx in (0..raw_sections.len()).rev() {
        let sec = &raw_sections[sec_idx];
        let has_lit_sky = top_sky_sy.is_some_and(|top| sec.sy <= top);

        let update_air_or_skipped = |above_sky: &mut [u8; SECTION_SIZE * SECTION_SIZE],
                                     above_blk: &mut [u8; SECTION_SIZE * SECTION_SIZE],
                                     in_water_col: &mut [bool; SECTION_SIZE * SECTION_SIZE]| {
            if has_lit_sky && let Some(bytes) = sec.sky_bytes {
                for (col, slot) in above_sky.iter_mut().enumerate() {
                    *slot = read_nibble(bytes, col);
                }
            }
            if let Some(bbytes) = sec.block_bytes {
                for (col, slot) in above_blk.iter_mut().enumerate() {
                    *slot = read_nibble(bbytes, col);
                }
            } else {
                above_blk.fill(0);
            }
            in_water_col.fill(false);
        };

        let Some(bs) = sec.tag.get("block_states") else {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        };
        let Some(Tag::List(palette_tags)) = bs.get("palette") else {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        };
        if palette_tags.is_empty() {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        }
        let mut palette = Vec::with_capacity(palette_tags.len());
        let mut any_solid = false;
        for entry in palette_tags {
            let class = match entry {
                Tag::String(name) => {
                    let s = name.to_string_lossy();
                    lut.name_to_class.get(&s).copied().unwrap_or_default()
                }
                _ => match entry
                    .get("Name")
                    .or_else(|| entry.get("id"))
                    .or_else(|| entry.get(""))
                {
                    Some(Tag::String(name)) => {
                        let s = name.to_string_lossy();
                        let is_snowy = entry
                            .get("Properties")
                            .and_then(|p| p.get("snowy"))
                            .is_some_and(|v| match v {
                                Tag::String(sv) => sv.to_string_lossy() == "true",
                                _ => false,
                            });
                        if is_snowy && let Some(&sc) = lut.snowy_name_to_class.get(&s) {
                            sc
                        } else {
                            lut.name_to_class.get(&s).copied().unwrap_or_default()
                        }
                    }
                    _ => BlockLodClass::default(),
                },
            };
            if class.mat_id != 0 && class.opacity != OpacityClass::Air {
                any_solid = true;
            }
            palette.push(class);
        }
        if !any_solid {
            update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
            continue;
        }

        // Resolve dominant section biome from `biomes.palette[0]`, falling back to plains
        // (biome ID 0 is sorted alphabetically and can be badlands/desert).
        let section_biome = match sec
            .tag
            .get("biomes")
            .and_then(|b| b.get("palette"))
            .and_then(|p| match p {
                Tag::List(list) => list.first(),
                _ => None,
            }) {
            Some(Tag::String(name)) => {
                let s = name.to_string_lossy();
                lut.biome_name_to_id
                    .get(&s)
                    .copied()
                    .unwrap_or(lut.default_biome_id)
            }
            Some(other) => match other
                .get("Name")
                .or_else(|| other.get("id"))
                .or_else(|| other.get(""))
            {
                Some(Tag::String(name)) => {
                    let s = name.to_string_lossy();
                    lut.biome_name_to_id
                        .get(&s)
                        .copied()
                        .unwrap_or(lut.default_biome_id)
                }
                _ => lut.default_biome_id,
            },
            None => lut.default_biome_id,
        }
        .min(511);

        let (data_slice, bits, per_long, mask): (Option<&[i64]>, usize, usize, u64) =
            if palette.len() == 1 {
                (None, 0, 0, 0)
            } else {
                let Some(Tag::LongArray(data)) = bs.get("data") else {
                    update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
                    continue;
                };
                let bits = (usize::BITS - (palette.len() - 1).leading_zeros()).max(4) as usize;
                let per_long = 64 / bits;
                if per_long == 0 {
                    update_air_or_skipped(&mut above_sky, &mut above_blk, &mut in_water_col);
                    continue;
                }
                let mask = (1u64 << bits) - 1;
                (Some(data.as_slice()), bits, per_long, mask)
            };

        let decode_class = |idx: usize| -> BlockLodClass {
            let Some(data) = data_slice else {
                return palette[0];
            };
            let long_idx = idx / per_long;
            let bit_off = (idx % per_long) * bits;
            let Some(&raw_long) = data.get(long_idx) else {
                return BlockLodClass::default();
            };
            let pal_idx = ((raw_long as u64 >> bit_off) & mask) as usize;
            palette.get(pal_idx).copied().unwrap_or_default()
        };

        let mut dense = DenseSection::empty();
        let mut any_non_air = false;

        if has_lit_sky {
            let bytes = sec.sky_bytes.unwrap_or(&ZERO_LIGHT);
            let below_sky_bytes = if sec_idx > 0 && raw_sections[sec_idx - 1].sy == sec.sy - 1 {
                Some(raw_sections[sec_idx - 1].sky_bytes.unwrap_or(&ZERO_LIGHT))
            } else {
                None
            };
            let below_blk_bytes = if sec_idx > 0 && raw_sections[sec_idx - 1].sy == sec.sy - 1 {
                raw_sections[sec_idx - 1].block_bytes
            } else {
                None
            };
            let mut next_above_sky = [0u8; SECTION_SIZE * SECTION_SIZE];
            let mut next_above_blk = [0u8; SECTION_SIZE * SECTION_SIZE];

            for ly in (0..SECTION_SIZE).rev() {
                for lz in 0..SECTION_SIZE {
                    for lx in 0..SECTION_SIZE {
                        let col = (lz << 4) | lx;
                        let idx = (ly << 8) | col;
                        let c = decode_class(idx);
                        let self_sky = read_nibble(bytes, idx);
                        let self_blk = sec.block_bytes.map_or(0, |bb| read_nibble(bb, idx));
                        if ly == 0 {
                            next_above_sky[col] = self_sky;
                            next_above_blk[col] = self_blk;
                            in_water_col[col] =
                                c.mat_id != 0 && lut.is_water_mat(u32::from(c.mat_id));
                        }
                        if c.mat_id == 0 || c.opacity == OpacityClass::Air {
                            if self_sky != 0 || self_blk != 0 {
                                dense.set(
                                    lx,
                                    ly,
                                    lz,
                                    PackedVoxel::air_with_light(self_sky, self_blk),
                                );
                            }
                            continue;
                        }
                        any_non_air = true;
                        let mut eff_sky = self_sky;
                        let mut eff_blk = if c.is_lava { 15 } else { self_blk };
                        if eff_sky == 0 {
                            let mut nbr_sky = 0u8;
                            if lx > 0 {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx - 1));
                            }
                            if lx + 1 < SECTION_SIZE {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx + 1));
                            }
                            if lz > 0 {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx - SECTION_SIZE));
                            }
                            if lz + 1 < SECTION_SIZE {
                                nbr_sky = nbr_sky.max(read_nibble(bytes, idx + SECTION_SIZE));
                            }
                            if ly > 0 {
                                nbr_sky = nbr_sky
                                    .max(read_nibble(bytes, idx - SECTION_SIZE * SECTION_SIZE));
                            } else if let Some(bb) = below_sky_bytes {
                                nbr_sky = nbr_sky.max(read_nibble(bb, (15 << 8) | col));
                            }
                            if ly + 1 < SECTION_SIZE {
                                nbr_sky = nbr_sky
                                    .max(read_nibble(bytes, idx + SECTION_SIZE * SECTION_SIZE));
                            } else {
                                nbr_sky = nbr_sky.max(above_sky[col]);
                            }
                            eff_sky = nbr_sky;
                        }
                        if eff_blk == 0
                            && let Some(bbytes) = sec.block_bytes
                        {
                            let mut nbr_blk = 0u8;
                            if lx > 0 {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx - 1));
                            }
                            if lx + 1 < SECTION_SIZE {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx + 1));
                            }
                            if lz > 0 {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx - SECTION_SIZE));
                            }
                            if lz + 1 < SECTION_SIZE {
                                nbr_blk = nbr_blk.max(read_nibble(bbytes, idx + SECTION_SIZE));
                            }
                            if ly > 0 {
                                nbr_blk = nbr_blk
                                    .max(read_nibble(bbytes, idx - SECTION_SIZE * SECTION_SIZE));
                            } else if let Some(bb) = below_blk_bytes {
                                nbr_blk = nbr_blk.max(read_nibble(bb, (15 << 8) | col));
                            }
                            if ly + 1 < SECTION_SIZE {
                                nbr_blk = nbr_blk
                                    .max(read_nibble(bbytes, idx + SECTION_SIZE * SECTION_SIZE));
                            } else {
                                nbr_blk = nbr_blk.max(above_blk[col]);
                            }
                            eff_blk = nbr_blk;
                        }
                        dense.set(
                            lx,
                            ly,
                            lz,
                            PackedVoxel::new(
                                u32::from(c.mat_id),
                                section_biome,
                                eff_sky,
                                eff_blk,
                                c.opacity,
                                c.shape,
                            ),
                        );
                    }
                }
            }
            above_sky = next_above_sky;
            above_blk = next_above_blk;
        } else {
            // Unlit proto-chunk (`isLightOn == 0` / no stored `SkyLight`) or section
            // above `top_sky_sy`: propagate `above_sky` top-down with water/leaf
            // attenuation and opaque occlusion.
            for ly in (0..SECTION_SIZE).rev() {
                for lz in 0..SECTION_SIZE {
                    for lx in 0..SECTION_SIZE {
                        let col = (lz << 4) | lx;
                        let idx = (ly << 8) | col;
                        let c = decode_class(idx);
                        let incoming = above_sky[col];
                        let self_blk = sec.block_bytes.map_or(0, |bb| read_nibble(bb, idx));
                        if c.mat_id == 0 || c.opacity == OpacityClass::Air {
                            in_water_col[col] = false;
                            if incoming != 0 || self_blk != 0 {
                                dense.set(
                                    lx,
                                    ly,
                                    lz,
                                    PackedVoxel::air_with_light(incoming, self_blk),
                                );
                            }
                            continue;
                        }
                        any_non_air = true;
                        let (eff_sky, next_col_sky) = if lut.is_water_mat(u32::from(c.mat_id)) {
                            in_water_col[col] = true;
                            let s = incoming.saturating_sub(1);
                            (s, s)
                        } else if c.opacity == OpacityClass::Translucent {
                            let s = incoming.saturating_sub(1);
                            (s, s)
                        } else if c.opacity == OpacityClass::Transparent {
                            if in_water_col[col] {
                                let s = incoming.saturating_sub(1);
                                (s, s)
                            } else if c.shape == ShapeHint::FullCube {
                                (incoming, incoming.saturating_sub(1))
                            } else {
                                (incoming, incoming)
                            }
                        } else {
                            in_water_col[col] = false;
                            (incoming, 0)
                        };
                        above_sky[col] = next_col_sky;
                        let eff_blk = if c.is_lava { 15 } else { self_blk };
                        dense.set(
                            lx,
                            ly,
                            lz,
                            PackedVoxel::new(
                                u32::from(c.mat_id),
                                section_biome,
                                eff_sky,
                                eff_blk,
                                c.opacity,
                                c.shape,
                            ),
                        );
                    }
                }
            }
            above_blk.fill(0);
        }

        if any_non_air {
            out.push((sec.sy, dense));
        }
    }

    out.reverse();
    out
}

