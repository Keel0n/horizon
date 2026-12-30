//! Blend the biomes already present in surface and cave summaries. A tile
//! knows one column beyond each edge. Extend that column for wider kernels
//! rather than loading more chunks or drawing a hard line at the boundary.
use super::{CELLS, EdgeColumn, Span, TileKey, Tint};
use crate::biome::Biomes;

const SIDE: usize = CELLS + 2;
#[derive(Clone, Copy)]
struct Sample {
    tint: Tint,
    biome: u16,
    band: i16,
    rgb: u32,
}
pub(super) struct TileTints<'a> {
    radius: u8,
    origin: [i32; 2],
    stride: i32,
    grid: [&'a [Span]; SIDE * SIDE],
    cached: [Option<Sample>; CELLS * CELLS],
}
impl<'a> TileTints<'a> {
    pub fn new(
        key: TileKey,
        columns: &[&'a [Span]],
        edges: &[Vec<EdgeColumn<'a>>; 4],
        blend: u8,
    ) -> Self {
        let [ox, _, oz] = key.origin();
        let stride = 1 << key.level;
        let radius = (i32::from(blend.min(7)) / stride) as u8;
        let mut grid = [&[][..]; SIDE * SIDE];
        if radius > 0 {
            for (z, row) in columns.as_chunks::<CELLS>().0.iter().enumerate() {
                let start = (z + 1) * SIDE + 1;
                grid[start..start + CELLS].copy_from_slice(row);
            }
            for (side, columns) in edges.iter().enumerate() {
                for col in columns.iter().filter(|col| !col.unknown) {
                    // At a mixed-resolution edge, sample the cell centre.
                    for k in col.start / stride..(col.end + stride - 1) / stride {
                        let centre = k * stride + stride / 2;
                        if !(0..CELLS as i32).contains(&k)
                            || !(col.start..col.end).contains(&centre)
                        {
                            continue;
                        }
                        let along = k as usize + 1;
                        grid[match side {
                            0 => along * SIDE,
                            1 => along * SIDE + SIDE - 1,
                            2 => along,
                            _ => (SIDE - 1) * SIDE + along,
                        }] = col.spans;
                    }
                }
            }
        }
        Self {
            radius,
            origin: [ox, oz],
            stride,
            grid,
            cached: [None; CELLS * CELLS],
        }
    }

    pub fn resolve(&mut self, tint: Tint, span: &Span, at: [i32; 2], biomes: &Biomes) -> u32 {
        let color = |id, x, z| match tint {
            Tint::Water => biomes.get(id).water,
            Tint::Foliage => biomes.get(id).foliage,
            Tint::Dry => biomes.get(id).dry_foliage,
            Tint::Grass => biomes.grass(id, f64::from(x), f64::from(z)),
            Tint::None => 0xffffff,
            Tint::Constant(c) => c,
        };
        if matches!(tint, Tint::None | Tint::Constant(_))
            || self.radius == 0
            // Neighbour probes are outside the tile. Gap probes use the
            // origin, which is a real cell centre only at block scale.
            || at[0] < self.origin[0] + self.stride / 2
        {
            return color(span.biome, at[0], at[1]);
        }
        let x = (at[0] - self.origin[0]) / self.stride;
        let z = (at[1] - self.origin[1]) / self.stride;
        let band = span.max.saturating_sub(1) >> 2;
        let i = z as usize * CELLS + x as usize;
        if let Some(hit) = self.cached[i]
            && hit.biome == span.biome
            && hit.tint == tint
            && hit.band == band
        {
            return hit.rgb;
        }
        let rgb = self.average([x, z], span.biome, band, |id, dx, dz| {
            color(id, at[0] + dx * self.stride, at[1] + dz * self.stride)
        });
        self.cached[i] = Some(Sample {
            tint,
            biome: span.biome,
            band,
            rgb,
        });
        rgb
    }

    fn average(
        &self,
        [x, z]: [i32; 2],
        biome: u16,
        band: i16,
        mut color: impl FnMut(u16, i32, i32) -> u32,
    ) -> u32 {
        let r = i32::from(self.radius);
        let coord = |n: i32| (n + 1).clamp(0, SIDE as i32 - 1) as usize;
        // Use the same height band. A deep cave must not colour a
        // tree above it, nor a canopy change an underground lake.
        let sample = |x: usize, z: usize| {
            self.grid[z * SIDE + x]
                .iter()
                .rev()
                .find(|s| s.min >> 2 <= band && (s.max.saturating_sub(1) >> 2) >= band)
                .map(|s| s.biome)
        };
        let mut sum = [0u32; 3];
        for dz in -r..=r {
            let row = coord(z + dz);
            for dx in -r..=r {
                let col = coord(x + dx);
                let id = if (row == 0 || row == SIDE - 1) && (col == 0 || col == SIDE - 1) {
                    // No diagonal tile is available. Continue a straight
                    // biome boundary when one halo agrees with our corner.
                    let cx = col.clamp(1, CELLS);
                    let cz = row.clamp(1, CELLS);
                    let corner = sample(cx, cz).unwrap_or(biome);
                    match (sample(col, cz), sample(cx, row)) {
                        (Some(a), Some(b)) if a == b || b == corner => a,
                        (Some(a), Some(b)) if a == corner => b,
                        (Some(a), None) | (None, Some(a)) => a,
                        _ => corner,
                    }
                } else {
                    sample(col, row).unwrap_or(biome)
                };
                let c = color(id, dx, dz);
                sum[0] += c >> 16 & 255;
                sum[1] += c >> 8 & 255;
                sum[2] += c & 255;
            }
        }
        let n = (2 * r + 1).pow(2) as u32;
        ((sum[0] / n) << 16) | ((sum[1] / n) << 8) | (sum[2] / n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_world::registry::BlockStateId;

    #[test]
    fn water_uses_the_cell_centre_across_a_finer_edge_after_a_material_probe() {
        let biomes = Biomes::from_jsons(&[
            (
                "minecraft:plains",
                serde_json::json!({"effects":{"water_color": 0x00ff00}}),
            ),
            (
                "minecraft:river",
                serde_json::json!({"effects":{"water_color": 0x0000ff}}),
            ),
        ]);
        let plain = [Span {
            min: 62,
            max: 63,
            state: BlockStateId(1),
            biome: biomes.id("minecraft:plains"),
            light: 240,
        }];
        let river = [Span {
            biome: biomes.id("minecraft:river"),
            ..plain[0]
        }];
        let key = TileKey {
            x: -1,
            z: -1,
            level: 1,
        };
        let columns = [&plain[..]; CELLS * CELLS];
        // Each two-block cell meets two one-block columns. The second
        // column covers its centre, including at the north-west corner.
        let mut edges = std::array::from_fn(|_| vec![]);
        for start in 0..32 {
            edges[0].push(EdgeColumn {
                start,
                end: start + 1,
                spans: if start % 2 == 0 { &plain } else { &river },
                unknown: false,
            });
        }
        let mut tints = TileTints::new(key, &columns, &edges, 3);
        let mut water = |at| tints.resolve(Tint::Water, &plain[0], at, &biomes);
        assert_eq!(water([-33, -32]), 0x00ff00);
        assert_eq!(water([-32, -32]), 0x00ff00);
        // Three blocks reach one whole cell. Three of nine samples are river.
        assert_eq!(water([-31, -31]), 0x00aa55);
        assert_eq!(water([-29, -31]), 0x00ff00);
    }

    #[test]
    fn straight_biome_edge_keeps_the_same_gradient_through_both_tile_corners() {
        let land = [Span {
            min: 60,
            max: 64,
            state: BlockStateId(1),
            biome: 1,
            light: 240,
        }];
        let river = [Span {
            biome: 2,
            ..land[0]
        }];
        let key = TileKey {
            x: -1,
            z: -1,
            level: 0,
        };
        for side in 0..4 {
            let columns = [&land[..]; CELLS * CELLS];
            let edges = std::array::from_fn(|i| {
                vec![EdgeColumn {
                    start: 0,
                    end: 16,
                    spans: if side == i { &river } else { &land },
                    unknown: false,
                }]
            });
            let tints = TileTints::new(key, &columns, &edges, 2);
            for along in [0, 1, 7, 14, 15] {
                for (distance, expected) in [(0, 102), (1, 51), (2, 0)] {
                    let across = if side % 2 == 0 {
                        distance
                    } else {
                        15 - distance
                    };
                    let cell = if side < 2 {
                        [across, along]
                    } else {
                        [along, across]
                    };
                    assert_eq!(
                        tints.average(cell, 1, 15, |id, _, _| if id == 2 { 255 } else { 0 }),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn shore_blends_across_a_loaded_tile_edge_but_not_with_a_cave_or_pending_tile() {
        let land = [Span {
            min: 62,
            max: 63,
            state: BlockStateId(1),
            biome: 1,
            light: 240,
        }];
        let river = [Span {
            biome: 2,
            ..land[0]
        }];
        let cave = [Span {
            min: -32,
            max: -31,
            ..river[0]
        }];
        let key = TileKey {
            x: -1,
            z: 0,
            level: 0,
        };
        let mut columns = [&land[..]; CELLS * CELLS];
        columns[7 * CELLS + 14] = &cave;
        let mut edges: [Vec<EdgeColumn<'_>>; 4] = std::array::from_fn(|_| vec![]);
        edges[1].push(EdgeColumn {
            start: 0,
            end: 16,
            spans: &river,
            unknown: false,
        });
        let check = |t: TileTints<'_>, x| {
            t.average([x, 7], 1, 62 >> 2, |id, _, _| {
                if id == 1 { 0x00ff00 } else { 0x0000ff }
            })
        };
        assert_eq!(
            check(TileTints::new(key, &columns, &edges, 2), 15),
            0x009966
        );
        assert_eq!(
            check(TileTints::new(key, &columns, &edges, 2), 14),
            0x00cc33
        );
        assert_eq!(
            check(TileTints::new(key, &columns, &edges, 0), 15),
            0x00ff00
        );
        edges[1][0].unknown = true;
        assert_eq!(
            check(TileTints::new(key, &columns, &edges, 2), 15),
            0x00ff00
        );
    }
}
