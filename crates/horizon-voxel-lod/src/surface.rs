//! Surface-shell extraction filter for `16^3` chunk sections.
//!
//! Strips fully buried opaque solid interior voxels before they enter `L0` bricks
//! while preserving every block exposed to air, transparent cutouts, water, or
//! section borders (so adjacent section faces can never disappear).

use crate::ingest::{DenseSection, SECTION_SIZE, SectionInput};
use crate::voxel::PackedVoxel;

/// Compression telemetry accumulated by [`extract_surface_shell`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceFilterStats {
    /// Total non-air voxels examined before filtering.
    pub total_non_air: u64,
    /// Non-air voxels retained after stripping buried interiors.
    pub kept_surface: u64,
}

impl SurfaceFilterStats {
    /// Number of buried interior voxels stripped.
    #[inline]
    pub const fn stripped(&self) -> u64 {
        self.total_non_air.saturating_sub(self.kept_surface)
    }

    /// Percentage of non-air voxels retained (`0.0..=100.0`).
    #[inline]
    pub fn kept_pct(&self) -> f32 {
        if self.total_non_air == 0 {
            return 0.0;
        }
        (self.kept_surface as f64 / self.total_non_air as f64 * 100.0) as f32
    }

    /// Adds counts from `other` into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.total_non_air = self.total_non_air.saturating_add(other.total_non_air);
        self.kept_surface = self.kept_surface.saturating_add(other.kept_surface);
    }
}

/// Filters a `16^3` section down to its visible surface shell.
///
/// - Preserves all section border voxels (`x/y/z` in `{0, 15}`) conservatively.
/// - Preserves all non-opaque voxels (leaves, cross vegetation, water, glass, air light).
/// - Strips interior opaque solid voxels surrounded on all 6 sides by opaque solid blocks.
pub fn extract_surface_shell<S: SectionInput + ?Sized>(
    section: &S,
) -> (DenseSection, SurfaceFilterStats) {
    extract_surface_shell_with_lava(section, |_| false)
}

/// Like [`extract_surface_shell`], additionally treating voxels matched by `is_lava`
/// as both preserved themselves (lava surface) and shielding solid blocks directly
/// beneath them when no air, water, or transparent block touches the solid block.
pub fn extract_surface_shell_with_lava<S, F>(
    section: &S,
    is_lava: F,
) -> (DenseSection, SurfaceFilterStats)
where
    S: SectionInput + ?Sized,
    F: Fn(PackedVoxel) -> bool,
{
    let mut raw = DenseSection::empty();
    let mut out = DenseSection::empty();
    let mut stats = SurfaceFilterStats::default();

    for y in 0..SECTION_SIZE {
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                raw.set(x, y, z, section.get_voxel(x, y, z));
            }
        }
    }

    let last = SECTION_SIZE - 1;
    for y in 0..SECTION_SIZE {
        let on_y_border = y == 0 || y == last;
        for z in 0..SECTION_SIZE {
            let on_yz_border = on_y_border || z == 0 || z == last;
            for x in 0..SECTION_SIZE {
                let v = raw.get(x, y, z);
                if v.is_air() {
                    out.set(x, y, z, v);
                    continue;
                }

                stats.total_non_air += 1;

                // Keep all border voxels conservatively so neighbor section faces never vanish.
                if on_yz_border || x == 0 || x == last {
                    out.set(x, y, z, v);
                    stats.kept_surface += 1;
                    continue;
                }

                // Always keep non-opaque blocks (water, glass, leaves, flowers, tall grass, etc.)
                // and lava blocks themselves.
                if !v.is_opaque() || is_lava(v) {
                    out.set(x, y, z, v);
                    stats.kept_surface += 1;
                    continue;
                }

                // Strip interior opaque solid blocks only when all 6 face neighbors are
                // opaque solid blocks or lava.
                let buried = shields_opaque(raw.get(x - 1, y, z), &is_lava)
                    && shields_opaque(raw.get(x + 1, y, z), &is_lava)
                    && shields_opaque(raw.get(x, y - 1, z), &is_lava)
                    && shields_opaque(raw.get(x, y + 1, z), &is_lava)
                    && shields_opaque(raw.get(x, y, z - 1), &is_lava)
                    && shields_opaque(raw.get(x, y, z + 1), &is_lava);

                if buried {
                    out.set(x, y, z, PackedVoxel::AIR);
                } else {
                    out.set(x, y, z, v);
                    stats.kept_surface += 1;
                }
            }
        }
    }

    (out, stats)
}

#[inline]
fn shields_opaque<F: Fn(PackedVoxel) -> bool>(neighbor: PackedVoxel, is_lava: &F) -> bool {
    neighbor.is_opaque() || is_lava(neighbor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::{OpacityClass, ShapeHint};

    fn stone() -> PackedVoxel {
        PackedVoxel::new(1, 0, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    fn water() -> PackedVoxel {
        PackedVoxel::new(2, 0, 12, 0, OpacityClass::Translucent, ShapeHint::FullCube)
    }

    fn lava() -> PackedVoxel {
        PackedVoxel::new(3, 0, 15, 15, OpacityClass::Translucent, ShapeHint::FullCube)
    }

    fn leaves() -> PackedVoxel {
        PackedVoxel::new(4, 0, 10, 0, OpacityClass::Transparent, ShapeHint::FullCube)
    }

    fn flower() -> PackedVoxel {
        PackedVoxel::new(5, 0, 15, 0, OpacityClass::Transparent, ShapeHint::Cross)
    }

    fn tall_grass() -> PackedVoxel {
        PackedVoxel::new(6, 0, 15, 0, OpacityClass::Transparent, ShapeHint::Cross)
    }

    fn sapling() -> PackedVoxel {
        PackedVoxel::new(7, 0, 15, 0, OpacityClass::Transparent, ShapeHint::Cross)
    }

    fn log() -> PackedVoxel {
        PackedVoxel::new(8, 0, 14, 0, OpacityClass::Opaque, ShapeHint::FullCube)
    }

    #[test]
    fn solid_cube_strips_all_14_cubed_interior_voxels() {
        let full = DenseSection::filled(stone());
        let (shell, stats) = extract_surface_shell(&full);

        assert_eq!(stats.total_non_air, 16 * 16 * 16);
        assert_eq!(stats.stripped(), 14 * 14 * 14);
        assert_eq!(stats.kept_surface, 1352);

        let expected_pct = 1352.0_f32 / 4096.0_f32 * 100.0_f32;
        assert!((stats.kept_pct() - expected_pct).abs() < 0.01);

        // Verify exact interior is air and exact border is retained.
        for y in 0..SECTION_SIZE {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    let is_border = x == 0 || x == 15 || y == 0 || y == 15 || z == 0 || z == 15;
                    if is_border {
                        assert_eq!(shell.get(x, y, z), stone());
                    } else {
                        assert!(shell.get(x, y, z).is_air());
                    }
                }
            }
        }
    }

    #[test]
    fn ocean_water_and_seabed_are_preserved() {
        let mut sec = DenseSection::empty();
        // Solid seabed layers y=0..=5, water y=6..=10, air y=11..=15.
        for y in 0..=5 {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    sec.set(x, y, z, stone());
                }
            }
        }
        for y in 6..=10 {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    sec.set(x, y, z, water());
                }
            }
        }

        let (shell, stats) = extract_surface_shell(&sec);
        assert!(stats.stripped() > 0);

        // Entire water column and top seabed layer (y=5) must remain intact.
        for z in 1..15 {
            for x in 1..15 {
                assert_eq!(shell.get(x, 5, z), stone(), "seabed under water stripped");
                for y in 6..=10 {
                    assert_eq!(shell.get(x, y, z), water(), "water voxel stripped");
                }
                // Deep interior seabed (y=1..=4) should be stripped.
                for y in 1..=4 {
                    assert!(shell.get(x, y, z).is_air(), "buried seabed kept");
                }
            }
        }
    }

    #[test]
    fn lava_pool_surface_preserved_and_solid_beneath_stripped() {
        let mut sec = DenseSection::filled(stone());
        // Lava surface at y=10..=11 in the interior, air above at y=12..=15.
        for y in 12..SECTION_SIZE {
            for z in 0..SECTION_SIZE {
                for x in 0..SECTION_SIZE {
                    sec.set(x, y, z, PackedVoxel::AIR);
                }
            }
        }
        for y in 10..=11 {
            for z in 1..15 {
                for x in 1..15 {
                    sec.set(x, y, z, lava());
                }
            }
        }

        let (shell, _stats) = extract_surface_shell_with_lava(&sec, |v| v.block_id() == 3);

        for z in 2..14 {
            for x in 2..14 {
                assert_eq!(shell.get(x, 11, z), lava(), "lava surface stripped");
                assert_eq!(shell.get(x, 10, z), lava(), "lava pool stripped");
                assert!(
                    shell.get(x, 9, z).is_air(),
                    "solid directly beneath lava pool should be stripped"
                );
            }
        }
    }

    #[test]
    fn trees_and_cross_vegetation_are_preserved() {
        let mut sec = DenseSection::empty();
        // Ground at y=0, trunk at x=8,z=8 y=1..=6, canopy of leaves around y=5..=8.
        for z in 0..SECTION_SIZE {
            for x in 0..SECTION_SIZE {
                sec.set(x, 0, z, stone());
            }
        }
        for y in 1..=6 {
            sec.set(8, y, 8, log());
        }
        for y in 5..=8 {
            for z in 6..=10 {
                for x in 6..=10 {
                    if sec.get(x, y, z).is_air() {
                        sec.set(x, y, z, leaves());
                    }
                }
            }
        }
        sec.set(3, 1, 3, flower());
        sec.set(4, 1, 3, tall_grass());
        sec.set(5, 1, 3, sapling());

        let (shell, stats) = extract_surface_shell(&sec);
        assert_eq!(stats.stripped(), 0, "exposed tree/vegetation stripped");
        assert_eq!(stats.kept_surface, stats.total_non_air);

        for y in 1..=6 {
            assert_eq!(shell.get(8, y, 8), log());
        }
        for y in 5..=8 {
            for z in 6..=10 {
                for x in 6..=10 {
                    if !(x == 8 && z == 8 && y <= 6) {
                        assert_eq!(shell.get(x, y, z), leaves());
                    }
                }
            }
        }
        assert_eq!(shell.get(3, 1, 3), flower());
        assert_eq!(shell.get(4, 1, 3), tall_grass());
        assert_eq!(shell.get(5, 1, 3), sapling());
    }
}
