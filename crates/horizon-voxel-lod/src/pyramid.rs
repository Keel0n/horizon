//! 3D opacity-weighted `2x2x2` mip downsampler for the brick pyramid.

use crate::brick::Brick32;
use crate::coords::BRICK_SIZE;
use crate::voxel::{OpacityClass, PackedVoxel, ShapeHint};

/// Downsamples up to 8 child bricks at level `L` into one parent brick at level `L + 1`.
///
/// Child bricks are ordered by `(oy << 2) | (oz << 1) | ox` matching
/// [`crate::BrickKey::children`]. Missing (`None`) children are treated as absent
/// air so they never darken light averages in adjacent populated bricks.
///
/// Rules for each `2x2x2` cell:
/// - **Solid preservation:** picks the highest-opacity non-air voxel (breaking ties
///   by frequency, then lowest `block_id` for complete determinism).
/// - **Cave/air preservation:** becomes air only when all 8 children are air.
/// - **Lighting:** averages `sky_light` and `block_light` across non-opaque
///   (air/transparent) present children when available; otherwise takes the max
///   across all present children so tunnels, overhangs, and foliage never go black.
/// - **Biome:** picks the mode among non-air children, breaking ties by the winning
///   voxel's biome and then lowest `biome_id`.
pub fn downsample_2x2x2(children: [Option<&Brick32>; 8]) -> Brick32 {
    if children.iter().all(|c| c.is_none()) {
        return Brick32::empty();
    }

    let mut out = Brick32::empty();

    for py in 0..BRICK_SIZE {
        let oy = py >> 4;
        let cy0 = (py & 15) * 2;
        for pz in 0..BRICK_SIZE {
            let oz = pz >> 4;
            let cz0 = (pz & 15) * 2;
            for px in 0..BRICK_SIZE {
                let ox = px >> 4;
                let cx0 = (px & 15) * 2;
                let octant = (oy << 2) | (oz << 1) | ox;
                let Some(child) = children[octant] else {
                    continue;
                };

                let samples = [
                    child.get(cx0, cy0, cz0),
                    child.get(cx0 + 1, cy0, cz0),
                    child.get(cx0, cy0, cz0 + 1),
                    child.get(cx0 + 1, cy0, cz0 + 1),
                    child.get(cx0, cy0 + 1, cz0),
                    child.get(cx0 + 1, cy0 + 1, cz0),
                    child.get(cx0, cy0 + 1, cz0 + 1),
                    child.get(cx0 + 1, cy0 + 1, cz0 + 1),
                ];

                let merged = merge_2x2x2(&samples);
                if merged.raw() != 0 {
                    out.set(px, py, pz, merged);
                }
            }
        }
    }

    out.compact();
    out
}

#[inline]
fn merge_2x2x2(samples: &[PackedVoxel; 8]) -> PackedVoxel {
    // Track lighting separately over non-opaque cells vs max over all cells.
    let mut light_sky_sum = 0u32;
    let mut light_block_sum = 0u32;
    let mut light_count = 0u32;
    let mut max_sky = 0u8;
    let mut max_block = 0u8;

    // When the upper layer contains translucent voxels (e.g. surface water) and
    // no opaque or non-cross cutout voxels, preserve the upper translucent surface
    // instead of letting a submerged seabed in the lower layer override it.
    let top_has_translucent = samples[4..].iter().any(|&v| {
        !v.is_air()
            && v.shape_hint() != ShapeHint::Cross
            && matches!(v.opacity_class(), OpacityClass::Translucent)
    });
    let top_has_solid_or_cutout = samples[4..].iter().any(|&v| {
        !v.is_air()
            && v.shape_hint() != ShapeHint::Cross
            && matches!(
                v.opacity_class(),
                OpacityClass::Opaque | OpacityClass::Transparent
            )
    });
    let prefer_top_translucent = top_has_translucent && !top_has_solid_or_cutout;

    // Snow layers are thin transparent overlays, not leaves: they must neither
    // count as canopy nor outvote the foliage they sit on when merging a cell.
    let is_foliage = |v: PackedVoxel| {
        !v.is_air()
            && matches!(v.opacity_class(), OpacityClass::Transparent)
            && matches!(v.shape_hint(), ShapeHint::FullCube)
    };

    // Preserve organic tree canopies:
    // 1. If the upper layer contains >= 2 foliage voxels and no opaque/translucent
    //    blocks, keep the canopy top instead of letting buried ground/log voxels
    //    below turn forests into bare dirt at L1+.
    // 2. If a 2x2x2 cell contains only air and a single stray foliage voxel
    //    (with no opaque/translucent neighbors), drop it to air so outer crown tips
    //    keep organic silhouettes instead of inflating into flat slabs.
    let top_has_opaque_or_translucent = samples[4..].iter().any(|&v| {
        !v.is_air()
            && v.shape_hint() != ShapeHint::Cross
            && matches!(
                v.opacity_class(),
                OpacityClass::Opaque | OpacityClass::Translucent
            )
    });
    let top_leaf_count = samples[4..].iter().filter(|&&v| is_foliage(v)).count();
    let any_opaque_or_translucent = samples.iter().any(|&v| {
        !v.is_air()
            && v.shape_hint() != ShapeHint::Cross
            && matches!(
                v.opacity_class(),
                OpacityClass::Opaque | OpacityClass::Translucent
            )
    });
    let total_leaf_count = samples.iter().filter(|&&v| is_foliage(v)).count();
    let prefer_top_foliage = !top_has_opaque_or_translucent && top_leaf_count >= 2;
    let drop_lone_leaf_tip = !any_opaque_or_translucent && total_leaf_count == 1;

    let mut non_air_count = 0usize;
    let mut best_weight = 0u32;
    let mut best_freq = 0u32;
    let mut best_voxel = PackedVoxel::AIR;

    for (i, &v) in samples.iter().enumerate() {
        let sky = v.sky_light();
        let blk = v.block_light();
        if sky > max_sky {
            max_sky = sky;
        }
        if blk > max_block {
            max_block = blk;
        }

        let opacity = v.opacity_class();
        if (v.is_air() && v.raw() != 0) || matches!(opacity, OpacityClass::Transparent) {
            light_sky_sum += sky as u32;
            light_block_sum += blk as u32;
            light_count += 1;
        }

        if v.is_air() || v.shape_hint() == ShapeHint::Cross {
            continue;
        }
        non_air_count += 1;

        if prefer_top_translucent {
            if i < 4 || !matches!(opacity, OpacityClass::Translucent) {
                continue;
            }
            let mut freq = 1u32;
            for &other in &samples[i + 1..] {
                if other.block_id() == v.block_id() && other.opacity_class() == opacity {
                    freq += 1;
                }
            }
            let better = freq > best_freq
                || (freq == best_freq && (best_freq == 0 || v.block_id() < best_voxel.block_id()));
            if better {
                best_freq = freq;
                best_voxel = v;
            }
            continue;
        }

        if prefer_top_foliage {
            if i < 4 || !is_foliage(v) {
                continue;
            }
            let mut freq = 1u32;
            for &other in &samples[i + 1..] {
                if other.block_id() == v.block_id() && other.opacity_class() == opacity {
                    freq += 1;
                }
            }
            let better = freq > best_freq
                || (freq == best_freq && (best_freq == 0 || v.block_id() < best_voxel.block_id()));
            if better {
                best_freq = freq;
                best_voxel = v;
            }
            continue;
        }

        // Ground and full foliage outweigh thin transparent overlays such as a
        // snow layer capping a spruce crown, so the green voxel survives at L1+.
        let weight = match (opacity, v.shape_hint()) {
            (OpacityClass::Transparent, ShapeHint::Slab | ShapeHint::Custom) => 1,
            _ => opacity.mip_weight().max(1),
        };
        let mut freq = 1u32;
        for &other in &samples[i + 1..] {
            if other.block_id() == v.block_id() && other.opacity_class() == opacity {
                freq += 1;
            }
        }

        let better = weight > best_weight
            || (weight == best_weight && freq > best_freq)
            || (weight == best_weight && freq == best_freq && v.block_id() < best_voxel.block_id());
        if better {
            best_weight = weight;
            best_freq = freq;
            best_voxel = v;
        }
    }

    let (sky_out, block_out) = match (
        (light_sky_sum + light_count / 2).checked_div(light_count),
        (light_block_sum + light_count / 2).checked_div(light_count),
    ) {
        (Some(sky), Some(blk)) => (sky as u8, blk as u8),
        _ => (max_sky, max_block),
    };

    if non_air_count == 0 || drop_lone_leaf_tip {
        return PackedVoxel::air_with_light(sky_out, block_out);
    }

    // Choose biome by mode among non-air voxels; tie-break by winning voxel's biome then lowest ID.
    let biome_samples = if prefer_top_translucent || prefer_top_foliage {
        &samples[4..]
    } else {
        &samples[..]
    };
    let mut best_biome = best_voxel.biome_id();
    let mut best_biome_count = 0u32;
    for &v in biome_samples {
        if v.is_air() || v.shape_hint() == ShapeHint::Cross {
            continue;
        }
        let b = v.biome_id();
        let count = biome_samples
            .iter()
            .filter(|s| s.is_non_empty() && s.shape_hint() != ShapeHint::Cross && s.biome_id() == b)
            .count() as u32;
        let better_biome = count > best_biome_count
            || (count == best_biome_count && b == best_voxel.biome_id() && best_biome != b)
            || (count == best_biome_count
                && b != best_voxel.biome_id()
                && best_biome != best_voxel.biome_id()
                && b < best_biome);
        if better_biome {
            best_biome_count = count;
            best_biome = b;
        }
    }

    let shape = match best_voxel.opacity_class() {
        OpacityClass::Air => ShapeHint::Empty,
        _ => best_voxel.shape_hint(),
    };

    PackedVoxel::new(
        best_voxel.block_id(),
        best_biome,
        sky_out,
        block_out,
        best_voxel.opacity_class(),
        shape,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_overhang_beats_air_and_preserves_light() {
        let mut child = Brick32::empty();
        // Fill air cells with bright sky light (14) and warm block light (8).
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    child.set(x, y, z, PackedVoxel::air_with_light(14, 8));
                }
            }
        }
        // Single stone block forms an overhang edge.
        let stone = PackedVoxel::new(10, 3, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        child.set(0, 1, 0, stone);

        let parent = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        let v = parent.get(0, 0, 0);
        assert_eq!(v.block_id(), 10);
        assert_eq!(v.biome_id(), 3);
        assert_eq!(v.opacity_class(), OpacityClass::Opaque);
        assert_eq!(v.sky_light(), 14);
        assert_eq!(v.block_light(), 8);
    }

    #[test]
    fn opaque_beats_translucent_and_transparent_with_deterministic_tiebreak() {
        let mut child = Brick32::empty();
        let leaves = PackedVoxel::new(20, 1, 10, 0, OpacityClass::Transparent, ShapeHint::FullCube);
        let water = PackedVoxel::new(30, 2, 12, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        let stone = PackedVoxel::new(40, 4, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);

        child.set(0, 0, 0, leaves);
        child.set(1, 0, 0, water);
        let parent_wt = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        assert_eq!(parent_wt.get(0, 0, 0).block_id(), 30);

        child.set(0, 1, 0, stone);
        let parent_s = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        assert_eq!(parent_s.get(0, 0, 0).block_id(), 40);

        // Two equal-weight opaque blocks: lower block_id wins deterministically.
        let mut tie = Brick32::empty();
        tie.set(
            0,
            0,
            0,
            PackedVoxel::new(99, 5, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube),
        );
        tie.set(
            1,
            0,
            0,
            PackedVoxel::new(12, 5, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube),
        );
        let parent_tie = downsample_2x2x2([Some(&tie), None, None, None, None, None, None, None]);
        assert_eq!(parent_tie.get(0, 0, 0).block_id(), 12);
    }

    #[test]
    fn cave_air_stays_air_and_averages_light() {
        let mut child = Brick32::empty();
        for x in 0..2 {
            for z in 0..2 {
                child.set(x, 0, z, PackedVoxel::air_with_light(4, 12));
                child.set(x, 1, z, PackedVoxel::air_with_light(8, 4));
            }
        }
        let parent = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        let v = parent.get(0, 0, 0);
        assert!(v.is_air());
        assert_eq!(v.sky_light(), 6);
        assert_eq!(v.block_light(), 8);
    }

    #[test]
    fn all_opaque_uses_max_light() {
        let mut child = Brick32::empty();
        for y in 0..2 {
            for z in 0..2 {
                for x in 0..2 {
                    let sky = if x == 1 && y == 1 && z == 1 { 15 } else { 2 };
                    let blk = if x == 0 && y == 0 && z == 0 { 11 } else { 1 };
                    child.set(
                        x,
                        y,
                        z,
                        PackedVoxel::new(1, 0, sky, blk, OpacityClass::Opaque, ShapeHint::FullCube),
                    );
                }
            }
        }
        let parent = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        let v = parent.get(0, 0, 0);
        assert_eq!(v.sky_light(), 15);
        assert_eq!(v.block_light(), 11);
    }

    #[test]
    fn sparse_cross_vegetation_never_promotes_to_l1_block() {
        let mut child = Brick32::empty();
        // Fill 2x2x2 cell with bright desert air and a single dead-bush cross voxel.
        for y in 0..2 {
            for z in 0..2 {
                for x in 0..2 {
                    child.set(x, y, z, PackedVoxel::air_with_light(15, 0));
                }
            }
        }
        let dead_bush = PackedVoxel::new(88, 2, 15, 0, OpacityClass::Transparent, ShapeHint::Cross);
        child.set(0, 0, 0, dead_bush);

        let parent = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        let v = parent.get(0, 0, 0);
        assert!(
            v.is_air(),
            "Cross vegetation must not promote into L1+ blocks"
        );
        assert_eq!(v.sky_light(), 15);

        // If sand sits next to the dead bush, sand must win cleanly.
        let sand = PackedVoxel::new(12, 2, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        child.set(1, 0, 0, sand);
        let parent2 = downsample_2x2x2([Some(&child), None, None, None, None, None, None, None]);
        let v2 = parent2.get(0, 0, 0);
        assert_eq!(v2.block_id(), 12);
        assert_eq!(v2.shape_hint(), ShapeHint::FullCube);
    }

    #[test]
    fn merge_2x2x2_preserves_surface_water_over_opaque_seabed() {
        let stone = PackedVoxel::new(1, 10, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let water_a = PackedVoxel::new(
            30,
            12,
            15,
            0,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        );
        let water_b = PackedVoxel::new(
            20,
            12,
            15,
            0,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        );
        let kelp = PackedVoxel::new(55, 12, 15, 0, OpacityClass::Transparent, ShapeHint::Cross);

        // Bottom half (0..4): submerged opaque seabed. Top half (4..8): surface water + cross kelp.
        let samples = [stone, stone, stone, stone, water_a, water_a, water_b, kelp];
        let merged = merge_2x2x2(&samples);
        assert_eq!(merged.block_id(), 30);
        assert_eq!(merged.opacity_class(), OpacityClass::Translucent);
        assert_eq!(merged.shape_hint(), ShapeHint::FullCube);

        // Frequency tie in top half breaks by lowest block_id.
        let tie_samples = [
            stone,
            stone,
            stone,
            stone,
            water_a,
            water_b,
            PackedVoxel::air_with_light(15, 0),
            PackedVoxel::air_with_light(15, 0),
        ];
        let merged_tie = merge_2x2x2(&tie_samples);
        assert_eq!(merged_tie.block_id(), 20);
        assert_eq!(merged_tie.opacity_class(), OpacityClass::Translucent);
    }

    #[test]
    fn merge_2x2x2_keeps_opaque_cliff_or_tree_in_top_half() {
        let stone = PackedVoxel::new(40, 4, 0, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let leaves = PackedVoxel::new(50, 4, 10, 0, OpacityClass::Transparent, ShapeHint::FullCube);
        let water = PackedVoxel::new(30, 2, 12, 0, OpacityClass::Translucent, ShapeHint::FullCube);
        let air = PackedVoxel::air_with_light(15, 0);

        // Opaque cliff in top half still overrides water via normal opacity weighting.
        let cliff_samples = [water, water, water, water, stone, water, air, air];
        let merged_cliff = merge_2x2x2(&cliff_samples);
        assert_eq!(merged_cliff.block_id(), 40);
        assert_eq!(merged_cliff.opacity_class(), OpacityClass::Opaque);

        // Non-cross cutout foliage (tree canopy) in top half prevents surface-water override.
        let tree_samples = [stone, stone, stone, stone, leaves, water, air, air];
        let merged_tree = merge_2x2x2(&tree_samples);
        assert_eq!(merged_tree.block_id(), 40);
        assert_eq!(merged_tree.opacity_class(), OpacityClass::Opaque);
    }

    #[test]
    fn merge_2x2x2_preserves_dense_canopy_and_drops_lone_leaf_tip() {
        let grass = PackedVoxel::new(10, 4, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
        let cherry = PackedVoxel::new(50, 7, 15, 0, OpacityClass::Transparent, ShapeHint::FullCube);
        let air = PackedVoxel::air_with_light(15, 0);

        // Dense canopy (>= 2 leaves) in top half beats buried ground below so forests
        // stay pink/green instead of turning into bare dirt at L1+.
        let canopy_samples = [grass, grass, grass, grass, cherry, cherry, air, air];
        let merged_canopy = merge_2x2x2(&canopy_samples);
        assert_eq!(merged_canopy.block_id(), 50);
        assert_eq!(merged_canopy.biome_id(), 7);
        assert_eq!(merged_canopy.opacity_class(), OpacityClass::Transparent);

        // A single lone protruding leaf twig in pure air drops back to air so crown
        // silhouettes stay organic instead of inflating into flat slabs.
        let twig_samples = [air, air, air, air, cherry, air, air, air];
        let merged_twig = merge_2x2x2(&twig_samples);
        assert!(merged_twig.is_air());
        assert_eq!(merged_twig.sky_light(), 15);
    }

    #[test]
    fn snow_layer_over_canopy_keeps_leaves_at_coarser_levels() {
        let leaves = PackedVoxel::new(
            50,
            7,
            14,
            0,
            OpacityClass::Transparent,
            ShapeHint::FullCube,
        );
        let snow_layer =
            PackedVoxel::new(20, 7, 15, 0, OpacityClass::Transparent, ShapeHint::Slab);

        // A 2x2x2 cell whose lower half is spruce leaves and upper half is the
        // snow layer lying on those leaves. The thin cap must not replace the
        // canopy with a white slab at L1+.
        let samples = [
            leaves, leaves, leaves, leaves, snow_layer, snow_layer, snow_layer, snow_layer,
        ];
        let merged = merge_2x2x2(&samples);
        assert_eq!(merged.block_id(), 50);
        assert_eq!(merged.opacity_class(), OpacityClass::Transparent);
        assert_eq!(merged.shape_hint(), ShapeHint::FullCube);
    }
}
