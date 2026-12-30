use super::*;
use crate::mobs::world::{test_player, with_built_test_world, with_test_world};
use std::sync::Arc;

/// `Drowned.okTarget` / `wantsToSwim`: the target's `isInWater` is its
/// box touching water, so a player standing on the shore block whose
/// box reaches the neighbouring water block counts as in water even in
/// daylight; one clear of it does not.
#[test]
#[ignore = "daily"]
fn a_drowned_targets_a_player_whose_box_touches_water() {
    let build = |world: &mut crate::world::World,
                 registry: &horizon_world::registry::BlockRegistry| {
        for cx in -2..2 {
            for cz in -2..2 {
                world
                    .chunks
                    .insert((cx, cz), Arc::new(crate::chunk::Chunk::empty(cx, cz)));
            }
        }
        let water = registry.default_state("minecraft:water").unwrap();
        for x in 1..4 {
            for z in -2..2 {
                for y in 58..=66 {
                    world.set(x, y, z, water).unwrap();
                }
            }
        }
    };
    let ran = with_built_test_world(&[], build, |w, types| {
        let kind = Arc::new(types.types["minecraft:drowned"].clone());
        let mut m = Mob::new(1, kind, Vec3::new(-3.5, 64.0, 0.5), 0.0);
        let mut w = w.clone();
        w.daylight = true;
        // Feet block x=0 is dry; the box reaches x=1.2, into the water.
        w.player = Some(test_player(Vec3::new(0.9, 64.0, 0.5)));
        assert!(drowned_can_attack(&m, &w), "the shore player is in water");
        m.ai.target = Some(Who::Player);
        assert!(drowned_wants_to_swim(&m, &w), "and the drowned swims");
        // Clear of the water: bright daylight refuses it.
        w.player = Some(test_player(Vec3::new(-2.5, 64.0, 0.5)));
        assert!(!drowned_can_attack(&m, &w), "the dry player is refused");
        assert!(!drowned_wants_to_swim(&m, &w));
    });
    assert!(ran, "vanilla data is missing");
}

/// `Level.isBrightOutside` in a fixed-time dimension (the End): never
/// bright, so a drowned may attack a dry player in what the overworld
/// clock calls daylight.
#[test]
#[ignore = "daily"]
fn a_drowned_is_not_refused_by_daylight_in_a_fixed_time_dimension() {
    let ran = with_test_world(&[], |w, types| {
        let kind = Arc::new(types.types["minecraft:drowned"].clone());
        let m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
        let mut w = w.clone();
        w.daylight = true;
        w.player = Some(test_player(Vec3::new(2.5, 64.0, 0.5)));
        assert!(
            !drowned_can_attack(&m, &w),
            "bright overworld daylight, dry player"
        );
        w.dimension_type = horizon_world::dimension_type::DimensionFacts::of_builtin_level(
            horizon_core::LevelKey::END,
        );
        assert!(
            drowned_can_attack(&m, &w),
            "the End's daylight is never bright outside"
        );
    });
    assert!(ran, "vanilla data is missing");
}

/// The gates on the target's water test (`isInWater`): the fluid
/// interaction box deflated by 0.001 (a penetration of 0.000005 or
/// 0.0005 into the neighbouring water block does not count, one of
/// 0.002 does, and a box clear of the block does not) and each
/// fluid's top reaching the deflated box bottom (the
/// `water[level=7]` layer beside a player whose box bottom is at
/// 64.5 tops out below it: no touch). Source water fills y 58..=63 at
/// x >= 1, the shallow layer sits at y 64.
#[test]
#[ignore = "daily"]
fn the_drowned_water_test_uses_the_fluid_interaction_box() {
    let build = |world: &mut crate::world::World,
                 registry: &horizon_world::registry::BlockRegistry| {
        for cx in -2..2 {
            for cz in -2..2 {
                world
                    .chunks
                    .insert((cx, cz), Arc::new(crate::chunk::Chunk::empty(cx, cz)));
            }
        }
        let source = registry.default_state("minecraft:water").unwrap();
        let shallow = registry
            .resolve(&horizon_world::chunk::BlockState {
                name: "minecraft:water".into(),
                properties: [("level".into(), "7".into())].into_iter().collect(),
            })
            .unwrap();
        for x in 1..4 {
            for z in -2..2 {
                for y in 58..=63 {
                    world.set(x, y, z, source).unwrap();
                }
                world.set(x, 64, z, shallow).unwrap();
            }
        }
    };
    let ran = with_built_test_world(&[], build, |w, types| {
        let kind = Arc::new(types.types["minecraft:drowned"].clone());
        let mut m = Mob::new(1, kind, Vec3::new(-3.5, 64.0, 0.5), 0.0);
        let mut w = w.clone();
        w.daylight = true;
        let (fluid, h) = w.fluid_height(1, 64, 0);
        assert_eq!(fluid, crate::blocks::Fluid::Water);
        assert!(h < 0.5, "the shallow layer tops out at {h}");
        let mut shore = |p: Vec3| {
            w.player = Some(test_player(p));
            drowned_can_attack(&m, &w)
        };
        // Box clear of the water block (max x 0.99): no touch.
        assert!(
            !shore(Vec3::new(0.69, 64.0, 0.5)),
            "clear of the water block"
        );
        // Box reaches at most 0.001 into the water block: the
        // 0.001-deflated interaction box stays clear of it.
        assert!(
            !shore(Vec3::new(0.700005, 64.0, 0.5)),
            "0.000005 penetration"
        );
        assert!(!shore(Vec3::new(0.7005, 64.0, 0.5)), "0.0005 penetration");
        assert!(shore(Vec3::new(0.702, 64.0, 0.5)), "0.002 penetration");
        // Box bottom at 64.5: the shallow top (64 + h) never reaches the
        // box bottom, however far the box penetrates.
        w.player = Some(test_player(Vec3::new(0.9, 64.5, 0.5)));
        m.ai.target = Some(Who::Player);
        assert!(
            !drowned_wants_to_swim(&m, &w),
            "a fluid top below the box bottom"
        );
        assert!(!drowned_can_attack(&m, &w), "and okTarget agrees");
    });
    assert!(ran, "vanilla data is missing");
}
