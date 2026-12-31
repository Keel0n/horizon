use super::*;
use crate::mobs::world::with_built_test_world;
use std::sync::Arc;

/// `DrownedGoToWaterGoal.getWaterPos` takes only `Blocks.WATER` blocks:
/// an area of kelp (which holds water too) gives it nowhere to go.
#[test]
#[ignore = "daily"]
fn a_drowned_goes_to_water_blocks_not_kelp() {
    for (block, expect) in [("minecraft:kelp", false), ("minecraft:water", true)] {
        let build = |world: &mut crate::world::World,
                     registry: &horizon_world::registry::BlockRegistry| {
            for cx in -2..2 {
                for cz in -2..2 {
                    world
                        .chunks
                        .insert((cx, cz), Arc::new(crate::chunk::Chunk::empty(cx, cz)));
                }
            }
            let state = registry.default_state(block).unwrap();
            for x in -12..12 {
                for z in -12..12 {
                    for y in 58..=66 {
                        world.set(x, y, z, state).unwrap();
                    }
                }
            }
            let stone = registry.default_state("minecraft:stone").unwrap();
            world.set(0, 63, 0, stone).unwrap();
        };
        let ran = with_built_test_world(&[], build, |w, types| {
            let mut kind = types.types["minecraft:drowned"].clone();
            kind.species = Species::Drowned;
            let mut m = Mob::new(1, Arc::new(kind), Vec3::new(0.5, 64.0, 0.5), 0.0);
            assert!(w.fluid(3, 64, 3) == crate::blocks::Fluid::Water, "{block}");
            let mut goal = DrownedGoToWater::default();
            let mut events = Vec::new();
            let mut test_level = crate::health::TestLevel::new(0);
            let level = &mut test_level.level();
            let mut cx = Cx {
                w,
                level,
                events: &mut events,
            };
            assert_eq!(goal.can_use(&mut m, &mut cx), expect, "{block}");
        });
        assert!(ran, "vanilla data is missing");
    }
}
