use super::*;
use std::sync::Arc;

/// Refuses mob 1 the block at (2, 64, 0).
struct Keep;
impl crate::mobs::MobHooks for Keep {
    fn enderman_anger_suppressed(&self, _: u32, _: &crate::mobs::PlayerView) -> bool {
        false
    }
    fn can_grief(&self, _: u32, rule: bool) -> bool {
        rule
    }
    fn grief_hooked(&self) -> bool {
        false
    }
    fn living_visibility(&self, _: &crate::mobs::PlayerView, _: u32, v: f64) -> f64 {
        v
    }
    fn can_entity_destroy(&self, mob: u32, pos: [i32; 3], vanilla: bool) -> bool {
        vanilla && !(mob == 1 && pos == [2, 64, 0])
    }
}

/// `RemoveBlockGoal.isValidTarget` asks the egg's `canEntityDestroy` for
/// the zombie: refused, the egg at (2, 64, 0) is no target; the one at
/// (4, 64, 0), and the same egg for another zombie, still are.
#[test]
#[ignore = "daily"]
fn a_refused_turtle_egg_is_no_target() {
    let build = |world: &mut crate::world::World,
                 registry: &horizon_world::registry::BlockRegistry| {
        world
            .chunks
            .insert((0, 0), Arc::new(crate::chunk::Chunk::empty(0, 0)));
        let egg = registry.default_state("minecraft:turtle_egg").unwrap();
        world.set(2, 64, 0, egg).unwrap();
        world.set(4, 64, 0, egg).unwrap();
    };
    assert!(crate::mobs::world::with_built_test_world(
        &[],
        build,
        |world, _| {
            let mut world = world.clone();
            assert!(turtle_egg_target(&world, 1, [2, 64, 0]));
            world.mob_hooks = Some(&Keep);
            assert!(!turtle_egg_target(&world, 1, [2, 64, 0]));
            assert!(turtle_egg_target(&world, 2, [2, 64, 0]));
            assert!(turtle_egg_target(&world, 1, [4, 64, 0]));
        }
    ));
}
