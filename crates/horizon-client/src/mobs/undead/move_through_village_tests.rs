use super::*;
use crate::mobs::Seen;
use crate::mobs::sensor_scan_tests::kind;
use crate::mobs::world::with_built_test_world;
use horizon_core::random::RandomSource;
use std::sync::Arc;

/// A village bell at (5, 1, 5), and its villager meeting there.
fn village(world: &mut crate::world::World, registry: &horizon_world::registry::BlockRegistry) {
    for cx in -1..=1 {
        for cz in -1..=1 {
            world
                .chunks
                .insert((cx, cz), Arc::new(crate::chunk::Chunk::empty(cx, cz)));
        }
    }
    let bell = registry.default_state("minecraft:bell").unwrap();
    world.set(5, 1, 5, bell).unwrap();
}

fn villager_of_the_bell() -> Seen {
    let mut kind = (*kind()).clone();
    kind.species = Species::Villager;
    let mut seen = Mob::new(2, Arc::new(kind), Vec3::new(5.5, 1.0, 5.5), 0.0)
        .seen(None, &crate::items::Items::empty());
    seen.meeting = Some([5, 1, 5]);
    seen
}

/// `MoveThroughVillageGoal.canUse` refuses at night-only while
/// `Level.isBrightOutside`: by overworld day it refuses at once and
/// draws nothing, but in a fixed-time dimension it is never bright
/// outside, so the goal goes on to its village search — drawing its
/// random positions — even under a bright sky.
#[test]
#[ignore = "daily"]
fn a_night_only_village_walk_is_not_refused_by_an_end_day() {
    let mut outcomes = Vec::new();
    if !with_built_test_world(&[villager_of_the_bell()], village, |w, types| {
        for end in [false, true] {
            let mut world = w.clone();
            if end {
                world.dimension_type =
                    horizon_world::dimension_type::DimensionFacts::vanilla("minecraft:the_end")
                        .unwrap();
            }
            let kind = Arc::new(types.types["minecraft:zombie"].clone());
            let mut zombie = Mob::new(1, kind, Vec3::new(0.5, 1.0, 0.5), 0.0);
            let mut expected = zombie.random.clone();
            let mut goal = MoveThroughVillage::new(1.0, true, 4, |m| m.extra.can_break_doors);
            let mut level = crate::health::TestLevel::new(0);
            let mut events = Vec::new();
            let mut cx = Cx {
                w: &world,
                level: &mut level.level(),
                events: &mut events,
            };
            let used = goal.can_use(&mut zombie, &mut cx);
            outcomes.push((used, zombie.random.next_long() != expected.next_long()));
        }
    }) {
        return;
    }
    assert_eq!(
        outcomes[0],
        (false, false),
        "overworld day refuses before any draw"
    );
    assert!(
        outcomes[1].1,
        "the End goes on to the village search and draws: {outcomes:?}"
    );
}
