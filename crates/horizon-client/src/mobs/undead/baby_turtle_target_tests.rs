use super::*;
use crate::mobs::goals::Cx;
use crate::mobs::world::with_test_world;
use std::sync::Arc;

/// Whether a freshly registered `species` takes a baby turtle three blocks
/// away as its target within 200 target-selector ticks, the turtle in or out
/// of water. `None` without the extracted mob data.
fn hunts(species: &str, in_water: bool) -> Option<bool> {
    let mut kinds = None;
    if !with_test_world(&[], |_, types| {
        kinds = Some((
            Arc::new(types.types[species].clone()),
            Arc::new(types.types["minecraft:turtle"].clone()),
        ));
    }) {
        return None;
    }
    let (kind, turtle) = kinds?;
    let mut turtle = Mob::new(2, turtle, Vec3::new(3.5, 64.0, 0.5), 0.0);
    turtle.extra.age = -24000;
    turtle.fluids.in_water = in_water;
    let seen = [turtle.seen(None, &crate::items::Items::empty())];
    let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
    register(&mut m);
    let mut out = None;
    with_test_world(&seen, |w, _| {
        let mut targets = std::mem::take(&mut m.ai.targets);
        let mut level = crate::health::TestLevel::new(0);
        let mut events = Vec::new();
        let mut cx = Cx {
            w,
            level: &mut level.level(),
            events: &mut events,
        };
        // `NearestAttackableTargetGoal`'s random interval of 10: tick until
        // the goal has had many turns.
        for _ in 0..200 {
            targets.tick(&mut m, &mut cx);
            if m.ai.target == Some(Who::Mob(2)) {
                break;
            }
        }
        out = Some(m.ai.target == Some(Who::Mob(2)));
    });
    out
}

/// `Zombie.addBehaviourGoals`, `Drowned.addBehaviourGoals` and
/// `AbstractSkeleton.registerGoals` target turtles through
/// `Turtle.BABY_ON_LAND_SELECTOR` (`isBaby() && !isInWater()`): a hatchling
/// on the beach is hunted, one that reached the water is not.
#[test]
#[ignore = "daily"]
fn undead_hunt_baby_turtles_on_land_only() {
    for species in [
        "minecraft:zombie",
        "minecraft:drowned",
        "minecraft:skeleton",
    ] {
        let (Some(land), Some(water)) = (hunts(species, false), hunts(species, true)) else {
            eprintln!("skipped: no extracted mob data");
            return;
        };
        assert!(land, "{species} hunts a baby turtle on land");
        assert!(!water, "{species} leaves a swimming baby turtle alone");
    }
}
