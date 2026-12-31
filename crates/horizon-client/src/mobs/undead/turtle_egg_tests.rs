use super::*;
use crate::mobs::world::with_built_test_world;
use std::sync::Arc;

#[test]
#[ignore = "daily"]
fn an_alerted_target_expires_without_a_player() {
    let floor = |world: &mut crate::world::World,
                 registry: &horizon_world::registry::BlockRegistry| {
        world
            .chunks
            .insert((0, 0), Arc::new(crate::chunk::Chunk::empty(0, 0)));
        let stone = registry.default_state("minecraft:stone").unwrap();
        for x in 0..16 {
            for z in 0..16 {
                world.set(x, 63, z, stone).unwrap();
            }
        }
    };
    let ran = with_built_test_world(&[], floor, |w, types| {
        let mut w = w.clone();
        w.daylight = false;
        let kind = Arc::new(types.types["minecraft:zombified_piglin"].clone());
        let mut mob = Mob::new(2, kind, Vec3::new(8.5, 64.0, 5.5), 0.0);
        mob.on_ground = true;
        let mut test_level = crate::health::TestLevel::new(0);
        let level = &mut test_level.level();
        let mut events = Vec::new();
        // A group alert, with no target goal owning the target yet.
        w.player = Some(crate::mobs::world::test_player(Vec3::new(13.5, 64.0, 2.5)));
        mob.set_target(Some(Who::Player));
        w.game_time += 1;
        mob.tick(&w, level, &mut events);
        assert!(mob.extra.anger > 0);
        // Disconnect before the nearest-player goal ever acquires the attacker.
        w.player = None;
        w.game_time += 1;
        mob.tick(&w, level, &mut events);
        assert_eq!(mob.ai.target, None);
        assert!(mob.extra.anger > 0);
        // The area stops ticking until after the anger deadline.
        w.game_time += 800;
        mob.tick(&w, level, &mut events);
        assert_eq!(mob.extra.angry_at, None);
        assert_eq!(mob.extra.anger, 0);
    });
    assert!(ran, "vanilla data is missing");
}

/// The pitch of the `entity.turtle.egg_break` sound the goal plays on the
/// tick it breaks the egg, and the level random's next draw afterwards,
/// with the level random seeded `level_seed`. `None` without the extracted
/// data.
fn break_tick(level_seed: i64) -> Option<(f32, f32)> {
    let build = |world: &mut crate::world::World,
                 registry: &horizon_world::registry::BlockRegistry| {
        world
            .chunks
            .insert((0, 0), Arc::new(crate::chunk::Chunk::empty(0, 0)));
        let egg = registry.default_state("minecraft:turtle_egg").unwrap();
        world.set(0, 63, 0, egg).unwrap();
    };
    let mut out = None;
    let ran = with_built_test_world(&[], build, |w, types| {
        let kind = Arc::new(types.types["minecraft:zombie"].clone());
        let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
        let mut goal = AttackTurtleEgg::default();
        goal.base.block = [0, 63, 0];
        goal.base.reached = true;
        // Past `RemoveBlockGoal`'s sixty ticks: the egg goes this tick.
        goal.since_reached = 61;
        let mut lr = crate::health::TestLevel::new(level_seed);
        let mut events = Vec::new();
        let mut cx = Cx {
            w,
            level: &mut lr.level(),
            events: &mut events,
        };
        goal.tick(&mut m, &mut cx);
        out = events
            .iter()
            .find_map(|e| match e {
                MobEvent::Sound("entity.turtle.egg_break", _, volume, pitch) => {
                    assert_eq!(*volume, 0.7);
                    Some(*pitch)
                }
                _ => None,
            })
            .map(|pitch| (pitch, lr.random().next_float()));
    });
    ran.then_some(out).flatten()
}

/// `Zombie.ZombieAttackTurtleEggGoal.playBreakSound`:
/// `0.9F + level.getRandom().nextFloat() * 0.2F`. One draw of the level's
/// random, not the mob's, so the pitch varies with the level seed over
/// 0.9-1.1 rather than a fixed 1.0.
#[test]
#[ignore = "daily"]
fn the_egg_break_pitch_draws_from_the_level_random() {
    // java.util.Random(seed)'s first nextFloat, from an independent
    // implementation: 0.7306990027427673 for 7, 0.0978928804397583 for
    // 4096, so the pitches are 0.9 + f * 0.2 in f32.
    let Some((pitch, next)) = break_tick(7) else {
        return;
    };
    assert_eq!(pitch, 1.046_139_7);
    // Exactly one draw: the seed's second float is what comes next.
    assert_eq!(next, 0.638_537_65);
    assert_eq!(break_tick(4096), Some((0.919_578_55, 0.875_477_85)));
}
