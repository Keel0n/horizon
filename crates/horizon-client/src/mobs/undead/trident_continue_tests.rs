use super::*;
use crate::mobs::world::{test_player, with_test_world};
use std::sync::Arc;

/// `DrownedTridentAttackGoal` overrides `canUse` with the trident test and
/// inherits `RangedAttackGoal.canContinueToUse`, which calls `canUse()`
/// again. Losing the trident mid-attack must therefore stop the goal;
/// Horizon's continue asked only the base ranged goal.
#[test]
#[ignore = "daily"]
fn a_drowned_that_loses_its_trident_stops_the_trident_attack() {
    let mut outcomes = None;
    let ran = with_test_world(&[], |w, types| {
        let kind = Arc::new(types.types["minecraft:drowned"].clone());
        let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
        m.extra.set_main_hand(Some("minecraft:trident".into()));
        m.ai.target = Some(Who::Player);
        let mut world = w.clone();
        world.player = Some(test_player(Vec3::new(3.5, 64.0, 0.5)));
        m.ai.goals.add(
            2,
            DrownedTridentAttack(crate::mobs::witch::RangedAttack::new(
                1.0,
                40,
                40,
                10.0,
                drowned_throw,
            )),
        );
        let mut fixture = crate::health::TestLevel::new(0);
        let mut events = Vec::new();
        let mut cx = Cx {
            w: &world,
            level: &mut fixture.level(),
            events: &mut events,
        };
        let mut goals = std::mem::take(&mut m.ai.goals);
        goals.tick(&mut m, &mut cx);
        let started = goals.is_running("DrownedTridentAttackGoal");
        // No path left to follow: only the trident used to keep it going.
        m.nav_stop();
        m.extra.set_main_hand(None);
        goals.tick(&mut m, &mut cx);
        outcomes = Some((started, goals.is_running("DrownedTridentAttackGoal")));
        m.ai.goals = goals;
    });
    if !ran {
        return;
    }
    assert_eq!(
        outcomes,
        Some((true, false)),
        "a trident attack starts for a drowned holding one and stops when it is gone"
    );
}

#[test]
#[ignore = "daily"]
fn drowned_and_husk_conversion_starts_at_301_ticks_and_converts_on_tick_301() {
    let ran = with_test_world(&[], |w, types| {
        let kind = Arc::new(types.types["minecraft:zombie"].clone());
        let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
        m.fluids.eye_in_water = true;
        m.extra.counter = 599;

        let mut lr = crate::health::TestLevel::new(0);
        let mut events = Vec::new();
        let mut cx = Cx {
            w,
            level: &mut lr.level(),
            events: &mut events,
        };

        // Tick 600 of being in water starts conversion with counter2 = 301.
        custom_server_ai_step(&mut m, &mut cx);
        assert_eq!(m.extra.counter, 600);
        assert_eq!(m.extra.counter2, 301);

        // Conversion ticks down across 300 ticks without firing.
        for i in (2..=301).rev() {
            assert_eq!(m.extra.counter2, i);
            cx.events.clear();
            custom_server_ai_step(&mut m, &mut cx);
            assert!(cx.events.is_empty(), "tick {i} should not convert yet");
        }
        assert_eq!(m.extra.counter2, 1);

        // On the 301st tick of conversion, counter2 reaches 0 and converts.
        cx.events.clear();
        custom_server_ai_step(&mut m, &mut cx);
        assert_eq!(m.extra.counter2, 0);
        assert!(
            cx.events
                .iter()
                .any(|e| matches!(e, MobEvent::Convert { .. })),
            "conversion should trigger on tick 301"
        );
    });
    assert!(ran, "vanilla data is missing");
}
