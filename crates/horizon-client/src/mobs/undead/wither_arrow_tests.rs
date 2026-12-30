use super::*;
use crate::mobs::world::{test_player, with_test_world};
use std::sync::Arc;

fn mob(species: Species) -> Mob {
    let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
    kind.species = species;
    Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0)
}
fn arrow() -> Projectile {
    Projectile::new(
        ProjectileKind::Arrow {
            base_damage: 2.0,
            critical: false,
            effect: None,
        },
        Vec3::ZERO,
        None,
    )
}

/// `WitherSkeleton.getArrow`: `super.getArrow(...)` then
/// `igniteForSeconds(100)` on the arrow it returns — 2000 fire ticks —
/// where a plain skeleton's arrow is not burning at all.
#[test]
fn only_a_wither_skeletons_arrow_comes_out_burning() {
    for (species, fire_ticks) in [(Species::WitherSkeleton, 2000), (Species::Skeleton, 0)] {
        let m = mob(species);
        let mut p = arrow();
        ignite_for_wither_skeleton(&m, &mut p);
        let a = p.arrow.as_ref().expect("an arrow");
        assert_eq!(a.fire_ticks, fire_ticks, "{species:?}");
        assert_eq!(a.on_fire(), fire_ticks > 0, "{species:?}");
    }
    // `igniteForTicks` keeps the longer burn: a Flame arrow already alight
    // for 4000 ticks is not shortened to the wither skeleton's 2000.
    let m = mob(Species::WitherSkeleton);
    let mut p = arrow();
    if let Some(a) = p.arrow.as_mut() {
        a.ignite_for_seconds(200.0);
    }
    ignite_for_wither_skeleton(&m, &mut p);
    assert_eq!(p.arrow.as_ref().unwrap().fire_ticks, 4000);
}

/// The same rule through the shooting path: `perform_ranged_attack` hands
/// the arrow to `ignite_for_wither_skeleton` before it flies.
#[test]
#[ignore = "daily"]
fn a_wither_skeletons_shot_leaves_with_the_ignite() {
    let ran = with_test_world(&[], |w, types| {
        let mut w = w.clone();
        // A player four blocks away: the aim needs a visible target.
        w.player = Some(test_player(Vec3::new(0.5, 64.0, 4.5)));
        for (name, fire_ticks) in [
            ("minecraft:wither_skeleton", 2000),
            ("minecraft:skeleton", 0),
        ] {
            let kind = Arc::new(types.types[name].clone());
            let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
            let mut events = Vec::new();
            let mut test_level = crate::health::TestLevel::new(0);
            let level = &mut test_level.level();
            let mut cx = Cx {
                w: &w,
                level,
                events: &mut events,
            };
            perform_ranged_attack(&mut m, Who::Player, &mut cx, 1.0);
            let arrow = events
                .iter()
                .find_map(|e| match e {
                    MobEvent::Projectile(p) | MobEvent::BowShot { arrow: p, .. } => {
                        p.arrow.as_ref()
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{name} shot nothing"));
            assert_eq!(arrow.fire_ticks, fire_ticks, "{name}");
        }
    });
    assert!(ran, "vanilla data is missing");
}

/// #9808: a zombified piglin angry at another mob (a skeleton's arrow
/// hit it) is not angry at the player (`NeutralMob.isAngryAt`).
#[test]
#[ignore = "daily"]
fn a_piglin_angry_at_a_mob_does_not_target_the_player() {
    assert!(
        with_test_world(&[], |w, types| {
            let mut w = w.clone();
            w.player = Some(test_player(Vec3::new(3.5, 64.0, 0.5)));
            let kind = Arc::new(types.types["minecraft:zombified_piglin"].clone());
            let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
            m.extra.anger = 300;
            m.extra.angry_at = Some(Who::Mob(99));
            let mut test_level = crate::health::TestLevel::new(0);
            let level = &mut test_level.level();
            for _ in 0..40 {
                let mut events = Vec::new();
                m.tick(&w, level, &mut events);
                assert_ne!(m.ai.target, Some(Who::Player));
            }
            // Fresh piglin, angry at the player: it does take the player.
            let kind = Arc::new(types.types["minecraft:zombified_piglin"].clone());
            let mut m = Mob::new(2, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
            m.extra.anger = 300;
            m.extra.angry_at = Some(Who::Player);
            let mut hit = false;
            for _ in 0..60 {
                let mut events = Vec::new();
                m.tick(&w, level, &mut events);
                hit |= m.ai.target == Some(Who::Player);
            }
            assert!(hit, "angry at the player targets the player");
        }),
        "vanilla data is missing"
    );
}
