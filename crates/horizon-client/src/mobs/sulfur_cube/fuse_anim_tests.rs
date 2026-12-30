use super::*;
use crate::mobs::{Mob, Species};
use horizon_core::geometry::Vec3;
use std::sync::Arc;

fn cube() -> Mob {
    let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
    kind.species = Species::SulfurCube;
    Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0)
}

#[test]
fn a_primed_cube_is_still_knocked_about() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    // SulfurCube.hurtServer runs the immune knockback before
    // LivingEntity's invulnerability check, and priming makes it invulnerable.
    test_archetype_items();
    let mut m = cube();
    m.extra.set_body(Some("minecraft:tnt".into()));
    assert!(prime(&mut m, false));
    assert!(m.invulnerable_flag);
    let (health, fuse_left) = (m.health, fuse(&m));
    m.damage(level, 5.0, crate::mobs::Damage::player([2.0, 0.0, 0.0]));
    assert!(m.velocity.x < 0.0, "velocity {:?}", m.velocity);
    assert_eq!(m.health, health);
    assert_eq!(fuse(&m), fuse_left);
}

#[test]
fn client_fuse_counts_down_without_going_negative() {
    let mut m = cube();
    m.extra.counter2 = 5; // fuse() == 4
    assert!(primed(&m));
    client_tick(&mut m);
    assert_eq!(fuse(&m), 3);
    for _ in 0..10 {
        client_tick(&mut m);
    }
    // Stops at counter2 == 1 → fuse 0 (primed until the server removes it).
    assert_eq!(m.extra.counter2, 1);
    assert_eq!(fuse(&m), 0);
}

#[test]
fn a_rockets_burst_primes_a_tnt_cube_that_shrugs_it_off() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    // `fireworks` is in #is_explosion, so it lights the short fuse
    // (`PrimedTnt.getRandomShortFuse`: 15 to 44 of 120 ticks), and so in
    // #sulfur_cube_with_block_immune_to; it is not in #no_knockback.
    test_archetype_items();
    let source = Damage::fireworks(Some(crate::mobs::Who::Player), [2.0, 0.0, 0.0]);
    assert_eq!(source.kind, DamageKind::Fireworks);
    assert!(!source.no_knockback());
    let mut m = cube();
    m.extra.set_body(Some("minecraft:tnt".into()));
    let health = m.health;
    m.damage(level, 7.0, source);
    assert!((15..45).contains(&fuse(&m)), "fuse {}", fuse(&m));
    assert_eq!(m.health, health);
    assert!(m.velocity.x < 0.0);
    // Without a block it takes the hit, records it and is knocked away
    // from the rocket.
    let mut m = cube();
    m.damage(level, 1.0, source);
    assert_eq!(m.health, health - 1.0);
    assert_eq!(
        m.last_damage.map(|(d, _)| d.kind),
        Some(DamageKind::Fireworks)
    );
    assert!(m.velocity.x < 0.0);
}
