use super::*;
use crate::mobs::{Damage, DamageKind, Mob, Species};
use horizon_core::geometry::Vec3;
use std::sync::Arc;

fn tnt_cube() -> Mob {
    test_archetype_items();
    let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
    kind.species = Species::SulfurCube;
    let mut m = Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0);
    m.extra.set_body(Some("minecraft:tnt".into()));
    m
}

#[test]
#[ignore = "daily"]
fn mob_tick_counts_the_fuse_but_keeps_noai_cooldowns_still() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    crate::mobs::world::with_test_world(&[], |w, _| {
        for no_ai in [true, false] {
            let mut m = tnt_cube();
            m.no_ai = no_ai;
            m.no_gravity = true;
            m.persistent = true;
            m.extra.counter2 = 4; // loaded fuse 3
            m.extra.ints[3] = 100;
            m.extra.scratch[2] = 10;
            let mut events = Vec::new();
            for remaining in [2, 1] {
                assert!(m.tick(w, level, &mut events));
                assert_eq!(fuse(&m), remaining);
                assert_eq!(m.extra.ints[3], if no_ai { 100 } else { 97 + remaining });
                assert_eq!(m.extra.scratch[2], if no_ai { 10 } else { 7 + remaining });
            }
            assert!(!m.tick(w, level, &mut events));
            assert!(m.removed);
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, MobEvent::Explode(..)))
                    .count(),
                1
            );
            assert!(!m.tick(w, level, &mut events));
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, MobEvent::Explode(..)))
                    .count(),
                1
            );
        }
    });
}

/// `SulfurCube.tickFuse` at zero marks the discard the corpses pass
/// reads: vanilla drops the lead and runs the death effects before
/// `discard()`, which a plain removal (`removed` alone) never reaches.
#[test]
#[ignore = "daily"]
fn a_fuse_at_zero_is_marked_for_its_death_effects_and_lead() {
    let ran = crate::mobs::world::with_test_world(&[], |_, _| {
        let mut events = Vec::new();
        let mut m = tnt_cube();
        m.extra.leash = Some(super::super::leash::Holder::Player);
        m.extra.counter2 = 4; // fuse 3
        tick_fuse(&mut m, &mut events);
        assert!(!m.removed && !m.extra.fuse_discarded, "still counting");
        // fuse 1, then 0: the discard tick.
        tick_fuse(&mut m, &mut events);
        assert!(!m.removed && !m.extra.fuse_discarded, "one tick left");
        tick_fuse(&mut m, &mut events);
        assert!(
            m.removed && m.extra.fuse_discarded,
            "discarded with its death effects and lead still to run"
        );
    });
    assert!(ran, "vanilla data is missing");
}

#[test]
fn no_fuse_is_lit_while_tnt_does_not_explode() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    // primeTime checks the tnt_explodes rule: no fuse, no invulnerability,
    // and no draw for the short fuse.
    let mut m = tnt_cube();
    let state = m.random.state();
    set_tnt_explodes(false);
    m.damage(level, 5.0, Damage::of(DamageKind::Explosion));
    let lit = prime(&mut m, true);
    let (unprimed, vulnerable) = (!primed(&m), !m.invulnerable_flag);
    set_tnt_explodes(true);
    assert!(!lit && unprimed && vulnerable);
    assert_eq!(m.random.state(), state);
    assert!(prime(&mut m, false));
    assert!(m.invulnerable_flag);
}

#[test]
#[ignore = "daily"]
fn a_fuse_running_out_while_tnt_does_not_explode_makes_no_blast() {
    // tickFuse: the blast (and its source) only with tnt_explodes, the
    // discard either way.
    let mut events = Vec::new();
    let ran = crate::mobs::world::with_test_world(&[], |_, _| {
        let mut m = tnt_cube();
        assert!(prime(&mut m, false));
        m.extra.counter2 = 2; // fuse 1, 0 after this tick
        set_tnt_explodes(false);
        tick_fuse(&mut m, &mut events);
        set_tnt_explodes(true);
        assert!(m.removed);
    });
    if !ran {
        return; // needs the prepared 26.3 data
    }
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, MobEvent::Explode(..) | MobEvent::ExplosionSource { .. })),
        "{events:?}"
    );
}
