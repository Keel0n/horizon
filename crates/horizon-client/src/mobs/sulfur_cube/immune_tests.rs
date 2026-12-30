use super::*;
use crate::mobs::{Mob, Species};
use std::sync::Arc;

fn cube(head: Option<&str>) -> Mob {
    let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
    kind.species = Species::SulfurCube;
    let mut m = Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0);
    m.extra.set_body(head.map(Into::into));
    m
}

/// `#sulfur_cube_with_block_immune_to` has these too: a cube with a block
/// loses no health to any of them (and `hurtServer` still answers true), a cube without one does.
#[test]
fn a_cube_with_a_block_shrugs_off_the_whole_tag() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    for kind in [
        DamageKind::FallingAnvil,
        DamageKind::FallingBlock,
        DamageKind::FallingStalactite,
        DamageKind::DryOut,
        DamageKind::Spit,
        DamageKind::Stalagmite,
        DamageKind::SulfurCubeHot,
        DamageKind::WindCharge,
    ] {
        let mut m = cube(Some("minecraft:dirt"));
        let health = m.health;
        // `SulfurCube.hurtServer` returns true for these, though no health is lost.
        assert!(m.damage(level, 1.0, Damage::of(kind)), "{kind:?}");
        assert_eq!(m.health, health, "{kind:?}");
        let mut m = cube(None);
        assert!(m.damage(level, 1.0, Damage::of(kind)), "{kind:?}");
        assert_eq!(m.health, health - 1.0, "{kind:?}");
    }
}

/// `SulfurCube.knockback` with `comesFromEffect`: a sprint hit's extra push (power 0.5) is
/// `0.5 * 0.25` of the plain push, a Knockback II hit's (power 1.0) a quarter of it.
#[test]
fn an_effect_push_is_a_fraction_of_the_blows_own() {
    let push = |scale: f32| {
        launch(
            (1.0, 0.5),
            0.0,
            4.0,
            (1.0, 0.0),
            [-2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            1.0,
            None,
            scale,
        )
    };
    let plain = push(1.0);
    assert!(plain[0].abs() > 0.01, "the plain push moves it: {plain:?}");
    for (power, scale) in [(0.5_f32, 0.125_f64), (1.0, 0.25)] {
        let extra = push(power * 0.25);
        for axis in 0..3 {
            assert!(
                (extra[axis] - plain[axis] * scale).abs() < 1.0e-6,
                "{power}: {extra:?} against {plain:?}"
            );
        }
    }
}

/// outside the tag (`magic`) a cube with a block is hurt.
#[test]
fn a_cube_with_a_block_takes_magic() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    let mut m = cube(Some("minecraft:dirt"));
    let health = m.health;
    assert!(m.damage(level, 1.0, Damage::of(DamageKind::Magic)));
    assert_eq!(m.health, health - 1.0);
}
