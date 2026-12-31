use super::*;
use crate::mobs::{Mob, Species};
use horizon_core::geometry::Vec3;
use horizon_core::nbt::Tag;
use std::sync::Arc;

fn cube() -> Mob {
    let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
    kind.species = Species::SulfurCube;
    Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0)
}

fn load(m: &mut Mob, fuse: i32) {
    let tag = Tag::compound([("fuse", Tag::Int(fuse))]);
    from_nbt(m, &tag);
}

fn saved_fuse(m: &Mob) -> Option<Tag> {
    let mut map = horizon_core::nbt::Compound::new();
    to_nbt(m, &mut map);
    map.get(&"fuse".into()).cloned()
}

/// `readAdditionalSaveData` stores the fuse verbatim: a value below the
/// -1 default is unprimed (`fuse >= 0` primes) and neither the server
/// tick nor the client tick counts it anywhere.
#[test]
fn a_loaded_negative_fuse_below_minus_one_round_trips() {
    test_archetype_items();
    let mut m = cube();
    m.extra.set_body(Some("minecraft:tnt".into()));
    load(&mut m, -50);
    assert_eq!(fuse(&m), -50);
    assert!(!primed(&m));
    let mut events = Vec::new();
    tick_fuse(&mut m, &mut events);
    assert_eq!(fuse(&m), -50, "tickFuse counts only a positive fuse down");
    assert!(!m.removed);
    client_tick(&mut m);
    assert_eq!(fuse(&m), -50);
    assert_eq!(saved_fuse(&m), Some(Tag::Int(-50)));
}

/// Loading a primed cube leaves `Invulnerable` as `Entity.load` read it:
/// only `primeTime` during play makes a cube permanently invulnerable.
#[test]
fn a_loaded_primed_cube_keeps_its_saved_invulnerable_flag() {
    let mut m = cube();
    m.invulnerable_flag = false; // saved as Invulnerable:0b
    load(&mut m, 40);
    assert!(primed(&m));
    assert_eq!(fuse(&m), 40);
    assert!(!m.invulnerable_flag, "loading must not force invulnerable");
    assert_eq!(saved_fuse(&m), Some(Tag::Int(40)));
    m.invulnerable_flag = true; // saved as Invulnerable:1b
    load(&mut m, 40);
    assert!(m.invulnerable_flag, "a saved 1b stays 1b");
}

/// The other half: priming during play still lights the fuse and makes
/// the cube invulnerable, including from a loaded negative fuse.
#[test]
fn priming_a_cube_loaded_with_a_negative_fuse_still_invulnerables_it() {
    test_archetype_items();
    let mut m = cube();
    m.extra.set_body(Some("minecraft:tnt".into()));
    load(&mut m, -50);
    assert!(!m.invulnerable_flag);
    assert!(prime(&mut m, false));
    assert!(primed(&m));
    assert_eq!(fuse(&m), 120);
    assert!(m.invulnerable_flag, "primeTime sets invulnerable");
    assert_eq!(saved_fuse(&m), Some(Tag::Int(120)));
}
