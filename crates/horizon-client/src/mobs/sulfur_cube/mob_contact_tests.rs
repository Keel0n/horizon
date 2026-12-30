use super::*;
use std::sync::Arc;

#[test]
#[ignore = "daily"]
fn mob_tick_contacts_only_overlapping_pushable_mobs_with_a_hot_body() {
    let mut test_level = crate::health::TestLevel::new(0);
    let level = &mut test_level.level();
    test_archetype_items();
    let victim = |id: u32, at: Vec3, alive: bool| {
        let mut m = Mob::new(id, crate::mobs::sensor_scan_tests::kind(), at, 0.0);
        if !alive {
            m.health = 0.0;
        }
        m.seen(None, &crate::items::Items::empty())
    };
    let others = [
        victim(2, Vec3::ZERO, true),
        victim(3, Vec3::new(8.0, 0.0, 0.0), true),
        victim(4, Vec3::ZERO, false),
    ];
    crate::mobs::world::with_test_world(&others, |w, types| {
        for no_ai in [true, false] {
            for body in [
                None,
                Some("minecraft:white_concrete_powder"),
                Some("minecraft:magma_block"),
            ] {
                let mut m = Mob::new(
                    1,
                    Arc::new(types.types["minecraft:sulfur_cube"].clone()),
                    Vec3::ZERO,
                    0.0,
                );
                m.no_ai = no_ai;
                m.no_gravity = true;
                m.persistent = true;
                m.extra.set_body(body.map(Into::into));
                let mut events = Vec::new();
                assert!(m.tick(w, level, &mut events));
                let hits: Vec<_> = events
                    .iter()
                    .filter_map(|event| match event {
                        MobEvent::DamageMob {
                            target,
                            amount,
                            source,
                        } => Some((*target, *amount, source.kind)),
                        _ => None,
                    })
                    .collect();
                if body == Some("minecraft:magma_block") {
                    assert_eq!(hits, [(2, 1.0, DamageKind::SulfurCubeHot)], "NoAI={no_ai}");
                } else {
                    assert!(hits.is_empty(), "{body:?}, NoAI={no_ai}: {hits:?}");
                }
            }
        }
    });
}
