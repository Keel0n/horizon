use super::*;
use crate::{items::ItemStack, mobs::world::with_test_world};
use std::sync::Arc;

/// The mob the game makes of a conversion event (`Game::convert_to` or,
/// for a plain spawn, `spawn_mob` plus `apply_setup` without the spawn
/// finalization's random gear).
fn resolve(event: &MobEvent, types: &crate::mobs::MobTypes) -> Option<Mob> {
    let new =
        |kind: &str, at: Vec3, yaw: f32| Mob::new(2, Arc::new(types.types[kind].clone()), at, yaw);
    match event {
        MobEvent::Convert {
            from, kind, params, ..
        } => {
            let mut m = new(kind, from.position, from.yaw);
            crate::mobs::conversion::single(from, &mut m, *params);
            Some(m)
        }
        MobEvent::SpawnKind { kind, at, setup } => {
            let mut m = new(kind, Vec3::new(at[0], at[1], at[2]), setup.yaw);
            m.persistent = setup.persistent;
            if setup.baby {
                m.extra.age = -24000;
            }
            Some(m)
        }
        _ => None,
    }
}

/// `Zombie.drowningTracker` / `Husk`: the last tick of the conversion
/// under water turns the mob into `into`; what comes out (None only
/// without the extracted vanilla data).
fn drown(kind: &str, dress: impl FnOnce(&mut Mob)) -> Option<Mob> {
    let mut out = None;
    with_test_world(&[], |w, types| {
        let mut m = Mob::new(
            1,
            Arc::new(types.types[kind].clone()),
            Vec3::new(0.5, 64.0, 0.5),
            30.0,
        );
        dress(&mut m);
        m.fluids.eye_in_water = true;
        m.extra.counter2 = 1;
        let mut test_level = crate::health::TestLevel::new(0);
        let level = &mut test_level.level();
        let mut events = Vec::new();
        let mut cx = Cx {
            w,
            level,
            events: &mut events,
        };
        custom_server_ai_step(&mut m, &mut cx);
        assert!(m.removed, "the {kind} is discarded");
        let new = events.iter().find_map(|e| resolve(e, types));
        out = Some(new.expect("the conversion makes a new mob"));
    });
    out
}

#[test]
#[ignore = "daily"]
fn a_drowning_zombie_keeps_its_gear_and_name_tag() {
    let Some(d) = drown("minecraft:zombie", |m| {
        m.custom_name = Some("Bob".into());
        m.name_visible = true;
        m.persistent = true;
        m.extra.set_slot_stack(
            horizon_items::equipment::HEAD,
            Some(ItemStack::new("minecraft:iron_helmet", 1)),
        );
        m.extra
            .set_main_hand_stack(Some(ItemStack::new("minecraft:iron_sword", 1)));
        m.extra.drop_chances = Some(Box::new([2.0; 8]));
        m.extra.pick_up_loot = true;
        m.add_effect("minecraft:speed", 600, 1);
    }) else {
        return;
    };
    assert_eq!(d.species(), Species::Drowned);
    assert_eq!(d.custom_name.as_deref(), Some("Bob"));
    assert!(d.name_visible && d.persistent);
    assert_eq!(d.extra.head_id(), Some("minecraft:iron_helmet"));
    assert_eq!(
        d.extra.slot_id(horizon_items::equipment::HEAD),
        Some("minecraft:iron_helmet")
    );
    assert_eq!(
        d.extra.main_hand_stack().map(|s| &*s.item),
        Some("minecraft:iron_sword")
    );
    assert_eq!(d.extra.drop_chances.as_deref(), Some(&[2.0; 8]));
    assert!(d.extra.pick_up_loot);
    assert!(d.has_effect("minecraft:speed"));
    assert_eq!(d.position, Vec3::new(0.5, 64.0, 0.5));
}

#[test]
#[ignore = "daily"]
fn a_husk_turns_into_a_zombie_with_its_flags() {
    let Some(z) = drown("minecraft:husk", |m| {
        m.custom_name = Some("Dusty".into());
        m.no_ai = false;
        m.silent = true;
        m.extra.age = i32::MIN / 2;
        m.extra.set_slot_stack(
            horizon_items::equipment::FEET,
            Some(ItemStack::new("minecraft:golden_boots", 1)),
        );
        m.extra.left_handed = true;
    }) else {
        return;
    };
    assert_eq!(z.species(), Species::Zombie);
    assert_eq!(z.custom_name.as_deref(), Some("Dusty"));
    assert!(z.silent && z.is_baby() && z.extra.left_handed);
    assert_eq!(
        z.extra.slot_id(horizon_items::equipment::FEET),
        Some("minecraft:golden_boots")
    );
}
