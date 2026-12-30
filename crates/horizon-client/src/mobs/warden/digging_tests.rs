use super::*;
use crate::mobs::MobTypes;
use std::sync::Arc;

fn mob(kind: &str) -> Option<Mob> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.local/horizon-client")
        .join(horizon_core::VANILLA_VERSION);
    if !root.join("entity-types.json").exists() {
        return None;
    }
    let data = MobTypes::load(&root).ok()?;
    let kind = Arc::new(data.types.get(kind)?.clone());
    Some(Mob::new(
        1,
        kind,
        horizon_core::geometry::Vec3::new(0.0, 4.0, 0.0),
        0.0,
    ))
}

/// `Warden.clientDiggingParticles` (#8614): while the emerging or digging
/// animation is under 4500 ms the client wants 30 block particles a tick,
/// so `client_tick` has to hand the event to the caller instead of
/// dropping it.
#[test]
fn an_emerging_warden_hands_its_digging_particles_back() {
    let Some(mut m) = mob("minecraft:warden") else {
        return;
    };
    let mut out = Vec::new();
    // The client moves the age on before it ticks (`tickCount++`), so a
    // warden's first client tick is never at age 0, a heartbeat tick.
    m.age += 1;
    client_tick(&mut m, &mut out);
    assert!(out.is_empty(), "a standing warden digs nothing: {out:?}");

    set_pose(&mut m, Pose::Emerging);
    client_tick(&mut m, &mut out);
    assert!(
        out.iter()
            .any(|e| matches!(e, MobEvent::DigParticles { .. })),
        "an emerging warden digs: {out:?}"
    );

    // Past 4500 ms the animation has played out.
    m.age += 20 * 5;
    out.clear();
    client_tick(&mut m, &mut out);
    assert!(
        !out.iter()
            .any(|e| matches!(e, MobEvent::DigParticles { .. })),
        "the animation is over: {out:?}"
    );
}

/// A vibration from guest U must not anger the warden against guest V
/// just because V is the player it sees this tick: the info names U by
/// UUID, so the anger is skipped unless U is the player seen. (The mob
/// tick binds U as the seen player while the vibration travels; this is
/// the delivery side of the same rule.)
#[test]
#[ignore = "daily"]
fn a_vibration_from_another_player_does_not_anger_the_guest_it_sees() {
    assert!(
        crate::mobs::world::with_test_world(&[], |w, types| {
            let anger_seen_by = |seen_uuid: [i32; 4]| {
                let mut m = Mob::new(
                    1,
                    std::sync::Arc::new(types.types["minecraft:warden"].clone()),
                    Vec3::new(0.5, 64.0, 0.5),
                    0.0,
                );
                register(&mut m);
                let mut seen = crate::mobs::world::test_player(Vec3::new(2.5, 64.0, 0.5));
                seen.uuid = seen_uuid;
                let mut w = w.clone();
                w.player = Some(seen);
                let info = Info {
                    event: "minecraft:splash",
                    distance: 2.0,
                    pos: [2.5, 64.0, 0.5],
                    source: Some(Who::Player.into()),
                    owner: None,
                    source_uuid: Some([1, 2, 3, 4]),
                    owner_uuid: None,
                };
                let mut events = Vec::new();
                receive_vibration(&mut m, &w, info, &mut events);
                m.extra.warden.as_ref().unwrap().anger.anger_of(Who::Player)
            };
            assert_eq!(
                anger_seen_by([5, 6, 7, 8]),
                0,
                "guest V seen, guest U heard: no anger"
            );
            assert!(
                anger_seen_by([1, 2, 3, 4]) > 0,
                "the heard guest seen: anger"
            );
            // The same rule for a landed projectile: the warden's anger
            // is for the shooter the info names by UUID (`owner_uuid`),
            // so a different player seen this tick takes none of it.
            let projectile_anger_seen_by = |seen_uuid: [i32; 4]| {
                let mut m = Mob::new(
                    1,
                    std::sync::Arc::new(types.types["minecraft:warden"].clone()),
                    Vec3::new(0.5, 64.0, 0.5),
                    0.0,
                );
                register(&mut m);
                let mut seen = crate::mobs::world::test_player(Vec3::new(2.5, 64.0, 0.5));
                seen.uuid = seen_uuid;
                let mut w = w.clone();
                w.player = Some(seen);
                let info = Info {
                    event: "minecraft:projectile_land",
                    distance: 2.0,
                    pos: [2.5, 64.0, 0.5],
                    source: Some(Who::Mob(42).into()),
                    owner: Some(Who::Player),
                    source_uuid: None,
                    owner_uuid: Some([1, 2, 3, 4]),
                };
                let mut events = Vec::new();
                receive_vibration(&mut m, &w, info, &mut events);
                m.extra.warden.as_ref().unwrap().anger.anger_of(Who::Player)
            };
            assert_eq!(
                projectile_anger_seen_by([5, 6, 7, 8]),
                0,
                "guest V seen, guest U's arrow landed: no anger"
            );
            assert!(
                projectile_anger_seen_by([1, 2, 3, 4]) > 0,
                "guest U seen, guest U's arrow landed: anger"
            );
        }),
        "the prepared resources the test world needs are present"
    );
}

/// #13873: `AngerManagement` keys a suspect by the entity, so a warden angered by a
/// vibration alone saves the UUID of the player who made it. Vanilla 26.4.1 saves
/// `[I; 1100571785, 643185331, -1474652091, 687307347]` for the player `ParityObserver`.
#[test]
#[ignore = "daily"]
fn a_vibration_saves_the_uuid_of_the_player_who_made_it() {
    const PLAYER: [i32; 4] = [1_100_571_785, 643_185_331, -1_474_652_091, 687_307_347];
    assert!(
        crate::mobs::world::with_test_world(&[], |w, types| {
            let mut m = Mob::new(
                1,
                std::sync::Arc::new(types.types["minecraft:warden"].clone()),
                Vec3::new(0.5, 64.0, 0.5),
                0.0,
            );
            register(&mut m);
            let mut seen = crate::mobs::world::test_player(Vec3::new(2.5, 64.0, 0.5));
            seen.uuid = PLAYER;
            let mut w = w.clone();
            // A touch saves the first guest's identity without forcing the LAN
            // player selector to ignore the second guest's incoming vibration.
            let mut first = seen.clone();
            first.uuid = [42; 4];
            w.player = Some(first);
            do_push(&mut m, &w, Who::Player, &mut Vec::new());
            let state = m.extra.warden.as_ref().unwrap();
            assert_eq!(state.anger.player(), Some([42; 4]));
            assert_eq!(state.hurt_players().next(), None);
            w.player = Some(seen);
            let info = Info {
                event: "minecraft:splash",
                distance: 2.0,
                pos: [2.5, 64.0, 0.5],
                source: Some(Who::Player.into()),
                owner: None,
                source_uuid: Some(PLAYER),
                owner_uuid: None,
            };
            receive_vibration(&mut m, &w, info, &mut Vec::new());
            let tag = crate::entity_nbt::mob_to_nbt(&m, [9; 4], None, None, |_| None);
            let suspects = tag.get("anger").and_then(|a| a.get("suspects"));
            let Some(horizon_core::nbt::Tag::List(suspects)) = suspects else {
                panic!("the anger is saved as a suspects list");
            };
            assert_eq!(suspects.len(), 2);
            assert_eq!(
                crate::save::uuid_from_tag(suspects[1].get("uuid")),
                Some([42; 4])
            );
            assert_eq!(
                crate::save::uuid_from_tag(suspects[0].get("uuid")),
                Some(PLAYER)
            );
        }),
        "vanilla data is missing"
    );
}
