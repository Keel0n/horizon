//! #28901: a warden angry at one player still hears the others. The expected values are what
//! `Warden.VibrationUser.onReceiveVibration` gave in vanilla 26.4.1 for two survival players.
use super::*;
use crate::mobs::player_selection::{PlayerSelection, TickPlayer};

const ONE: [i32; 4] = [1; 4];
const TWO: [i32; 4] = [2; 4];

/// What the warden remembers after a step: the anger at each player, the x of the disturbance
/// and the player it is angry at.
type Row = ([i32; 2], Option<i32>, Option<[i32; 4]>);

/// Play `plan` as the mob tick does. `a` and `b` are a step of player one and two, `A` and `B`
/// their landed projectile, `T` makes player one the attack target, `C` puts player one in
/// creative mode. `D` puts player two in creative, `L` removes them from the level,
/// `S` restores both in survival and `t` runs the periodic anger update.
fn play(plan: &str) -> Vec<Row> {
    play_with_sounds(plan).into_iter().map(|r| r.0).collect()
}

/// [`play`] with the listening sounds of each step.
fn play_with_sounds(plan: &str) -> Vec<(Row, Vec<&'static str>)> {
    let mut rows = Vec::new();
    assert!(crate::mobs::world::with_test_world(&[], |w, types| {
        let at = |x: f64, uuid| {
            let mut p = crate::mobs::world::test_player(Vec3::new(x, 64.0, 0.5));
            p.uuid = uuid;
            p
        };
        let players = [at(-4.5, ONE), at(5.5, TWO)];
        let select = |creative: Option<usize>| {
            let tick_player = |i: usize| {
                let mut view = players[i].clone();
                view.creative = creative == Some(i);
                TickPlayer {
                    entity_id: 100 + i as u32,
                    connection: Some(i as u32),
                    view,
                }
            };
            PlayerSelection::new(vec![tick_player(0), tick_player(1)], Some(100)).unwrap()
        };
        let survival = select(None);
        let first_creative = select(Some(0));
        let second_creative = select(Some(1));
        let alone = PlayerSelection::new(vec![survival.players()[0].clone()], Some(100)).unwrap();
        let mut selection = &survival;
        let mut w = w.clone();
        w.player_selection = Some(selection);
        let kind = std::sync::Arc::new(types.types["minecraft:warden"].clone());
        let mut m = Mob::new(1, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
        register(&mut m);
        for step in plan.chars() {
            if matches!(step, 'C' | 'D' | 'L' | 'S') {
                selection = match step {
                    'C' => &first_creative,
                    'D' => &second_creative,
                    'L' => &alone,
                    _ => &survival,
                };
                w.player_selection = Some(selection);
                continue;
            }
            let mut events = Vec::new();
            let source = usize::from(step.eq_ignore_ascii_case(&'b'));
            // `lan_mobs::player_for`: the bound player, else the one the vibration names.
            let bound = m.extra.warden.as_ref().unwrap().hurt_players().next();
            let seen = bound.map_or(source, |uuid| usize::from(uuid == TWO));
            assert!(selection.reset(100 + seen as u32, true));
            if step == 't' {
                tick_anger(&mut m, &w);
            } else if step == 'T' {
                warden_brain::mem(&mut m)
                    .attack_target
                    .set_opt(Some(Who::Player));
            } else {
                let shot = step.is_ascii_uppercase();
                let p = &players[source];
                let info = Info {
                    event: "minecraft:step",
                    distance: 3.0,
                    pos: [p.position.x, p.position.y, p.position.z],
                    source: (!shot).then(|| Who::Player.into()),
                    owner: shot.then_some(Who::Player),
                    source_uuid: (!shot).then_some(p.uuid),
                    owner_uuid: shot.then_some(p.uuid),
                };
                receive_vibration(&mut m, &w, info, &mut events);
            }
            // The AI step comes after the vibration.
            handle_hurt(&mut m, &w, &mut Vec::new());
            let st = m.extra.warden.as_mut().unwrap();
            // The anger tick keeps the tick on the player it is angry at.
            if st.anger.hurt_player.is_none() {
                st.anger.hurt_player = st.anger.player;
            }
            let anger = [ONE, TWO].map(|uuid| st.anger.player_anger(uuid));
            let disturbance = st.brain.mem.disturbance_location.value().map(|p| p[0]);
            // The next tick's view answers who it is angry at.
            let bound = st.anger.hurt_player.unwrap();
            assert!(selection.reset(100 + u32::from(bound == TWO), true));
            let mut next = m.clone();
            handle_hurt(&mut next, &w, &mut Vec::new());
            let angry_at = entity_angry_at(&next, &w).map(|_| w.selected_player().unwrap().uuid);
            let sounds = events.iter().filter_map(|e| match e {
                MobEvent::Sound(name, ..) if name.contains("listening") => Some(*name),
                _ => None,
            });
            rows.push(((anger, disturbance, angry_at), sounds.collect()));
        }
    }));
    rows
}

#[test]
#[ignore = "daily"]
fn a_second_players_steps_add_up_and_turn_the_warden() {
    assert_eq!(
        play("abbb"),
        [
            ([35, 0], Some(-5), None),
            ([35, 35], Some(-5), None),
            ([35, 70], Some(5), None),
            ([35, 105], Some(5), Some(TWO)),
        ]
    );
    let last = |plan: &str| play(plan).pop().unwrap();
    assert_eq!(last("aaab"), ([105, 35], Some(-5), Some(ONE)));
    // A landed projectile adds 10, then 35 while the last one is fresh.
    assert_eq!(last("bA"), ([10, 35], Some(-5), None));
    assert_eq!(last("AB"), ([10, 35], Some(5), None));
}

/// The attack target stays while the anger at the other player passes it.
#[test]
#[ignore = "daily"]
fn an_attacked_player_stays_the_target_while_another_angers_the_warden() {
    let rows = play("aaaTbbbbb");
    let second: Vec<i32> = rows[4..].iter().map(|r| r.0[1]).collect();
    assert_eq!(second, [35, 70, 105, 140, 150]);
    assert!(rows[4..].iter().all(|r| r.0[0] == 105 && r.2 == Some(ONE)));
}

/// A vibration that lands on the tick that turns to the other player still counts:
/// `increaseAnger` adds to the anger of its own source.
#[test]
#[ignore = "daily"]
fn a_vibration_counts_on_the_tick_that_turns_to_another_player() {
    let anger: Vec<[i32; 2]> = play("abba").iter().map(|r| r.0).collect();
    assert_eq!(anger, [[35, 0], [35, 35], [35, 70], [70, 70]]);
}

/// `getAngerLevel` takes the highest anger of all suspects, so 70 at the second player is
/// already the agitated sound.
#[test]
#[ignore = "daily"]
fn the_listening_sound_follows_the_angriest_player() {
    let sounds: Vec<_> = play_with_sounds("abb").into_iter().map(|r| r.1).collect();
    assert_eq!(
        sounds,
        [
            ["entity.warden.listening"],
            ["entity.warden.listening"],
            ["entity.warden.listening_angry"],
        ]
    );
}

/// `getTopSuspect` skips player one in creative mode, whose anger is higher.
#[test]
#[ignore = "daily"]
fn a_player_it_cannot_target_does_not_hide_the_other() {
    let rows = play("aaaaCbbb");
    let last = rows.last().unwrap();
    assert_eq!((last.0, last.2), ([140, 105], Some(TWO)));
}

#[test]
#[ignore = "daily"]
fn a_creative_suspect_is_forgotten_while_an_absent_one_cools() {
    // At 70 each, player one still has the live slot.
    assert_eq!(play("aabbDtSb").last().unwrap().0, [69, 35]);
    assert_eq!(play("aabbLtSb").last().unwrap().0, [69, 104]);
}
