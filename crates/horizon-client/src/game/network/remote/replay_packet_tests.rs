//! Play a session's snapshot and later packets, then rebuild the same frame on a seek.
use crate::game::{Game, native_entity_refs::tests::with_client_game};
use horizon_client::studio::{Metadata, StudioRecorder};
use horizon_protocol::packets::play::{self, Clientbound as C};

fn record_and_open(game: &mut Game<'_>, later: &[(u32, C)]) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.mcpr");
    let recorder = StudioRecorder::start(path.clone(), Metadata::default())
        .unwrap()
        .with_own_player(game.remote.as_ref().unwrap().profile);
    game.dump_world_snapshot_to_recorder(&recorder);
    for (time, packet) in later {
        recorder.record_filtered_at(*time, packet);
    }
    recorder.stop().unwrap();
    game.remote = None;
    assert_eq!(
        game.open_studio_replay(path.to_str().unwrap()).unwrap()["ok"],
        true
    );
}

#[test]
#[ignore = "daily"]
fn anonymous_players_spawn_from_the_snapshot_and_the_stream() {
    use horizon_protocol::entity_data::{Value, serializer};
    with_client_game(|game| {
        game.init_remote_for_replay().unwrap();
        let kind = game
            .remote
            .as_ref()
            .unwrap()
            .builtin
            .get("minecraft:entity_type")
            .unwrap()
            .id("minecraft:player")
            .unwrap();
        let player = |id, uuid| {
            [
                C::PlayerInfoUpdate(play::PlayerInfoUpdate {
                    actions: 1 | 8,
                    entries: vec![play::PlayerInfo {
                        uuid,
                        name: Some("Other".into()),
                        listed: Some(false),
                        ..Default::default()
                    }],
                }),
                C::AddEntity(play::AddEntity {
                    id,
                    uuid,
                    kind,
                    position: [1., 64., 1.],
                    velocity: [0.; 3],
                    pitch: 0,
                    yaw: 0,
                    head_yaw: 0,
                    data: 0,
                }),
                C::SetEntityData(play::SetEntityData {
                    id,
                    values: vec![(16, serializer::BYTE, Value::Byte(0x7e))],
                }),
                C::PlayerInfoRemove(play::PlayerInfoRemove { uuids: vec![uuid] }),
            ]
        };
        for packet in player(50, 90) {
            game.handle_packet(packet).unwrap();
        }
        let [info, add, data, remove] = player(51, 91);
        record_and_open(game, &[(100, info), (100, add), (100, data), (200, remove)]);
        for at in [0, 100, 200, 0, 200] {
            game.seek_studio_replay(at).unwrap();
            game.update_remote_skins();
            let remote = game.remote.as_ref().unwrap();
            assert_eq!(remote.level_players.contains_key(&51), at >= 100);
            for id in 50..=if at < 100 { 50 } else { 51 } {
                let (uuid, name) = remote.level_player(id).expect("anonymous body");
                assert!(![90, 91].contains(&uuid));
                assert!(name.is_none() && !remote.listed.contains(&uuid));
                let mob = game.mobs.iter().find(|m| m.id == id as u32).unwrap();
                assert_eq!(
                    mob.skin.as_deref(),
                    Some(horizon_client::tab_list::default_skin(uuid))
                );
                assert_eq!(mob.extra.hidden_model_parts, 1);
            }
        }
    });
}

#[test]
#[ignore = "daily"]
fn rewinding_before_the_recorders_swing_clears_it() {
    with_client_game(|game| {
        game.init_remote_for_replay().unwrap();
        game.remote.as_mut().unwrap().entity_id = 1;
        let swing = C::SwingAnimation(play::SwingAnimation {
            id: 1,
            hand: 0,
            kind: 0,
            duration: 6,
        });
        record_and_open(game, &[(100, swing)]);
        game.export_replay_to(100.).unwrap();
        assert!(game.swing.swinging());
        game.seek_studio_replay(0).unwrap();
        assert!(!game.swing.swinging());
        game.seek_studio_replay(100).unwrap();
        assert!(game.swing.swinging());
    });
}
