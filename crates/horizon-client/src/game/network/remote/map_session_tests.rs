//! `ClientPacketListener.handleLogin` / `handleRespawn`: the maps belong to the `ClientLevel`,
//! so a login starts with none and a dimension change keeps them.
use crate::game::native_entity_refs::tests::with_client_game;
use horizon_protocol::{
    connection::Pipe,
    packets::play::{self, Clientbound},
};

fn spawn(dimension: &str) -> play::SpawnInfo {
    play::SpawnInfo {
        dimension_type: 0,
        dimension: dimension.into(),
        game_type: 0,
        previous_game_type: None,
        flat: true,
        last_death: None,
        portal_cooldown: 0,
        sea_level: 63,
    }
}

fn login() -> Clientbound {
    Clientbound::Login(play::Login {
        player_id: 7,
        hardcore: false,
        levels: vec!["minecraft:overworld".into(), "minecraft:the_nether".into()],
        max_players: 1,
        chunk_radius: 8,
        simulation_distance: 8,
        reduced_debug_info: false,
        show_death_screen: true,
        limited_crafting: false,
        spawn: spawn("minecraft:overworld"),
        online_mode: false,
        enforces_secure_chat: false,
    })
}

#[test]
#[ignore = "daily"]
fn a_login_forgets_the_last_worlds_maps_and_a_respawn_keeps_them() {
    with_client_game(|game| {
        let (client, _server) = Pipe::pair();
        game.connect_local(client, "MapSessionTest").unwrap();
        game.handle_packet(login()).unwrap();
        game.handle_packet(Clientbound::MapItemData(play::MapItemData {
            map_id: 0,
            scale: 0,
            locked: false,
            decorations: None,
            patch: None,
        }))
        .unwrap();
        game.handle_packet(Clientbound::Respawn(play::Respawn {
            spawn: spawn("minecraft:the_nether"),
            keep: 3,
        }))
        .unwrap();
        assert!(game.with_map(0, |_| ()).is_some());
        // The next world or server: its map 0 is not this one.
        game.handle_packet(login()).unwrap();
        assert!(game.with_map(0, |_| ()).is_none());
    });
}
