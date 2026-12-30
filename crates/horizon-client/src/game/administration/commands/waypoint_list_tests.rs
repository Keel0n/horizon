//! `/waypoint list` (`WaypointCommand.listWaypoints`): the transmitters of the source's level.
use crate::game::Game;
use crate::game::native_entity_refs::tests::with_game;
use crate::game::native_living_flags::tests::{guest, guest_server};

/// What the guest 12 is told by `command`.
fn told(game: &mut Game<'_>, command: &str) -> String {
    game.as_guest(12, |game| {
        game.chat_capture = Some(Vec::new());
        game.run_command(command);
        let said = game.chat_capture.take().unwrap_or_default();
        let said: Vec<_> = said.iter().map(horizon_client::text::Text::plain).collect();
        said.join("\n")
    })
    .unwrap()
}

#[test]
#[ignore = "daily"]
fn waypoint_list_is_of_one_level_and_of_every_player_in_it() {
    with_game(|game| {
        game.build_registries();
        game.set_allow_commands(true);
        guest_server(game, false, true);
        let _first = guest(game, 12);
        let hub = &mut game.lan.as_mut().unwrap().hub;
        hub.update_guest(12, |g| g.permission = 2);
        game.lan_update_waypoints();
        assert_eq!(
            told(game, "waypoint list"),
            "1 waypoint(s) in minecraft:overworld: guest12"
        );
        // One who joins after the first list.
        let _second = guest(game, 13);
        game.lan_update_waypoints();
        assert_eq!(
            told(game, "waypoint list"),
            "2 waypoint(s) in minecraft:overworld: guest12, guest13"
        );

        told(game, "summon armor_stand 3 64 5 {Tags:[\"w\"]}");
        told(
            game,
            "attribute @e[tag=w,limit=1] waypoint_transmit_range base set 100",
        );
        game.tick_waypoints();
        for command in [
            "effect give @s invisibility",
            "effect give guest13 invisibility",
        ] {
            told(game, command);
        }
        game.lan_update_waypoints();
        // The list of another level is its own, and leaves the stand tracked in this one.
        assert_eq!(
            told(game, "execute in the_nether run waypoint list"),
            "No waypoints in minecraft:the_nether"
        );
        assert_eq!(
            told(game, "waypoint list"),
            "1 waypoint(s) in minecraft:overworld: Armor Stand"
        );
        // Changing the icon tracks the hidden player at once.
        told(game, "waypoint modify @s color red");
        assert_eq!(
            told(game, "waypoint list"),
            "2 waypoint(s) in minecraft:overworld: guest12, Armor Stand"
        );
    });
}
