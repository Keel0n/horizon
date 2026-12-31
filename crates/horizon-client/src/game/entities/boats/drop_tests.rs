use crate::game::game_tests::tests::server_game;

/// `VehicleEntity.destroy`: a broken boat drops its item under the
/// vehicle's `CustomName` (`DataComponents.CUSTOM_NAME`).
#[test]
#[ignore = "daily"]
fn a_broken_boat_drops_its_item_under_its_name() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    game.build_registries();
    game.set_allow_commands(true);
    assert!(game.run_command(r#"summon oak_boat 8.5 64 8.5 {CustomName:"Raft"}"#));
    assert_eq!(game.boats.len(), 1);
    assert_eq!(game.hurt_boat_result(0, 100.0, false, None), Some(true));
    assert!(game.boats.is_empty(), "the boat is broken");
    assert_eq!(game.dropped.len(), 1, "the boat item alone");
    let stack = &game.dropped[0].stack;
    assert_eq!(&*stack.item, "minecraft:oak_boat");
    assert_eq!(
        stack.custom_name().as_deref(),
        Some("Raft"),
        "the drop is named as the boat was"
    );
}
