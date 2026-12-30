use super::*;
use crate::game::game_tests::tests::server_game;
use horizon_core::position::BlockPos;

/// What vanilla 26.4.1 gives (the harness group `item modify loot functions`).
#[test]
#[ignore = "daily"]
fn item_modify_runs_the_functions_of_a_loot_table() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    game.build_registries();
    game.load_server_loot();
    game.set_allow_commands(true);
    game.block_ticks
        .add_empty_chunk(BlockPos::new(0, 0, 0).chunk())
        .unwrap();
    assert!(game.run_command("forceload add 0 0 15 15"));
    assert!(game.run_command("setblock 4 200 4 chest"));
    // The commands below run as a player, which a dedicated server's own source is not.
    game.options.dedicated = None;
    crate::game::native_entity_refs::tests::bind_local_player(&mut game, 1, 99);
    let mut modified = |item: &str, function: &str| {
        for command in [
            format!("item replace block 4 200 4 container.0 with {item}"),
            format!("item modify block 4 200 4 container.0 {function}"),
        ] {
            assert!(game.run_command(&command), "{command}");
        }
        game.slot_get(&Slot::Block([4, 200, 4], 0)).unwrap()
    };
    for (item, function, want) in [
        (
            "beef 5",
            "{type:\"furnace_smelt\"}",
            ("minecraft:cooked_beef", 5),
        ),
        (
            "stick 5",
            "{type:\"set_item\",item:\"diamond\"}",
            ("minecraft:diamond", 5),
        ),
    ] {
        let stack = modified(item, function);
        assert_eq!((&*stack.item, stack.count), want, "{function}");
    }
    let sword = modified(
        "diamond_sword",
        "{type:\"enchant_randomly\",options:\"mending\"}",
    );
    assert_eq!(sword.enchantment_level("minecraft:mending"), 1);
    let bundle = modified(
        "bundle",
        "{type:\"set_contents\",component:\"bundle_contents\",\
         entries:[{type:\"item\",name:\"minecraft:stone\"}]}",
    );
    let held = &bundle.data().unwrap().bundle_contents;
    assert_eq!(held.len(), 1);
    assert_eq!((&*held[0].item, held[0].count), ("minecraft:stone", 1));
    // A condition inside another function sees who runs the command.
    for (entity, want) in [("player", 4), ("pig", 9)] {
        let bundle = modified(
            "bundle[bundle_contents=[{id:\"stone\",count:9}]]",
            &format!(
                "{{type:\"modify_contents\",component:\"bundle_contents\",\
                 modifier:{{type:\"set_count\",count:4,condition:{{\
                 type:\"entity_properties\",entity:\"this\",\
                 predicate:{{\"minecraft:entity_type\":\"minecraft:{entity}\"}}}}}}}}"
            ),
        );
        let held = &bundle.data().unwrap().bundle_contents;
        assert_eq!(held[0].count, want, "{entity}");
    }
}
