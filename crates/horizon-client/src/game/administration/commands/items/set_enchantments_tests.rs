use super::*;
use crate::game::game_tests::tests::server_game;
use horizon_core::position::BlockPos;

/// The command's own modifier path, with the signed provider added before
/// vanilla's clamp, and book transmutation before the command's count limit.
#[test]
#[ignore = "daily"]
fn set_enchantments_through_item_modify_uses_the_signed_level_and_transmutes_books() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    game.build_registries();
    game.set_allow_commands(true);
    game.block_ticks
        .add_empty_chunk(BlockPos::new(0, 0, 0).chunk())
        .unwrap();
    assert!(game.run_command("forceload add 0 0 15 15"));
    assert!(game.run_command("setblock 4 200 4 chest"));
    let slot = Slot::Block([4, 200, 4], 0);
    let modifier = |g: &mut Game<'_>, provider: i32, add: bool| {
        let cmd = format!(
            "item modify block 4 200 4 container.0 {{type:\"minecraft:set_enchantments\",enchantments:{{\"minecraft:sharpness\":{provider}}},add:{add}}}"
        );
        assert!(g.run_command(&cmd), "{cmd}");
    };
    for (start, delta, add, expected) in [
        (3, -1, true, 2),
        (3, -3, true, 0),
        (250, 10, true, 255),
        (3, 300, false, 255),
        (3, 1, true, 4),
        (3, 0, false, 0),
        (3, i32::MAX, true, 0),
        (0, i32::MAX, true, 255),
        (3, i32::MIN, true, 0),
    ] {
        let entries = if start == 0 {
            "\"minecraft:mending\":1".to_owned()
        } else {
            format!("\"minecraft:sharpness\":{start},\"minecraft:mending\":1")
        };
        assert!(game.run_command(&format!(
            "item replace block 4 200 4 container.0 with minecraft:diamond_sword[enchantments={{{entries}}}]"
        )));
        modifier(&mut game, delta, add);
        let stack = game.slot_get(&slot).unwrap();
        let level = |id| {
            stack
                .crafting_enchantments()
                .iter()
                .find(|(e, _)| &**e == id)
                .map_or(0, |(_, l)| *l)
        };
        assert_eq!(
            level("minecraft:sharpness"),
            expected,
            "start={start} provider={delta} add={add}"
        );
        assert_eq!(
            level("minecraft:mending"),
            1,
            "unrelated enchantment is retained"
        );
    }
    for (maximum, expected_count) in [("", 1), (",max_stack_size=16", 2)] {
        assert!(game.run_command(&format!(
            "item replace block 4 200 4 container.0 with minecraft:book[custom_name=\"Probe book\"{maximum}] 2"
        )));
        modifier(&mut game, 3, false);
        let stack = game.slot_get(&slot).unwrap();
        assert_eq!(
            (&*stack.item, stack.count),
            ("minecraft:enchanted_book", expected_count)
        );
        assert_eq!(stack.custom_name().as_deref(), Some("Probe book"));
        assert_eq!(
            stack.stored_enchantments(),
            [(std::sync::Arc::<str>::from("minecraft:sharpness"), 3)]
        );
        assert!(stack.enchantments().is_empty());
    }
    assert!(
        game.run_command("item replace block 4 200 4 container.0 with minecraft:enchanted_book")
    );
    modifier(&mut game, 3, false);
    assert_eq!(
        game.slot_get(&slot).unwrap().stored_enchantments(),
        [(std::sync::Arc::<str>::from("minecraft:sharpness"), 3)]
    );
    assert!(game.run_command(
        "item replace block 4 200 4 container.0 with minecraft:diamond_sword[!enchantments]"
    ));
    modifier(&mut game, 3, false);
    let stack = game.slot_get(&slot).unwrap();
    assert!(stack.enchantments().is_empty());
    assert!(
        stack
            .data()
            .and_then(|d| d.other("!minecraft:enchantments"))
            .is_some()
    );
}
