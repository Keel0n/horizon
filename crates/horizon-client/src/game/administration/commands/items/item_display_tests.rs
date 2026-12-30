//! `/item` on an item display: `ItemDisplay.getSlot`.
use super::*;
use crate::game::game_tests::tests::server_game;

/// `ItemDisplay.getSlot(0)` is the item it shows, which `contents`, `container.0` and `hotbar.0`
/// name (`SlotRanges`). It has no other slot, and a block display has none.
#[test]
#[ignore = "daily"]
fn an_item_displays_slot_is_the_item_it_shows() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    game.build_registries();
    game.set_allow_commands(true);
    for kind in ["item_display", "block_display"] {
        assert!(game.run_command(&format!("summon {kind} 4.5 200 4.5")));
    }
    let display = game
        .others
        .iter()
        .find(|o| o.kind == "minecraft:item_display")
        .map(|o| o.id)
        .unwrap();
    let shown = |game: &mut Game<'_>| {
        let stack = game.slot_get(&Slot::Display(display));
        stack.map(|s| (s.item.to_string(), s.count))
    };
    let replace = |game: &mut Game<'_>, kind: &str, slot: &str, item: &str| {
        game.run_command(&format!(
            "item replace entity @e[type={kind},limit=1] {slot} with {item}"
        ))
    };
    assert_eq!(shown(&mut game), None);
    for (slot, item, count) in [
        ("contents", "diamond", 3),
        ("container.0", "stone", 1),
        ("hotbar.0", "apple", 2),
    ] {
        let with = format!("{item} {count}");
        assert!(replace(&mut game, "item_display", slot, &with), "{slot}");
        let expected = (format!("minecraft:{item}"), count);
        assert_eq!(shown(&mut game), Some(expected), "{slot}");
    }
    assert!(game.run_command("execute if items entity @e[type=item_display] contents apple"));
    assert!(!game.run_command("execute if items entity @e[type=item_display] contents stone"));
    assert!(!replace(&mut game, "item_display", "container.1", "stone"));
    assert!(!replace(&mut game, "block_display", "contents", "stone"));

    assert!(replace(&mut game, "item_display", "contents", "air"));
    assert_eq!(shown(&mut game), None);
    let saved = game.persist.raw.get(&display).and_then(|t| t.get("item"));
    assert_eq!(saved, None, "an empty item is not saved");
}

/// A tracked stack keeps its id in a display and in the save, and a command doesn't show it.
#[test]
#[ignore = "daily"]
fn an_item_display_keeps_the_id_of_a_tracked_stack() {
    use horizon_core::provenance::{Loaded, STACK_ID_NBT_KEY, StackId, with_disk_codec};
    crate::game::native_guest_turn_tests::with_guests(|game| {
        let dir = tempfile::tempdir().unwrap();
        let Loaded::Active(sink) = horizon_antidupe::load_from_server_toml(
            "[antidupe]\nenabled=true\ntrack='all'\nlog=''",
            dir.path(),
        ) else {
            panic!("ledger did not open");
        };
        let hub = &mut game.lan.as_mut().unwrap().hub;
        hub.set_provenance(Some(sink.clone()));
        game.build_registries();
        game.set_allow_commands(true);
        let chunk = horizon_client::chunk::Chunk::empty(0, 0);
        game.world.chunks.insert((0, 0), std::sync::Arc::new(chunk));
        assert!(game.run_command("summon item_display 4.5 200 4.5"));
        let index = game
            .others
            .iter()
            .position(|o| o.kind == "minecraft:item_display")
            .unwrap();
        let slot = Slot::Display(game.others[index].id);
        let mut stack = ItemStack::new("minecraft:diamond", 3);
        stack.stack_id = StackId::from_raw(sink.reserve(1).start);
        assert!(game.slot_set(&slot, Some(stack.clone())));
        let kept = game.slot_get(&slot).unwrap();
        assert!(kept.stack_id.same_id(stack.stack_id));

        let id = |tag: Tag| tag.get("item").unwrap().get(STACK_ID_NBT_KEY).cloned();
        let shown = game.other_to_nbt(&game.others[index], [0; 4]);
        assert_eq!(id(shown), None);
        let saved = with_disk_codec(|| game.other_to_nbt(&game.others[index], [0; 4]));
        assert_eq!(id(saved), Some(Tag::Long(stack.stack_id.raw() as i64)));
    });
}
