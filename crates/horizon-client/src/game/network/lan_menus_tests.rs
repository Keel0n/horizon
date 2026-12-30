//! A guest's menu owners live in `LanHost::menus`, outside the `GuestPlay` that a guest's turn
//! lifts, and the hub's click runs with the host lifted out of the game. The fixtures use the
//! LAN host with two guests (`with_guests`), which needs prepared resources.
use super::transactions::decision::{
    Admission,
    engine::{Owner, Target},
};
use crate::game::{Game, native_guest_turn_tests::with_guests};
use horizon_client::menu::{Kind, Menu};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Give guest `conn` an inventory menu carrying `count` sticks on its cursor, and some play
/// state, as a guest who has clicked in their inventory has.
fn open_inventory(game: &mut Game<'_>, conn: u32, count: u32) {
    let mut menu = Box::new(Menu::new(Kind::Inventory));
    menu.carried = Some(horizon_client::items::ItemStack::new(
        "minecraft:stick",
        count,
    ));
    let host = game.lan.as_mut().unwrap();
    *host.menus.entry(conn).or_default().crafting.inventory = Some(menu);
    host.play.entry(conn).or_default().chat_spam = 5;
}

fn carried(game: &Game<'_>, conn: u32) -> Option<u32> {
    let menu = game
        .lan
        .as_ref()?
        .menus
        .get(&conn)?
        .crafting
        .inventory
        .as_ref()?;
    menu.carried.as_ref().map(|stack| stack.count)
}

#[test]
#[ignore = "daily"]
fn menu_owners_stay_reachable_through_nested_guest_turns() {
    with_guests(|game| {
        open_inventory(game, 12, 3);
        open_inventory(game, 13, 7);
        let outside = Target::admit(game, 12, Owner::Inventory).unwrap();
        assert!(game.lan.as_ref().unwrap().play.contains_key(&12));

        let inside = game
            .as_guest(12, |game| {
                // The turn lifted the guest's play state, as before...
                assert!(!game.lan.as_ref().unwrap().play.contains_key(&12));
                // ...but not the menu: the owner is found, with the same identity, and its
                // content is the guest's own.
                let found = Target::admit(game, 12, Owner::Inventory).unwrap();
                assert_eq!(carried(game, 12), Some(3));
                // A nested turn of another guest sees both guests' owners.
                let nested = game.as_guest(13, |game| {
                    assert!(!game.lan.as_ref().unwrap().play.contains_key(&13));
                    assert!(Target::admit(game, 13, Owner::Inventory).is_ok());
                    assert!(Target::admit(game, 12, Owner::Inventory).is_ok());
                    (carried(game, 12), carried(game, 13))
                });
                // The same guest cannot nest in their own turn.
                assert!(game.as_guest(12, |_| ()).is_none());
                (found, nested)
            })
            .unwrap();
        assert_eq!(inside.1, Some((Some(3), Some(7))));
        // Same owner before, during and after: nothing was replaced by a placeholder.
        assert_eq!(inside.0.owner_id(), outside.owner_id());
        let after = Target::admit(game, 12, Owner::Inventory).unwrap();
        assert_eq!(after.owner_id(), outside.owner_id());
        // The play state came back as it was.
        assert_eq!(game.lan.as_ref().unwrap().play[&12].chat_spam, 5);
        assert_eq!(game.lan.as_ref().unwrap().play[&13].chat_spam, 5);
    });
}

#[test]
#[ignore = "daily"]
fn a_panicking_turn_leaves_play_state_and_menus_restored() {
    with_guests(|game| {
        open_inventory(game, 12, 3);
        let before = Target::admit(game, 12, Owner::Inventory).unwrap();
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            game.as_guest(12, |game| {
                let host = game.lan.as_mut().unwrap();
                host.menus
                    .get_mut(&12)
                    .unwrap()
                    .crafting
                    .inventory
                    .as_mut()
                    .unwrap()
                    .carried = None;
                panic!("a listener panicked in the guest's turn");
            })
        }));
        assert!(panicked.is_err());
        let host = game.lan.as_ref().unwrap();
        // The swap is undone: the guest's play state is back, and the menu is as the turn left it.
        assert_eq!(host.play[&12].chat_spam, 5);
        assert!(game.lan_guest_swaps.is_empty());
        assert_eq!(carried(game, 12), None);
        let after = Target::admit(game, 12, Owner::Inventory).unwrap();
        assert_eq!(after.owner_id(), before.owner_id());
        // And the next turn works.
        assert_eq!(game.as_guest(12, |_| 4), Some(4));
    });
}

#[test]
#[ignore = "daily"]
fn a_lifted_host_comes_back_after_a_panic_and_is_never_lifted_twice() {
    with_guests(|game| {
        open_inventory(game, 12, 3);
        let guests = game.lan.as_ref().unwrap().hub.guests.len();
        // The game and the host are separate while lifted, and a second lift finds none.
        let seen = game
            .with_lan_lifted(|game, host| {
                let nested = game.with_lan_lifted(|_, _| ());
                (game.lan.is_none(), nested.is_none(), host.hub.guests.len())
            })
            .unwrap();
        assert_eq!(seen, (true, true, guests));
        assert!(game.lan.is_some());

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            game.with_lan_lifted(|_, host| {
                host.menus.remove(&12);
                panic!("a hook panicked in a lifted click");
            })
        }));
        assert!(panicked.is_err());
        let host = game.lan.as_ref().unwrap();
        assert_eq!(host.hub.guests.len(), guests);
        // What the lifted code did to the host stays done; nothing was swapped back for it.
        assert!(!host.menus.contains_key(&12));
        assert!(game.with_lan_lifted(|_, _| 1).is_some());
    });
}

#[test]
#[ignore = "daily"]
fn removing_a_fake_player_drops_its_menu_owners() {
    with_guests(|game| {
        let _serving = super::integrated::tests::install_serving(game, false);
        game.next_entity = 100;
        let level = game.level(game.dim.id()).unwrap();
        let fake = game.fake_player(level, 1234, "machine").unwrap();
        let conn = game
            .lan
            .as_ref()
            .unwrap()
            .hub
            .guests
            .iter()
            .find(|g| g.is_fake())
            .unwrap()
            .conn;
        open_inventory(game, conn, 2);
        assert_eq!(carried(game, conn), Some(2));
        // A guest of the same host, untouched by the removal.
        open_inventory(game, 12, 3);
        assert!(game.player_remove_fake(fake));
        let host = game.lan.as_ref().unwrap();
        assert!(!host.menus.contains_key(&conn));
        assert!(!host.play.contains_key(&conn));
        assert_eq!(carried(game, 12), Some(3));
        assert!(matches!(
            Target::admit(game, conn, Owner::Inventory),
            Err(Admission::MissingHolder)
        ));
    });
}

/// `BaseContainerBlockEntity.canOpen` asks `Player.getMainHandItem`, also when a mod opens the
/// menu from the player's own click.
#[test]
#[ignore = "daily"]
fn a_lock_reads_the_acting_guests_hand() {
    use crate::game::lan_actions::MenuOpen;
    use horizon_client::containers::BlockEntity;
    use horizon_core::nbt::Tag;
    with_guests(|game| {
        let conn = game.lan.as_ref().unwrap().hub.guests[0].conn;
        let pos = (1, 200, 1);
        let barrel = game.pack.assets.registry.default_state("minecraft:barrel");
        let mut chunk = horizon_client::chunk::Chunk::empty(0, 0);
        chunk.set(1, 200, 1, barrel.unwrap().0);
        game.world.chunks.insert((0, 0), std::sync::Arc::new(chunk));
        let items = BlockEntity::Chest(vec![None; 27]);
        game.world.block_entities.insert(pos, items);
        let stick = Tag::compound([("items", Tag::String("minecraft:stick".into()))]);
        let lock = Tag::compound([("lock", stick)]);
        game.world.set_block_lock(pos, &lock);
        for (held, opens) in [("minecraft:stone", false), ("minecraft:stick", true)] {
            let mut opened = None;
            game.as_guest(conn, |game| {
                let selected = game.selected;
                game.inventory[selected] = Some(horizon_client::items::ItemStack::new(held, 1));
                opened = Some(game.open_block_menu(conn, pos) == MenuOpen::Opened);
            });
            assert_eq!(opened, Some(opens), "{held}");
        }
    });
}

/// The stacks of an inventory, then of a cursor, as `(item, count)`.
fn held(
    inventory: &[Option<horizon_client::items::ItemStack>],
    carried: &Option<horizon_client::items::ItemStack>,
) -> Vec<(String, u32)> {
    inventory
        .iter()
        .chain([carried])
        .flatten()
        .map(|stack| (stack.item.to_string(), stack.count))
        .collect()
}

/// `AbstractContainerMenu.removed` gives the cursor stack, and `removed` of a crafting table, a
/// workstation and a trade their inputs, back to the player whose menu it is, also when it closes
/// in their own turn (a mod opening another menu from their click). Their items are in the game's
/// fields then, and their record has the outer player's. A lectern, a mount's menu and a trade are
/// in the play state the turn lifts, so in the turn they are closed only when opened in it.
#[test]
#[ignore = "daily"]
fn a_menu_closed_in_the_guests_turn_gives_back_their_own_items() {
    use crate::game::stations::Kind as StationKind;
    use crate::game::{
        lan_mount_menu::GuestMount, lan_stations::GuestLectern, lan_trading::GuestMerchant,
    };
    use horizon_client::items::ItemStack;
    let menus = ["table", "grindstone", "lectern", "mount", "trade"];
    for (which, in_turn) in menus
        .iter()
        .flat_map(|menu| [(*menu, false), (*menu, true)])
    {
        with_guests(|game| {
            let conn = game.lan.as_ref().unwrap().hub.guests[0].conn;
            game.inventory.fill(None);
            game.inventory[5] = Some(ItemStack::new("minecraft:dirt", 4));
            game.carried = Some(ItemStack::new("minecraft:dirt", 1));
            game.lan.as_mut().unwrap().hub.guests.update(0, |guest| {
                guest.inventory.fill(None);
                guest.inventory[5] = Some(ItemStack::new("minecraft:stone", 9));
            });
            let sticks = Some(ItemStack::new("minecraft:stick", 3));
            match which {
                "table" => game.lan_open_crafting(conn, [1, 64, 1]),
                "grindstone" => {
                    let kind = StationKind::Grindstone;
                    let opened = game.lan_open_station_at(conn, kind, [1, 64, 1], Vec::new());
                    assert!(matches!(opened, Some(Some(_))));
                }
                _ => {}
            }
            let host = game.lan.as_mut().unwrap();
            host.hub.guests.update(0, |guest| {
                guest.carried = Some(ItemStack::new("minecraft:stone", 2));
            });
            if matches!(which, "table" | "grindstone") {
                let menus = host.menus.get_mut(&conn).unwrap();
                let mut station = menus.station.take();
                let mut table = menus.crafting.table.take();
                let menu = match (&mut station, &mut table) {
                    (Some(station), _) => &mut station.menu,
                    (_, Some(table)) => &mut table.2,
                    _ => unreachable!("a menu was opened"),
                };
                menu.set_slot(&game.menu_env(), 1, sticks.clone());
                let menus = game.lan.as_mut().unwrap().menus.get_mut(&conn).unwrap();
                *menus.station = station;
                *menus.crafting.table = table;
            }
            let close = |game: &mut Game<'_>| {
                let play = game.lan.as_mut().unwrap().play.entry(conn).or_default();
                match which {
                    "lectern" => play.lectern = Some(GuestLectern::open_for_test(6)),
                    "mount" => play.mount_window = Some(GuestMount::open_for_test(8, 40)),
                    "trade" => {
                        let mut trade = GuestMerchant::open_for_test(9);
                        trade.pay_for_test(sticks.clone());
                        play.merchant = Some(trade);
                    }
                    _ => {}
                }
                game.guest_close_all(conn);
                let play = &game.lan.as_ref().unwrap().play[&conn];
                assert!(play.lectern.is_none() && play.mount_window.is_none());
                assert!(play.merchant.is_none(), "{which}");
            };
            if in_turn {
                assert!(game.as_guest(conn, close).is_some());
            } else {
                close(game);
            }
            let guest = &game.lan.as_ref().unwrap().hub.guests[0];
            let mut theirs = held(&guest.inventory, &guest.carried);
            theirs.sort();
            let mut expected = vec![("minecraft:stone".into(), 11)];
            if !matches!(which, "lectern" | "mount") {
                expected.insert(0, ("minecraft:stick".into(), 3));
            }
            assert_eq!(theirs, expected, "{which}, in the guest's turn: {in_turn}");
            assert!(guest.carried.is_none(), "{which}, in their turn: {in_turn}");
            assert_eq!(
                held(&game.inventory, &None),
                [("minecraft:dirt".into(), 4)],
                "the host's inventory: {which}, in the guest's turn: {in_turn}"
            );
            assert_eq!(
                game.carried.as_ref().map(|stack| stack.count),
                Some(1),
                "the host's cursor: {which}, in the guest's turn: {in_turn}"
            );
        });
    }
}
