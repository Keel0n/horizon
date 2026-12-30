use super::*;
use crate::game::native_guest_turn_tests::with_guests;
use horizon_client::lan::playerdata;
use horizon_core::provenance::{Actor, Loaded, Location, MintSource, Minted, Query, StackId};

#[test]
#[ignore = "daily"]
fn provenance_quarantine_full_inventory_keeps_closed_station_and_beacon_inputs() {
    with_guests(|game| {
        game.build_registries();
        let dir = tempfile::tempdir().unwrap();
        let Loaded::Active(sink) = horizon_antidupe::load_from_server_toml(
            "[antidupe]\nenabled=true\nmode='quarantine'\nlog=''",
            dir.path(),
        ) else {
            panic!("expected quarantine ledger")
        };
        let held = |item, count| {
            let mut stack = ItemStack::new(item, count);
            stack.stack_id = StackId::from_raw(sink.reserve(1).start);
            sink.minted(&Minted {
                tick: 0,
                id: stack.stack_id,
                item: stack.item.clone(),
                count,
                actor: Actor::Server,
                source: MintSource::Command,
                at: Location::PlayerSlot {
                    player: 12,
                    slot: 0,
                },
            });
            assert!(
                sink.query_as(0, &Query::Quarantine(stack.stack_id), 1, Actor::Server)
                    .lines[0]
                    .ends_with("held.")
            );
            stack
        };
        let first = held("minecraft:diamond", 4);
        let second = held("minecraft:iron_ingot", 1);
        let third = held("minecraft:oak_log", 1);
        let host = &mut game.lan.as_mut().unwrap().hub;
        host.set_provenance(Some(sink.clone()));
        host.update_guest(12, |g| {
            g.inventory
                .fill(Some(ItemStack::new("minecraft:stone", 64)));
            g.inventory[0] = Some(ItemStack::new("minecraft:diamond", 60));
            g.inventory[1] = Some(ItemStack::new("minecraft:iron_ingot", 63));
        });
        let close = |game: &mut Game<'_>, window| {
            let cursor = ItemStack::new("minecraft:paper", 1);
            game.lan.as_mut().unwrap().hub.update_guest(12, |guest| {
                guest.inventory[2] = None;
                guest.carried = Some(cursor.clone());
            });
            game.lan_guest_packet(
                12,
                play::Serverbound::ContainerClose(play::ContainerClose { container: window }),
            );
            let guest = game.lan.as_ref().unwrap().hub.guest(12).unwrap();
            assert_eq!(guest.inventory[2].as_ref(), Some(&cursor));
            assert!(guest.carried.is_none());
            assert!(game.dropped.is_empty());
        };
        for (kind, stack) in [
            (StationKind::Grindstone, first.clone()),
            (StationKind::Beacon, second.clone()),
        ] {
            let window = game
                .lan_open_station_at(12, kind, [4, 64, 5], vec![Some(stack)])
                .flatten()
                .unwrap();
            close(game, window);
            assert!(game.dropped.is_empty());
        }
        let window = game
            .lan_open_crafting_with(12, [4, 64, 5], vec![Some(third.clone())])
            .unwrap();
        close(game, window);
        let ids = [
            first.stack_id.raw(),
            second.stack_id.raw(),
            third.stack_id.raw(),
        ];
        let check = |guest: &horizon_client::lan::guest::Guest| {
            assert_eq!(
                guest
                    .retained_inputs
                    .iter()
                    .map(|stack| stack.stack_id.raw())
                    .collect::<Vec<_>>(),
                ids
            );
            assert_eq!(
                guest
                    .retained_inputs
                    .iter()
                    .map(|stack| stack.count)
                    .collect::<Vec<_>>(),
                [4, 1, 1]
            );
            assert_eq!(guest.inventory[0].as_ref().unwrap().count, 60);
            assert_eq!(guest.inventory[1].as_ref().unwrap().count, 63);
            assert!(guest.carried.is_none());
        };
        assert!(game.dropped.is_empty());
        let host = &mut game.lan.as_mut().unwrap().hub;
        let guest = host.guest(12).unwrap();
        check(guest);
        playerdata::directory(dir.path());
        assert!(playerdata::save_disk(guest, dir.path(), true));
        host.update_guest(12, |guest| {
            guest.retained_inputs.clear();
            assert!(playerdata::load_disk(
                guest,
                dir.path(),
                &Default::default(),
                true
            ));
            check(guest);
            guest.inventory[2..5].fill(None);
        });
        game.guest_return_retained_inputs(0);
        let guest = game.lan.as_ref().unwrap().hub.guest(12).unwrap();
        assert!(guest.retained_inputs.is_empty());
        assert_eq!(
            guest.inventory[2..5]
                .iter()
                .flatten()
                .map(|stack| stack.stack_id.raw())
                .collect::<Vec<_>>(),
            ids
        );
        assert!(game.dropped.is_empty());
    });
}
