//! Vanilla shulker box items answer `ITEM_ITEMS` with 27 slots over `minecraft:container`.
use crate::game::api_values::TryIntoApi;
use crate::game::native_entity_refs::tests::with_game;
use crate::game::native_item_places::tests::{guest, open_to_lan};
use horizon_client::items::ItemStack;
use horizon_core::nbt::{JavaString, Tag};
use mod_api::{HostTransaction, ITEM_ITEMS, ItemPlace, ItemResource};

fn hand() -> ItemPlace {
    ItemPlace::PlayerHand {
        player: 123,
        hand: mod_api::Hand::Main,
    }
}

fn resource(item: &str) -> ItemResource {
    ItemResource::of(&ItemStack::new(item, 1).try_into_api().unwrap())
}

fn hold(game: &mut crate::game::Game<'_>, stack: ItemStack) {
    game.creative = false;
    if let Some(lan) = game.lan.as_mut() {
        lan.hub
            .guests
            .update(0, |guest| guest.inventory[0] = Some(stack));
    } else {
        open_to_lan(game);
        let mut player = guest(1);
        player.inventory[0] = Some(stack);
        if let Some(lan) = game.lan.as_mut() {
            lan.hub.guests.push(player);
        }
    }
}

fn held(game: &crate::game::Game<'_>) -> ItemStack {
    game.lan.as_ref().unwrap().hub.guests[0].inventory[0]
        .clone()
        .expect("held stack")
}

#[test]
#[ignore = "daily"]
fn shulker_box_item_items_answers_for_empty_and_coloured_boxes() {
    with_game(|game| {
        hold(game, ItemStack::new("minecraft:shulker_box", 1));
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        assert_eq!(handler.size(game), 27);
        assert_eq!(handler.amount(game, 0), 0);

        hold(game, ItemStack::new("minecraft:red_shulker_box", 1));
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        assert_eq!(handler.size(game), 27);

        hold(game, ItemStack::new("minecraft:stone", 1));
        assert!(hand().capability(game, &ITEM_ITEMS).is_none());

        hold(game, ItemStack::new("minecraft:shulker_box", 0));
        assert!(hand().capability(game, &ITEM_ITEMS).is_none());
    });
}

#[test]
#[ignore = "daily"]
fn shulker_box_item_items_inserts_extracts_and_rolls_back() {
    with_game(|game| {
        let empty = ItemStack::new("minecraft:shulker_box", 1);
        hold(game, empty.clone());
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        let stone = resource("minecraft:stone");
        let dirt = resource("minecraft:dirt");
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 4, &stone, 10))),
            Ok(10)
        );
        assert_eq!(handler.amount(game, 4), 10);
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 4, &stone, 60))),
            Ok(54)
        );
        assert_eq!(handler.amount(game, 4), 64);
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 4, &dirt, 1))),
            Ok(0)
        );
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.extract(host, tx, 4, &stone, 15))),
            Ok(15)
        );
        assert_eq!(handler.amount(game, 4), 49);
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.extract(host, tx, 4, &stone, 64))),
            Ok(49)
        );
        assert_eq!(held(game), empty);
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.extract(host, tx, 0, &stone, 1))),
            Ok(0)
        );

        let mut named = ItemStack::new("minecraft:blue_shulker_box", 1);
        named.data_mut().set_other(
            "minecraft:custom_name",
            Some(Tag::String(JavaString::from("Loot"))),
        );
        hold(game, named.clone());
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 2, &stone, 3))),
            Ok(3)
        );
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.extract(host, tx, 2, &stone, 3))),
            Ok(3)
        );
        assert_eq!(held(game), named);

        hold(game, empty.clone());
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        let before = held(game);
        let aborted = game.transaction(|host, tx| {
            assert_eq!(handler.insert(host, tx, 0, &stone, 10), 10);
            Err::<(), _>(())
        });
        assert_eq!(aborted, Err(()));
        assert_eq!(held(game), before);
        let other = hand().capability(game, &ITEM_ITEMS).unwrap();
        game.transaction(|host, tx| {
            assert_eq!(handler.insert(host, tx, 0, &stone, 10), 10);
            assert_eq!(other.extract(host, tx, 0, &stone, 10), 10);
            assert_eq!(handler.extract(host, tx, 0, &stone, 10), 0);
            Ok::<_, ()>(())
        })
        .unwrap();
        assert_eq!(held(game), before);
        let mut unusual = empty.clone();
        unusual.data_mut().container = vec![(27, ItemStack::new("minecraft:diamond", 1))];
        hold(game, unusual.clone());
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 0, &stone, 1))),
            Ok(0)
        );
        assert_eq!(held(game), unusual);
    });
}

#[test]
#[ignore = "daily"]
fn shulker_box_item_items_refuses_nesting_and_extracts_a_nested_box() {
    with_game(|game| {
        hold(game, ItemStack::new("minecraft:shulker_box", 1));
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        let inner = resource("minecraft:red_shulker_box");
        assert_eq!(handler.capacity(game, 0, &inner), 0);
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 0, &inner, 1))),
            Ok(0)
        );

        let mut nested_inner = ItemStack::new("minecraft:red_shulker_box", 1);
        nested_inner.data_mut().container = vec![(0, ItemStack::new("minecraft:diamond", 2))];
        let mut outer = ItemStack::new("minecraft:shulker_box", 1);
        outer.data_mut().container = vec![(3, nested_inner.clone())];
        hold(game, outer);
        let slots = game.item_container_slots(&held(game)).unwrap();
        assert_eq!(slots[3].as_ref(), Some(&nested_inner));
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        let filled = handler.resource(game, 3).unwrap();
        assert!(filled.matches(&nested_inner.try_into_api().unwrap()));
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.extract(host, tx, 3, &filled, 1))),
            Ok(1)
        );
        assert_eq!(held(game), ItemStack::new("minecraft:shulker_box", 1));
    });
}

#[test]
#[ignore = "daily"]
fn shulker_box_item_items_splits_one_changed_box_from_a_stack() {
    with_game(|game| {
        hold(game, ItemStack::new("minecraft:shulker_box", 2));
        let original = game.lan.as_ref().unwrap().hub.guests[0].inventory.clone();
        let handler = hand().capability(game, &ITEM_ITEMS).unwrap();
        let stone = resource("minecraft:stone");
        assert_eq!(
            game.transaction(|host, tx| {
                assert_eq!(handler.insert(host, tx, 0, &stone, 3), 3);
                Err::<(), _>(())
            }),
            Err(())
        );
        assert_eq!(game.lan.as_ref().unwrap().hub.guests[0].inventory, original);
        assert_eq!(
            game.transaction(|host, tx| Ok::<_, ()>(handler.insert(host, tx, 0, &stone, 3))),
            Ok(3)
        );
        let mut changed = ItemStack::new("minecraft:shulker_box", 1);
        changed.data_mut().container = vec![(0, ItemStack::new("minecraft:stone", 3))];
        let stacks: Vec<_> = game.lan.as_ref().unwrap().hub.guests[0]
            .inventory
            .iter()
            .flatten()
            .cloned()
            .collect();
        assert_eq!(stacks.len(), 2);
        assert!(stacks.contains(&ItemStack::new("minecraft:shulker_box", 1)));
        assert!(stacks.contains(&changed));
    });
}

struct BeforeGameShulker;
#[mod_api::__subscriptions]
impl mod_api::Hooks for BeforeGameShulker {
    fn register(&self, r: &mut dyn mod_api::Registrar, _: &mod_api::RegistrationContext) {
        r.item_capability_before_game(
            &mod_api::ITEM_ITEMS,
            "minecraft:shulker_box",
            |_: &mut dyn mod_api::ServerHost, _: &mod_api::ItemPlace| {
                Some(Box::new(super::native_capability_cache_tests::Empty(2))
                    as Box<dyn mod_api::ResourceHandler<ItemResource>>)
            },
        );
    }
}

#[test]
#[ignore = "daily"]
fn shulker_box_before_game_provider_wins_over_the_game_default() {
    let mods: mod_api::Mods = vec![mod_api::ModEntry::new(
        "shulker_before_game",
        Box::new(BeforeGameShulker),
    )]
    .into();
    crate::game::api_values::install_parts(&mods).unwrap();
    mod_platform::testing::with_mods(mods, || {
        with_game(|game| {
            hold(game, ItemStack::new("minecraft:shulker_box", 1));
            assert_eq!(hand().capability(game, &ITEM_ITEMS).unwrap().size(game), 2);
            hold(game, ItemStack::new("minecraft:red_shulker_box", 1));
            assert_eq!(hand().capability(game, &ITEM_ITEMS).unwrap().size(game), 27);
        })
    });
}

#[test]
#[ignore = "daily"]
fn shulker_box_item_storage_aggregates_amount_and_pages_contents() {
    use mod_api::{ITEM_STORAGE, StoragePage};
    with_game(|game| {
        let mut filled = ItemStack::new("minecraft:shulker_box", 1);
        filled.data_mut().container = vec![
            (0, ItemStack::new("minecraft:stone", 10)),
            (2, ItemStack::new("minecraft:stone", 5)),
            (4, ItemStack::new("minecraft:dirt", 3)),
        ];
        hold(game, filled);
        let storage = hand().capability(game, &ITEM_STORAGE).unwrap();
        let stone = resource("minecraft:stone");
        let dirt = resource("minecraft:dirt");
        assert_eq!(storage.amount(game, &stone), Ok(15));
        assert_eq!(storage.amount(game, &dirt), Ok(3));
        let mut page = StoragePage::new(8).unwrap();
        assert_eq!(storage.page(game, 0, &mut page), Ok(None));
        assert_eq!(
            page.entries()
                .iter()
                .map(|(_, amount)| *amount)
                .sum::<u64>(),
            18
        );
        let shulker = game
            .item_key(&mod_api::Identifier::parse("minecraft:shulker_box").unwrap())
            .unwrap();
        assert!(ITEM_STORAGE.covers(game, shulker));
        hold(game, ItemStack::new("minecraft:stone", 1));
        assert!(hand().capability(game, &ITEM_STORAGE).is_none());
    });
}
