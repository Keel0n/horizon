//! A content mod's shulker box whose item has another id than its block,
//! broken and placed again in survival.
use crate::game::{Game, Hit, native_entity_refs::tests::with_game_at};
use horizon_client::{containers::BlockEntity, items::ItemStack};
use std::{path::Path, sync::Arc};

const FLOOR: [i32; 3] = [8, 63, 8];
const POS: [i32; 3] = [8, 64, 8];

fn resources(scratch: &Path) -> std::path::PathBuf {
    let base = std::path::PathBuf::from(std::env::var_os("HORIZON_TEST_RESOURCES").unwrap());
    let module = scratch.join("boxes");
    let write = |name: &str, text: &str| {
        let path = module.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "horizon-mod.toml",
        "id = 'test'\nname = 'Boxes'\nversion = '1.0'\napi = '0.2'\ncapabilities = ['registries']\n",
    );
    for name in ["crate", "leaky"] {
        write(
            &format!("data/test/horizon/block/{name}_block.json"),
            &format!(
                r#"{{"template": "minecraft:shulker_box", "item": false, "block_item": "test:{name}"}}"#
            ),
        );
        write(
            &format!("data/test/horizon/item/{name}.json"),
            &format!(
                r#"{{"template": "minecraft:shulker_box", "block": "test:{name}_block"}}"#
            ),
        );
    }
    let package = horizon_mod_package::Package::read(&module).unwrap();
    let mods = [horizon_client::mod_content::ContentMod {
        id: "test".into(),
        content: horizon_mod_package::Content::read(&module, &package.manifest).unwrap(),
        jars: vec![],
    }];
    horizon_client::mod_content::resource_root(
        &base,
        Path::new(""),
        &mods,
        &scratch.join("cache"),
        &horizon_mod_package::enabled::EnabledMods::new([("test".into(), mod_api::Side::Both)]),
    )
    .unwrap()
}

/// `useItemOn` the floor's top face with `stack` in the main hand.
fn place(game: &mut Game<'_>, stack: ItemStack) {
    let hit = Hit {
        pos: FLOOR,
        inside: false,
        face: [0, 1, 0],
        point: [8.5, 64.0, 8.5],
    };
    game.forced_hit = Some(hit);
    *game.held_mut() = Some(stack);
    assert!(game.use_hand(Some(&hit)).unwrap());
    game.forced_hit = None;
    assert!(game.held().is_none(), "the box was placed out of the hand");
}

fn kept(game: &Game<'_>) -> Vec<(String, u32)> {
    match game.world.block_entities.get(&(POS[0], POS[1], POS[2])) {
        Some(BlockEntity::Chest(slots)) => slots
            .iter()
            .flatten()
            .map(|s| (s.item.to_string(), s.count))
            .collect(),
        _ => panic!("no box stands there"),
    }
}

#[test]
#[ignore = "daily"]
fn a_mods_box_of_another_item_id_keeps_its_contents_through_break_and_place() {
    let scratch = tempfile::tempdir().unwrap();
    with_game_at(resources(scratch.path()), |game| {
        // A table whose drop places no shulker box.
        let files = [(
            "loot_table/test:blocks/leaky_block".into(),
            vec![br#"{"pools":[{"rolls":1,"entries":[{"type":"minecraft:item","name":"minecraft:stick"}]}]}"#.to_vec()],
        ), (
            "loot_table/test:blocks/crate_block".into(),
            vec![br#"{"pools":[{"rolls":1,"entries":[{"type":"minecraft:item","name":"test:crate"}]}]}"#.to_vec()],
        )];
        let loot = horizon_world::loot::LootData::load(
            &game.options.resources,
            &horizon_world::loot::PackOverlay {
                files: &files,
                ..horizon_world::loot::PackOverlay::NONE
            },
            game.res.item_defaults(),
        )
        .unwrap();
        game.server_loot.set(Some(Arc::new(loot)));
        game.build_registries();
        game.set_allow_commands(true);
        game.world
            .chunks
            .insert((0, 0), Arc::new(horizon_client::chunk::Chunk::empty(0, 0)));
        assert!(game.run_command("setblock 8 63 8 minecraft:stone"));
        game.creative = false;

        for (item, carried) in [("test:crate", true), ("test:leaky", false)] {
            game.dropped.clear();
            assert!(game.run_command("setblock 8 64 8 minecraft:air"));
            place(game, ItemStack::new(item, 1));
            assert!(game.run_command("item replace block 8 64 8 container.3 with minecraft:diamond 5"));
            game.break_block(POS).unwrap();
            let dropped: Vec<ItemStack> = game.dropped.iter().map(|d| d.stack.clone()).collect();
            if carried {
                assert_eq!(dropped.len(), 1, "one box, nothing spilled");
                assert_eq!(&*dropped[0].item, item);
                place(game, dropped[0].clone());
                assert_eq!(kept(game), [("minecraft:diamond".to_owned(), 5)]);
            } else {
                let diamonds: u32 = dropped
                    .iter()
                    .filter(|s| &*s.item == "minecraft:diamond")
                    .map(|s| s.count)
                    .sum();
                assert_eq!(diamonds, 5, "no drop takes them, so they spill");
            }
        }
    });
}
