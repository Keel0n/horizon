use crate::game::native_entity_refs::tests::{with_client_game, with_game};
use horizon_client::{first_person::Hand, items::ItemStack};

#[test]
#[ignore = "daily"]
fn remote_mob_takes_only_adult_piglin_currency_with_free_offhand() {
    mod_platform::testing::with_mods(Vec::new().into(), || {
        with_game(|g| {
            g.build_registries();
            g.player = Some(
                horizon_client::motion::PlayerMotion::new(
                    g.motion,
                    horizon_core::geometry::Vec3::new(4.5, 100.0, 4.5),
                )
                .unwrap(),
            );
            g.set_allow_commands(true);
            assert!(g.run_command("summon minecraft:piglin 0 100 0"));
            g.mobs[0]
                .extra
                .set_slot_stack(horizon_items::equipment::OFFHAND, None);
            g.mobs[0].extra.age = 0;
            g.inventory[g.selected] = Some(ItemStack::new("minecraft:gold_ingot", 1));
            assert!(g.remote_mob_takes(0, Hand::Main));
            g.mobs[0].extra.age = -24000;
            assert!(!g.remote_mob_takes(0, Hand::Main));
            g.mobs[0].extra.age = 0;
            g.inventory[g.selected] = Some(ItemStack::new("minecraft:golden_apple", 1));
            assert!(!g.remote_mob_takes(0, Hand::Main));
            g.use_item().unwrap();
            assert!(g.using.is_some());
            g.inventory[g.selected] = Some(ItemStack::new("minecraft:gold_ingot", 1));
            g.mobs[0].extra.set_slot_stack(
                horizon_items::equipment::OFFHAND,
                Some(ItemStack::new("minecraft:gold_ingot", 1)),
            );
            assert!(!g.remote_mob_takes(0, Hand::Main));
        })
    });
}

/// The player hears a wolf's collar being dyed from their own client, once a
/// click: asking whether the wolf would take the dye plays nothing. A cat's
/// comes from the server.
#[test]
#[ignore = "daily"]
fn the_client_plays_the_dye_sound_for_a_wolfs_collar_and_not_for_a_cats() {
    with_client_game(|g| {
        let (client, _server) = horizon_protocol::connection::Pipe::pair();
        g.connect_local(client, "collar-dye-test").unwrap();
        let owner =
            horizon_client::lan::playerdata::uuid_ints(g.remote.as_ref().unwrap().profile());
        for (kind, plays) in [("minecraft:wolf", 1), ("minecraft:cat", 0)] {
            let kind = g.res.mob_types().get(kind).unwrap().clone();
            let mut pet = horizon_client::mobs::Mob::new(
                7,
                kind,
                horizon_core::geometry::Vec3::new(0.5, 64.0, 2.0),
                0.0,
            );
            pet.extra.tame = true;
            pet.extra.owner = Some(owner);
            pet.extra.color = 14;
            g.mobs.clear();
            g.mobs.push(pet);
            g.inventory[g.selected] = Some(ItemStack::new("minecraft:blue_dye", 1));
            let mut heard = |act: bool| {
                g.audio.capture = Some(Vec::new());
                let takes = if act {
                    g.remote_mob_takes(0, Hand::Main)
                } else {
                    g.remote_mob_would_take(0, Hand::Main)
                };
                assert!(takes, "the owner's click is taken");
                let sounds = g.audio.capture.take().unwrap();
                sounds
                    .iter()
                    .filter(|s| s.event == "minecraft:item.dye.use" && s.source == 7)
                    .count()
            };
            assert_eq!((heard(false), heard(true)), (0, plays));
        }
    });
}
