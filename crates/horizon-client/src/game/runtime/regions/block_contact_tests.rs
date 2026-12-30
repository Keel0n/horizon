//! What mods' blocks hear of the entities on them in a region, as in the levels the server itself ticks.
use super::tests::on_worker_region;
use super::*;
use crate::game::minecarts::{CartKind, Minecart};
use horizon_core::{geometry::Vec3, position::BlockPos};
use mod_api::{BlockPart, FallOnEvent, LandingWrite, MinecartPassEvent, ModEntry};
use std::sync::Mutex;

/// What the parts heard: the block, and the kind or id of the entity on it.
#[derive(Clone, Default)]
struct Heard(Arc<Mutex<Vec<(BlockPos, String)>>>);

/// On stone: hears each landing, and asks for the stone to be destroyed.
struct Lands(Heard);
#[mod_api::horizon_part]
impl BlockPart for Lands {
    fn fall_on(&self, _: &mut dyn mod_api::LevelRandomHost, event: &mut FallOnEvent<'_>) {
        self.0
            .0
            .lock()
            .unwrap()
            .push((event.pos, event.kind.to_owned()));
        event.request(LandingWrite::DestroyBlock { drop: false });
    }
}

/// On rails: hears each minecart that passes.
struct Passes(Heard);
#[mod_api::horizon_part]
impl BlockPart for Passes {
    fn minecart_pass(&self, _: &mut dyn mod_api::ServerHost, event: &mut MinecartPassEvent) {
        self.0
            .0
            .lock()
            .unwrap()
            .push((event.pos, "cart".to_owned()));
    }
}

struct Mod(Heard);
#[mod_api::__subscriptions]
impl mod_api::Hooks for Mod {
    fn register(&self, r: &mut dyn mod_api::Registrar, _: &mod_api::RegistrationContext) {
        let (stone, rail) = (
            r.block_key("minecraft:stone"),
            r.block_key("minecraft:rail"),
        );
        r.block_part(stone, Lands(self.0.clone()));
        r.block_part(rail, Passes(self.0.clone()));
    }
}

/// An item and a cow that fall onto a mod's block in a region are heard once each, and the block changes the mod
/// asks for are made; a minecart on a mod's rail is heard too.
#[test]
#[ignore = "daily"]
fn a_mods_block_hears_the_item_the_mob_and_the_cart_on_it_in_a_region() {
    crate::game::region_teleport_tests::on_server_stack(|| {
        let heard = Heard::default();
        let mods: mod_api::Mods =
            vec![ModEntry::new("contacts", Box::new(Mod(heard.clone())))].into();
        crate::game::api_values::install_parts(&mods).unwrap();
        crate::game::native_hooks::install_block_contact_hooks();
        mod_platform::testing::with_mods(mods, || {
            on_worker_region(Dim::Overworld, |game, _| {
                let state = |name| game.pack.assets.registry.default_state(name).unwrap();
                let (stone, dirt, rail) = (
                    state("minecraft:stone"),
                    state("minecraft:dirt"),
                    state("minecraft:rail"),
                );
                let (under_item, under_cow) = (BlockPos::new(1, 64, 1), BlockPos::new(12, 64, 12));
                let under_cart = BlockPos::new(4, 64, 12);
                game.world.set(1, 64, 1, stone).unwrap();
                for (x, z) in [(11, 11), (11, 12), (12, 11), (12, 12)] {
                    game.world.set(x, 64, z, stone).unwrap();
                }
                game.world.set(4, 63, 12, dirt).unwrap();
                game.world.set(4, 64, 12, rail).unwrap();

                let level = game.level(game.dim.id()).unwrap();
                let apple = horizon_client::items::ItemStack::new("minecraft:apple", 1);
                let item = game
                    .level_spawn_item(level, 1.5, 68.0, 1.5, apple, 10)
                    .unwrap()
                    .id();
                game.dropped
                    .iter_mut()
                    .find(|i| i.id == item)
                    .unwrap()
                    .velocity = Vec3::ZERO;
                let cow = game.res.mob_types().get("minecraft:cow").unwrap().clone();
                game.mobs
                    .push(Mob::new(900, cow, Vec3::new(12.5, 68.0, 12.5), 0.0));
                game.carts.push(Minecart::new(
                    901,
                    CartKind::Rideable,
                    Vec3::new(4.5, 64.0625, 12.5),
                ));

                for _ in 0..40 {
                    game.tick_region_phases().unwrap();
                }

                let heard = heard.0.lock().unwrap().clone();
                let of = |at: BlockPos| -> Vec<&str> {
                    let on = heard.iter().filter(|(pos, _)| *pos == at);
                    on.map(|(_, kind)| kind.as_str()).collect()
                };
                assert_eq!(of(under_item), ["minecraft:item"], "{heard:?}");
                assert_eq!(of(under_cow), ["minecraft:cow"], "{heard:?}");
                assert!(!of(under_cart).is_empty(), "the cart passes: {heard:?}");
                for at in [under_item, under_cow] {
                    assert_eq!(
                        game.world.block(at.x, at.y, at.z),
                        game.world.air,
                        "the change the mod asked for at {at:?}"
                    );
                }
                assert!(!horizon_client::block_contact::has_pending());
            });
        });
    });
}
