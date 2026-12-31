//! A result-slot take from a guest's real mod block menu, through the existing global hook.
use super::*;
use horizon_client::containers::{ModBlockEntity, ModBlockEntityFields};
use mod_api::{
    BlockEntityItemError, BlockEntityPart, BlockPart, Hooks, Host, HostTransaction,
    MenuSlotTakeEvent, ModEntry, Registrar, RegistrationContext, ServerHost,
};
use std::sync::{Arc, Mutex};

const BLOCK: &str = "result_take:press";
const MENU: &str = "result_take:press";
const POS: (i32, i32, i32) = (3, 64, 4);
const AT: [i32; 3] = [POS.0, POS.1, POS.2];

struct Press;
#[mod_api::horizon_part]
impl BlockPart for Press {}
#[mod_api::horizon_part]
impl BlockEntityPart for Press {
    fn screen(&self, _: &dyn Host, _: &mut mod_api::ScreenEvent<'_>) -> Option<mod_api::Screen> {
        Some(mod_api::Screen {
            width: 176.0,
            height: 166.0,
            slots: vec![Some([56.0, 35.0]), Some([116.0, 35.0])],
            inventory_x: 8.0,
            inventory_y: 84.0,
            ..Default::default()
        })
    }
}

type Take = (mod_api::PlayerRef, u32);
struct TestMod(Arc<Mutex<Vec<Take>>>);
#[mod_api::__subscriptions]
impl Hooks for TestMod {
    fn menu_slot_take(&self, host: &mut dyn ServerHost, event: &mut MenuSlotTakeEvent<'_>) {
        if event.menu != MENU {
            return;
        }
        assert_eq!(event.pos, Some(AT));
        assert_eq!(event.slot, 1);
        let player = host
            .player(event.player)
            .expect("clicking player still online");
        assert_eq!(player, host.player(12).unwrap());
        assert_eq!(event.taken.item().id(host), "minecraft:iron_ingot");
        assert!(event.left.is_none());
        let entity = host
            .block_entity(host.level(host.dimension()).unwrap(), AT)
            .unwrap();
        assert_eq!(entity.item_slot(host, 1), Ok(None));
        self.0.lock().unwrap().push((player, event.taken.count()));
        assert!(player.give_experience_points(host, event.taken.count()));
        let refill = mod_api::ItemStack::new(event.taken.item(), 3).unwrap();
        host.transaction(|host, tx| {
            entity.set_item_slot(host, tx, 1, Some(refill))?;
            Ok::<_, BlockEntityItemError>(())
        })
        .unwrap();
        entity.set_changed(host).unwrap();
    }
    fn blocks(&self, _: &RegistrationContext, event: &mut mod_api::BlocksEvent<'_>) {
        event
            .blocks
            .push(mod_api::Block::new(BLOCK, "minecraft:stone"));
    }

    fn register(&self, r: &mut dyn Registrar, _: &RegistrationContext) {
        let block = r.block_key(BLOCK);
        r.block_container(
            &block,
            mod_api::ModContainer {
                slots: 2,
                inputs: vec![0],
                outputs: vec![1],
                menu: Some(MENU.into()),
                ..Default::default()
            },
        );
        let kind = r.block_entity_type("press").blocks(&[BLOCK]).build();
        r.block_entity_part(&kind, Press).unwrap();
    }
}

#[test]
#[ignore = "daily"]
fn guest_takes_result_and_listener_refill_survives_the_click() {
    if crate::game::native_entity_refs::tests::run_fresh_cases(
        "game::lan_crafting::mod_result_take_tests::guest_takes_result_and_listener_refill_survives_the_click",
        "HORIZON_GUEST_RESULT_TAKE_CHILD",
        &["take"],
    ) {
        return;
    }
    let heard = Arc::new(Mutex::new(Vec::new()));
    let mods: mod_api::Mods = vec![ModEntry::new(
        "result_take",
        Box::new(TestMod(Arc::clone(&heard))),
    )]
    .into();
    mod_platform::__private::install(mods.clone());
    crate::game::api_values::install_parts(&mods).unwrap();
    mod_api::__private::mark_game_thread();
    let scratch = tempfile::tempdir().unwrap();
    let package = scratch.path().join("result_take");
    let menus = package.join("data/result_take/horizon/menu");
    std::fs::create_dir_all(&menus).unwrap();
    std::fs::write(
        package.join("horizon-mod.toml"),
        "id = \"result_take\"\nname = \"Result take test\"\nversion = \"1.0\"\napi = \"0.2\"\ncapabilities = [\"registries\"]\n",
    )
    .unwrap();
    std::fs::write(menus.join("press.json"), r#"{"slots":2,"results":[1]}"#).unwrap();
    let selected = horizon_mod_package::selection::SelectedPackage {
        path: package.clone(),
        package: Arc::new(horizon_mod_package::Package::read(&package).unwrap()),
    };
    let sources = crate::game::mods::ModsState {
        dev: vec![package],
        selected: vec![selected].into(),
        ..Default::default()
    };
    let base = std::path::PathBuf::from(std::env::var_os("HORIZON_TEST_RESOURCES").unwrap());
    let root = crate::game::mods::content_root(&base, &sources).unwrap();
    crate::game::native_guest_turn_tests::with_guests_at(root.prepared().to_owned(), |game| {
        let containers = game.native_containers();
        game.world.block_entities.set_mod_containers(containers);
        game.world
            .chunks
            .insert((0, 0), Arc::new(horizon_client::chunk::Chunk::empty(0, 0)));
        let state = game.pack.assets.registry.default_state(BLOCK).unwrap();
        game.world.set(POS.0, POS.1, POS.2, state).unwrap();
        game.world.block_entities.insert(
            POS,
            BlockEntity::Mod(Box::new(ModBlockEntity::new(
                BLOCK.into(),
                ModBlockEntityFields {
                    items: vec![None, Some(ItemStack::new("minecraft:iron_ingot", 7))],
                    ..Default::default()
                },
            ))),
        );
        let (tx, _rx) = std::sync::mpsc::channel();
        game.lan
            .as_mut()
            .unwrap()
            .hub
            .update_guest(12, |guest| {
                guest.sender = horizon_client::lan::PlayerSender::new(tx, Arc::default());
                guest.sender.menu_extra_rev = 1;
                guest.brand = "horizon".into();
                guest.loaded = true;
            })
            .unwrap();
        assert_eq!(game.mod_menu_at(POS), Some(MENU));
        assert!(game.lan_open_container(12, POS));
        assert!(game.native_hidden_slots(POS, 2).is_empty());
        let player = game.player(12).unwrap();
        let host = game.lan.as_ref().unwrap();
        let menu = host.hub.guest(12).unwrap().menu.as_ref().unwrap();
        let (window, state) = (menu.window, menu.state);
        let other_inventory = host.hub.guest(13).unwrap().inventory.clone();
        let other_xp = host.hub.guest(13).unwrap().xp_total;
        let before_xp = host.hub.guest(12).unwrap().xp_total;
        let click = play::ContainerClick {
            container: window,
            state,
            slot: 1,
            button: 0,
            input: 1,
            changed: Vec::new(),
            carried: None,
        };
        game.lan_guest_packet(12, play::Serverbound::ContainerClick(click));
        assert_eq!(*heard.lock().unwrap(), [(player, 7)]);
        let guest = game.lan.as_ref().unwrap().hub.guest(12).unwrap();
        let moved: u32 = guest
            .inventory
            .iter()
            .flatten()
            .filter(|s| s.item.as_ref() == "minecraft:iron_ingot")
            .map(|s| s.count)
            .sum();
        assert_eq!(moved, 7);
        assert_eq!(guest.xp_total, before_xp + 7);
        assert_eq!(
            game.lan.as_ref().unwrap().hub.guest(13).unwrap().xp_total,
            other_xp
        );
        assert_eq!(
            game.lan.as_ref().unwrap().hub.guest(13).unwrap().inventory,
            other_inventory
        );
        let slots = game.world.block_entities.get(&POS).unwrap().slots();
        assert_eq!(slots[1], Some(ItemStack::new("minecraft:iron_ingot", 3)));
    });
}
