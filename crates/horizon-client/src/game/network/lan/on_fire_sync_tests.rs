use horizon_client::{
    entities::{ArmorStand, ItemEntity},
    items::ItemStack,
    lan::entity::States,
};
use horizon_core::geometry::Vec3;
use horizon_protocol::entity_data::{Value, serializer};

/// `Entity.setSharedFlagOnFire` reaches the clients for a burning armor stand and dropped item,
/// and theirs burn, so their flames are drawn, until the bit goes.
#[test]
#[ignore = "daily"]
fn burning_stands_and_items_burn_on_the_clients_too() {
    const STAND: u32 = 500;
    const ITEM: u32 = 501;
    crate::game::native_guest_turn_tests::with_guests(|game| {
        let mut stand = ArmorStand::new(STAND, Vec3::new(0.5, 70.0, 0.5), 0.0);
        stand.fire_ticks = 100;
        game.armor_stands.push(stand);
        let stone = ItemStack::new("minecraft:stone", 1);
        let mut item = ItemEntity::new(ITEM, stone, Vec3::new(1.5, 70.0, 0.5), Vec3::ZERO, 0.0);
        item.fire_ticks = 100;
        game.dropped.push(item);

        let on_fire = |flags| (0, serializer::BYTE, Value::Byte(flags));
        let mut states = States::default();
        game.lan_entities(&mut states, false, 0, None);
        for id in [STAND, ITEM] {
            let state = states.as_slice().iter().find(|e| e.id == id as i32);
            assert!(state.unwrap().meta.contains(&on_fire(1)), "{id} is sent");
        }

        // 0x40 is a glowing entity's bit.
        for (flags, burns) in [(0, false), (1, true), (0x40, false), (0x41, true)] {
            for id in [STAND, ITEM] {
                game.remote_object_data(id as i32, &[on_fire(flags)]);
            }
            let stand = game.armor_stands.iter().find(|a| a.id == STAND).unwrap();
            let item = game.dropped.iter().find(|d| d.id == ITEM).unwrap();
            assert_eq!(stand.fire_ticks > 0, burns, "stand, flags {flags:#x}");
            assert_eq!(item.fire_ticks > 0, burns, "item, flags {flags:#x}");
        }
    });
}
