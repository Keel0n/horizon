//! `Entity.rideTick` for an armor stand (#28274). The values are what vanilla 26.4.1 reads for the same commands
//! (`tools/command_exec_groups/stand_riding.py`).

#[test]
#[ignore = "daily"]
fn a_riding_stand_sits_at_the_carts_seat_and_keeps_one_tick_of_gravity() {
    let mut resources = None;
    let mut game = super::loaded_stand_game(&mut resources);
    for (own, motion) in [("", -0.0784000015258789), ("Marker:1b,", 0.0)] {
        for command in [
            "summon minecart 8.5 200 8.5 {NoGravity:1b,Tags:[\"v\"]}".to_owned(),
            format!("summon armor_stand 4.5 200 8.5 {{{own}Tags:[\"s\"]}}"),
            "ride @e[tag=s,limit=1] mount @e[tag=v,limit=1]".to_owned(),
        ] {
            assert!(game.run_command(&command), "{command}");
        }
        for _ in 0..3 {
            game.tick_armor_stands().unwrap();
            game.position_riders();
            game.position_saved_passengers();
        }
        let stand = game.armor_stands.iter().next().unwrap();
        assert_eq!(stand.position.y, 200.1875, "{own}");
        assert_eq!(stand.velocity.y, motion, "{own}");
        assert_eq!(stand.enchantment_fall_distance, 0.0, "{own}");
        assert!(game.run_command("kill @e[tag=s]"));
        assert!(game.run_command("kill @e[tag=v]"));
    }
}

/// Pushes a stand up when its equipment changes.
struct PushUp;

#[mod_api::__subscriptions]
impl mod_api::Hooks for PushUp {
    fn living_equipment_change(
        &self,
        host: &mut dyn mod_api::ServerHost,
        event: &mut mod_api::LivingEquipmentChangeEvent<'_>,
    ) {
        let stand = host.entity(event.entity).unwrap();
        assert!(stand.set_velocity(host, [0.0, 0.5, 0.0]));
    }
}

/// `Entity.rideTick` clears the velocity before `tick`, so one set in the tick stays: (0.5 - 0.08) * 0.98.
#[test]
#[ignore = "daily"]
fn a_velocity_set_in_a_riding_stands_tick_counts() {
    let mods: mod_api::Mods = vec![mod_api::ModEntry::new("push_up", Box::new(PushUp))].into();
    mod_platform::testing::with_mods(mods, || {
        let mut resources = None;
        let mut game = super::loaded_stand_game(&mut resources);
        for command in [
            "summon minecart 8.5 200 8.5 {NoGravity:1b,Tags:[\"v\"]}",
            "summon armor_stand 4.5 200 8.5 {Tags:[\"s\"]}",
            "ride @e[tag=s,limit=1] mount @e[tag=v,limit=1]",
            "item replace entity @e[tag=s] armor.head with stone",
        ] {
            assert!(game.run_command(command), "{command}");
        }
        game.tick_armor_stands().unwrap();
        let velocity = game.armor_stands.iter().next().unwrap().velocity;
        assert!((velocity.y - 0.4116).abs() < 1.0e-6, "{velocity:?}");
    });
}

/// `ServerLevel.tick`: a stand whose vehicle is gone rides nothing, so it falls as a free one does.
#[test]
#[ignore = "daily"]
fn a_stand_on_a_vehicle_that_is_gone_falls() {
    let mut resources = None;
    let mut game = super::loaded_stand_game(&mut resources);
    assert!(game.run_command("summon armor_stand 4.5 200 8.5"));
    game.armor_stands.iter_mut().next().unwrap().vehicle = Some(u32::MAX);
    for _ in 0..2 {
        game.tick_armor_stands().unwrap();
    }
    // Two ticks of gravity: (-0.0784 - 0.08) * 0.98.
    let velocity = game.armor_stands.iter().next().unwrap().velocity;
    assert!((velocity.y + 0.155232).abs() < 1.0e-6, "{velocity:?}");
}

/// `Entity.rideTick` for a boat and a cart on a stand (#28904): the motion of one tick from rest, and a boat's fall
/// summed from its positions. The values are vanilla 26.4.1's.
#[test]
#[ignore = "daily"]
fn a_riding_boat_and_cart_keep_one_tick_of_gravity() {
    let mut resources = None;
    let mut game = super::loaded_stand_game(&mut resources);
    for command in [
        "summon armor_stand 4.5 200 8.5 {NoGravity:1b,Tags:[\"a\"]}",
        "summon armor_stand 10.5 200 8.5 {NoGravity:1b,Tags:[\"b\"]}",
        "summon oak_boat 4.5 204 8.5 {Tags:[\"boat\"]}",
        "summon minecart 10.5 204 8.5 {Tags:[\"cart\"]}",
        "ride @e[tag=boat,limit=1] mount @e[tag=a,limit=1]",
        "ride @e[tag=cart,limit=1] mount @e[tag=b,limit=1]",
    ] {
        assert!(game.run_command(command), "{command}");
    }
    game.sync_tick_chunks();
    game.position_saved_passengers();
    for tick in 1..=7 {
        game.tick_boats();
        game.tick_carts();
        game.position_saved_passengers();
        let boat = &game.boats[0];
        assert_eq!(boat.position.y, 200.0 + f64::from(1.975_f32));
        assert_eq!(boat.velocity.y, -0.04, "boat, tick {tick}");
        assert_eq!(
            game.carts[0].velocity.y, -0.037999999523162846,
            "cart, tick {tick}"
        );
        let fall = match tick {
            1 => 0.03999999999999204,
            2 => 0.07999999999998408,
            7 => 0.2799999999999443,
            _ => continue,
        };
        assert_eq!(boat.fall_distance, fall, "tick {tick}");
    }
    // A dismount must take effect even after earlier ticks looked up the rider.
    assert!(game.run_command("ride @e[tag=boat,limit=1] dismount"));
    game.tick_boats();
    assert!(game.boats[0].velocity.y < -0.04);
}

/// `Entity.startRiding` seats nobody in what rides them: a boat or a cart on a pig does not take the pig
/// aboard. The two rode each other, and the server's tick never ended.
#[test]
#[ignore = "daily"]
fn a_boat_or_cart_on_a_pig_does_not_take_it_aboard() {
    let mut resources = None;
    let mut game = super::loaded_stand_game(&mut resources);
    for command in [
        "summon pig 4.5 200 8.5 {NoAI:1b,NoGravity:1b,Tags:[\"a\"]}",
        "summon pig 10.5 200 8.5 {NoAI:1b,NoGravity:1b,Tags:[\"b\"]}",
        "summon oak_boat 4.5 204 8.5 {Tags:[\"boat\"]}",
        "summon minecart 10.5 204 8.5 {Tags:[\"cart\"]}",
        "ride @e[tag=boat,limit=1] mount @e[tag=a,limit=1]",
        "ride @e[tag=cart,limit=1] mount @e[tag=b,limit=1]",
    ] {
        assert!(game.run_command(command), "{command}");
    }
    game.sync_tick_chunks();
    game.position_saved_passengers();
    for _ in 0..3 {
        game.tick_boats();
        let mut cart = game.carts[0].clone();
        assert!(!game.new_cart_push_and_pickup(&mut cart, false, false));
        game.position_saved_passengers();
        assert!(game.mobs.iter().all(|m| m.extra.mount.is_none()));
    }
}
