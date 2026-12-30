//! A player's spear on the Ender Dragon: `Level.getEntities` gives a stab the dragon's
//! parts, the jab (`PiercingWeapon.attack`) stabs each of them, and the charge
//! (`KineticWeapon.damageEntities`) stabs their `parentMob` once.
use super::{Game, dragon::Dragon, native_entity_refs::tests::with_game};
use horizon_client::{chunk::Chunk, items::ItemStack, mobs::Mob, motion::PlayerMotion};
use horizon_core::geometry::Vec3;
use std::sync::Arc;

const DRAGON: u32 = 225_200;

/// A player at (0.5, 64, 0.5) looking south, an iron spear in hand at full
/// charge, with the dragon's head (one block wide) from 2.5 blocks ahead and its
/// body (five blocks wide) from 3.9: both within a spear's 2 to 4.5 blocks. The
/// other parts are far away.
fn facing_the_dragon(test: impl FnOnce(&mut Game<'_>, ItemStack)) {
    with_game(|game| {
        let mut dragon = Dragon::new(Vec3::new(0.5, 64.0, 12.5), 0.0, 0);
        dragon.id = DRAGON;
        // In flight: a sitting dragon (it starts out hovering) takes no knockback.
        dragon.set_native_phase(mod_api::DragonPhase::HoldingPattern);
        for part in &mut dragon.parts {
            part.0 = Vec3::new(0.5, 200.0, 0.5);
        }
        dragon.parts[0].0 = Vec3::new(0.5, 65.1, 3.5);
        dragon.parts[2].0 = Vec3::new(0.5, 64.5, 6.9);
        game.dragon.replace(dragon);
        game.world
            .chunks
            .insert((0, 0), Arc::new(Chunk::empty(0, 0)));
        let at = Vec3::new(0.5, 64.0, 0.5);
        game.player = Some(PlayerMotion::new(game.motion, at).unwrap());
        game.previous_position = at;
        (game.yaw, game.pitch) = (0.0, 0.0);
        game.creative = false;
        game.attack_ticks = 100;
        let spear = ItemStack::new("minecraft:iron_spear", 1);
        game.inventory[game.selected] = Some(spear.clone());
        game.apply_equipment();
        test(game, spear);
    });
}

fn wear(game: &Game<'_>) -> i32 {
    game.inventory[game.selected].as_ref().unwrap().damage as i32
}

#[test]
#[ignore = "daily"]
fn a_jab_stabs_every_part_of_the_dragon_it_meets() {
    facing_the_dragon(|game, _| {
        assert!(game.jab().is_some(), "the spear jabbed");
        let dragon = game.dragon.get(DRAGON).unwrap();
        // Player's 1 and iron's 2 on the head. The body's 3 / 4 + 1 is less than
        // that, so the hurt cooldown takes nothing more.
        assert_eq!(dragon.health, 197.0);
        assert_eq!(dragon.last_source.map(|s| s.0), Some("minecraft:spear"));
        // Spear damage is `#no_knockback`, and `causeExtraKnockback` pushes the
        // part, not the dragon.
        assert_eq!(dragon.velocity, Vec3::ZERO);
        assert_eq!(wear(game), 2, "itemAttackInteraction ran for both parts");
        let exhaustion = game.player.as_ref().unwrap().health.food.exhaustion;
        assert!((exhaustion - 0.2).abs() < 1e-6, "{exhaustion}");
    });
}

#[test]
#[ignore = "daily"]
fn a_charge_stabs_the_dragon_once_through_its_body() {
    facing_the_dragon(|game, spear| {
        game.using = Some((game.selected, 0));
        // 0.3 blocks a tick along the view: 6 blocks a second, past the damage's
        // 4.6 and the knockback's 5.1. The iron spear's delay is 12 ticks.
        game.previous_position = Vec3::new(0.5, 64.0, 0.2);
        game.spear_tick(&spear, 12);
        // 1 + floor(6 * 0.95) = 6, and EnderDragon.hurtServer hurts the body:
        // 6 / 4 + 1 = 2.5.
        let dragon = game.dragon.get(DRAGON).unwrap();
        assert_eq!(dragon.health, 197.5);
        // The dragon is the target here, and gets causeExtraKnockback's 0.4.
        let pushed = dragon.velocity;
        assert!((pushed.z - f64::from(0.4_f32)).abs() < 1e-6, "{pushed:?}");
        assert_eq!(wear(game), 1, "two parts are one contact");
        // The contact cooldown is ten ticks.
        game.world.game_time += 9;
        game.spear_tick(&spear, 21);
        assert_eq!(wear(game), 1);
        game.world.game_time += 1;
        game.spear_tick(&spear, 22);
        assert_eq!(wear(game), 2);
        // A player whose mount rides the dragon is in its entity graph.
        let kind = game.res.mob_types().get("minecraft:pig").unwrap().clone();
        let mut mount = Mob::new(901, kind, Vec3::new(0.5, 64.0, 0.5), 0.0);
        mount.extra.mount = Some(DRAGON);
        game.mobs.push(mount);
        assert_eq!(game.stabbable_dragon_parts().len(), 8);
        game.riding = Some(901);
        assert!(game.stabbable_dragon_parts().is_empty());
    });
}

#[test]
#[ignore = "daily"]
fn spear_jab_and_charge_break_a_vulnerable_crystal_without_wear() {
    for charge in [false, true] {
        with_game(|game| {
            let at = Vec3::new(0.5, 64.0, 0.5);
            game.player = Some(PlayerMotion::new(game.motion, at).unwrap());
            game.world
                .chunks
                .insert((0, 0), Arc::new(Chunk::empty(0, 0)));
            game.previous_position = at;
            (game.yaw, game.pitch) = (0.0, 0.0);
            game.creative = false;
            game.attack_ticks = 100;
            let spear = ItemStack::new("minecraft:iron_spear", 1);
            game.inventory[game.selected] = Some(spear.clone());
            game.apply_equipment();
            for id in [41, 42] {
                let mut crystal =
                    super::dragon::Crystal::new(id, Vec3::new(0.5, 64.5, 4.0), false, 0);
                crystal.invulnerable = id == 41;
                game.crystals.push(crystal);
            }
            if charge {
                game.using = Some((game.selected, 0));
                game.previous_position = Vec3::new(0.5, 64.0, 0.2);
                game.spear_tick(&spear, 12);
            } else {
                assert!(game.jab().is_some());
            }
            assert_eq!(game.crystals.len(), 1);
            assert_eq!(game.crystals[0].id, 41);
            assert_eq!(wear(game), 0);
        });
    }
}

#[test]
#[ignore = "daily"]
fn removing_a_crystal_during_a_jab_spares_its_neighbor() {
    use std::sync::atomic::{AtomicBool, Ordering};
    struct Remove(Arc<AtomicBool>);
    #[mod_api::__subscriptions]
    impl mod_api::Hooks for Remove {
        fn attack_entity(
            &self,
            host: &mut dyn mod_api::ServerHost,
            event: &mut mod_api::AttackEntityEvent<'_>,
        ) -> mod_api::Flow {
            assert_eq!(event.entity, 41);
            let removed = host.entity(41).is_some_and(|entity| entity.discard(host));
            self.0
                .store(removed && host.entity(41).is_none(), Ordering::SeqCst);
            mod_api::Flow::Continue
        }
    }
    let removed = Arc::new(AtomicBool::new(false));
    let mods = vec![mod_api::ModEntry::new(
        "remove-crystal",
        Box::new(Remove(removed.clone())),
    )];
    mod_platform::testing::with_mods(mods.into(), || {
        with_game(|game| {
            let at = Vec3::new(0.5, 64.0, 0.5);
            game.player = Some(PlayerMotion::new(game.motion, at).unwrap());
            game.world
                .chunks
                .insert((0, 0), Arc::new(Chunk::empty(0, 0)));
            game.previous_position = at;
            (game.yaw, game.pitch) = (0.0, 0.0);
            game.attack_ticks = 100;
            game.inventory[game.selected] = Some(ItemStack::new("minecraft:iron_spear", 1));
            game.apply_equipment();
            for (id, x) in [(41, 0.5), (42, 3.5)] {
                game.crystals.push(super::dragon::Crystal::new(
                    id,
                    Vec3::new(x, 64.5, 4.0),
                    false,
                    0,
                ));
            }
            game.jab();
            assert!(removed.load(Ordering::SeqCst));
            game.native_removals_flush();
            assert_eq!(game.player.as_ref().unwrap().health.health(), 20.0);
            assert_eq!(game.crystals.iter().map(|c| c.id).collect::<Vec<_>>(), [42]);
        })
    });
}
