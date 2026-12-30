//! Real skull, rocket, command and zero-damage projectile entries.
use super::*;
use crate::game::native_entity_refs::tests::{bind_local_player, with_game};
use horizon_client::{
    command::args::GameMode,
    motion::PlayerMotion,
    projectiles::{Hit, Projectile, ProjectileKind, ThrownType},
};
use mod_api::{
    EnderPearlTeleportEvent, EntityInvulnerabilityCheckEvent, Flow, Hooks, LevelSide, ServerHost,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Probe(Arc<AtomicUsize>);
#[mod_api::__subscriptions]
impl Hooks for Probe {
    fn entity_invulnerability_check(
        &self,
        _: LevelSide<'_>,
        _: &mut EntityInvulnerabilityCheckEvent<'_>,
    ) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
    fn ender_pearl_teleport(
        &self,
        _: &mut dyn ServerHost,
        event: &mut EnderPearlTeleportEvent<'_>,
    ) -> Flow {
        event.damage = 0.0;
        Flow::Continue
    }
}

fn fresh_player(game: &mut Game<'_>, mode: GameMode) {
    game.player = Some(PlayerMotion::new(game.motion, Vec3::ZERO).unwrap());
    bind_local_player(game, 7, 7);
    game.lan_acting_name = Some("attempts".into());
    game.lan_acting_permission = Some(4);
    game.set_game_mode(GameMode::Survival);
    game.set_game_mode(mode);
    game.remove_player_effects(None);
}

#[test]
#[ignore = "daily"]
fn remaining_hit_callers_observe_refusals_and_zero_damage() {
    let count = Arc::new(AtomicUsize::new(0));
    let mods: mod_api::Mods = vec![mod_api::ModEntry::new(
        "remaining_attempts",
        Box::new(Probe(count.clone())),
    )]
    .into();
    mod_platform::testing::with_mods(mods, || {
        with_game(|game| {
            let check =
                |expected, case| assert_eq!(count.swap(0, Ordering::Relaxed), expected, "{case}");
            for mode in [GameMode::Creative, GameMode::Survival] {
                fresh_player(game, mode);
                let skull = Projectile::new(
                    ProjectileKind::WitherSkull { dangerous: false },
                    Vec3::ZERO,
                    None,
                );
                game.projectile_hit(
                    &skull,
                    Hit::Entity {
                        who: Who::Player,
                        at: Vec3::ZERO,
                    },
                )
                .unwrap();
                check(2, "skull impact and its separate explosion each ask once");
                let health = game.player.as_ref().unwrap().health.health();
                if mode == GameMode::Creative {
                    assert_eq!(health, 20.0);
                } else {
                    assert!(health < 20.0);
                }
            }
            for (mode, attached, dead, loaded, expected) in [
                (GameMode::Creative, true, false, true, 1),
                (GameMode::Spectator, true, false, true, 1),
                (GameMode::Survival, true, true, true, 1),
                (GameMode::Creative, false, false, true, 1),
                (GameMode::Spectator, false, false, true, 0),
                (GameMode::Survival, false, true, true, 1),
                (GameMode::Survival, false, false, false, 1),
                (GameMode::Survival, false, false, true, 1),
            ] {
                fresh_player(game, mode);
                if dead {
                    game.player
                        .as_mut()
                        .unwrap()
                        .set_health(0.0, false)
                        .unwrap();
                }
                game.player.as_mut().unwrap().client_loaded = loaded;
                let mut rocket = Rocket::remote(900, Vec3::ZERO, Vec3::ZERO);
                rocket.attached = attached;
                rocket.explosions.push(FireworkExplosion::default());
                game.explode_rocket(&rocket);
                check(
                    expected,
                    "rocket explosion: attached target versus spectator-filtered splash query",
                );
                let health = game.player.as_ref().unwrap().health.health();
                assert_eq!(
                    health,
                    if dead {
                        0.0
                    } else if mode == GameMode::Survival && loaded {
                        13.0
                    } else {
                        20.0
                    }
                );
            }
            fresh_player(game, GameMode::Spectator);
            let kind = game.res.mob_types().get("minecraft:pig").unwrap().clone();
            let mut corpse = horizon_client::mobs::Mob::new(903, kind, Vec3::ZERO, 0.0);
            corpse.health = 0.0;
            game.mobs.push(corpse);
            let mut rocket = Rocket::remote(902, Vec3::ZERO, Vec3::ZERO);
            rocket.explosions.push(FireworkExplosion::default());
            game.explode_rocket(&rocket);
            check(
                1,
                "resident dead mob is included in the rocket splash query",
            );
            assert_eq!(game.mobs.iter().find(|m| m.id == 903).unwrap().health, 0.0);
            game.mobs.clear();

            fresh_player(game, GameMode::Spectator);
            game.build_registries();
            game.set_allow_commands(true);
            game.chat_capture = Some(Vec::new());
            assert!(
                !game
                    .run_command("damage 00000000-0000-0000-0000-000000000007 4 minecraft:generic")
            );
            let feedback = game.chat_capture.take().unwrap();
            assert_eq!(
                count.swap(0, Ordering::Relaxed),
                1,
                "spectator damage command asks before its error: {feedback:?}"
            );
            assert_eq!(game.player.as_ref().unwrap().health.health(), 20.0);

            static ZERO: ThrownType = ThrownType {
                id: "remaining:zero",
                item: "minecraft:snowball",
                damage: 0.0,
                slot: 0,
            };
            for mode in [GameMode::Survival, GameMode::Creative] {
                for kind in [
                    ProjectileKind::Snowball,
                    ProjectileKind::Egg,
                    ProjectileKind::EnderPearl,
                    ProjectileKind::Thrown(&ZERO),
                ] {
                    fresh_player(game, mode);
                    let shot = Projectile::new(kind, Vec3::ZERO, None);
                    game.projectile_hit(
                        &shot,
                        Hit::Entity {
                            who: Who::Player,
                            at: Vec3::ZERO,
                        },
                    )
                    .unwrap();
                    check(
                        1,
                        "zero-damage projectile still enters the player predicate",
                    );
                    assert_eq!(game.player.as_ref().unwrap().health.health(), 20.0);
                }
            }
            fresh_player(game, GameMode::Survival);
            assert!(
                game.native_acting_player().is_some(),
                "fixture pearl owner has a live handle"
            );
            let mut pearl = Projectile::new(
                ProjectileKind::EnderPearl,
                Vec3::new(2.0, 1.0, 0.0),
                Some(Who::Player),
            );
            pearl.previous = Vec3::new(2.0, 1.0, 0.0);
            game.projectile_hit(
                &pearl,
                Hit::Entity {
                    who: Who::Player,
                    at: Vec3::ZERO,
                },
            )
            .unwrap();
            check(
                2,
                "zero collision and listener-zeroed teleport fall damage are separate attempts",
            );
            assert_eq!(game.player.as_ref().unwrap().health.health(), 20.0);
            assert_eq!(game.player.as_ref().unwrap().position, pearl.previous);

            // A pearl can leave an endermite in range of the next blast.
            game.mobs.clear();
            // A blast's entity query includes resident dead and not-yet-loaded
            // network players, unlike the combat-target helper formerly used here.
            use horizon_client::lan::{NetConfig, hub::HubConfig};
            game.lan_host(
                crate::game::lan::LanSettings {
                    port: 0,
                    guest_commands: false,
                    force_game_mode: false,
                },
                NetConfig {
                    announce: false,
                    ..NetConfig::lan(0, "attempts".into(), 2)
                },
                HubConfig {
                    default_game_mode: 0,
                    guest_commands: false,
                    force_game_mode: false,
                    hardcore: false,
                    view_distance: 10,
                    simulation_distance: 10,
                    dimension: "minecraft:overworld".into(),
                    allow_flight: false,
                    seed: 0,
                    max_players: 20,
                    integrated: false,
                    levels: Default::default(),
                    level_seeds: Default::default(),
                },
            )
            .unwrap();
            let (guest, _packets) = crate::game::native_sound_refs::tests::guest(88, 88, [0.0; 3]);
            game.lan.as_mut().unwrap().hub.guests.push(guest);
            for dead in [true, false] {
                fresh_player(game, GameMode::Spectator); // excluded from splash
                let mut body = Box::new(PlayerMotion::new(game.motion, Vec3::ZERO).unwrap());
                if dead {
                    body.set_health(0.0, false).unwrap();
                }
                game.lan
                    .as_mut()
                    .unwrap()
                    .hub
                    .guests
                    .update_connection(88, |guest| {
                        guest.motion = Some(body);
                        guest.dead = dead;
                        guest.loaded = dead;
                        guest.loading = !dead;
                    })
                    .unwrap();
                let mut rocket = Rocket::remote(901, Vec3::ZERO, Vec3::ZERO);
                rocket.explosions.push(FireworkExplosion::default());
                game.explode_rocket(&rocket);
                check(
                    1,
                    "resident dead or unloaded guest is still a rocket damage target",
                );
            }
        })
    });
}

fn guest_crossbow_blast(
    game: &mut Game<'_>,
    friendly_fire: bool,
    health: f32,
    shots: &[(u32, usize)],
    restored: bool,
) {
    let host = game.acting_player_name().to_owned();
    game.score.board.add_team("red").allow_friendly_fire = friendly_fire;
    assert!(game.score.board.add_to_team(&host, "red"));
    assert!(game.score.board.add_to_team("guest12", "red"));
    let at = Vec3::new(10.0, 64.0, 5.0);
    game.world
        .chunks
        .insert((0, 0), Arc::new(horizon_client::chunk::Chunk::empty(0, 0)));
    let mut body = PlayerMotion::new(game.motion, at).unwrap();
    body.entity_id = 99;
    game.player = Some(body);
    game.level.player_uuid = Some([0, 0, 0, 99]);
    game.set_game_mode(GameMode::Creative);
    game.set_game_mode(GameMode::Survival);
    game.player
        .as_mut()
        .unwrap()
        .set_health(health, false)
        .unwrap();
    fire_guest_rockets(game, shots, restored);
}

fn fire_guest_rockets(game: &mut Game<'_>, shots: &[(u32, usize)], restored: bool) {
    let at = game.player.as_ref().unwrap().position;
    for &(shooter, stars) in shots {
        game.as_guest(shooter, |g| {
            let stack = ItemStack::new("minecraft:firework_rocket", 1);
            g.launch_angled_rocket(at, &stack, Some(Who::Player), |_| Vec3::new(1.0, 0.0, 0.0));
        })
        .unwrap();
        let join = game.rockets[0].join;
        let mut rocket = game.rockets.extract(join).unwrap();
        if restored {
            assert!(rocket.owner_uuid.is_some());
            rocket.owner = None;
            rocket.guest = None;
        }
        rocket
            .explosions
            .resize_with(stars, FireworkExplosion::default);
        game.explode_rocket(&rocket);
        game.rockets.retire_extracted(rocket.id, join);
    }
    let events = std::mem::take(&mut game.player.as_mut().unwrap().events);
    game.record_combat(&events);
}

#[test]
#[ignore = "daily"]
fn a_crossbow_rocket_respects_friendly_fire() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        guest_crossbow_blast(game, false, 5.0, &[(12, 1)], false);
        assert_eq!(game.player.as_ref().unwrap().health.health(), 5.0);
        assert_eq!(game.combat.kill_credit(game.world.game_time), None);
    });
}

#[test]
#[ignore = "daily"]
fn a_crossbow_rocket_credits_its_shooter() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        guest_crossbow_blast(game, true, 5.0, &[(12, 1)], false);
        assert_eq!(game.player.as_ref().unwrap().health.health(), 0.0);
        let credit = game.combat.kill_credit(game.world.game_time);
        let death = game
            .combat_death_message_for(Text::literal("Victim"))
            .component();
        assert_eq!(
            (credit, death.to_string().contains("guest12")),
            (Some(12), true),
            "{death}"
        );
    });
}

#[test]
#[ignore = "daily"]
fn a_rocket_ignored_during_cooldown_does_not_take_the_next_kill() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        // Seven damage starts the cooldown. The next seven do nothing,
        // then the stronger blast deals the remaining two before the drain.
        guest_crossbow_blast(game, true, 9.0, &[(13, 1), (12, 1), (13, 2)], false);
        assert_eq!(game.player.as_ref().unwrap().health.health(), 0.0);
        let death = game
            .combat_death_message_for(Text::literal("Victim"))
            .component();
        assert_eq!(
            game.combat.kill_credit(game.world.game_time),
            Some(13),
            "{death}"
        );
        assert!(death.to_string().contains("guest13"), "{death}");
    });
}

#[test]
#[ignore = "daily"]
fn a_saved_rocket_identifies_its_shooter_by_uuid() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        guest_crossbow_blast(game, true, 5.0, &[(12, 1)], true);
        assert_eq!(game.combat.kill_credit(game.world.game_time), Some(12));
    });
}

#[test]
#[ignore = "daily"]
fn absorption_credits_the_shooter_for_the_criterion_only_once() {
    for together in [false, true] {
        crate::game::native_guest_turn_tests::with_guests(|game| {
            guest_crossbow_blast(game, true, 2.0, &[], false);
            game.player
                .as_mut()
                .unwrap()
                .internal_set_absorption(7.0)
                .unwrap();
            if together {
                fire_guest_rockets(game, &[(12, 1), (13, 2)], false);
            } else {
                fire_guest_rockets(game, &[(12, 1)], false);
                assert_eq!(game.player.as_ref().unwrap().health.health(), 2.0);
                assert_eq!(game.combat.kill_credit(game.world.game_time), Some(12));
                fire_guest_rockets(game, &[(13, 2)], false);
            }
            assert_eq!(game.player.as_ref().unwrap().health.health(), 0.0);
            assert_eq!(game.combat.kill_credit(game.world.game_time), Some(13));
        });
    }
}

#[test]
#[ignore = "daily"]
fn a_blocked_rocket_credits_its_shooter_without_health_loss() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        guest_crossbow_blast(game, true, 5.0, &[], false);
        game.yaw = 0.0;
        game.offhand = Some(ItemStack::new("minecraft:shield", 1));
        game.using = Some((crate::game::shield::OFFHAND_SLOT, 20));
        game.combat.projectile_attacker = game.player_attacker(Some(12));
        game.rocket_hurt_player(Vec3::new(10.0, 64.0, 6.0), 7.0, &game.attack_of(12));
        let events = std::mem::take(&mut game.player.as_mut().unwrap().events);
        game.record_combat(&events);
        assert_eq!(game.player.as_ref().unwrap().health.health(), 5.0);
        assert_eq!(game.combat.kill_credit(game.world.game_time), Some(12));
    });
}

#[test]
#[ignore = "daily"]
fn an_ownerless_rocket_cannot_take_the_next_shooters_credit() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        guest_crossbow_blast(game, true, 2.0, &[], false);
        game.player
            .as_mut()
            .unwrap()
            .internal_set_absorption(7.0)
            .unwrap();
        game.rocket_hurt_player(Vec3::new(10.0, 64.0, 6.0), 7.0, &Attack::default());
        fire_guest_rockets(game, &[(13, 2)], false);
        assert_eq!(game.player.as_ref().unwrap().health.health(), 0.0);
        let death = game
            .combat_death_message_for(Text::literal("Victim"))
            .component();
        assert!(death.to_string().contains("guest13"), "{death}");
    });
}
