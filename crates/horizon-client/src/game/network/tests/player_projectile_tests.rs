use crate::game::native_guest_turn_tests::with_guests;
use horizon_client::{
    command::args::GameMode,
    mobs::Who,
    motion::PlayerMotion,
    projectiles::{Projectile, ProjectileKind},
};
use horizon_core::geometry::Vec3;

#[test]
#[ignore = "daily"]
fn a_guest_pearl_landing_on_a_teammate_takes_only_its_thrower() {
    use mod_api::{EnderPearlTeleportEvent, Flow, Hooks, ModEntry, ServerHost};
    use std::sync::{Arc, Mutex};
    struct Impact(Arc<Mutex<(Option<u32>, i32)>>);
    #[mod_api::__subscriptions]
    impl Hooks for Impact {
        fn entity_invulnerability_check(
            &self,
            _: mod_api::LevelSide<'_>,
            event: &mut mod_api::EntityInvulnerabilityCheckEvent<'_>,
        ) {
            if event.source.damage_type == "minecraft:thrown" {
                self.0.lock().unwrap().1 = event.source.causing;
            }
        }

        fn ender_pearl_teleport(
            &self,
            _: &mut dyn ServerHost,
            event: &mut EnderPearlTeleportEvent<'_>,
        ) -> Flow {
            if event.pearl == 103 {
                return Flow::Cancel;
            }
            self.0.lock().unwrap().0 = event.hit_entity;
            Flow::Continue
        }
    }
    let struck = Arc::default();
    let mods: mod_api::Mods = vec![ModEntry::new(
        "impact",
        Box::new(Impact(Arc::clone(&struck))),
    )]
    .into();
    mod_platform::testing::with_mods(mods, || {
        with_guests(|game| {
            let host = game.acting_player_name().to_owned();
            game.score.board.add_team("red").allow_friendly_fire = false;
            assert!(game.score.board.add_to_team(&host, "red"));
            assert!(game.score.board.add_to_team("guest12", "red"));
            game.world.chunks.insert(
                (0, 0),
                std::sync::Arc::new(horizon_client::chunk::Chunk::empty(0, 0)),
            );
            game.tickets.add_ender_pearl((0, 0));
            game.update_chunk_tickets();
            let start = Vec3::new(8.0, 64.0, 5.0);
            let mut body = PlayerMotion::new(game.motion, start).unwrap();
            body.entity_id = 99;
            game.player = Some(body);
            game.level.player_uuid = Some([0, 0, 0, 99]);
            game.set_game_mode(GameMode::Creative);
            game.set_game_mode(GameMode::Survival);
            game.lan
                .as_mut()
                .unwrap()
                .hub
                .update_guest(12, |g| {
                    g.loaded = true;
                    g.load_timeout = 0;
                })
                .unwrap();
            game.as_guest(12, |g| {
                g.set_game_mode(GameMode::Creative);
                g.set_game_mode(GameMode::Survival);
            })
            .unwrap();
            let at = Vec3::new(7.0, 65.0, 5.0);
            let mut wind = Projectile::new(ProjectileKind::WindCharge, at, Some(Who::Player));
            wind.guest = Some(12);
            wind.id = 98;
            wind.left_owner = true;
            wind.velocity = Vec3::new(1.5, 0.0, 0.0);
            game.creatures.projectiles.push(wind);
            game.tick_projectiles_now().unwrap();
            assert!(game.creatures.projectiles.is_empty());
            assert_eq!(game.player.as_ref().unwrap().health.health(), 20.0);
            use horizon_core::nbt::Tag;
            game.world.game_time = 100;
            game.creatures.shoulder_time.insert([0, 0, 0, 99], 0);
            let parrot = Tag::compound([("id", Tag::String("minecraft:parrot".into()))]);
            game.level.player_extra = Some(Tag::compound([("ShoulderEntityLeft", parrot.clone())]));
            let mut pearl = Projectile::new(ProjectileKind::EnderPearl, at, Some(Who::Player));
            pearl.guest = Some(12);
            pearl.id = 100;
            pearl.left_owner = true;
            pearl.velocity = Vec3::new(1.5, 0.0, 0.0);
            // The previous projectile hit a block and left its owner in place.
            game.combat.projectile_owner = Some(77);
            game.creatures.projectiles.push(pearl);
            game.tick_projectiles_now().unwrap();
            assert!(game.creatures.projectiles.is_empty());
            let host = game.player.as_ref().unwrap();
            assert_eq!(
                game.level
                    .player_extra
                    .as_ref()
                    .and_then(|e| e.get("ShoulderEntityLeft")),
                Some(&parrot)
            );
            assert_eq!(host.position, start);
            assert_eq!(host.health.health(), 20.0);
            let guest = game.lan.as_ref().unwrap().hub.guest(12).unwrap();
            assert_eq!(guest.position, [at.x, at.y, at.z]);
            assert_eq!(guest.motion.as_ref().unwrap().health.health(), 15.0);
            assert_eq!(*struck.lock().unwrap(), (Some(99), 12));

            // Cancel the teleport so its fall damage cannot dislodge the parrot.
            let returning = |g: &mut crate::game::Game<'_>, who| {
                g.level.player_extra =
                    Some(Tag::compound([("ShoulderEntityLeft", parrot.clone())]));
                let mut shot = Projectile::new(ProjectileKind::EnderPearl, at, Some(Who::Player));
                shot.guest = g.lan_acting;
                shot.id = 103;
                assert!(g.native_acting_player().is_some());
                let health = g.player.as_ref().unwrap().health.health();
                g.projectile_hit(&shot, horizon_client::projectiles::Hit::Entity { who, at })
                    .unwrap();
                assert_eq!(g.player.as_ref().unwrap().health.health(), health);
                assert_eq!(
                    g.level
                        .player_extra
                        .as_ref()
                        .and_then(|e| e.get("ShoulderEntityLeft")),
                    Some(&parrot)
                );
            };
            crate::game::native_entity_refs::tests::bind_local_player(game, 99, 99);
            game.lan_acting_name = Some(game.acting_player_name().to_owned());
            game.lan_acting_permission = Some(4);
            returning(game, Who::Player);
            game.as_guest(12, |g| returning(g, Who::Mob(12))).unwrap();
        })
    });
}

#[test]
#[ignore = "daily"]
fn pearls_and_wind_charges_collide_with_guests() {
    with_guests(|game| {
        game.world.chunks.insert(
            (0, 0),
            std::sync::Arc::new(horizon_client::chunk::Chunk::empty(0, 0)),
        );
        game.tickets.add_ender_pearl((0, 0));
        game.update_chunk_tickets();
        for (conn, x) in [(12, 1.0), (13, 8.0)] {
            let at = Vec3::new(x, 64.0, 5.0);
            let mut body = PlayerMotion::new(game.motion, at).unwrap();
            body.entity_id = conn as i32;
            game.lan
                .as_mut()
                .unwrap()
                .hub
                .update_guest(conn, |g| {
                    g.position = [x, 64.0, 5.0];
                    g.motion = Some(Box::new(body));
                    g.loaded = true;
                    g.load_timeout = 0;
                })
                .unwrap();
            game.as_guest(conn, |g| {
                g.set_game_mode(GameMode::Creative);
                g.set_game_mode(GameMode::Survival);
            })
            .unwrap();
        }
        let at = Vec3::new(7.0, 65.0, 5.0);
        for (id, kind) in [
            (101, ProjectileKind::WindCharge),
            (102, ProjectileKind::EnderPearl),
        ] {
            let mut shot = Projectile::new(kind, at, Some(Who::Player));
            shot.guest = Some(12);
            shot.id = id;
            shot.left_owner = true;
            shot.velocity = Vec3::new(1.5, 0.0, 0.0);
            game.creatures.projectiles.push(shot);
            game.tick_projectiles_now().unwrap();
            assert!(
                game.creatures.projectiles.is_empty(),
                "projectile {id} missed"
            );
        }
        let hub = &game.lan.as_ref().unwrap().hub;
        assert_eq!(hub.guest(12).unwrap().position, [at.x, at.y, at.z]);
        let target = hub.guest(13).unwrap();
        assert_eq!(target.position, [8.0, 64.0, 5.0]);
        assert_eq!(target.motion.as_ref().unwrap().health.health(), 19.0);
    });
}

#[test]
#[ignore = "daily"]
fn returning_pearl_contacts_its_thrower_and_orphan_wind_has_no_owner() {
    use horizon_client::projectiles::Hit;
    use mod_api::{
        EntityInvulnerabilityCheckEvent, ExplosionStartEvent, Flow, Hooks, LevelSide, ModEntry,
        ServerHost,
    };
    use std::sync::{Arc, Mutex};
    #[derive(Default)]
    struct Observed {
        contacts: Vec<i32>,
        owners: Vec<Option<u32>>,
    }
    struct Probe(Arc<Mutex<Observed>>);
    #[mod_api::__subscriptions]
    impl Hooks for Probe {
        fn entity_invulnerability_check(
            &self,
            _: LevelSide<'_>,
            event: &mut EntityInvulnerabilityCheckEvent<'_>,
        ) {
            if event.source.damage_type == "minecraft:thrown" {
                self.0.lock().unwrap().contacts.push(event.entity);
            }
        }
        fn explosion_start(
            &self,
            _: &mut dyn ServerHost,
            event: &mut ExplosionStartEvent<'_>,
        ) -> Flow {
            self.0.lock().unwrap().owners.push(event.explosion.owner);
            Flow::Continue
        }
    }
    let heard = Arc::new(Mutex::new(Observed::default()));
    let mods: mod_api::Mods = vec![ModEntry::new("contact", Box::new(Probe(heard.clone())))].into();
    mod_platform::testing::with_mods(mods, || {
        with_guests(|game| {
            game.options.dedicated = Some(Vec::new());
            let at = Vec3::new(7.0, 65.0, 5.0);
            let mut host = PlayerMotion::new(game.motion, at).unwrap();
            host.entity_id = 99;
            game.player = Some(host);
            game.world
                .chunks
                .insert((0, 0), Arc::new(horizon_client::chunk::Chunk::empty(0, 0)));
            let mut pearl = Projectile::new(ProjectileKind::EnderPearl, at, Some(Who::Player));
            pearl.guest = Some(12);
            pearl.id = 101;
            game.guest_projectile_hit(
                12,
                &mut pearl,
                Hit::Entity {
                    who: Who::Mob(12),
                    at,
                },
            )
            .unwrap();
            let mut wind = Projectile::new(ProjectileKind::WindCharge, at, Some(Who::Player));
            game.set_game_mode(GameMode::Creative);
            game.player.as_mut().unwrap().flying = true;
            wind.guest = Some(14);
            wind.id = 102;
            game.projectile_hits_player(
                &wind,
                Hit::Entity {
                    who: Who::Mob(13),
                    at,
                },
                super::Victim::Guest(13),
            )
            .unwrap();
            game.flush_wind_bursts().unwrap();
            assert_eq!(game.player.as_ref().unwrap().velocity, Vec3::ZERO);
            let observed = heard.lock().unwrap();
            assert_eq!(
                (&observed.contacts[..], &observed.owners[..]),
                (&[12][..], &[None][..])
            );
        })
    });
}

#[test]
#[ignore = "daily"]
fn the_host_remembers_a_wind_charge_target_even_when_damage_is_refused() {
    with_guests(|game| {
        let at = Vec3::new(7.0, 65.0, 5.0);
        let mut host = PlayerMotion::new(game.motion, at).unwrap();
        host.entity_id = 99;
        host.health.tick_count = 27;
        game.player = Some(host);
        game.world.chunks.insert(
            (0, 0),
            std::sync::Arc::new(horizon_client::chunk::Chunk::empty(0, 0)),
        );
        let name = game.acting_player_name().to_owned();
        game.score.board.add_team("red").allow_friendly_fire = false;
        assert!(game.score.board.add_to_team(&name, "red"));
        assert!(game.score.board.add_to_team("guest13", "red"));
        game.as_guest(13, |g| {
            g.set_game_mode(GameMode::Creative);
            g.set_game_mode(GameMode::Survival);
        })
        .unwrap();
        game.combat.last_hurt_mob = Some((777, 2));
        let mut wind = Projectile::new(ProjectileKind::WindCharge, at, Some(Who::Player));
        wind.id = 102;
        game.projectile_hits_player(
            &wind,
            horizon_client::projectiles::Hit::Entity {
                who: Who::Mob(13),
                at,
            },
            super::Victim::Guest(13),
        )
        .unwrap();
        assert_eq!(game.combat.last_hurt_mob, Some((13, 27)));
        let guest = game.lan.as_ref().unwrap().hub.guest(13).unwrap();
        assert_eq!(guest.motion.as_ref().unwrap().health.health(), 20.0);
    });
}
