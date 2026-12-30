//! `execute on origin`, `on target` and `on attacker`
//! (`ExecuteCommand.createRelationOperations`) from the entities that keep
//! who they name as a UUID: `TraceableEntity.getOwner` of a trident, a rocket,
//! a primed TNT, evoker fangs and a cloud, and `Interaction.getTarget` and
//! `getLastAttacker`.
use super::*;
use crate::game::native_guest_turn_tests::with_guests;
use horizon_client::{items::ItemStack, mobs::Who};
use horizon_core::{geometry::Vec3, position::BlockPos};

const COW: &str = "00000080-0000-0000-0000-000000000001";
const STAND: &str = "00000080-0000-0000-0000-000000000002";
const MARKER: &str = "00000080-0000-0000-0000-000000000003";

/// Two players, guest12 (UUID 0,0,0,12) and guest13, and a cow, an armor stand
/// and a marker to own things.
fn game(test: impl FnOnce(&mut Game<'_>)) {
    with_guests(|game| {
        game.build_registries();
        game.set_allow_commands(true);
        // The guests are entities 12 and 13.
        game.next_entity = game.next_entity.max(13);
        game.world.chunks.insert(
            (0, 0),
            std::sync::Arc::new(horizon_client::chunk::Chunk::empty(0, 0)),
        );
        game.block_ticks
            .add_empty_chunk(BlockPos::new(0, 0, 0).chunk())
            .unwrap();
        for conn in [12, 13] {
            let dimension = game.dim.id().into();
            (game.lan.as_mut().unwrap().hub)
                .update_guest(conn, |g| g.dimension = dimension)
                .unwrap();
        }
        assert!(game.run_command("forceload add 0 0"));
        assert!(game.run_command("scoreboard objectives add reached dummy"));
        for (i, kind) in [(1, "cow"), (2, "armor_stand"), (3, "marker")] {
            assert!(game.run_command(&format!(
                "summon {kind} 8.5 200 8.5 {{UUID:[I;128,0,0,{i}],NoGravity:1b}}"
            )));
        }
        test(game);
    });
}

/// Every entity `execute as <from> on <relation>` runs as, sorted.
fn reached(game: &mut Game<'_>, from: &str, relation: &str) -> Vec<String> {
    game.run_command("scoreboard players reset * reached");
    game.run_command(&format!(
        "execute as {from} on {relation} run scoreboard players set @s reached 1"
    ));
    let mut found: Vec<String> = (game.score.board.scores_for("reached"))
        .map(|(holder, _)| holder.to_owned())
        .collect();
    found.sort();
    found
}

#[test]
#[ignore = "daily"]
fn origin_finds_the_saved_owner_of_each_traceable_entity() {
    game(|game| {
        // The arrow is the control: it was found before. `getOwner` of a
        // projectile is any entity, of the rest a `LivingEntity`.
        let mut summoned = 100;
        for (kind, key, any) in [
            ("arrow", "Owner", true),
            ("trident", "Owner", true),
            ("firework_rocket", "Owner", true),
            ("tnt", "owner", false),
            ("evoker_fangs", "Owner", false),
            ("area_effect_cloud", "Owner", false),
        ] {
            for (owner, found) in [
                ("[I;128,0,0,1]", Some(COW)),
                ("[I;128,0,0,2]", Some(STAND)),
                ("[I;128,0,0,3]", any.then_some(MARKER)),
                // A player, and nobody the server knows.
                ("[I;0,0,0,12]", Some("guest12")),
                ("[I;128,0,0,99]", None),
            ] {
                summoned += 1;
                assert!(game.run_command(&format!(
                    "summon {kind} 4.5 200 4.5 \
                     {{UUID:[I;128,0,0,{summoned}],NoGravity:1b,{key}:{owner}}}"
                )));
                let uuid = format!("00000080-0000-0000-0000-{summoned:012x}");
                assert_eq!(
                    reached(game, &uuid, "origin"),
                    Vec::from_iter(found),
                    "{kind} of {owner}"
                );
            }
        }
        // Each source gives its own owner; the marker's TNT and the lost
        // owner's give none.
        assert_eq!(
            reached(game, "@e[type=tnt]", "origin"),
            [COW, STAND, "guest12"]
        );
        assert_eq!(reached(game, COW, "origin"), [""; 0]);
    });
}

#[test]
#[ignore = "daily"]
fn origin_finds_the_mob_that_lit_shot_or_summoned_it() {
    game(|game| {
        let cow = (game.mobs.iter())
            .find(|m| game.persist.uuid_of(m.id) == Some([128, 0, 0, 1]))
            .unwrap()
            .id;
        game.add_primed_tnt(BlockPos::new(4, 200, 4), 0.0, 80, Some(Who::Mob(cow)), None);
        game.launch_angled_rocket(
            Vec3::new(4.5, 200.0, 4.5),
            &ItemStack::new("minecraft:firework_rocket", 1),
            Some(Who::Mob(cow)),
            |_| Vec3::ZERO,
        );
        game.add_fangs([4.5, 200.0, 4.5], 0.0, 0, cow);
        for kind in ["tnt", "firework_rocket", "evoker_fangs"] {
            assert_eq!(
                reached(game, &format!("@e[type={kind}]"), "origin"),
                [COW],
                "{kind}"
            );
        }
    });
}

/// `Projectile.owner` is an `EntityReference`: the rocket keeps the UUID of the
/// guest who launched it, and finds that player on a new connection too.
#[test]
#[ignore = "daily"]
fn a_rocket_finds_the_guest_who_launched_it_after_a_rejoin() {
    game(|game| {
        let acting = (game.lan_acting, game.lan_acting_uuid);
        (game.lan_acting, game.lan_acting_uuid) = (Some(12), Some(12));
        game.launch_angled_rocket(
            Vec3::new(4.5, 200.0, 4.5),
            &ItemStack::new("minecraft:firework_rocket", 1),
            Some(Who::Player),
            |_| Vec3::ZERO,
        );
        (game.lan_acting, game.lan_acting_uuid) = acting;
        let rocket = "@e[type=firework_rocket]";
        assert_eq!(reached(game, rocket, "origin"), ["guest12"]);
        let hub = &mut game.lan.as_mut().unwrap().hub;
        hub.update_guest(12, |g| g.conn = 14).unwrap();
        assert_eq!(reached(game, rocket, "origin"), ["guest12"]);
    });
}

#[test]
#[ignore = "daily"]
fn an_interaction_finds_the_players_of_its_own_level() {
    game(|game| {
        let summon = |game: &mut Game<'_>, tag: &str, target: &str, attacker: &str| {
            assert!(game.run_command(&format!(
                "summon interaction 4.5 200 4.5 {{Tags:[{tag}],\
                 interaction:{{player:{target},timestamp:0L}},\
                 attack:{{player:{attacker},timestamp:0L}}}}"
            )));
        };
        summon(game, "players", "[I;0,0,0,12]", "[I;0,0,0,13]");
        // `Level.getPlayerByUUID`: a mob of that UUID is no player.
        summon(game, "others", "[I;128,0,0,1]", "[I;128,0,0,99]");
        assert!(game.run_command("summon interaction 4.5 200 4.5 {Tags:[unused]}"));
        assert!(game.run_command("summon trident 4.5 200 4.5 {NoGravity:1b,Owner:[I;0,0,0,12]}"));
        assert_eq!(reached(game, "@e[tag=players]", "target"), ["guest12"]);
        assert_eq!(reached(game, "@e[tag=players]", "attacker"), ["guest13"]);
        for tag in ["others", "unused"] {
            for relation in ["target", "attacker"] {
                assert_eq!(
                    reached(game, &format!("@e[tag={tag}]"), relation),
                    [""; 0],
                    "{tag} {relation}"
                );
            }
        }
        let guest = |game: &mut Game<'_>, change: fn(&mut horizon_client::lan::guest::Guest)| {
            let hub = &mut game.lan.as_mut().unwrap().hub;
            hub.update_guest(12, change).unwrap();
        };
        // In another level: not a player of the interaction's, still the
        // trident's owner (`Level.getEntityInAnyDimension`).
        guest(game, |g| g.dimension = "minecraft:the_nether".into());
        assert_eq!(reached(game, "@e[tag=players]", "target"), [""; 0]);
        assert_eq!(reached(game, "@e[type=trident]", "origin"), ["guest12"]);
        // Dead, it is found until its body is removed (`LivingEntity.tickDeath`).
        guest(game, |g| {
            g.dimension = "minecraft:overworld".into();
            (g.dead, g.health, g.death_time) = (true, 0.0, 19);
        });
        assert_eq!(reached(game, "@e[tag=players]", "target"), ["guest12"]);
        guest(game, |g| g.death_time = 20);
        assert_eq!(reached(game, "@e[tag=players]", "target"), [""; 0]);
        assert_eq!(reached(game, "@e[type=trident]", "origin"), [""; 0]);
    });
}
