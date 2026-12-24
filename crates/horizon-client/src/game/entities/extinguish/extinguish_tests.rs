//! Powder snow and water cauldrons putting a burning player out: the hiss
//! (`Entity.playEntityOnFireExtinguishedSound`) plays either way, the block
//! change only where `mayInteract` allows it.
use super::*;
use crate::game::game_tests::tests::server_game;
use horizon_client::motion::{MotionWorld, PlayerMotion};
use horizon_core::geometry::Vec3;
use horizon_world::chunk::BlockState;
use horizon_world::entity_move::MovementRecord;
use horizon_world::registry::BlockStateId;

/// A server's game on the prepared resources, or None when they are absent
/// (CI has none: the tests then skip quietly).
fn server<'a>(
    resources: &'a mut Option<std::sync::Arc<crate::game::Resources>>,
) -> Option<Game<'a>> {
    std::env::var_os("HORIZON_TEST_RESOURCES")?;
    Some(server_game(resources))
}

fn state(game: &Game<'_>, name: &str, level: &str) -> BlockStateId {
    let mut state = BlockState {
        name: name.into(),
        properties: Default::default(),
    };
    if !level.is_empty() {
        state.properties.insert("level".into(), level.into());
    }
    game.pack.assets.registry.resolve(&state).unwrap()
}

fn block(game: &Game<'_>, pos: [i32; 3]) -> String {
    let state = game.world.block(pos[0], pos[1], pos[2]);
    game.res.facts().get(state).name.to_string()
}

fn heard(game: &Game<'_>) -> u32 {
    game.audio
        .heard
        .get("minecraft:entity.generic.extinguish_fire")
        .copied()
        .unwrap_or(0)
}

/// A server's player standing in the block at `pos` (feet on its floor), on
/// fire: the tick `guest_server_tick` runs for it, its block effects and the
/// consumer of their events.
fn burn_in(game: &mut Game<'_>, pos: [i32; 3]) {
    let at = Vec3::new(
        f64::from(pos[0]) + 0.5,
        f64::from(pos[1]),
        f64::from(pos[2]) + 0.5,
    );
    game.player = Some(PlayerMotion::new(game.motion, at).unwrap());
    game.player.as_mut().unwrap().fire_ticks = 100;
    let events = {
        let player = game.player.as_mut().unwrap();
        // The move the client sent: standing still, inside the block.
        player.history.add(MovementRecord {
            from: at,
            to: at,
            original: None,
        });
        let mut w = MotionWorld {
            entities: &[],
            player,
            scene: &mut game.world,
            assets: &game.pack.assets,
            collision_binding: game.collision,
            resources: game.motion,
            health: &game.health_resources,
            tag_items: Some(game.res.items()),
            loop_context: &game.loop_context,
            damage_hooks: &game.damage_hooks,
            block_registries: Some(&game.pack.block_registries),
        };
        w.server_block_damage(at).unwrap();
        std::mem::take(&mut w.player.events)
    };
    game.block_extinguish_player(&events);
}

/// Outside the world border, as `/worldborder center 1000 1000` and
/// `/worldborder set 100` put the origin.
fn outside_the_border(game: &mut Game<'_>) {
    game.border.set_center([1000.0, 1000.0]);
    game.border.set_size(100.0);
}

/// `PowderSnowBlock.entityInside`: the powder snow is destroyed and the
/// burning player put out, with the hiss.
#[test]
fn powder_snow_puts_a_burning_player_out_with_the_hiss() {
    let mut resources = None;
    let Some(mut game) = server(&mut resources) else {
        return;
    };
    let pos = [4, 64, 4];
    let snow = state(&game, "minecraft:powder_snow", "");
    game.world.set(pos[0], pos[1], pos[2], snow).unwrap();
    burn_in(&mut game, pos);
    assert!(game.player.as_ref().unwrap().fire_ticks <= 0, "fire out");
    assert_eq!(block(&game, pos), "minecraft:air", "the snow is destroyed");
    assert_eq!(heard(&game), 1, "one hiss");
}

/// `LayeredCauldronBlock.handleEntityOnFireInside`: the level-3 water
/// cauldron drops to level 2, and the hiss plays.
#[test]
fn a_cauldron_puts_a_burning_player_out_with_the_hiss() {
    let mut resources = None;
    let Some(mut game) = server(&mut resources) else {
        return;
    };
    let pos = [4, 64, 4];
    let water = state(&game, "minecraft:water_cauldron", "3");
    game.world.set(pos[0], pos[1], pos[2], water).unwrap();
    burn_in(&mut game, pos);
    assert!(game.player.as_ref().unwrap().fire_ticks <= 0, "fire out");
    let level = game
        .pack
        .assets
        .registry
        .state(game.world.block(pos[0], pos[1], pos[2]))
        .and_then(|s| s.properties.get("level").cloned());
    assert_eq!(level.as_deref(), Some("2"), "the water drops a level");
    assert_eq!(heard(&game), 1, "one hiss");
}

/// `ServerPlayer.mayInteract` outside the world border: the fire still goes
/// out and the hiss still plays, but the powder snow stays.
#[test]
fn outside_the_border_powder_snow_stays_but_the_fire_goes_out() {
    let mut resources = None;
    let Some(mut game) = server(&mut resources) else {
        return;
    };
    let pos = [4, 64, 4];
    let snow = state(&game, "minecraft:powder_snow", "");
    game.world.set(pos[0], pos[1], pos[2], snow).unwrap();
    outside_the_border(&mut game);
    burn_in(&mut game, pos);
    assert!(game.player.as_ref().unwrap().fire_ticks <= 0, "fire out");
    assert_eq!(block(&game, pos), "minecraft:powder_snow", "it stays");
    assert_eq!(heard(&game), 1, "the hiss still plays");
}

/// The same for a cauldron: level 3 stays level 3, the fire goes out and the
/// hiss plays.
#[test]
fn outside_the_border_a_cauldron_keeps_its_level_but_the_fire_goes_out() {
    let mut resources = None;
    let Some(mut game) = server(&mut resources) else {
        return;
    };
    let pos = [4, 64, 4];
    let water = state(&game, "minecraft:water_cauldron", "3");
    game.world.set(pos[0], pos[1], pos[2], water).unwrap();
    outside_the_border(&mut game);
    burn_in(&mut game, pos);
    assert!(game.player.as_ref().unwrap().fire_ticks <= 0, "fire out");
    let level = game
        .pack
        .assets
        .registry
        .state(game.world.block(pos[0], pos[1], pos[2]))
        .and_then(|s| s.properties.get("level").cloned());
    assert_eq!(level.as_deref(), Some("3"), "it keeps its level");
    assert_eq!(heard(&game), 1, "the hiss still plays");
}

/// `LayeredCauldronBlock.entityInside` and `PowderSnowBlock.entityInside` for burning entities other than players:
/// the cauldron loses a level (`lowerFillLevel`; a powder snow cauldron leaves water) and the snow melts, the fire
/// goes out and hisses. Without `mob_griefing` nothing melts, and only a mob's projectile, by its
/// `Projectile.mayInteract`, leaves the cauldron alone.
#[test]
#[ignore = "daily"]
fn burning_items_and_projectiles_lower_cauldrons_and_melt_powder_snow() {
    use crate::game::{native_entity_refs::tests::with_game, trident::ThrownTrident};
    use horizon_client::entities::ItemEntity;
    use horizon_client::projectiles::{Projectile, ProjectileKind};
    const POS: [i32; 3] = [8, 64, 8];
    const ABOVE: Vec3 = Vec3::new(8.5, 66.5, 8.5);
    let down = Vec3::new(0.0, -2.0, 0.0);
    let shoot = move |game: &mut Game<'_>, kind, owner| {
        let mut p = Projectile::new(kind, ABOVE, owner);
        p.velocity = down;
        p.fire_ticks = 100;
        if let Some(arrow) = &mut p.arrow {
            arrow.fire_ticks = 100;
        }
        game.add_projectile(p);
        game.tick_projectiles_now().unwrap();
        game.creatures.projectiles.clear();
    };
    let arrow = ProjectileKind::Arrow {
        base_damage: 2.0,
        critical: false,
        effect: None,
    };
    let burn = |game: &mut Game<'_>, what: &str| match what {
        "item" => {
            let stack = horizon_client::items::ItemStack::new("minecraft:diamond", 1);
            let at = Vec3::new(8.5, 64.5, 8.5);
            let mut item = ItemEntity::new(900, stack, at, Vec3::ZERO, 0.0);
            item.fire_ticks = 100;
            game.dropped.push(item);
            game.tick_items();
            assert_eq!(game.dropped[0].fire_ticks, 0, "the item is out");
            game.dropped.clear();
        }
        "trident" => {
            let mut t = ThrownTrident::remote(83, ABOVE, 0.0, 0.0);
            t.velocity = down;
            t.fire_ticks = 100;
            game.tridents.push(t);
            game.tick_tridents();
            game.tridents.clear();
        }
        "arrow" => shoot(game, arrow.clone(), None),
        "mob's arrow" => shoot(game, arrow.clone(), Some(Who::Mob(5))),
        "mob's fireball" => shoot(game, ProjectileKind::SmallFireball, Some(Who::Mob(5))),
        _ => shoot(game, ProjectileKind::Snowball, None),
    };
    with_game(|game| {
        let empty = horizon_client::chunk::Chunk::empty(0, 0);
        game.world.chunks.insert((0, 0), std::sync::Arc::new(empty));
        // The forced chunk ticks entities once its ticket is applied.
        game.tickets.update(None);
        for griefing in [true, false] {
            assert!(
                game.ui
                    .rules
                    .set_string("mob_griefing", &griefing.to_string())
            );
            for what in [
                "item",
                "trident",
                "arrow",
                "snowball",
                "mob's arrow",
                "mob's fireball",
            ] {
                let lowers = griefing || !what.starts_with("mob's");
                for (from, to, changes) in [
                    (("water_cauldron", "3"), ("water_cauldron", "2"), lowers),
                    (
                        ("powder_snow_cauldron", "3"),
                        ("water_cauldron", "2"),
                        lowers,
                    ),
                    (("powder_snow", ""), ("air", ""), griefing),
                ] {
                    let id = |(name, level): (&str, &str)| {
                        state(game, &format!("minecraft:{name}"), level)
                    };
                    let (before, after) = (id(from), id(to));
                    game.world.set(POS[0], POS[1], POS[2], before).unwrap();
                    let hisses = heard(game);
                    burn(game, what);
                    let left = game.world.block(POS[0], POS[1], POS[2]);
                    let case = format!("{what} in {from:?}, mob_griefing {griefing}");
                    assert_eq!(left, if changes { after } else { before }, "{case}");
                    assert_eq!(heard(game), hisses + 1, "{case}: one hiss");
                }
            }
        }
    });
}
