//! `Projectile.mayInteract` for a player's projectile is the player's own
//! `ServerPlayer.mayInteract`, world border included: outside it a player's
//! flaming arrow lights no TNT (`TntBlock.onProjectileHit`) and their shot
//! breaks no decorated pot (`DecoratedPotBlock.onProjectileHit`).
use super::*;
use horizon_client::arrows::{ArrowEvent, BlockReaction};

const POS: [i32; 3] = [4, 64, 4];

fn place(game: &mut Game<'_>, name: &str) {
    let state = game.pack.assets.registry.default_state(name).unwrap();
    game.world.set(POS[0], POS[1], POS[2], state).unwrap();
}

fn block(game: &Game<'_>) -> String {
    let state = game.world.block(POS[0], POS[1], POS[2]);
    game.res.facts().get(state).name.to_string()
}

/// What a player's burning arrow that struck the TNT at `POS` asks for.
fn flaming_arrow_hits_tnt(game: &mut Game<'_>) {
    arrow_hits_tnt(game, Some(Who::Player), None);
}

/// The same arrow shot by a guest: during the tick its owner is the guest's
/// entity (`tick_projectiles_now`), and `guest` names the guest.
fn guest_flaming_arrow_hits_tnt(game: &mut Game<'_>) {
    arrow_hits_tnt(game, Some(Who::Mob(5)), Some(1));
}

fn arrow_hits_tnt(game: &mut Game<'_>, owner: Option<Who>, guest: Option<u32>) {
    game.arrow_event(
        Vec3::new(4.5, 65.0, 4.5),
        ArrowEvent::Block {
            pos: BlockPos::new(POS[0], POS[1], POS[2]),
            reaction: BlockReaction::PrimeTnt,
            owner,
            guest,
            owner_uuid: None,
        },
    );
}

/// A player's snowball striking the block at `POS`.
fn snowball_hits(game: &mut Game<'_>) {
    let mut snowball = Projectile::new(ProjectileKind::Snowball, Vec3::ZERO, Some(Who::Player));
    snowball.id = 77;
    game.projectile_breaks_block(&snowball, POS);
}

#[test]
#[ignore = "daily"]
fn outside_the_world_border_a_players_projectile_lights_no_tnt_and_breaks_no_pot() {
    let mut resources = None;
    let mut game = crate::game::game_tests::tests::server_game(&mut resources);
    // `/worldborder center 1000 1000` and `/worldborder set 100`.
    game.border.set_center([1000.0, 1000.0]);
    game.border.set_size(100.0);
    place(&mut game, "minecraft:tnt");
    flaming_arrow_hits_tnt(&mut game);
    assert_eq!(block(&game), "minecraft:tnt", "the TNT is not lit");
    guest_flaming_arrow_hits_tnt(&mut game);
    assert_eq!(block(&game), "minecraft:tnt", "nor by a guest's arrow");
    place(&mut game, "minecraft:decorated_pot");
    snowball_hits(&mut game);
    assert_eq!(block(&game), "minecraft:decorated_pot", "the pot stays");

    // Inside the border the same hits go through.
    game.border.set_center([0.0, 0.0]);
    snowball_hits(&mut game);
    assert_eq!(block(&game), "minecraft:air", "the pot breaks");
    place(&mut game, "minecraft:tnt");
    flaming_arrow_hits_tnt(&mut game);
    assert_eq!(block(&game), "minecraft:air", "the TNT is lit");
}

/// `Projectile.mayInteract` asks `mob_griefing` for a mob's projectile only: a guest's flaming arrow lights TNT
/// without it, though the guest's entity owns the arrow while it ticks.
#[test]
#[ignore = "daily"]
fn without_mob_griefing_a_guests_flaming_arrow_lights_tnt_and_a_skeletons_does_not() {
    crate::game::native_guest_turn_tests::with_guests(|game| {
        let empty = horizon_client::chunk::Chunk::empty(0, 0);
        game.world.chunks.insert((0, 0), Arc::new(empty));
        assert!(game.ui.rules.set_string("mob_griefing", "false"));
        for (owner, guest, left) in [
            (Some(Who::Player), Some(13), "minecraft:air"),
            (Some(Who::Mob(500)), None, "minecraft:tnt"),
        ] {
            place(game, "minecraft:tnt");
            let kind = ProjectileKind::Arrow {
                base_damage: 2.0,
                critical: false,
                effect: None,
            };
            let mut arrow = Projectile::new(kind, Vec3::new(4.5, 66.5, 4.5), owner);
            arrow.guest = guest;
            arrow.owner_uuid =
                guest.map(|id| horizon_client::lan::playerdata::uuid_ints(id.into()));
            arrow.velocity = Vec3::new(0.0, -2.0, 0.0);
            arrow.arrow.as_mut().unwrap().fire_ticks = 100;
            game.creatures.projectiles.clear();
            game.add_projectile(arrow);
            game.tick_projectiles_now().unwrap();
            assert_eq!(block(game), left, "{owner:?}");
        }
    });
}
