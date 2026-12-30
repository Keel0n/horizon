use super::Boat;
use crate::game::game_tests::tests::server_game;
use horizon_client::chunk::Chunk;
use horizon_core::geometry::Vec3;
use std::sync::Arc;

/// `AbstractBoat.tick`'s `applyEffectsFromBlocks` calls `WebBlock.entityInside`, which
/// makes the boat stuck: its next move goes a quarter of the speed across and a
/// twentieth down, its velocity is spent and its fall is reset. A boat outside the web
/// moves as it did and keeps falling.
#[test]
#[ignore = "daily"]
fn a_cobweb_slows_a_boat_and_resets_its_fall() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    let web = game
        .pack
        .assets
        .registry
        .default_state("minecraft:cobweb")
        .unwrap();
    game.world
        .chunks
        .insert((0, 0), Arc::new(Chunk::empty(0, 0)));
    game.world.set(8, 64, 8, web).unwrap();
    let boat = |x: f64| {
        let mut b = Boat::new(1, Arc::from("oak"), Vec3::new(x, 64.0, 8.5), 0.0);
        b.velocity = Vec3::new(1.0, 0.0, 0.0);
        b.fall_distance = 5.0;
        b
    };
    let (mut in_web, mut outside) = (boat(8.5), boat(12.5));
    // The tick in the web sets the multiplier and resets the fall.
    in_web = game.tick_boat(in_web, false);
    outside = game.tick_boat(outside, false);
    let (web_fall, free_fall) = (in_web.fall_distance, outside.fall_distance);
    // The next move spends the multiplier.
    let (web_from, free_from) = (in_web.position, outside.position);
    in_web = game.tick_boat(in_web, false);
    outside = game.tick_boat(outside, false);
    let (web_moved, free_moved) = (
        in_web.position.subtract(web_from),
        outside.position.subtract(free_from),
    );
    assert!(
        free_moved.x > 0.5,
        "the boat outside the web moves: {free_moved:?}"
    );
    assert_eq!(
        web_moved.x,
        free_moved.x * 0.25,
        "a quarter of the speed across"
    );
    assert_eq!(web_moved.z, 0.0);
    assert!(
        (web_moved.y - free_moved.y * f64::from(0.05_f32)).abs() < 1e-12,
        "a twentieth down: {} against {}",
        web_moved.y,
        free_moved.y
    );
    assert_eq!(
        in_web.velocity,
        Vec3::ZERO,
        "the multiplier and velocity are spent"
    );
    assert_eq!(web_fall, 0.0, "makeStuckInBlock resets the fall");
    assert!(
        free_fall > 5.0,
        "a boat outside the web keeps falling: {free_fall}"
    );
}

/// A boat whose box reaches a cobweb and, after the move, powder snow takes
/// the multiplier of the block vanilla's traversal reaches last: the one
/// after the move, not the one it leaves.
#[test]
#[ignore = "daily"]
fn a_boat_leaving_a_cobweb_for_powder_snow_takes_the_powder_snow() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    let (web, snow) = {
        let registry = &game.pack.assets.registry;
        (
            registry.default_state("minecraft:cobweb").unwrap(),
            registry.default_state("minecraft:powder_snow").unwrap(),
        )
    };
    game.world
        .chunks
        .insert((0, 0), Arc::new(Chunk::empty(0, 0)));
    game.world.set(8, 64, 8, web).unwrap();
    game.world.set(10, 64, 8, snow).unwrap();
    let mut boat = Boat::new(1, Arc::from("oak"), Vec3::new(8.5, 64.0, 8.5), 0.0);
    // Far enough in one move to leave the cobweb's cell and reach the snow's.
    boat.velocity = Vec3::new(2.0, 0.0, 0.0);
    boat = game.tick_boat(boat, false);
    // The same boat without the stored multiplier: the next move is the full one.
    let mut free = boat.clone();
    free.stuck = Vec3::ZERO;
    let (from, free_from) = (boat.position, free.position);
    boat = game.tick_boat(boat, false);
    free = game.tick_boat(free, false);
    let (moved, free_moved) = (
        boat.position.subtract(from),
        free.position.subtract(free_from),
    );
    assert!(
        free_moved.x > 1.0,
        "the boat outside the blocks moves: {free_moved:?}"
    );
    assert!(
        (moved.x - free_moved.x * f64::from(0.9_f32)).abs() < 1e-12,
        "powder snow's across multiplier: {} against {}",
        moved.x,
        free_moved.x
    );
    assert!(
        (moved.y - free_moved.y * 1.5).abs() < 1e-12,
        "powder snow's down multiplier: {} against {}",
        moved.y,
        free_moved.y
    );
}
