use super::Boat;
use crate::game::game_tests::tests::server_game;
use horizon_client::chunk::Chunk;
use horizon_core::geometry::Vec3;
use std::sync::Arc;

/// `Entity.move` drops a step that the collisions cut and that is shorter than
/// `sqrt(1e-7)`: a boat on the ground creeping 1e-4 a tick (gravity's step down cut by
/// the floor) stays where it is, as vanilla's does; one moving 0.05 a tick still goes.
#[test]
#[ignore = "daily"]
fn a_boat_creeping_on_the_ground_does_not_move() {
    let mut resources = None;
    let mut game = server_game(&mut resources);
    let stone = game
        .pack
        .assets
        .registry
        .default_state("minecraft:stone")
        .unwrap();
    game.world
        .chunks
        .insert((0, 0), Arc::new(Chunk::empty(0, 0)));
    for x in 4..13 {
        game.world.set(x, 63, 8, stone).unwrap();
    }
    let boat = |vx: f64| {
        let mut b = Boat::new(1, Arc::from("oak"), Vec3::new(8.5, 64.0, 8.5), 0.0);
        b.velocity = Vec3::new(vx, 0.0, 0.0);
        b.on_ground = true;
        b
    };
    let creeping = game.tick_boat(boat(1.0e-4), false);
    assert_eq!(
        creeping.position,
        Vec3::new(8.5, 64.0, 8.5),
        "the tiny step is dropped"
    );
    assert!(creeping.on_ground, "it stays on the ground");
    let moving = game.tick_boat(boat(0.05), false);
    assert!(
        moving.position.x > 8.5,
        "a real step goes: {:?}",
        moving.position
    );
}
