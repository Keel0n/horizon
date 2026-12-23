//! Standing on boats through the packet bench (prediction_packets_tests.rs): a vanilla-like
//! client that has only the server's packets of a boat, some ticks late, stands, walks, jumps and
//! lands on it without being sent back.
use super::Game;
use super::prediction_packets_tests::*;
use crate::game::boats::Boat;
use crate::game::native_entity_refs::tests::with_game;
use horizon_core::geometry::Vec3;

const BOAT: u32 = 9000;

/// A game with a deep pool, an oak boat at `boat`, and a client that hears `lag` ticks late,
/// dropped onto it from a little above once it floats still.
fn on_a_boat(
    boat: Vec3,
    lag: u64,
    pool_scene: &mut dyn FnMut(&mut dyn FnMut(i32, i32, i32, &str)),
    then: impl FnOnce(&mut Game<'_>, Bench),
) {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    mod_platform::testing::with_mods(Vec::new().into(), || {
        with_game(|game| {
            // Waits on the far shore while the boat settles.
            let shore = Vec3::new(1.5, f64::from(FLOOR) + 1.0, 1.5);
            let mut bench = Bench::new(
                game,
                &mut |put| {
                    pool_scene(put);
                    for x in 1..3 {
                        for z in 1..3 {
                            put(x, FLOOR, z, "minecraft:stone");
                        }
                    }
                },
                shore,
            );
            game.boats.clear();
            game.boats.push(Boat::new(BOAT, "oak".into(), boat, 0.0));
            for _ in 0..60 {
                step(game, &mut bench, 0, 0.0);
            }
            bench.lag = lag;
            then(game, bench);
        });
    });
}

/// One tick of the boats, the client and the server.
fn step(game: &mut Game<'_>, bench: &mut Bench, keys: u8, yaw: f32) {
    game.tick_boats();
    bench.client_tick(game, keys, yaw, 0.0, None, None);
    bench.server_tick(game);
}

/// The client is put a block above the boat and the server told so, as a `/tp` does.
fn board(game: &mut Game<'_>, bench: &mut Bench) {
    let at = game.boats[0].position;
    let hub = &mut game.lan.as_mut().unwrap().hub;
    let i = hub.guests.iter().position(|g| g.conn == CONN).unwrap();
    hub.teleport(i, Some([at.x, at.y + 1.5, at.z]));
    for _ in 0..20 + 2 * bench.lag {
        step(game, bench, 0, 0.0);
    }
    bench.teleports = 0;
}

fn feet_over(game: &Game<'_>, bench: &Bench) -> f64 {
    bench.client.position.y - game.boats[0].bounds().max_position().y
}

/// Stands, turns in small circles and jumps on the spot for `ticks`.
fn wander(game: &mut Game<'_>, bench: &mut Bench, ticks: usize) {
    for i in 0..ticks {
        let keys = match i % 40 {
            0..10 => 0,
            10..13 => FORWARD,
            13..16 => BACKWARD,
            20..22 => JUMP,
            _ => 0,
        };
        step(game, bench, keys, (i / 40 * 90 % 360) as f32);
    }
}

fn clean(bench: &Bench, what: &str) {
    assert_eq!(bench.teleports, 0, "{what}: sent back");
}

/// Wherever the boat comes to rest between two of the codec's 1/4096 steps, the client that has
/// it a hair lower lands and stays on it.
#[test]
#[ignore = "daily"]
fn a_client_stands_walks_and_jumps_on_a_floating_boat() {
    for lag in [0, 4] {
        for dy in [0.0, 0.013, 0.21, 0.3307, 0.4999] {
            let from = Vec3::new(24.5 + dy, f64::from(FLOOR) - 0.4 + dy, 24.5 - dy);
            on_a_boat(from, lag, &mut pool(true), |game, mut bench| {
                board(game, &mut bench);
                let over = feet_over(game, &bench);
                assert!(over.abs() < 0.01, "lag {lag}, {dy}: {over} over the boat");
                wander(game, &mut bench, 200);
                let over = feet_over(game, &bench);
                assert!(over.abs() < 0.01, "lag {lag}, {dy}: {over} over the boat");
                clean(&bench, &format!("lag {lag}, {dy}"));
            });
        }
    }
}

/// A client on a boat at rest stays on it for as long as it likes: what the server sends of the
/// boat every 60 and every 400 ticks doesn't lift the client's copy into its feet.
#[test]
#[ignore = "daily"]
fn a_client_stays_on_a_boat_that_lies_still() {
    for dy in [0.0, 0.21] {
        let from = Vec3::new(24.5, f64::from(FLOOR) - 0.4 + dy, 24.5);
        on_a_boat(from, 2, &mut pool(true), |game, mut bench| {
            board(game, &mut bench);
            for _ in 0..450 {
                step(game, &mut bench, 0, 0.0);
            }
            let over = feet_over(game, &bench);
            assert!(over.abs() < 0.01, "{dy}: {over} over the boat");
            clean(&bench, &format!("{dy}"));
        });
    }
}

/// A boat a player pushes, or a current takes, under the client's feet: until it is gone from
/// under them the client stands, and then it falls into the water.
#[test]
#[ignore = "daily"]
fn a_client_stands_on_a_boat_that_drifts() {
    for lag in [0, 4] {
        for speed in [0.02, 0.1, 0.3] {
            let from = Vec3::new(24.5, f64::from(FLOOR) - 0.4, 24.5);
            on_a_boat(from, lag, &mut pool(true), |game, mut bench| {
                board(game, &mut bench);
                for i in 0..120 {
                    if i % 4 == 0 && i < 60 {
                        game.boats.update(0, |b| b.velocity.x = speed);
                    }
                    step(game, &mut bench, 0, 0.0);
                }
                clean(&bench, &format!("lag {lag}, speed {speed}"));
            });
        }
    }
}
