//! A client that a block came to stand in (a shulker box closed on it, a piston's block) through
//! the packet bench (prediction_packets_tests.rs): it slides out of a closed shulker box, mud and
//! stone as vanilla's does, without a line in the anticheat's log; one that slides where nothing
//! pushes it has one.
use super::prediction_packets_tests::*;
use crate::block_entity_anim::Shulker;
use crate::world::World;
use horizon_core::geometry::{Aabb, Direction, Vec3};
use horizon_world::{entity_move::MoverType, piston_shape::MovingPistonState};

/// The block's cell, west of whose middle the client stands.
const CELL: i32 = 24;

/// `LocalPlayer.moveTowardsClosestSpace`, worked out by hand for a body in the west part of the
/// one block about, all of it between the cell's north and south sides: its eastern corners
/// (0.35 of its width off its middle) are in the cell by less than 0.29, so west is the nearest free side, and the speed
/// that way is set to 0.1.
fn push_west(world: &World, at: Vec3) -> [Option<f64>; 2] {
    let corner = at.x + f64::from(0.6_f32) * 0.35;
    let there = world.block(CELL, FLOOR, CELL) != world.block(CELL, FLOOR + 5, CELL);
    [(there && corner > f64::from(CELL)).then_some(-0.1), None]
}

/// The same with no block about.
fn push_always(_: &World, at: Vec3) -> [Option<f64>; 2] {
    let corner = at.x + f64::from(0.6_f32) * 0.35;
    [(corner > f64::from(CELL)).then_some(-0.1), None]
}

/// The client stands `inside` blocks into the cell as `block` comes to be there, and slides from
/// `slides` ticks later on. What the log says, and how often it was sent back.
fn pushed(
    block: &'static str,
    inside: f64,
    lag: u64,
    slides: u64,
    push: Push,
) -> (Vec<String>, u32) {
    let mut out = None;
    let mut floor = |put: &mut dyn FnMut(i32, i32, i32, &str)| {
        for x in 1..40 {
            for z in 1..40 {
                put(x, FLOOR - 1, z, "minecraft:stone");
            }
        }
    };
    let x = f64::from(CELL) - 0.3 + inside;
    let start = Vec3::new(x, f64::from(FLOOR), f64::from(CELL) + 0.5);
    mod_platform::testing::with_mods(Vec::new().into(), || {
        crate::game::native_entity_refs::tests::with_game(|game| {
            let mut bench = Bench::new(game, &mut floor, start);
            (bench.lag, bench.push) = (lag, None);
            for i in 0..60 + slides + 2 * lag {
                let at = [CELL, FLOOR, CELL];
                let act = (i == 30).then_some(Act::Fill(at, at, block));
                if i == 30 {
                    bench.teleports = 0;
                }
                if i == 30 + slides {
                    bench.push = Some(push);
                }
                bench.client_tick(game, 0, 0.0, 0.0, act, None);
                bench.server_tick(game);
            }
            let (moved, sent) = (start.x - bench.client.position.x, bench.teleports);
            // It slid out, or was sent back on its way.
            assert!(moved > 0.05 || sent > 0, "{block}, {inside}: moved {moved}");
            let lines = bench.finish(game);
            let lines = lines.into_iter().filter(|l| l.contains(" failed "));
            out = Some((lines.collect(), sent));
        });
    });
    out.expect("the game ran")
}

/// Both a lid that closes on a player, whose
/// steps are no key of its, and the blocks that aren't quite a full cube.
#[test]
#[ignore = "daily"]
fn a_client_pushed_out_of_a_block_is_never_flagged() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    for block in ["minecraft:shulker_box", "minecraft:mud", "minecraft:stone"] {
        for lag in [0, 3] {
            for inside in [0.15, 0.25, 0.36] {
                let (lines, sent) = pushed(block, inside, lag, 0, push_west);
                assert!(
                    lines.is_empty() && sent == 0,
                    "{block}, {inside}, lag {lag}: sent back {sent}\n{}",
                    lines.join("\n")
                );
            }
        }
    }
}

#[test]
#[ignore = "daily"]
fn a_slide_no_block_pushes_is_still_found() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    for block in ["minecraft:glass", "minecraft:air"] {
        let (lines, _) = pushed(block, 0.36, 2, 40, push_always);
        assert!(!lines.is_empty(), "{block}");
    }
}

/// What a client by a shulker box does, and what it is told.
#[derive(Clone, Copy)]
struct Lid<'a> {
    /// The box's facing as a 3D data value: 1 up, with the client on top of it, or 4 west, with
    /// the client against it.
    facing: u8,
    /// How many ticks late the client hears.
    lag: usize,
    /// When the box is told to open and to close.
    told: &'a [(usize, i32)],
    /// Whether the server's box is, too: without, only the client's lid moves.
    server: bool,
    /// The client runs along the box at this many blocks a tick from this tick on, with no key.
    rush: Option<(usize, f64)>,
}

struct Stood {
    lines: Vec<String>,
    sent: u32,
    /// The farthest a lid had the client from where it stood, and the first tick flagged.
    moved: f64,
    found: Option<u64>,
}

/// Opened once; and again and again, turned round half way and after a rest.
const ONCE: &[(usize, i32)] = &[(30, 1)];
const REPEATED: &[(usize, i32)] = &[
    (30, 1),
    (36, 0),
    (39, 1),
    (55, 0),
    (57, 1),
    (75, 0),
    (95, 1),
    (106, 0),
];

/// A shulker box on the floor moves its lid by a client. The lid moves who it runs into 0.11 a
/// tick.
fn by_a_lid(lid: Lid) -> Stood {
    let at = [CELL, FLOOR, CELL];
    let mut scene = |put: &mut dyn FnMut(i32, i32, i32, &str)| {
        for x in 1..40 {
            for z in 1..40 {
                put(x, FLOOR - 1, z, "minecraft:stone");
            }
        }
        put(CELL, FLOOR, CELL, "minecraft:shulker_box");
    };
    let start = if lid.facing == 1 {
        Vec3::new(24.5, f64::from(FLOOR) + 1.0, 24.5)
    } else {
        Vec3::new(f64::from(CELL) - 0.3, f64::from(FLOOR), 24.5)
    };
    let mut out = None;
    mod_platform::testing::with_mods(Vec::new().into(), || {
        crate::game::native_entity_refs::tests::with_game(|game| {
            let mut bench = Bench::new(game, &mut scene, start);
            bench.lag = lid.lag as u64;
            if lid.facing != 1 {
                // The state before the one that faces up, a box's default, faces west.
                let up = game.world.block(CELL, FLOOR, CELL).0;
                let west = horizon_world::registry::BlockStateId(up - 1);
                game.world.set(CELL, FLOOR, CELL, west).unwrap();
                bench.heard_block(at, west.0 as i32);
            }
            let (mut server, mut client) = (Shulker::default(), Shulker::default());
            let end = lid.told.last().map_or(30, |t| t.0) + 30 + 2 * lid.lag;
            let mut moved = 0.0_f64;
            for i in 0..end {
                if i == 30 {
                    bench.teleports = 0;
                }
                for &(when, open) in lid.told {
                    if i == when {
                        server.trigger_event(1, open);
                    }
                    if i == when + 1 + lid.lag {
                        client.trigger_event(1, open);
                    }
                }
                let lie = lid.rush.filter(|r| i >= r.0).map(|(_, speed)| {
                    let c = bench.client.position;
                    Lie::Stand(Vec3::new(c.x, c.y, c.z + speed))
                });
                bench.client_tick(game, 0, 0.0, 0.0, None, lie);
                let push = client.tick(at, lid.facing).push.map(|b| {
                    let way = if lid.facing == 1 {
                        Vec3::new(0.0, 0.11, 0.0)
                    } else {
                        Vec3::new(-0.11, 0.0, 0.0)
                    };
                    let (lo, hi) = (Vec3::new(b[0], b[1], b[2]), Vec3::new(b[3], b[4], b[5]));
                    (Aabb::new(lo, hi), way)
                });
                bench.lid(game, at, client.clone(), push);
                if lid.server {
                    let before = server.clone();
                    let push = server.tick(at, lid.facing).push;
                    if server != before {
                        let hub = &mut game.lan.as_mut().unwrap().hub;
                        crate::game::piston_push::note_lid(
                            hub, at, lid.facing, before, &server, push,
                        );
                    }
                    game.world.shulkers.insert(at, server.clone());
                    let pushes = push.map(|b| (at, lid.facing, b)).into_iter().collect();
                    game.push_shulker_entities(pushes);
                }
                bench.server_tick(game);
                let to = bench.client.position;
                moved = moved.max(if lid.facing == 1 {
                    to.y - start.y
                } else {
                    start.x - to.x
                });
            }
            let flagged = bench.prediction_ticks.first().copied();
            let sent = bench.teleports;
            let lines = bench.finish(game);
            let lines = lines.into_iter().filter(|l| l.contains(" failed "));
            out = Some(Stood {
                lines: lines.collect(),
                sent,
                moved,
                found: flagged,
            });
        });
    });
    out.expect("the game ran")
}

#[test]
#[ignore = "daily"]
fn a_client_a_lid_pushes_is_never_flagged() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    for facing in [1, 4] {
        for lag in [0, 3, 8] {
            for told in [ONCE, REPEATED] {
                let stood = by_a_lid(Lid {
                    facing,
                    lag,
                    told,
                    server: true,
                    rush: None,
                });
                let (lines, sent, moved) = (stood.lines.join("\n"), stood.sent, stood.moved);
                let what = format!("facing {facing}, lag {lag}, {} times", told.len());
                assert!(lines.is_empty(), "{what}: {lines}");
                assert_eq!(sent, 0, "{what}: sent back");
                assert!(moved > 0.4, "{what}: the lid moved the client {moved}");
            }
        }
    }
}

#[test]
#[ignore = "daily"]
fn a_push_of_a_lid_that_stays_shut_is_still_found() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    let stood = by_a_lid(Lid {
        facing: 4,
        lag: 2,
        told: ONCE,
        server: false,
        rush: None,
    });
    assert!(!stood.lines.is_empty());
}

/// A lid that pushed the client buys it nothing: what it does on the next tick is found on the
/// tick it is by a box that stays shut, in the middle of the lid's way and after it.
#[test]
#[ignore = "daily"]
fn a_run_after_a_lids_push_is_found_at_once() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    for lag in [0, 3, 8] {
        for after in [3, 12] {
            let run = |told| {
                by_a_lid(Lid {
                    facing: 4,
                    lag,
                    told,
                    server: true,
                    rush: Some((31 + lag + after, 0.3)),
                })
            };
            let (pushed, still) = (run(ONCE), run(&[]));
            assert!(
                pushed.moved > 0.2,
                "lag {lag}: the lid moved the client {}",
                pushed.moved
            );
            assert!(
                still.found.is_some(),
                "lag {lag}, {after}: found by the shut box"
            );
            assert_eq!(
                pushed.found,
                still.found,
                "lag {lag}, {after}: {}",
                pushed.lines.join("\n")
            );
        }
    }
}

/// A piston moves a stone a block west onto the client, in two ticks: it is pushed out of its way,
/// 0.31 and 0.5 blocks, `lag` ticks after the server's piston is done. Without `moves` the server
/// has no piston and the client moves itself so all the same.
fn piston_moves(lag: usize, moves: bool) -> (Vec<String>, u32) {
    let mut scene = |put: &mut dyn FnMut(i32, i32, i32, &str)| {
        for x in 1..40 {
            for z in 1..40 {
                put(x, FLOOR - 1, z, "minecraft:stone");
            }
        }
        if moves {
            put(CELL + 1, FLOOR, CELL, "minecraft:stone");
        }
    };
    let start = Vec3::new(24.5, f64::from(FLOOR), 24.5);
    let mut out = None;
    mod_platform::testing::with_mods(Vec::new().into(), || {
        crate::game::native_entity_refs::tests::with_game(|game| {
            let mut bench = Bench::new(game, &mut scene, start);
            bench.lag = lag as u64;
            let (to, from) = ([CELL, FLOOR, CELL], [CELL + 1, FLOOR, CELL]);
            for i in 0..60 + 2 * lag {
                if i == 30 {
                    bench.teleports = 0;
                }
                let act = match i {
                    30 if moves => Some(Act::Fill(from, from, "minecraft:air")),
                    32 if moves => Some(Act::Fill(to, to, "minecraft:stone")),
                    _ => None,
                };
                bench.client_tick(game, 0, 0.0, 0.0, act, None);
                for (at, step) in [(31, -0.31), (32, -0.5)] {
                    if i == at + lag {
                        bench.moved_by(game, MoverType::Piston, Vec3::new(step, 0.0, 0.0));
                    }
                }
                game.world.moving_pistons.clear();
                if moves && (30..32).contains(&i) {
                    let state = MovingPistonState {
                        moved_state: horizon_world::registry::BlockStateId(1),
                        direction: Direction::West,
                        extending: true,
                        source: false,
                        previous_progress: (i - 30) as f32 * 0.5,
                        progress: (i - 29) as f32 * 0.5,
                    };
                    game.world.moving_pistons.push((to, state));
                }
                bench.server_tick(game);
            }
            let moved = start.x - bench.client.position.x;
            let sent = bench.teleports;
            assert!(
                moved > 0.8 || sent > 0,
                "the piston moved the client {moved}"
            );
            let lines = bench.finish(game);
            let lines = lines.into_iter().filter(|l| l.contains(" failed "));
            out = Some((lines.collect(), sent));
        });
    });
    out.expect("the game ran")
}

#[test]
#[ignore = "daily"]
fn a_client_a_piston_pushes_late_is_never_flagged() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    for lag in [0, 3, 8] {
        let (lines, sent) = piston_moves(lag, true);
        assert!(
            lines.is_empty() && sent == 0,
            "lag {lag}: sent back {sent}\n{}",
            lines.join("\n")
        );
    }
}

#[test]
#[ignore = "daily"]
fn a_push_of_no_piston_is_still_found() {
    if std::env::var_os("HORIZON_TEST_RESOURCES").is_none() {
        return;
    }
    let (lines, _) = piston_moves(3, false);
    assert!(!lines.is_empty());
}
