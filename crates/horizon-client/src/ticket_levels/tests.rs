use horizon_core::chunk_alias::RepeatX;
fn repeat_x(chunks: i32) -> LevelAlias {
    LevelAlias::new(Some(Arc::new(RepeatX(chunks))))
}

/// On an aliased level a player beside the aliased edge ticks the chunks across it, at their
/// stored positions, as an endless level would, and a player at any alias counts as at the
/// position it names: the levels by stored chunk are the same.
#[test]
fn tickets_reach_across_an_aliased_edge() {
    let alias = repeat_x(1024);
    let at = |x: i32| {
        let mut tickets = ChunkTickets::default();
        tickets.set_alias(&alias);
        tickets.update(Some(Sources {
            players: vec![(x, 0)],
            view_distance: 8,
            simulation_distance: 4,
            ..Sources::default()
        }));
        tickets
    };
    let (here, there) = (at(1), at(1024 + 1));
    for tickets in [&here, &there] {
        let levels = tickets.levels();
        assert!(levels.entity_ticking(1, 0) && levels.entity_ticking(1023, 0));
        assert!(levels.entity_ticking(-1, 0) && levels.entity_ticking(2047, 0));
        assert!(!levels.entity_ticking(512, 0));
        let mut ticking = Vec::new();
        assert!(levels.random_ticking_sorted(&mut ticking));
        assert!(
            ticking.contains(&(1023, 0)) && ticking.iter().all(|&(x, _)| (0..1024).contains(&x))
        );
        let (x0, _, x1, _) = levels.random_tick_bounds().unwrap();
        assert!(x0 >= 0 && x1 < 1024);
        assert_eq!(tickets.loading_level(-3, 0), tickets.loading_level(1021, 0));
    }
    for x in -20..20 {
        for z in -12..12 {
            assert_eq!(
                here.loading_level(x, z),
                there.loading_level(x, z),
                "({x}, {z})"
            );
        }
    }
}

/// An aliased level reports its level changes by stored chunk: a player stepping over the
/// aliased edge changes the levels as one step on an endless level does, and no more.
#[test]
fn an_aliased_levels_changes_are_by_stored_chunk() {
    let sources = |x: i32| {
        Some(Sources {
            players: vec![(x, 0)],
            view_distance: 6,
            simulation_distance: 4,
            ..Sources::default()
        })
    };
    let mut endless = ChunkTickets::default();
    let mut ring = ChunkTickets::default();
    ring.set_alias(&repeat_x(64));
    for tickets in [&mut endless, &mut ring] {
        tickets.record_changes(true);
        tickets.update(sources(63));
        tickets.take_changes();
        tickets.update(sources(64));
    }
    let mut stored: Vec<_> = endless
        .take_changes()
        .into_iter()
        .map(|c| LevelChange {
            chunk: (c.chunk.0.rem_euclid(64), c.chunk.1),
            ..c
        })
        .collect();
    stored.sort_unstable_by_key(|c| c.chunk);
    assert!(!stored.is_empty());
    assert_eq!(ring.take_changes(), stored);
}

#[test]
fn recording_controls_reach_and_baseline() {
    for (sources, off_cells, on_cells, edge) in [
        (
            Sources {
                players: vec![(0, 0)],
                view_distance: 32,
                ..Sources::default()
            },
            4489,
            4761,
            34,
        ),
        (
            Sources {
                forced: vec![(0, 0)],
                ..Sources::default()
            },
            9,
            25,
            2,
        ),
        (
            Sources {
                portal: vec![((0, 0), 30)],
                ..Sources::default()
            },
            25,
            49,
            3,
        ),
    ] {
        for recording in [false, true] {
            let map = compute(&sources, recording);
            let Map::Grid { ref cells, .. } = map else {
                panic!("expected grid")
            };
            assert_eq!(cells.len(), if recording { on_cells } else { off_cells });
            assert_eq!(map.get(edge, 0).0, if recording { FULL } else { UNLOADED });
            if !recording {
                assert!(cells.iter().all(|&(loading, _)| loading <= BLOCK_TICKING));
            }
            let tiled = Tiled::new(&sources, recording);
            for z in -36..=36 {
                for x in -36..=36 {
                    assert_eq!(map.get(x, z), tiled.get(x, z));
                }
            }
        }
    }
    let boundary = Sources {
        forced: vec![(14, 14)],
        ..Sources::default()
    };
    assert_eq!(Tiled::new(&boundary, false).0.len(), 1);
    assert_eq!(Tiled::new(&boundary, true).0.len(), 4);
    let mut tickets = ChunkTickets::default();
    let sources = Some(Sources {
        forced: vec![(15, 15)],
        ..Sources::default()
    });
    tickets.update(sources.clone());
    assert_eq!(tickets.levels.0.as_ref().unwrap().get(17, 15).0, UNLOADED);
    tickets.record_changes(true);
    assert_eq!(tickets.levels.0.as_ref().unwrap().get(17, 15).0, FULL);
    tickets.update(sources.clone());
    assert!(tickets.take_changes().is_empty());
    tickets.record_changes(false);
    assert_eq!(tickets.levels.0.as_ref().unwrap().get(17, 15).0, UNLOADED);
    tickets.update(sources);
    assert!(tickets.take_changes().is_empty());
    tickets.record_changes(true);
    tickets.update(Some(Sources {
        forced: vec![(16, 15)],
        ..Sources::default()
    }));
    assert_eq!(tickets.levels.0.as_ref().unwrap().get(18, 15).0, FULL);
    assert!(
        tickets
            .take_changes()
            .iter()
            .any(|c| c.chunk == (18, 15) && c.new == FULL)
    );
}

#[test]
fn recording_preserves_ticking_predicates() {
    for view in [2, 4, 8, 16, 32] {
        for sim in [2, 4, 8, 16, 32] {
            for combo in 0..5 {
                let s = Sources {
                    players: vec![(0, 0)],
                    forced: if combo >= 1 { vec![(50, 0)] } else { vec![] },
                    portal: if combo >= 2 {
                        vec![((0, 50), 30)]
                    } else {
                        vec![]
                    },
                    dragon: (combo >= 3).then_some((50, 50)),
                    view_distance: view,
                    simulation_distance: sim,
                    ..Sources::default()
                };
                let a = Levels(
                    Some(Arc::new(compute(&s, false))),
                    random_bounds(&s),
                    LevelAlias::default(),
                    None,
                );
                let b = Levels(
                    Some(Arc::new(compute(&s, true))),
                    random_bounds(&s),
                    LevelAlias::default(),
                    None,
                );
                assert_eq!(a.random_tick_bounds(), b.random_tick_bounds());
                for z in -36..=60 {
                    for x in -36..=60 {
                        for predicate in [
                            Levels::entity_ticking,
                            Levels::in_entity_ticking_range,
                            Levels::block_ticking,
                            Levels::random_ticking,
                            Levels::loaded_entity_ticking,
                            Levels::loaded_ticking,
                        ] {
                            assert_eq!(predicate(&a, x, z), predicate(&b, x, z));
                        }
                    }
                }
                assert!(a.entity_ticking(0, 0));
                assert!(!a.entity_ticking(100, 100));
            }
        }
    }
}

use super::*;

fn levels(players: &[(i32, i32)], forced: &[(i32, i32)], view: i32, sim: i32) -> Levels {
    let mut t = ChunkTickets::default();
    t.update(Some(Sources {
        players: players.to_vec(),
        forced: forced.to_vec(),
        view_distance: view,
        simulation_distance: sim,
        ..Sources::default()
    }));
    t.levels()
}

/// A forced chunk (strength 3) and a `PORTAL` ticket (strength 4) on the same chunk pack
/// two unequal strengths in the other field, in that order. Removing the forced source
/// must leave the portal's strength intact (not OR into it), and removing the portal
/// afterwards must still find and remove it.
#[test]
fn removing_one_of_two_unequal_sources_on_a_chunk_keeps_the_other() {
    let mut tickets = ChunkTickets::default();
    tickets.add_portal((0, 0));
    let sources = |forced: Vec<(i32, i32)>| {
        Some(Sources {
            forced,
            view_distance: 10,
            simulation_distance: 10,
            ..Sources::default()
        })
    };
    tickets.update(sources(vec![(0, 0)]));
    assert_eq!(tickets.loading_level(0, 0), PORTAL_LEVEL as u8);
    tickets.update(sources(Vec::new()));
    assert_eq!(
        tickets.loading_level(0, 0),
        PORTAL_LEVEL as u8,
        "the portal source alone still gives its level"
    );
    for _ in 0..=PORTAL_TIMEOUT {
        tickets.tick_portal(|_| true);
    }
    tickets.update(sources(Vec::new()));
    assert!(
        !tickets.levels().loaded_ticking(0, 0),
        "with both sources gone the chunk is unloaded"
    );
}

/// A viewed `Ticking` area entity-ticks its square and block-ticks the ring past it; a
/// `Loaded` one is loaded and ticks nothing. Neither is a player's or a forced chunk's
/// ticket, and the grid and the tiles agree.
#[test]
fn viewed_areas_tick_by_their_mode_only() {
    let s = Sources {
        viewed: vec![
            ViewedTicket {
                center: (0, 0),
                radius: 2,
                ticking: true,
            },
            ViewedTicket {
                center: (100, 0),
                radius: 2,
                ticking: false,
            },
        ],
        ..Sources::default()
    };
    let mut t = ChunkTickets::default();
    t.update(Some(s.clone()));
    let l = t.levels();
    assert!(l.entity_ticking(2, -2) && l.random_ticking(-2, 2));
    assert!(!l.entity_ticking(3, 0) && l.block_ticking(3, 3) && !l.random_ticking(3, 0));
    assert!(!l.block_ticking(4, 0));
    assert!(l.loaded_ticking(3, 3) && !l.loaded_ticking(4, 4));
    for (x, z) in [(100, 0), (102, 2), (98, -2)] {
        assert!(!l.block_ticking(x, z) && !l.entity_ticking(x, z), "{x} {z}");
        assert_eq!(l.get(x, z), Some((FULL, UNLOADED)));
    }
    assert_eq!(l.get(103, 0), Some(NONE));
    assert!(s.players.is_empty() && s.forced.is_empty());
    for recording in [false, true] {
        let tiled = Map::Tiled(Tiled::new(&s, recording));
        let grid = compute(&s, recording);
        for z in -6..=6 {
            for x in -6..=106 {
                assert_eq!(tiled.get(x, z), grid.get(x, z), "{x} {z} {recording}");
            }
        }
    }
}

/// A compact ticket entity-ticks its exact square (`±radius`) and keeps only a 1-chunk
/// `FULL` border around it, with no `BLOCK_TICKING` ring. Grid, sparse, and tiled agree.
#[test]
fn compact_tickets_entity_tick_their_square_with_full_border_only() {
    let s = Sources {
        compact: vec![
            CompactTicket {
                center: (0, 0),
                radius: 0,
            },
            CompactTicket {
                center: (20, 0),
                radius: 1,
            },
        ],
        ..Sources::default()
    };
    let mut t = ChunkTickets::default();
    t.record_changes(true);
    t.update(Some(s.clone()));
    let l = t.levels();

    // Compact 1x1 at (0, 0): center is ENTITY_TICKING, ±1 is FULL (no BLOCK_TICKING), ±2 is UNLOADED.
    assert_eq!(l.get(0, 0), Some((ENTITY_TICKING, ENTITY_TICKING)));
    assert!(l.entity_ticking(0, 0) && l.random_ticking(0, 0));
    for dz in -1..=1 {
        for dx in -1..=1 {
            if (dx, dz) != (0, 0) {
                assert_eq!(l.get(dx, dz), Some((FULL, UNLOADED)), "({dx}, {dz})");
                assert!(!l.block_ticking(dx, dz) && !l.entity_ticking(dx, dz));
            }
        }
    }
    assert_eq!(l.get(2, 0), Some(NONE));
    assert_eq!(l.get(0, -2), Some(NONE));

    // Compact 3x3 at (20, 0): ±1 is ENTITY_TICKING, ±2 is FULL (25 chunks total), ±3 is UNLOADED.
    for dz in -1..=1 {
        for dx in -1..=1 {
            assert_eq!(
                l.get(20 + dx, dz),
                Some((ENTITY_TICKING, ENTITY_TICKING)),
                "({x}, {dz})",
                x = 20 + dx
            );
            assert!(l.entity_ticking(20 + dx, dz) && l.random_ticking(20 + dx, dz));
        }
    }
    for dz in -2i32..=2 {
        for dx in -2i32..=2 {
            if dx.abs() == 2 || dz.abs() == 2 {
                assert_eq!(
                    l.get(20 + dx, dz),
                    Some((FULL, UNLOADED)),
                    "({x}, {dz})",
                    x = 20 + dx
                );
                assert!(!l.block_ticking(20 + dx, dz));
            }
        }
    }
    assert_eq!(l.get(23, 0), Some(NONE));
    assert_eq!(l.get(17, 0), Some(NONE));

    // Random-tick bounds and sorted list cover exactly the 1 + 9 entity-ticking chunks.
    let mut random = Vec::new();
    assert!(l.random_ticking_sorted(&mut random));
    assert_eq!(random.len(), 10);
    assert_eq!(l.random_tick_bounds(), Some((0, -1, 21, 1)));

    // Grid, sparse, and tiled all agree both with and without change recording.
    let sparse = Map::Sparse(compute_sparse(&s));
    for recording in [false, true] {
        let tiled = Map::Tiled(Tiled::new(&s, recording));
        let grid = compute(&s, recording);
        for z in -4..=4 {
            for x in -4..=24 {
                assert_eq!(tiled.get(x, z), grid.get(x, z), "{x} {z} {recording}");
                if recording {
                    assert_eq!(grid.get(x, z), sparse.get(x, z), "{x} {z}");
                }
            }
        }
    }

    // Removing the compact tickets unloads every chunk cleanly.
    let _ = t.take_changes();
    t.update(Some(Sources::default()));
    let unloaded = t.take_changes();
    assert_eq!(unloaded.len(), 9 + 25);
    assert!(unloaded.iter().all(|c| c.new == UNLOADED));
}

#[test]
fn simulation_distance_inside_the_view() {
    // view 8, simulation 4: entities and random ticks out to 4 chunks,
    // scheduled ticks out to 5.
    let l = levels(&[(0, 0)], &[], 8, 4);
    assert!(l.entity_ticking(4, -4) && !l.entity_ticking(5, 0));
    assert!(l.random_ticking(-4, 4) && !l.random_ticking(0, 5));
    assert!(l.block_ticking(5, 5) && !l.block_ticking(6, 0));
    assert!(l.loaded_ticking(9, 9) && !l.loaded_ticking(10, 0));
    // A command asks the loading status, not the smaller simulation area.
    assert!(l.loaded_entity_ticking(8, 8));
    assert!(!l.loaded_entity_ticking(9, 0));
}

#[test]
fn view_distance_inside_the_simulation() {
    // view 4, simulation 10: what isn't loaded at entity ticking (beyond
    // the view distance) runs no entities, and block ticks stop where the
    // chunk is only full (beyond the view distance + 1).
    let l = levels(&[(0, 0)], &[], 4, 10);
    assert!(l.entity_ticking(4, 0) && !l.entity_ticking(5, 0));
    assert!(l.random_ticking(5, 0) && !l.random_ticking(6, 0));
    assert!(l.block_ticking(5, 5) && !l.block_ticking(6, 0));
    assert!(l.loaded_entity_ticking(4, 0));
    assert!(!l.loaded_entity_ticking(5, 0));
    // ChunkMap.tick's sendChanges reads the simulation level alone.
    assert!(l.in_entity_ticking_range(10, 0) && !l.in_entity_ticking_range(11, 0));
}

#[test]
fn every_player_and_forced_chunk() {
    let l = levels(&[(0, 0), (40, 0)], &[(-100, 7)], 4, 4);
    assert!(l.entity_ticking(44, 0) && l.entity_ticking(0, -4));
    assert!(!l.entity_ticking(20, 0));
    // A forced chunk entity ticks, its neighbours only block tick.
    assert!(l.entity_ticking(-100, 7) && !l.entity_ticking(-101, 7));
    assert!(l.block_ticking(-101, 8) && !l.block_ticking(-102, 7));
    assert!(!l.random_ticking(-101, 7));
    assert!(l.entity_ticking_at(-1600, 112) && !l.block_ticking_at(-1617, 112));
}

#[test]
fn no_tickets_tick_nothing_and_no_sources_everything() {
    let none = levels(&[], &[], 10, 10);
    assert!(!none.block_ticking(0, 0) && !none.entity_ticking(0, 0));
    let everywhere = ChunkTickets::default().levels();
    assert!(everywhere.random_ticking(1000, -1000));
}

/// `EnderDragonFight.tick` holds the arena's `TicketType.DRAGON` ticket
/// (radius 9, level 24) for as long as a player watches the fight, so the
/// island ticks with its watcher far outside their simulation distance,
/// and drops it when the last watcher goes.
#[test]
fn a_watched_dragon_arena_ticks_beyond_the_watchers_simulation_distance() {
    let mut t = ChunkTickets::default();
    // A watcher 12 chunks out whose simulation distance is 2: nothing
    // around (0, 0) ticks for it.
    let sources = |dragon| {
        Some(Sources {
            players: vec![(12, 0)],
            dragon,
            view_distance: 12,
            simulation_distance: 2,
            ..Sources::default()
        })
    };
    t.update(sources(None));
    let lonely = t.levels();
    assert!(!lonely.entity_ticking(0, 0) && !lonely.block_ticking(0, 0));
    assert!(!lonely.random_ticking(3, 3));
    t.update(sources(Some((0, 0))));
    let watched = t.levels();
    // Level 24 on the arena rising one a chunk away: entities out to 7
    // chunks, block ticks and scheduled ticks out to 8.
    assert!(watched.entity_ticking(0, 0) && watched.entity_ticking(-7, 7));
    assert!(!watched.entity_ticking(8, 0) && watched.block_ticking(8, -8));
    assert!(watched.random_ticking(-7, 7) && !watched.random_ticking(8, 0));
    assert!(watched.loaded_ticking(8, 0) && !watched.block_ticking(9, 9));
    // The watcher's own tickets are what they were.
    assert!(watched.entity_ticking(12, 0) && !watched.entity_ticking(15, 0));
    // No watcher: the arena goes back to nobody's ticket.
    t.update(sources(None));
    assert!(!t.levels().block_ticking(0, 0));
}

#[test]
fn rebuilt_only_when_sources_change() {
    let mut t = ChunkTickets::default();
    let s = |players: Vec<(i32, i32)>| {
        Some(Sources {
            players,
            view_distance: 2,
            simulation_distance: 2,
            ..Sources::default()
        })
    };
    t.update(s(vec![(0, 0), (5, 5)]));
    let first = t.levels();
    t.update(s(vec![(5, 5), (0, 0)]));
    assert!(Arc::ptr_eq(
        first.0.as_ref().unwrap(),
        t.levels().0.as_ref().unwrap()
    ));
    t.update(s(vec![(1, 0), (5, 5)]));
    assert!(t.levels().entity_ticking(3, 0) && !first.entity_ticking(3, 0));
    t.update(None);
    assert!(t.levels().0.is_none());
}

/// The grid answers as the map does, everywhere around the tickets.
#[test]
#[ignore = "daily"]
fn grid_matches_the_map() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: i32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % (2 * n as u64 + 1)) as i32 - n
    };
    for case in 0..200 {
        let spread = [3, 20, 80][case % 3];
        let players: Vec<_> = (0..1 + case % 12)
            .map(|_| (next(spread), next(spread)))
            .collect();
        let forced: Vec<_> = (0..case % 4)
            .map(|_| (next(spread), next(spread)))
            .collect();
        let s = Sources {
            players,
            forced,
            // Tiled maps hold the arena too.
            dragon: (case % 3 == 0).then(|| (next(spread), next(spread))),
            view_distance: 2 + next(12).abs(),
            simulation_distance: 2 + next(12).abs(),
            ..Sources::default()
        };
        let Map::Grid { .. } = compute(&s, true) else {
            panic!("case {case} fell back to the map");
        };
        let (grid, map) = (compute(&s, true), Map::Sparse(compute_sparse(&s)));
        let r = spread + 50;
        for z in -r..=r {
            for x in -r..=r {
                assert_eq!(grid.get(x, z), map.get(x, z), "case {case} at ({x}, {z})");
            }
        }
    }
}

#[test]
fn far_apart_tickets_tick_only_their_neighbourhoods() {
    let l = levels(
        &[(0, 0), (100_000, -100_000)],
        &[(i32::MAX - 2, i32::MIN + 2)],
        10,
        10,
    );
    assert!(matches!(**l.0.as_ref().unwrap(), Map::Tiled(_)));
    assert!(l.entity_ticking(100_010, -100_010) && !l.block_ticking(50_000, 0));
    assert!(l.entity_ticking(i32::MAX - 2, i32::MIN + 2));
}

/// `tick_blocks` filters its candidates with the bounds box before it asks
/// `random_ticking`: whatever random ticks is inside it, every ticket's
/// own area, a `PORTAL` ticket's with no player near it included.
#[test]
fn random_tick_bounds_cover_every_random_ticking_chunk() {
    // A saved ticket of a lower level random ticks further out.
    let mut t = ChunkTickets::with_saved_portal(vec![PortalTicket {
        chunk: (-60, 200),
        level: 20,
        ticks_left: 1,
    }]);
    // A view distance shorter than the simulation one, two players far
    // apart, a forced chunk, `PORTAL` tickets that outlive them, and the
    // dragon fight's arena, which random ticks with nobody near it.
    let sources = || {
        Some(Sources {
            players: vec![(60, 40), (80, 80)],
            forced: vec![(-30, 17)],
            dragon: Some((0, 0)),
            view_distance: 4,
            simulation_distance: 12,
            ..Sources::default()
        })
    };
    t.update(sources());
    for portal in [(0, 0), (25, -25), (300, 300), (-80, 95)] {
        t.add_portal(portal);
        t.update(sources());
        let levels = t.levels();
        let (min_x, min_z, max_x, max_z) = levels.random_tick_bounds().unwrap();
        for z in -100..=310 {
            for x in -100..=310 {
                if levels.random_ticking(x, z) {
                    assert!(
                        x >= min_x && x <= max_x && z >= min_z && z <= max_z,
                        "({x}, {z}) random ticks outside the box"
                    );
                }
            }
        }
    }
}

/// `random_ticking_sorted` is the chunks `random_ticking` holds for, ascending by `(x, z)`:
/// the list `random_tick_chunks` used to make by scanning the resident chunks and sorting
/// them. Random tickets, near each other (a grid) and far apart (tiles).
#[test]
fn random_ticking_sorted_is_the_chunks_that_random_tick_in_order() {
    let mut seed = 0x9e37_79b9_u32;
    let mut next = move |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % n) as i32
    };
    let (mut grids, mut tiles) = (0, 0);
    for round in 0..300 {
        let spread = if round % 3 == 0 { 3000 } else { 60 };
        let at = |next: &mut dyn FnMut(u32) -> i32| {
            (
                next(2 * spread as u32 + 1) - spread,
                next(2 * spread as u32 + 1) - spread,
            )
        };
        let players: Vec<(i32, i32)> = (0..next(6) + 1).map(|_| at(&mut next)).collect();
        let forced: Vec<(i32, i32)> = (0..next(3)).map(|_| at(&mut next)).collect();
        let sources = Sources {
            players: players.clone(),
            forced: forced.clone(),
            dragon: (next(4) == 0).then(|| at(&mut next)),
            view_distance: next(12) + 2,
            simulation_distance: next(12) + 2,
            ..Sources::default()
        };
        let mut t = ChunkTickets::with_saved_portal(Vec::new());
        t.update(Some(sources.clone()));
        let with_portals = next(3) == 0;
        if with_portals {
            t.add_portal(at(&mut next));
            t.update(Some(sources.clone()));
        }
        let levels = t.levels();
        match &**levels.0.as_ref().unwrap() {
            Map::Grid { .. } => grids += 1,
            Map::Tiled(_) => tiles += 1,
            #[cfg(test)]
            Map::Sparse(_) => {}
        }
        let mut got = vec![(7, 7)];
        assert!(levels.random_ticking_sorted(&mut got));
        assert_eq!(got.remove(0), (7, 7), "the list is appended to");
        assert!(
            got.windows(2).all(|w| w[0] < w[1]),
            "round {round}: sorted, no repeat"
        );
        for &(x, z) in &got {
            assert!(levels.random_ticking(x, z), "round {round}: ({x}, {z})");
        }
        // Players and forced chunks alone: the list is exactly what a scan of their areas
        // finds. With the arena or portal tickets, whose areas are elsewhere, it holds
        // at least that.
        let mut expected = Vec::new();
        for &(px, pz) in players.iter().chain(&forced) {
            for z in pz - 40..=pz + 40 {
                for x in px - 40..=px + 40 {
                    if levels.random_ticking(x, z) {
                        expected.push((x, z));
                    }
                }
            }
        }
        expected.sort_unstable();
        expected.dedup();
        if sources.dragon.is_none() && !with_portals {
            assert_eq!(got, expected, "round {round}");
        } else {
            assert!(
                expected.iter().all(|c| got.binary_search(c).is_ok()),
                "round {round}"
            );
        }
    }
    assert!(grids > 20 && tiles > 20, "grids {grids}, tiles {tiles}");
}

/// A saved `PORTAL` ticket keeps its own level, one more a chunk away
/// (`ChunkTracker`): 28 entity ticks out to three chunks (31) and block
/// ticks at four (32); 32 block ticks its own chunk only.
#[test]
fn saved_portal_tickets_keep_their_level() {
    let ticket = |chunk, level| PortalTicket {
        chunk,
        level,
        ticks_left: 5,
    };
    let mut t = ChunkTickets::with_saved_portal(vec![ticket((0, 0), 28), ticket((40, 0), 32)]);
    t.update(Some(Sources::default()));
    let l = t.levels();
    assert!(l.entity_ticking(3, -3) && !l.entity_ticking(4, 0));
    assert!(l.block_ticking(4, 4) && !l.block_ticking(5, 0));
    assert!(l.block_ticking(40, 0) && !l.entity_ticking(40, 0));
    assert!(!l.block_ticking(41, 0));
}

#[test]
fn moving_a_pearl_off_a_travel_only_portal_loads_its_new_chunk() {
    let mut tickets = ChunkTickets::default().with_travel_only_tickets(true);
    tickets.add_portal((0, 0));
    tickets.add_ender_pearl((0, 0));
    tickets.update(Some(Sources::default()));
    for _ in 0..41 {
        tickets.tick_portal(|_| true);
    }
    tickets.add_ender_pearl((8, 0));
    tickets.update(Some(Sources::default()));
    assert_eq!(tickets.loading_level(0, 0), FULL);
    assert_eq!(tickets.loading_level(8, 0), FULL);
}

#[test]
fn travel_only_tickets_load_without_running_unattended_chunks() {
    let saved = PortalTicket {
        chunk: (0, 0),
        level: 28,
        ticks_left: 9,
    };
    let mut tickets = ChunkTickets::with_saved_portal(vec![saved]).with_travel_only_tickets(true);
    tickets.add_portal((10, 0));
    tickets.add_ender_pearl((10, 0));
    tickets.update(Some(Sources::default()));
    for x in [0, 10] {
        assert_eq!(tickets.loading_level(x, 0), FULL);
        let levels = tickets.levels();
        assert!(!levels.entity_ticking(x, 0));
        assert!(!levels.random_ticking(x, 0));
        assert!(!levels.block_ticking(x, 0));
        assert!(!levels.block_ticking(x + 1, 0));
    }
    let mut direct = Vec::new();
    tickets.visit_direct_tickets((10, 0), |kind, level| direct.push((kind, level)));
    assert_eq!(direct, [("portal", 33), ("ender_pearl", 33)]);
    assert_eq!(tickets.portal_tickets()[0].level, 28);

    // Independent player and forced tickets still run their chunks. Once
    // they leave, refreshing the portal cannot sustain the machinery.
    tickets.update(Some(Sources {
        players: vec![(0, 0)],
        forced: vec![(10, 0)],
        ..Sources::default()
    }));
    assert!(tickets.levels().entity_ticking(0, 0));
    assert!(tickets.levels().entity_ticking(10, 0));
    for _ in 0..350 {
        tickets.tick_portal(|_| true);
        tickets.add_portal((10, 0));
        tickets.update(Some(Sources::default()));
        assert!(!tickets.levels().block_ticking(10, 0));
    }
    assert_eq!(tickets.loading_level(0, 0), UNLOADED);
    assert_eq!(tickets.loading_level(10, 0), FULL);
    for _ in 0..301 {
        tickets.tick_portal(|_| true);
    }
    tickets.update(Some(Sources::default()));
    assert_eq!(tickets.loading_level(10, 0), UNLOADED);
    assert!(!tickets.keeps_dimension_active());
}

/// `placeEnderPearlTicket`'s `ENDER_PEARL` ticket of radius 2 (level 31): the
/// pearl's chunk entity ticks, its neighbours block tick; it holds the
/// level active for 41 counted ticks (timeout 40) and is not saved.
#[test]
fn an_ender_pearl_ticket_entity_ticks_its_chunk_for_forty_ticks() {
    let mut t = ChunkTickets::default();
    t.add_ender_pearl((100, -7));
    t.update(Some(Sources::default()));
    let direct = |t: &ChunkTickets, x| {
        let mut tickets = Vec::new();
        t.visit_direct_tickets((x, -7), |kind, level| tickets.push((kind, level)));
        tickets
    };
    assert_eq!(direct(&t, 100), [("ender_pearl", 31)]);
    assert!(direct(&t, 101).is_empty());
    let l = t.levels();
    assert!(l.entity_ticking(100, -7) && !l.entity_ticking(101, -7));
    assert!(l.block_ticking(101, -6) && !l.block_ticking(102, -7));
    assert!(
        t.portal_tickets().is_empty(),
        "chunk_tickets.dat saves none"
    );
    assert!(t.keeps_dimension_active());
    // Not yet loaded: the timeout waits.
    t.tick_portal(|_| false);
    for _ in 0..40 {
        t.tick_portal(|_| true);
    }
    assert!(t.keeps_dimension_active(), "40 counted ticks in");
    t.tick_portal(|_| true);
    assert!(!t.keeps_dimension_active(), "gone at the 41st");
    assert!(direct(&t, 100).is_empty());
    t.update(Some(Sources::default()));
    assert!(!t.levels().block_ticking(100, -7));
}

#[test]
fn absorbed_ender_pearl_tickets_keep_ticking_and_their_longer_timeout() {
    let mut a = ChunkTickets::default();
    let mut b = ChunkTickets::default();
    a.add_ender_pearl((0, 0));
    b.add_ender_pearl((0, 0));
    b.add_ender_pearl((40, 0));
    for _ in 0..5 {
        a.tick_portal(|_| true);
    }
    for _ in 0..10 {
        b.tick_portal(|_| true);
    }
    a.absorb_ender_pearls(&mut b);
    a.update(Some(Sources::default()));
    assert!(b.ender_pearl_tickets().is_empty());
    let tickets: Vec<_> = a
        .ender_pearl_tickets()
        .iter()
        .map(|t| (t.chunk, t.ticks_left))
        .collect();
    assert_eq!(tickets, [((0, 0), 35), ((40, 0), 30)]);
    let levels = a.levels();
    assert!(levels.entity_ticking(0, 0));
    assert!(levels.entity_ticking(40, 0));
}

/// `PrepareSpawnTask.Ready.keepAlive`'s `PLAYER_SPAWN` ticket of radius 3 (level 30,
/// `FLAG_LOADING` only): it counts 20 ticks and is gone at the 21st, waits while its
/// chunk cannot expire, is not saved and gives no simulation level.
#[test]
fn a_player_spawn_ticket_holds_its_chunk_for_twenty_counted_ticks() {
    let mut t = ChunkTickets::default();
    t.update(Some(Sources::default()));
    t.add_player_spawn((3, -2));
    assert_eq!(
        t.player_spawn_tickets(),
        [PortalTicket {
            chunk: (3, -2),
            level: 30,
            ticks_left: 20,
        }]
    );
    t.update(Some(Sources::default()));
    assert_eq!(t.loading_level(3, -2), 30);
    assert!(t.propagated_entity_ticking(4, -1));
    assert!(!t.propagated_entity_ticking(5, -2));
    assert_eq!(t.loading_level(6, -2), FULL);
    assert_eq!(t.loading_level(7, -2), UNLOADED);
    assert_eq!(t.levels().simulation_level(3, -2), UNLOADED);
    assert!(!t.levels().block_ticking(3, -2), "loading only");
    assert!(!t.keeps_dimension_active());
    assert!(
        t.portal_tickets().is_empty(),
        "chunk_tickets.dat saves none"
    );
    t.tick_portal(|_| false);
    for _ in 0..20 {
        t.tick_portal(|_| true);
    }
    assert_eq!(t.player_spawn_tickets().len(), 1, "20 counted ticks in");
    t.tick_portal(|_| true);
    assert!(t.player_spawn_tickets().is_empty(), "gone at the 21st");
    t.update(Some(Sources::default()));
    assert_eq!(t.loading_level(3, -2), UNLOADED);
}

#[test]
fn a_spawn_ticket_and_a_forced_chunk_lose_their_levels_independently() {
    let mut t = ChunkTickets::default();
    t.record_changes(true);
    t.add_player_spawn((1, 1));
    t.update(Some(Sources {
        forced: vec![(1, 1)],
        ..Sources::default()
    }));
    assert_eq!(t.loading_level(1, 1), 30);
    assert_eq!(t.levels().simulation_level(1, 1), ENTITY_TICKING);
    t.update(Some(Sources::default()));
    assert_eq!(t.loading_level(1, 1), 30);
    assert_eq!(t.levels().simulation_level(1, 1), UNLOADED);
    t.add_player_spawn((20000, 1));
    t.update(Some(Sources::default()));
    assert_eq!(t.loading_level(20003, 1), FULL);
    assert!(!t.levels().random_ticking(20000, 1));
}

fn one_player(chunk: (i32, i32), view: i32, simulation: i32) -> Option<Sources> {
    Some(Sources {
        players: vec![chunk],
        view_distance: view,
        simulation_distance: simulation,
        ..Sources::default()
    })
}

fn change(chunk: (i32, i32), old: u8, new: u8) -> LevelChange {
    LevelChange { chunk, old, new }
}

/// A player's loading level is 31 (entity ticking) out to the view
/// distance, then one more a chunk: 32 block ticking, 33 full, and
/// nothing past it. Chunk (5, 0) of a player with view 4 changes level
/// four times as the player moves in one tick (several updates of the
/// tickets): the entries chain, each `old` the last `new`, and a level the
/// chunk keeps through an update has no entry.
#[test]
fn several_changes_to_one_chunk_chain_old_to_new() {
    let mut t = ChunkTickets::default();
    t.record_changes(true);
    let chunk = (5, 0);
    t.update(one_player((0, 0), 4, 4));
    assert!(t.take_changes().contains(&change(chunk, UNLOADED, 32)));
    // 2 away, 4 away (still 31), 6 away, 5 away, 10 away.
    for at in [(3, 0), (9, 0), (-1, 0), (0, 0), (-5, 0)] {
        t.update(one_player(at, 4, 4));
    }
    let chain: Vec<_> = t
        .take_changes()
        .into_iter()
        .filter(|c| c.chunk == chunk)
        .collect();
    assert_eq!(
        chain,
        [
            change(chunk, 32, 31),
            change(chunk, 31, 33),
            change(chunk, 33, 32),
            change(chunk, 32, UNLOADED),
        ]
    );
}

#[test]
fn full_and_unloaded_stay_apart_from_the_ticking_levels() {
    let mut t = ChunkTickets::default();
    t.record_changes(true);
    t.update(one_player((0, 0), 4, 4));
    let _ = t.take_changes();
    // View 4: 6 away is level 33 (full: loaded, not ticking), 7 away is
    // past it. A player a chunk nearer turns 7 into 33 and 6 into 32.
    t.update(one_player((1, 0), 4, 4));
    let nearer = t.take_changes();
    assert!(nearer.contains(&change((7, 0), UNLOADED, 33)));
    assert!(nearer.contains(&change((6, 0), 33, 32)));
    // Two chunks away from there, a full chunk is unloaded in one step
    // from 33, and a block-ticking one from 32: nothing is clamped to
    // the ticking range.
    t.update(one_player((-1, 0), 4, 4));
    let away = t.take_changes();
    assert!(away.contains(&change((7, 0), 33, UNLOADED)));
    assert!(away.contains(&change((6, 0), 32, UNLOADED)));
    assert!(away.contains(&change((5, 0), 31, 33)));
}

#[test]
fn unchanged_levels_report_nothing() {
    let mut t = ChunkTickets::default();
    t.record_changes(true);
    t.update(one_player((0, 0), 4, 4));
    let _ = t.take_changes();
    t.update(one_player((0, 0), 4, 4));
    assert!(t.take_changes().is_empty());
    // A simulation distance changes the simulation track, not a loading
    // level.
    t.update(one_player((0, 0), 4, 2));
    assert!(t.take_changes().is_empty());
    // One chunk over: the chunks both positions keep at 31 are not told.
    t.update(one_player((1, 0), 4, 2));
    let moved = t.take_changes();
    assert!(moved.iter().all(|c| c.old != c.new));
    assert!(
        !moved
            .iter()
            .any(|c| (-3..=4).contains(&c.chunk.0) && (-4..=4).contains(&c.chunk.1))
    );
    assert!(moved.contains(&change((-5, 0), 32, 33)));
    assert!(moved.contains(&change((-6, 0), 33, UNLOADED)));
}

#[test]
fn nothing_is_kept_unless_asked() {
    let mut t = ChunkTickets::default();
    t.update(one_player((0, 0), 4, 4));
    t.update(one_player((40, 0), 4, 4));
    assert!(t.take_changes().is_empty());
    assert_eq!(
        t.changes.capacity(),
        0,
        "an update with no listener allocated"
    );
    t.record_changes(true);
    t.update(one_player((0, 0), 4, 4));
    t.record_changes(false);
    assert!(t.take_changes().is_empty());
}

/// An update tells its chunks by position; tickets that were not there
/// load every chunk they keep, from unloaded, and no tickets (`None`)
/// unload them all.
#[test]
fn a_first_update_loads_every_chunk_and_none_unloads_them() {
    let mut t = ChunkTickets::default();
    t.record_changes(true);
    t.update(Some(Sources {
        forced: vec![(10, 10)],
        view_distance: 2,
        simulation_distance: 2,
        ..Sources::default()
    }));
    let loaded = t.take_changes();
    // A forced chunk is 31, 32 a ring out and 33 two rings out: 5x5.
    assert_eq!(loaded.len(), 25);
    assert_eq!(loaded[0], change((8, 8), UNLOADED, 33));
    assert_eq!(loaded[12], change((10, 10), UNLOADED, 31));
    assert_eq!(loaded[24], change((12, 12), UNLOADED, 33));
    assert!(loaded.windows(2).all(|w| w[0].chunk < w[1].chunk));
    t.update(None);
    let unloaded = t.take_changes();
    assert_eq!(unloaded.len(), 25);
    assert!(unloaded.iter().all(|c| c.new == UNLOADED));
    assert_eq!(unloaded[12], change((10, 10), 31, UNLOADED));
}

/// The changes between two sets of tickets are the chunks whose loading
/// level differs in the per-chunk reference map, however the levels are
/// stored (grid, map, tiles) and wherever the tickets are.
#[test]
fn changes_are_the_chunks_whose_reference_level_differs() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: i32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % (2 * n as u64 + 1)) as i32 - n
    };
    for case in 0..80 {
        let spread = [4, 25, 3000][case % 3];
        let mut sources = || Sources {
            players: (0..1 + case % 6)
                .map(|_| (next(spread), next(spread)))
                .collect(),
            forced: (0..case % 3)
                .map(|_| (next(spread), next(spread)))
                .collect(),
            portal: (0..case % 2)
                .map(|_| ((next(spread), next(spread)), PORTAL_LEVEL))
                .collect(),
            dragon: (case % 4 == 0).then(|| (next(spread), next(spread))),
            view_distance: 2 + next(8).abs(),
            simulation_distance: 2 + next(8).abs(),
            ..Sources::default()
        };
        let (a, b) = (sources(), sources());
        let (old, new) = (compute_sparse(&a), compute_sparse(&b));
        let mut expected = Vec::new();
        for &key in old.keys().chain(new.keys()) {
            let was = old.get(&key).map_or(UNLOADED, |l| l.0);
            let now = new.get(&key).map_or(UNLOADED, |l| l.0);
            if was != now {
                expected.push(change(key, was, now));
            }
        }
        expected.sort_unstable_by_key(|c| c.chunk);
        expected.dedup();
        let stored: [(Map, Map); 3] = [
            (compute(&a, true), compute(&b, true)),
            (Map::Sparse(old), Map::Sparse(new)),
            (
                Map::Tiled(Tiled::new(&a, true)),
                Map::Tiled(Tiled::new(&b, true)),
            ),
        ];
        for (old, new) in &stored {
            assert_eq!(level_changes(Some(old), Some(new)), expected, "case {case}");
        }
    }
}

/// Tickets come, go and move at random: after every update the kept levels are the ones
/// `compute` builds from scratch, all around every ticket, and with a listener the changes
/// taken lead, chunk by chunk, from the levels before to the levels after.
#[test]
fn kept_levels_match_a_rebuild_through_random_steps() {
    for recording in [false, true] {
        let mut seed = 0x2545_f491_4f6c_dd1du64 ^ u64::from(recording);
        let mut next = move |n: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as i32
        };
        let mut t = ChunkTickets::default();
        t.record_changes(recording);
        let mut s = Sources {
            view_distance: 4,
            simulation_distance: 6,
            ..Sources::default()
        };
        // The loading levels below `UNLOADED` that the taken changes lead to.
        let mut told: FxHashMap<(i32, i32), u8> = FxHashMap::default();
        let (mut grids, mut tiles) = (0, 0);
        for step in 0..600 {
            let near = |next: &mut dyn FnMut(i32) -> i32| (next(81) - 40, next(81) - 40);
            match next(18) {
                0..=4 if !s.players.is_empty() => {
                    let i = next(s.players.len() as i32) as usize;
                    let (dx, dz) = (next(7) - 3, next(7) - 3);
                    s.players[i].0 += dx;
                    s.players[i].1 += dz;
                }
                5 if !s.players.is_empty() => {
                    let i = next(s.players.len() as i32) as usize;
                    s.players[i] = if next(4) == 0 {
                        (next(6001) - 3000, next(6001) - 3000)
                    } else {
                        near(&mut next)
                    };
                }
                0..=6 => s.players.push(near(&mut next)),
                7 if !s.players.is_empty() => {
                    s.players.swap_remove(next(s.players.len() as i32) as usize);
                }
                8 => s.forced.push(near(&mut next)),
                9 if !s.forced.is_empty() => {
                    s.forced.swap_remove(next(s.forced.len() as i32) as usize);
                }
                10 => t.add(PortalTicket {
                    chunk: near(&mut next),
                    level: [PORTAL_LEVEL, 12, 31, 32, 33, 40][next(6) as usize],
                    ticks_left: 5,
                }),
                11 if !t.portal.is_empty() => {
                    t.portal.swap_remove(next(t.portal.len() as i32) as usize);
                }
                12 => s.dragon = s.dragon.is_none().then(|| near(&mut next)),
                13 => s.viewed.push(ViewedTicket {
                    center: near(&mut next),
                    radius: next(5),
                    ticking: next(2) == 0,
                }),
                14 if !s.viewed.is_empty() => {
                    s.viewed.swap_remove(next(s.viewed.len() as i32) as usize);
                }
                15 => s.compact.push(CompactTicket {
                    center: near(&mut next),
                    radius: next(2) as u8,
                }),
                16 if !s.compact.is_empty() => {
                    s.compact.swap_remove(next(s.compact.len() as i32) as usize);
                }
                _ if next(3) == 0 => {
                    s.view_distance = next(13);
                    s.simulation_distance = next(13);
                }
                _ => {}
            }
            let none = next(50) == 0;
            t.update((!none).then(|| s.clone()));
            let held = t.sources.clone();
            let changes = t.take_changes();
            assert!(
                changes.windows(2).all(|w| w[0].chunk < w[1].chunk),
                "step {step}: one change a chunk, by chunk"
            );
            let Some(held) = held else {
                assert!(t.levels.0.is_none() && t.levels.1.is_none());
                assert!(changes.iter().all(|c| c.new == UNLOADED));
                told.clear();
                continue;
            };
            let (got, want) = (t.levels(), compute(&held, recording));
            let map = got.0.as_deref().unwrap();
            match map {
                Map::Grid { .. } => grids += 1,
                _ => tiles += 1,
            }
            assert_eq!(got.1, Some(new_bounds(&held)), "step {step}");
            let (_, _, reach) = reach(&held, true);
            let around = held
                .players
                .iter()
                .map(|&p| (p, reach))
                .chain(held.forced.iter().map(|&f| (f, 2)))
                .chain(
                    held.portal
                        .iter()
                        .map(|&(p, l)| (p, ticket_radius(l, true))),
                )
                .chain(held.dragon.map(|a| (a, ARENA_RADIUS)))
                .chain(held.viewed.iter().map(|v| (v.center, v.reach(true))))
                .chain(held.compact.iter().map(|c| (c.center, c.reach())));
            for ((cx, cz), r) in around {
                for z in cz - r - 2..=cz + r + 2 {
                    for x in cx - r - 2..=cx + r + 2 {
                        assert_eq!(map.get(x, z), want.get(x, z), "step {step} ({x}, {z})");
                    }
                }
            }
            if recording {
                for c in &changes {
                    assert_ne!(c.old, c.new, "step {step}");
                    let was = told.get(&c.chunk).copied().unwrap_or(UNLOADED);
                    assert_eq!(c.old, was, "step {step}: {c:?} chains on");
                    if c.new == UNLOADED {
                        told.remove(&c.chunk);
                    } else {
                        told.insert(c.chunk, c.new);
                    }
                }
                let mut loaded = FxHashMap::default();
                want.for_each_loaded(|x, z, level| {
                    loaded.insert((x, z), level);
                });
                assert!(
                    told == loaded,
                    "step {step}: the changes lead to the levels"
                );
            } else {
                assert!(changes.is_empty());
            }
        }
        assert!(grids > 50 && tiles > 50, "grids {grids}, tiles {tiles}");
    }
}

/// cargo test --release -p horizon-client-lib --lib ticket_levels::tests::levels_cost -- --ignored --nocapture
#[test]
#[ignore]
fn levels_cost() {
    for (players, spacing, distance) in [
        (1usize, 0, 10),
        (10, 0, 10),
        (25, 0, 10),
        (50, 0, 10),
        (100, 150, 10),
        (100, 150, 32),
    ] {
        // The benchmark's bots: most near spawn, a fifth flying outwards.
        let at: Vec<_> = (0..players)
            .map(|i| {
                if spacing != 0 {
                    return ((i % 10) as i32 * spacing, (i / 10) as i32 * spacing);
                }
                let a = i as f64 * 2.399;
                let d = if i % 5 == 0 { 30.0 } else { 3.0 };
                ((a.cos() * d) as i32, (a.sin() * d) as i32)
            })
            .collect();
        let s = Sources {
            players: at.clone(),
            view_distance: distance,
            simulation_distance: distance,
            ..Sources::default()
        };
        let rounds = 20;
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(compute_sparse(std::hint::black_box(&s)));
        }
        let map_build = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(compute(std::hint::black_box(&s), true));
        }
        let selected_build = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        // One player walking round a square, a chunk a step, with and without a listener.
        for recording in [false, true] {
            let mut tickets = ChunkTickets::default();
            tickets.record_changes(recording);
            tickets.update(Some(s.clone()));
            let mut moved = s.clone();
            let steps = 1000;
            let t = std::time::Instant::now();
            for step in 0..steps {
                let (dx, dz) = [(1, 0), (0, 1), (-1, 0), (0, -1)][step / 2 % 4];
                moved.players[0].0 += dx;
                moved.players[0].1 += dz;
                tickets.update(Some(moved.clone()));
                std::hint::black_box(tickets.levels());
                std::hint::black_box(tickets.take_changes());
            }
            let moving = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
            println!("one player moving (recording {recording}): {moving:.4} ms/update");
        }
        // A tick's questions: every chunk within 12 of every player.
        let (map, selected) = (Map::Sparse(compute_sparse(&s)), compute(&s, true));
        let tiled = Map::Tiled(Tiled::new(&s, true));
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(Tiled::new(std::hint::black_box(&s), true));
        }
        let tiled_build = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        let ask = |m: &Map| {
            let t = std::time::Instant::now();
            let mut n = 0u32;
            for _ in 0..rounds {
                for &(px, pz) in &at {
                    for z in pz - 12..=pz + 12 {
                        for x in px - 12..=px + 12 {
                            n += u32::from(std::hint::black_box(m.get(x, z)).0 <= BLOCK_TICKING);
                        }
                    }
                }
            }
            std::hint::black_box(n);
            t.elapsed().as_secs_f64() * 1e3 / rounds as f64
        };
        println!(
            "{players} players: spacing={spacing} distance={distance}: scalar/selected/tiled build {map_build:.3}/{selected_build:.3}/{tiled_build:.3} ms, {} lookups {:.3}/{:.3}/{:.3} ms",
            players * 625,
            ask(&map),
            ask(&selected),
            ask(&tiled)
        );
    }
}
