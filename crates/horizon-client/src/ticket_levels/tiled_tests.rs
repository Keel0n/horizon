use super::*;
#[test]
#[ignore = "daily"]
fn tiles_match_scalar_levels_with_overlaps_and_portals() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: i32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % (2 * n as u64 + 1)) as i32 - n
    };
    for case in 0..60 {
        let s = Sources {
            players: (0..case % 13)
                .map(|_| (next(4000), next(4000)))
                .chain([(15, -16), (16, -15)])
                .collect(),
            forced: (0..case % 4).map(|_| (next(100), next(100))).collect(),
            // Saved tickets keep any level: these reach from no chunk to
            // past a tile.
            portal: (0..case % 5)
                .map(|i| ((next(100), next(100)), [30, 12, 31, 32, 40][i]))
                .chain([((16, -16), PORTAL_LEVEL)])
                .collect(),
            dragon: (case % 4 == 0).then(|| (next(100), next(100))),
            view_distance: [0, 2, 10, 32][case % 4],
            simulation_distance: [32, 10, 2, 0][(case / 4) % 4],
            ..Sources::default()
        };
        let expected = compute_sparse(&s);
        let tiled = Tiled::new(&s, true);
        for (&(x, z), &want) in &expected {
            assert_eq!(tiled.get(x, z), want, "case {case}, {x}, {z}");
        }
        // Query a fixed neighbourhood of every source, including holes
        // and negative coordinates, without depending on the tile layout.
        for &(cx, cz) in s
            .players
            .iter()
            .chain(&s.forced)
            .chain(s.portal.iter().map(|(p, _)| p))
        {
            for dz in -48..=48 {
                for dx in -48..=48 {
                    let key = (cx + dx, cz + dz);
                    assert_eq!(
                        tiled.get(key.0, key.1),
                        expected.get(&key).copied().unwrap_or(NONE),
                        "case {case}, {key:?}"
                    );
                }
            }
        }
        assert_eq!(tiled.get(50_000, -50_000), NONE);
    }
}
