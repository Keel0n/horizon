use super::native_entity_refs::tests::with_game;
use super::{Hit, ItemStack};

/// A data pack's transformer predicates ask the level while a tool is used, as vanilla's
/// block predicates do.
#[test]
#[ignore = "daily"]
fn a_packs_tool_rules_ask_the_level() {
    with_game(|game| {
        let id = |game: &super::Game<'_>, name: &str| {
            game.pack.assets.registry.default_state(name).unwrap()
        };
        let pos = |i: i32| [4 + 2 * i, 64, 8];
        for x in [0, 1] {
            let chunk = horizon_client::chunk::Chunk::empty(x, 0);
            game.world.chunks.insert((x, 0), std::sync::Arc::new(chunk));
        }
        let here = game.biome_name_at_block(pos(0)).unwrap();
        let elsewhere = match here.as_str() {
            "minecraft:warped_forest" => "minecraft:desert",
            _ => "minecraft:warped_forest",
        };
        let dandelion = serde_json::json!({"type": "minecraft:would_survive",
            "state": {"id": "minecraft:dandelion"}, "offset": [0, 1, 0]});
        let unobstructed = serde_json::json!({"type": "minecraft:unobstructed"});
        let sturdy = serde_json::json!({"type": "minecraft:has_sturdy_face", "direction": "up"});
        // (the block used on, the rule's predicate, whether vanilla passes it)
        let cases = [
            (
                "dirt",
                serde_json::json!({"type": "minecraft:matching_biomes", "biomes": here}),
                true,
            ),
            (
                "sand",
                serde_json::json!({"type": "minecraft:matching_biomes", "biomes": elsewhere}),
                false,
            ),
            ("grass_block", dandelion.clone(), true),
            ("stone", dandelion, false),
            ("glass", unobstructed.clone(), true),
            ("bricks", unobstructed, false),
            ("oak_slab", sturdy, false),
            (
                "torch",
                serde_json::json!({"type": "minecraft:solid"}),
                false,
            ),
            (
                "fire",
                serde_json::json!({"type": "minecraft:replaceable"}),
                true,
            ),
        ];
        let rules: Vec<serde_json::Value> = cases
            .iter()
            .map(|(block, predicate, _)| {
                serde_json::json!({
                    "if_true": {"type": "minecraft:all_of", "predicates": [
                        {"type": "minecraft:matching_blocks",
                            "blocks": format!("minecraft:{block}")},
                        predicate,
                    ]},
                    "then": {"id": "minecraft:gold_block"},
                })
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("horizon-tool-rules-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let data = dir.join("datapacks/rules/data/minecraft/block_transformer");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(
            dir.join("datapacks/rules/pack.mcmeta"),
            r#"{"pack":{"description":"fixture"}}"#,
        )
        .unwrap();
        std::fs::write(
            data.join("shovel.json"),
            serde_json::json!([{"block_state_provider":
                {"type": "minecraft:rule_based", "rules": rules}}])
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("datapacks.json"),
            r#"{"enabled":["file/rules"],"disabled":[]}"#,
        )
        .unwrap();
        game.world_root = dir.clone();
        let stack = game.reload_datapacks(false, &[]).unwrap();
        let root = game.options.resources.clone();
        game.world_tables = game.stage_world_tables(&stack, false, &root).unwrap().0;

        // Someone stands in the bricks' cell.
        let blocked = pos(5);
        let feet = super::Vec3::new(
            f64::from(blocked[0]) + 0.5,
            f64::from(blocked[1]) + 0.5,
            f64::from(blocked[2]) + 0.5,
        );
        game.player = Some(horizon_client::motion::PlayerMotion::new(game.motion, feet).unwrap());
        let shovel = ItemStack::new("minecraft:iron_shovel", 1);
        for (i, (block, predicate, passes)) in cases.iter().enumerate() {
            let pos = pos(i as i32);
            let state = id(game, &format!("minecraft:{block}"));
            game.world.set(pos[0], pos[1], pos[2], state).unwrap();
            let hit = Hit {
                pos,
                face: [0, 1, 0],
                point: [f64::from(pos[0]) + 0.5, 65.0, f64::from(pos[2]) + 0.5],
                inside: false,
            };
            let made = game.block_transform(&shovel, &hit).map(|made| made.0);
            let gold = passes.then(|| id(game, "minecraft:gold_block"));
            assert_eq!(made, gold, "{block}: {predicate}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    });
}
