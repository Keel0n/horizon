//! `EntityHasScoreCondition` in an entity's loot table (#28936).
use super::*;
use serde_json::json;

fn drops(condition: Value, params: &EntityLootParams) -> bool {
    let root = std::env::temp_dir().join(format!("loot-entity-scores-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("data/minecraft/loot_table");
    fs::create_dir_all(&dir).unwrap();
    let table = json!({"pools": [{"rolls": 1, "condition": condition,
        "entries": [{"type": "minecraft:item", "name": "minecraft:stone"}]}]});
    fs::write(dir.join("test.json"), table.to_string()).unwrap();
    fs::write(root.join("items.json"), "{}").unwrap();
    let defaults = crate::item_defaults::read(&root).unwrap();
    let data = LootData::load(&root, &PackOverlay::NONE, &defaults).unwrap();
    let _ = fs::remove_dir_all(&root);
    !data
        .roll_entity("minecraft:test", &mut LegacyRandom::new(1), params)
        .is_empty()
}

#[test]
fn a_drop_can_ask_for_an_entitys_scores() {
    let scored = |kind: &str, scores: &[(&str, i32)]| LootEntity {
        scores: scores.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(),
        ..LootEntity::new(kind)
    };
    let params = EntityLootParams {
        this: scored("minecraft:zombie", &[("wave", 3)]),
        player: Some(scored("minecraft:player", &[("kills", 7), ("deaths", 0)])),
        ..Default::default()
    };
    for (entity, scores, expected) in [
        ("attacking_player", json!({"kills": {"min": 5}}), true),
        ("attacking_player", json!({"kills": {"min": 8}}), false),
        ("attacking_player", json!({"kills": {"max": 6}}), false),
        ("attacking_player", json!({"kills": 7}), true),
        ("attacking_player", json!({"kills": 7, "deaths": 0}), true),
        (
            "attacking_player",
            json!({"kills": 7, "deaths": {"min": 1}}),
            false,
        ),
        // No score in the objective is not a score of 0.
        ("attacking_player", json!({"wave": {"max": 9}}), false),
        ("attacking_player", json!({"wave": {}}), false),
        ("attacking_player", json!({"kills": {}}), true),
        ("this", json!({"wave": 3}), true),
        ("this", json!({"kills": 7}), false),
        (
            "this",
            json!({"wave": {"min": {"type": "minecraft:sub", "left": 5, "right": 2}}}),
            true,
        ),
        // A bound this engine cannot read is not a bound of 0.
        ("this", json!({"wave": {"min": "test:registered"}}), false),
        (
            "this",
            json!({"wave": {"min": {"type": "minecraft:storage"}}}),
            false,
        ),
        (
            "this",
            json!({"wave": {"min": {"type": "minecraft:add", "inputs": [1, {"type": "minecraft:score"}]}}}),
            false,
        ),
        // A missing false/default branch reads as zero. An unreadable provider
        // inside a condition must not silently select a matching bound.
        (
            "this",
            json!({"wave":{"min":{"type":"minecraft:conditional",
            "condition":{"type":"minecraft:any_of","terms":[]},"on_true":9}}}),
            true,
        ),
        (
            "this",
            json!({"wave":{"min":{"type":"minecraft:number_dispatcher","cases":[]}}}),
            true,
        ),
        (
            "this",
            json!({"wave":{"type":"minecraft:conditional","on_true":3,"on_false":3,
            "condition":{"type":"minecraft:inverted","term":{"type":"minecraft:int_value_check",
                "value":{"type":"minecraft:score"},"test":0}}}}),
            false,
        ),
        (
            "this",
            json!({"wave":{"type":"minecraft:number_dispatcher","default":3,"cases":[{
            "value":3,"condition":{"type":"minecraft:all_of","terms":[{"type":"minecraft:float_value_check",
                "value":1,"test":{"max":{"type":"minecraft:storage"}}}]}}]}}),
            false,
        ),
        // Nothing dealt the damage.
        ("attacker", json!({}), false),
    ] {
        let condition =
            json!({"type": "minecraft:entity_scores", "entity": entity, "scores": scores});
        assert_eq!(drops(condition, &params), expected, "{entity} {scores}");
    }
}
