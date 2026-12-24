use super::*;
use std::fs;

fn write(root: &Path, rel: &str, body: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, body).unwrap();
}

fn item_table(item: &str) -> String {
    format!(
        r#"{{"pools":[{{"rolls":1,"entries":[{{"type":"minecraft:item","name":"{item}"}}]}}]}}"#
    )
}

fn ids(stacks: &[LootStack]) -> Vec<&str> {
    stacks.iter().map(|s| s.item.as_str()).collect()
}

fn load_root(tag: &str, files: &[(&str, &str)]) -> (std::path::PathBuf, LootData) {
    let root = std::env::temp_dir().join(format!(
        "horizon-glm-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    write(&root, "items.json", "{}");
    for (rel, body) in files {
        write(&root, rel, body);
    }
    let defaults = crate::item_defaults::read(&root).unwrap();
    let data = LootData::load(&root, &PackOverlay::NONE, &defaults).unwrap();
    (root, data)
}

fn pig_fixture(tag: &str, extra: &[(&str, &str)]) -> (std::path::PathBuf, LootData) {
    let pig = item_table("minecraft:porkchop");
    let ham = item_table("minecraft:cooked_porkchop");
    let mut files = vec![
        ("data/minecraft/loot_table/entities/pig.json", pig.as_str()),
        ("data/test/loot_table/ham.json", ham.as_str()),
        (
            "data/test/loot_modifiers/pig_ham.json",
            r#"{"type":"neoforge:add_table","table":"test:ham"}"#,
        ),
    ];
    files.extend_from_slice(extra);
    load_root(tag, &files)
}

#[test]
fn add_table_on_an_entity_roll_adds_the_item_and_keeps_base_drops() {
    let (root, data) = pig_fixture("entity", &[]);
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(1),
        &EntityLootParams::default(),
    );
    assert_eq!(
        ids(&items),
        ["minecraft:porkchop", "minecraft:cooked_porkchop"]
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn add_table_on_a_chest_roll_adds_the_item() {
    let (root, data) = load_root(
        "chest",
        &[
            (
                "data/minecraft/loot_table/chests/simple_dungeon.json",
                &item_table("minecraft:bone"),
            ),
            (
                "data/test/loot_table/tome.json",
                &item_table("minecraft:book"),
            ),
            (
                "data/test/loot_modifiers/dungeon_tome.json",
                r#"{"type":"neoforge:add_table","table":"test:tome"}"#,
            ),
        ],
    );
    let items = data
        .roll_container_with(
            "minecraft:chests/simple_dungeon",
            &mut LegacyRandom::new(2),
            ContainerLootContext::default(),
        )
        .unwrap();
    assert_eq!(ids(&items), ["minecraft:bone", "minecraft:book"]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn add_table_on_a_fishing_root_roll_adds_the_item() {
    let (root, data) = load_root(
        "fish",
        &[
            (
                "data/minecraft/loot_table/gameplay/fishing.json",
                &item_table("minecraft:cod"),
            ),
            (
                "data/test/loot_table/hook.json",
                &item_table("minecraft:nautilus_shell"),
            ),
            (
                "data/test/loot_modifiers/fishing_shell.json",
                r#"{"type":"neoforge:add_table","table":"test:hook"}"#,
            ),
        ],
    );
    let items = data.roll(
        "minecraft:gameplay/fishing",
        &mut LegacyRandom::new(3),
        0.0,
        None,
        Some(true),
    );
    assert_eq!(ids(&items), ["minecraft:cod", "minecraft:nautilus_shell"]);
    let vault = data.roll_split("minecraft:gameplay/fishing", &mut LegacyRandom::new(3));
    assert_eq!(ids(&vault), ["minecraft:cod", "minecraft:nautilus_shell"]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn modifiers_apply_by_priority_then_id() {
    let tables = ["a", "b", "c", "d"].map(|name| {
        (
            format!("data/test/loot_table/{name}.json"),
            item_table(&format!("minecraft:{name}")),
        )
    });
    let mut files = vec![(
        "data/minecraft/loot_table/entities/pig.json",
        item_table("minecraft:porkchop"),
    )];
    files.extend(
        tables
            .iter()
            .map(|(path, body)| (path.as_str(), body.clone())),
    );
    for (path, table, priority) in [
        (
            "data/test/loot_modifiers/first.json",
            "test:a",
            r#","priority":999"#,
        ),
        ("data/test/loot_modifiers/late.json", "test:b", ""),
        (
            "data/test/loot_modifiers/deep/last.json",
            "test:c",
            r#","priority":1000"#,
        ),
        (
            "data/other/loot_modifiers/z.json",
            "test:d",
            r#","priority":2000"#,
        ),
    ] {
        files.push((
            path,
            format!(r#"{{"type":"neoforge:add_table","table":"{table}"{priority}}}"#),
        ));
    }
    let files: Vec<_> = files
        .iter()
        .map(|(path, body)| (*path, body.as_str()))
        .collect();
    let (root, data) = load_root("order", &files);
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(4),
        &EntityLootParams::default(),
    );
    assert_eq!(
        ids(&items),
        ["porkchop", "d", "c", "b", "a"].map(|name| format!("minecraft:{name}"))
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_nested_table_roll_does_not_retrigger_modifiers() {
    let (root, data) = load_root(
        "nested",
        &[
            (
                "data/minecraft/loot_table/chests/simple_dungeon.json",
                r#"{"pools":[{"rolls":1,"entries":[{"type":"minecraft:loot_table","value":"test:inner"}]}]}"#,
            ),
            (
                "data/test/loot_table/inner.json",
                &item_table("minecraft:bone"),
            ),
            (
                "data/test/loot_table/extra.json",
                &item_table("minecraft:gold_ingot"),
            ),
            (
                "data/test/loot_modifiers/extra.json",
                r#"{"type":"neoforge:add_table","table":"test:extra"}"#,
            ),
        ],
    );
    let items = data
        .roll_container_with(
            "minecraft:chests/simple_dungeon",
            &mut LegacyRandom::new(5),
            ContainerLootContext::default(),
        )
        .unwrap();
    assert_eq!(
        ids(&items)
            .iter()
            .filter(|id| **id == "minecraft:gold_ingot")
            .count(),
        1
    );
    assert!(ids(&items).contains(&"minecraft:bone"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn an_unknown_modifier_type_names_the_file_and_other_modifiers_still_apply() {
    let (root, data) = load_root(
        "unknown",
        &[
            (
                "data/minecraft/loot_table/entities/pig.json",
                &item_table("minecraft:porkchop"),
            ),
            (
                "data/test/loot_table/ham.json",
                &item_table("minecraft:cooked_porkchop"),
            ),
            (
                "data/test/loot_modifiers/bad.json",
                r#"{"type":"neoforge:not_a_real_modifier"}"#,
            ),
            (
                "data/test/loot_modifiers/pig_ham.json",
                r#"{"type":"neoforge:add_table","table":"test:ham"}"#,
            ),
        ],
    );
    assert!(
        data.global_loot_modifiers()
            .errors()
            .iter()
            .any(|e| e.contains("data/test/loot_modifiers/bad.json") && e.contains("unknown type")),
        "{:?}",
        data.global_loot_modifiers().errors()
    );
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(6),
        &EntityLootParams::default(),
    );
    assert_eq!(
        ids(&items),
        ["minecraft:porkchop", "minecraft:cooked_porkchop"]
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_missing_modifier_table_names_the_file_and_other_modifiers_still_apply() {
    let (root, data) = load_root(
        "missing",
        &[
            (
                "data/minecraft/loot_table/entities/pig.json",
                &item_table("minecraft:porkchop"),
            ),
            (
                "data/test/loot_table/ham.json",
                &item_table("minecraft:cooked_porkchop"),
            ),
            (
                "data/test/loot_modifiers/gone.json",
                r#"{"type":"neoforge:add_table","table":"test:does_not_exist"}"#,
            ),
            (
                "data/test/loot_modifiers/pig_ham.json",
                r#"{"type":"neoforge:add_table","table":"test:ham"}"#,
            ),
        ],
    );
    assert!(
        data.global_loot_modifiers()
            .errors()
            .iter()
            .any(|e| e.contains("data/test/loot_modifiers/gone.json")
                && e.contains("does not exist")),
        "{:?}",
        data.global_loot_modifiers().errors()
    );
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(7),
        &EntityLootParams::default(),
    );
    assert_eq!(
        ids(&items),
        ["minecraft:porkchop", "minecraft:cooked_porkchop"]
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn reload_without_the_modifier_pack_stops_additions_and_keeps_base_loot() {
    let (root, data) = pig_fixture("reload", &[]);
    let before = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(8),
        &EntityLootParams::default(),
    );
    assert_eq!(
        ids(&before),
        ["minecraft:porkchop", "minecraft:cooked_porkchop"]
    );
    fs::remove_file(root.join("data/test/loot_modifiers/pig_ham.json")).unwrap();
    let defaults = crate::item_defaults::read(&root).unwrap();
    let reloaded = LootData::load(&root, &PackOverlay::NONE, &defaults).unwrap();
    let after = reloaded.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(8),
        &EntityLootParams::default(),
    );
    assert_eq!(ids(&after), ["minecraft:porkchop"]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_failing_condition_adds_nothing_and_a_matching_condition_adds() {
    let load = |tag: &str, condition: &str| {
        let modifier = format!(
            r#"{{"type":"neoforge:add_table","table":"test:ham","condition":{condition}}}"#
        );
        pig_fixture(tag, &[("data/test/loot_modifiers/pig_ham.json", &modifier)])
    };
    let chance = |chance: f32| format!(r#"{{"type":"minecraft:random_chance","chance":{chance}}}"#);
    for (tag, condition, applies) in [
        ("never", chance(0.0), false),
        ("always", chance(1.0), true),
        ("list", format!("[{},{}]", chance(1.0), chance(0.0)), false),
        ("named", r#""test:sure""#.to_owned(), true),
    ] {
        let (root, _) = load(tag, &condition);
        write(&root, "data/test/predicate/sure.json", &chance(1.0));
        let defaults = crate::item_defaults::read(&root).unwrap();
        let data = LootData::load(&root, &PackOverlay::NONE, &defaults).unwrap();
        let items = data.roll_entity(
            "minecraft:entities/pig",
            &mut LegacyRandom::new(9),
            &EntityLootParams::default(),
        );
        assert_eq!(items.len(), 1 + usize::from(applies), "{condition}");
        let _ = fs::remove_dir_all(root);
    }
}

/// Without a modifier a root roll draws exactly what the table does, and a refused condition
/// draws only its own chance.
#[test]
fn a_roll_without_modifiers_leaves_the_random_where_vanilla_does() {
    let pig = r#"{"pools":[{"rolls":{"type":"minecraft:uniform","min":1,"max":5},"entries":[{"type":"minecraft:item","name":"minecraft:porkchop"}]}]}"#;
    let (root, data) = load_root(
        "rng",
        &[("data/minecraft/loot_table/entities/pig.json", pig)],
    );
    let mut random = LegacyRandom::new(12);
    let mut expected = LegacyRandom::new(12);
    let rolls = 1 + expected.next_int_bound(5).unwrap();
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut random,
        &EntityLootParams::default(),
    );
    assert_eq!(items.len(), rolls as usize);
    assert_eq!(random.next_long(), expected.next_long());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn entity_roll_output_is_the_combined_list_the_loot_drops_hook_receives() {
    let (root, data) = pig_fixture("hook", &[]);
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(10),
        &EntityLootParams::default(),
    );
    // Death loot converts this list and then calls native_loot_drops.
    assert!(ids(&items).contains(&"minecraft:porkchop"));
    assert!(ids(&items).contains(&"minecraft:cooked_porkchop"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn malformed_modifier_json_names_the_file_and_other_modifiers_still_load() {
    let (root, data) = load_root(
        "malformed",
        &[
            (
                "data/minecraft/loot_table/entities/pig.json",
                &item_table("minecraft:porkchop"),
            ),
            (
                "data/test/loot_table/ham.json",
                &item_table("minecraft:cooked_porkchop"),
            ),
            ("data/test/loot_modifiers/broken.json", "{"),
            (
                "data/test/loot_modifiers/pig_ham.json",
                r#"{"type":"neoforge:add_table","table":"test:ham"}"#,
            ),
        ],
    );
    assert!(
        data.global_loot_modifiers()
            .errors()
            .iter()
            .any(|e| e.contains("data/test/loot_modifiers/broken.json")),
        "{:?}",
        data.global_loot_modifiers().errors()
    );
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(11),
        &EntityLootParams::default(),
    );
    assert_eq!(
        ids(&items),
        ["minecraft:porkchop", "minecraft:cooked_porkchop"]
    );
    let _ = fs::remove_dir_all(root);
}

fn abort_table() -> String {
    r#"{"pools":[{"rolls":1,"entries":[{"type":"minecraft:item","name":"minecraft:stone"}]},{"rolls":1,"entries":[{"type":"minecraft:item","name":"minecraft:a","weight":2147483647},{"type":"minecraft:item","name":"minecraft:b","weight":2147483647}]},{"rolls":1,"entries":[{"type":"minecraft:item","name":"minecraft:diamond"}]}]}"#.to_owned()
}

#[test]
fn aborted_base_roll_skips_global_modifiers_and_keeps_rng() {
    let abort = abort_table();
    let (root, data) = load_root(
        "base-abort",
        &[
            (
                "data/minecraft/loot_table/entities/pig.json",
                abort.as_str(),
            ),
            (
                "data/test/loot_table/ham.json",
                &item_table("minecraft:cooked_porkchop"),
            ),
            (
                "data/test/loot_modifiers/pig_ham.json",
                r#"{"type":"neoforge:add_table","condition":{"type":"minecraft:random_chance","chance":1.0},"table":"test:ham"}"#,
            ),
        ],
    );
    let mut rng = LegacyRandom::new(3);
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut rng,
        &EntityLootParams::default(),
    );
    assert_eq!(ids(&items), ["minecraft:stone"]);
    assert_eq!(rng.next_long(), LegacyRandom::new(3).next_long());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn aborted_add_table_keeps_pre_abort_stacks_and_skips_later_modifiers() {
    let abort = abort_table();
    let (root, data) = load_root(
        "mod-abort",
        &[
            (
                "data/minecraft/loot_table/entities/pig.json",
                &item_table("minecraft:porkchop"),
            ),
            ("data/test/loot_table/partial.json", abort.as_str()),
            (
                "data/test/loot_table/later.json",
                &item_table("minecraft:emerald"),
            ),
            (
                "data/test/loot_modifiers/partial.json",
                r#"{"type":"neoforge:add_table","table":"test:partial","priority":1001}"#,
            ),
            (
                "data/test/loot_modifiers/later.json",
                r#"{"type":"neoforge:add_table","condition":{"type":"minecraft:random_chance","chance":1.0},"table":"test:later"}"#,
            ),
        ],
    );
    let mut rng = LegacyRandom::new(3);
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut rng,
        &EntityLootParams::default(),
    );
    assert_eq!(ids(&items), ["minecraft:porkchop", "minecraft:stone"]);
    assert_eq!(rng.next_long(), LegacyRandom::new(3).next_long());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn global_modifier_holder_set_conditions_bind_in_the_published_snapshot() {
    let (root, data) = load_root(
        "bind",
        &[
            ("data/minecraft/worldgen/biome/plains.json", "{}"),
            ("data/minecraft/worldgen/biome/desert.json", "{}"),
            (
                "data/minecraft/loot_table/entities/pig.json",
                &item_table("minecraft:porkchop"),
            ),
            (
                "data/test/loot_table/ham.json",
                &item_table("minecraft:cooked_porkchop"),
            ),
            (
                "data/test/loot_modifiers/pig_ham.json",
                r#"{"type":"neoforge:add_table","condition":{"type":"minecraft:location_check","predicate":{"biomes":{"type":"neoforge:not","value":"minecraft:plains"}}},"table":"test:ham"}"#,
            ),
        ],
    );
    assert_eq!(
        data.global_loot_modifiers().entries()[0]
            .condition
            .as_ref()
            .unwrap()["predicate"]["biomes"],
        serde_json::json!(["minecraft:desert"])
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn invalid_global_modifier_holder_set_names_the_modifier_file() {
    let root = std::env::temp_dir().join(format!(
        "horizon-glm-bad-holder-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    write(&root, "items.json", "{}");
    write(&root, "data/minecraft/worldgen/biome/plains.json", "{}");
    write(
        &root,
        "data/minecraft/loot_table/entities/pig.json",
        &item_table("minecraft:porkchop"),
    );
    write(
        &root,
        "data/test/loot_table/ham.json",
        &item_table("minecraft:cooked_porkchop"),
    );
    write(
        &root,
        "data/test/loot_modifiers/pig_ham.json",
        r#"{"type":"neoforge:add_table","condition":{"type":"minecraft:location_check","predicate":{"biomes":{"type":"neoforge:or","values":42}}},"table":"test:ham"}"#,
    );
    let defaults = crate::item_defaults::read(&root).unwrap();
    let data = LootData::load(&root, &PackOverlay::NONE, &defaults).unwrap();
    let modifiers = data.global_loot_modifiers();
    assert!(modifiers.entries().is_empty());
    assert!(
        modifiers.errors()[0].contains("data/test/loot_modifiers/pig_ham.json"),
        "{:?}",
        modifiers.errors()
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn container_modifier_location_check_sees_the_roll_place() {
    let (root, data) = load_root(
        "place",
        &[
            (
                "data/minecraft/loot_table/chests/simple_dungeon.json",
                &item_table("minecraft:bone"),
            ),
            (
                "data/test/loot_table/tome.json",
                &item_table("minecraft:book"),
            ),
            (
                "data/test/loot_modifiers/dungeon_tome.json",
                r#"{"type":"neoforge:add_table","condition":{"type":"minecraft:location_check","predicate":{"biomes":"minecraft:jungle"}},"table":"test:tome"}"#,
            ),
        ],
    );
    let place = LootPlace {
        origin: Some([0.5, 64.0, 0.5]),
        biome: Some("minecraft:jungle".to_owned()),
        ..LootPlace::default()
    };
    let with_place = data
        .roll_container_with(
            "minecraft:chests/simple_dungeon",
            &mut LegacyRandom::new(2),
            ContainerLootContext {
                place: Some(&place),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(ids(&with_place), ["minecraft:bone", "minecraft:book"]);
    let without = data
        .roll_container_with(
            "minecraft:chests/simple_dungeon",
            &mut LegacyRandom::new(2),
            ContainerLootContext::default(),
        )
        .unwrap();
    assert_eq!(ids(&without), ["minecraft:bone"]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn invalid_overlay_modifier_json_drops_the_lower_definition() {
    let (root, _) = pig_fixture("overlay-bad", &[]);
    let files = [(
        "loot_modifiers/test:pig_ham".to_owned(),
        vec![b"{".to_vec()],
    )];
    let defaults = crate::item_defaults::read(&root).unwrap();
    let data = LootData::load(&root, &PackOverlay::new(&files), &defaults).unwrap();
    assert!(
        data.global_loot_modifiers()
            .errors()
            .iter()
            .any(|e| e.contains("data/test/loot_modifiers/pig_ham.json")),
        "{:?}",
        data.global_loot_modifiers().errors()
    );
    let items = data.roll_entity(
        "minecraft:entities/pig",
        &mut LegacyRandom::new(1),
        &EntityLootParams::default(),
    );
    assert_eq!(ids(&items), ["minecraft:porkchop"]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn files_of_the_old_format_are_refused_with_the_new_one_named() {
    let (root, data) = pig_fixture(
        "old",
        &[
            (
                "data/neoforge/loot_modifiers/global_loot_modifiers.json",
                r#"{"replace":false,"entries":["test:pig_ham"]}"#,
            ),
            (
                "data/test/loot_modifiers/old.json",
                r#"{"type":"neoforge:add_table","table":"test:ham","conditions":[{"type":"minecraft:random_chance","chance":0.0}]}"#,
            ),
        ],
    );
    let modifiers = data.global_loot_modifiers();
    assert_eq!(modifiers.entries().len(), 1);
    for (file, hint) in [
        (
            "neoforge/loot_modifiers/global_loot_modifiers",
            "\"priority\"",
        ),
        ("test/loot_modifiers/old", "\"condition\""),
    ] {
        assert!(
            (modifiers.errors().iter()).any(|e| e.contains(file) && e.contains(hint)),
            "{:?}",
            modifiers.errors()
        );
    }
    let _ = fs::remove_dir_all(root);
}
