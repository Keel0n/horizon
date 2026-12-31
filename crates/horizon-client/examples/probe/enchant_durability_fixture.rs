//! Rust side of tools/test_enchant_durability_parity.py: `Enchantments` value
//! effects for the `minecraft:item_damage` (Unbreaking) and
//! `minecraft:repair_with_xp` (Mending) components on one stack per case, and the
//! `match_tool` requirements of the enchantments the `#enchantments` line defines.
use horizon_client::{
    enchant::{EffectContext, Enchantments},
    item_data::{StackData, stack_from_hover},
    items::{ItemStack, Items},
};
use horizon_core::random::LegacyRandom;
use horizon_world::loot::{LootData, PackOverlay};
use serde_json::Value;
use std::{collections::BTreeMap, fs, io::Write, path::Path, sync::Arc};

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = crate::args().collect();
    let input = fs::read_to_string(args.get(1).ok_or("missing INPUT")?)?;
    let root = input
        .lines()
        .find_map(|line| line.strip_prefix("#resources "))
        .map(Path::new)
        .ok_or("no #resources line")?;
    let defaults = horizon_world::item_defaults::read(root)?;
    let defined: BTreeMap<String, Value> = input
        .lines()
        .find_map(|line| line.strip_prefix("#enchantments "))
        .map(serde_json::from_str)
        .ok_or("no #enchantments line")??;
    let enchantments = Enchantments::load(root, &defaults)?
        .with_entries(defined.iter().map(|(id, value)| (id.as_str(), value)))?
        .ok_or("no enchantment defined")?;
    let items = Items::catalog(root, &PackOverlay::NONE, &defaults)?;
    // Held here: `items` keeps only a weak reference.
    let loot = Arc::new(LootData::load(root, &PackOverlay::NONE, &defaults)?);
    items.set_loot_data(&loot);
    let out = fs::File::create(args.get(2).ok_or("missing OUTPUT")?)?;
    let mut out = std::io::BufWriter::new(out);
    for line in input.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let case: Value = serde_json::from_str(line)?;
        if let Some(id) = case["enchantment"].as_str() {
            let tool = stack_from_hover(&case["stack"]).ok_or("a stack does not decode")?;
            let value = requirement_value(&enchantments, &items, id, tool, &case["mode"]);
            writeln!(out, "{value}")?;
            continue;
        }
        let item = case["item"].as_str().unwrap();
        let level = case["level"].as_u64().unwrap() as u32;
        let component = if case["mode"] == "unbreaking" {
            "minecraft:item_damage"
        } else {
            "minecraft:repair_with_xp"
        };
        let mut extra = StackData::default();
        extra.enchantments = vec![(
            component_enchantment(case["mode"].as_str().unwrap()).into(),
            level,
        )];
        let stack = ItemStack {
            stack_id: horizon_core::provenance::StackId::NONE,
            item: item.into(),
            count: 1,
            damage: case["damage"].as_u64().unwrap() as u32,
            extra: Some(std::sync::Arc::new(extra)),
        };
        let ctx = EffectContext {
            tool: Some(&stack),
            items: Some(&items),
            ..Default::default()
        };
        let mut random = LegacyRandom::new(case["seed"].as_i64().unwrap());
        let value = enchantments.modify_value(
            Some(&stack),
            component,
            &ctx,
            &mut random,
            case["amount"].as_i64().unwrap() as f32,
        );
        let value = if case["mode"] == "mending" {
            value.max(0.0)
        } else {
            value
        };
        writeln!(out, "{}", value as i64)?;
    }
    Ok(())
}

/// One of four effects that see an item, whose enchantment `id` requires something of `tool`.
fn requirement_value(
    enchantments: &Enchantments,
    items: &Items,
    id: &str,
    mut tool: ItemStack,
    mode: &Value,
) -> i64 {
    let mode = mode.as_str().unwrap();
    let mut random = LegacyRandom::new(0);
    let mut weapon = ItemStack::new("minecraft:bow", 1);
    weapon.data_mut().enchantments.push((id.into(), 1));
    if mode == "ammo_use" {
        return enchantments
            .process_ammo_use(&weapon, &tool, items, &mut random, 1)
            .into();
    }
    let piercing = mode == "projectile_piercing";
    if !piercing {
        tool.data_mut().enchantments.push((id.into(), 1));
    }
    let ctx = EffectContext {
        tool: Some(&tool),
        items: Some(items),
        ..Default::default()
    };
    enchantments.modify_value(
        Some(if piercing { &weapon } else { &tool }),
        &format!("minecraft:{mode}"),
        &ctx,
        &mut random,
        if piercing { 0.0 } else { 1.0 },
    ) as i64
}

fn component_enchantment(mode: &str) -> &'static str {
    if mode == "unbreaking" {
        "minecraft:unbreaking"
    } else {
        "minecraft:mending"
    }
}
