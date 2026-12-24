//! The known packs of configuration: which of the server's packs the client names, and the
//! registry entries it then fills from its own copy of them.
use crate::lan::data::world::Refused;
use horizon_core::nbt::Tag;
use horizon_protocol::{
    packets::configuration as cfg,
    registry::{Dynamic, tag_number, to_flag},
};
use horizon_world::environment_attributes::{Kind, attribute};
use std::path::Path;

/// `KnownPacksManager.trySelectingPacks`: the packs of the server's list the
/// client has too. Horizon carries vanilla's core pack (the prepared
/// resources' `data/`), so it names that one when the server offers it, and
/// the server leaves that pack's entries' data out (`fill_known_entries`).
pub(super) fn select_known_packs(offered: Vec<cfg::KnownPack>) -> Vec<cfg::KnownPack> {
    let (namespace, id, version) = crate::lan::data::CORE_PACK;
    offered
        .into_iter()
        .filter(|p| p.namespace == namespace && p.id == id && p.version == version)
        .collect()
}

/// The values of environment attributes, in a timeline's tracks and the `attributes` of dimension
/// types and biomes, in the tag their type reads: vanilla takes a number or a boolean from any
/// numeric tag, while ours tell a byte (a boolean) from the rest.
pub(super) fn type_attribute_values(r: &mut cfg::RegistryData) {
    if r.registry.starts_with("minecraft:") {
        for data in r.entries.iter_mut().filter_map(|e| e.data.as_mut()) {
            type_values(data, None);
        }
    }
}

fn type_values(tag: &mut Tag, kind: Option<Kind>) {
    match tag {
        Tag::Compound(map) => {
            for (key, value) in map {
                let key = key.to_string_lossy();
                let kind = match key.as_str() {
                    // A keyframe's time, whatever its attribute.
                    "ticks" => Some(Kind::Float),
                    _ => attribute(&key).map(|a| a.kind).or(kind),
                };
                type_values(value, kind);
            }
        }
        Tag::List(items) => items.iter_mut().for_each(|item| type_values(item, kind)),
        _ => match kind {
            Some(Kind::Boolean | Kind::TriState) => to_flag(tag),
            Some(Kind::Float | Kind::AngleDegrees | Kind::RgbColor | Kind::ArgbColor) => {
                if let (Tag::Byte(_), Some(v)) = (&*tag, tag_number(tag)) {
                    *tag = Tag::Int(v as i32);
                }
            }
            Some(Kind::Other) | None => {}
        },
    }
}

fn valid_resource_segment(s: &str, allow_slash: bool) -> bool {
    !s.is_empty()
        && !s.starts_with('/')
        && !s.ends_with('/')
        && !s.contains("//")
        && s.split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
        && s.bytes().all(|b| {
            b.is_ascii_lowercase()
                || b.is_ascii_digit()
                || matches!(b, b'_' | b'-' | b'.')
                || (allow_slash && b == b'/')
        })
}

/// The registries whose entries may give way to the client's own (`with_own_entry`): what the sky
/// and a tool's predicted use look like, which the server corrects. Dimension, damage and chat
/// types and the rest must be the server's own, or the client reads its packets wrong.
const OWN_ENTRIES: &[&str] = &["timeline", "block_transformer"];

/// `registries` with the client's own copy of the entry `error` refuses, in its place, so every id
/// and tag stays the server's; and the registry. None when that is not what failed, for a registry
/// not in `OWN_ENTRIES`, or when the client has no other copy.
///
/// For a server of an older version: vanilla's client of that version names the core pack and
/// never reads the data such a server sends, so a limbo can send broken data that only Horizon,
/// whose pack is another version's, reads.
pub fn with_own_entry(
    registries: &Dynamic,
    error: &(dyn std::error::Error + 'static),
    resources: &Path,
) -> Option<(&'static str, Dynamic)> {
    let refused = error.downcast_ref::<Refused>()?;
    if !OWN_ENTRIES.contains(&refused.kind) {
        return None;
    }
    let mut own = cfg::RegistryData {
        registry: format!("minecraft:{}", refused.kind),
        entries: vec![cfg::RegistryEntry {
            id: refused.id.clone(),
            data: None,
        }],
    };
    fill_known_entries(&mut own, resources);
    let data = own.entries.pop()?.data?;
    let entries = registries.registries.get(&own.registry)?;
    let index = entries.iter().position(|(id, _)| *id == refused.id)?;
    if entries[index].1.as_ref() == Some(&data) {
        return None;
    }
    let mut registries = registries.clone();
    registries.registries.get_mut(&own.registry)?[index].1 = Some(data);
    // `try_add` counts its charge again.
    registries.counted = false;
    Some((refused.kind, registries))
}

/// `RegistryDataCollector`: an entry of a pack both sides know comes without
/// its data, which the client reads from its own copy of the pack
/// (`data/<namespace>/<registry path>/<path>.json`, `Registries.elementsDirPath`).
pub(super) fn fill_known_entries(r: &mut cfg::RegistryData, resources: &Path) {
    let (registry_ns, registry_path) = r
        .registry
        .split_once(':')
        .unwrap_or(("minecraft", r.registry.as_str()));
    if !valid_resource_segment(registry_ns, false) || !valid_resource_segment(registry_path, true) {
        return;
    }
    let dir = if registry_ns == "minecraft" {
        registry_path.to_owned()
    } else {
        format!("{registry_ns}/{registry_path}")
    };
    for entry in r.entries.iter_mut().filter(|e| e.data.is_none()) {
        let (ns, path) = entry
            .id
            .split_once(':')
            .unwrap_or(("minecraft", entry.id.as_str()));
        if !valid_resource_segment(ns, false) || !valid_resource_segment(path, true) {
            continue;
        }
        let file = resources
            .join("data")
            .join(ns)
            .join(&dir)
            .join(format!("{path}.json"));
        let json = std::fs::read(&file)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
        if let Some(json) = json {
            entry.data = Some(crate::lan::data::json_to_nbt(&json));
        }
    }
}
