//! NeoForge's `neoforge:transformables` (`NeoForgeDataMaps.TRANSFORMABLES`): transforms a block
//! adds to the `minecraft:block_transformer` entries an axe, a hoe, a shovel or a mod's own tool
//! uses. A value is `{"transformer": id, "transform_data": {...}}` or
//! `{"transformers": {id: {...}}}`, and files merge by transformer. `transform_data` binds through
//! the registry's own reader, so its provider, faces, sound, particle, loot and damage all count.
//! An entry applies to the block it is attached to and no other, whatever its provider matches:
//! the data map asks the same of its files.
use super::Game;
use super::native_data_maps::{DataMapType, DataMaps, MapValues};
use horizon_client::block_transform::Transformables;
use horizon_client::lan::data::world::Definitions;
use horizon_client_core::identifier::parse_identifier;
use horizon_world::registry::BlockRegistry;
use mod_api::{DataMapMerger, DataMapRemover, DataMapSync};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};

const ID: &str = "neoforge:transformables";
const REGISTRY: &str = "minecraft:block";

/// The map's type where a file gives it values; none otherwise, so a world without one syncs
/// nothing more to its clients.
pub(crate) fn map_type(overlay: &horizon_world::loot::PackOverlay<'_>) -> Option<DataMapType> {
    overlay
        .files
        .iter()
        .any(|(path, _)| path == "data_maps/neoforge:block/transformables")
        .then(|| {
            DataMapType::new(ID, REGISTRY)
                .merger(DataMapMerger::ObjectMerge)
                .remover(DataMapRemover::ObjectKeys)
                .sync(DataMapSync::Optional)
        })
}

pub(super) fn is_map(ty: &DataMapType) -> bool {
    ty.id == ID && ty.registry == REGISTRY
}

/// `Transformable.CODEC`: both forms as `{transformer id: transform_data}`.
fn split(value: &Value) -> Result<Value, String> {
    let id = |raw: &str| parse_identifier(raw).ok_or_else(|| format!("invalid transformer {raw}"));
    if let (Some(raw), Some(data)) = (value["transformer"].as_str(), value.get("transform_data")) {
        return Ok(Value::Object(Map::from_iter([(id(raw)?, data.clone())])));
    }
    let transformers = value["transformers"]
        .as_object()
        .ok_or("expected transformer and transform_data, or transformers")?;
    transformers
        .iter()
        .map(|(raw, data)| Ok((id(raw)?, data.clone())))
        .collect::<Result<Map<_, _>, String>>()
        .map(Value::Object)
}

/// One file with its values split by transformer, so the generic merge and removal work on them.
/// Entries that name a tag or don't have the map's form are left out, each with an error.
pub(super) fn split_file(file: &mut Value, path: &str) {
    const NO_TAGS: &str = "a transformable belongs to one block, not to a tag";
    let refused = |entry: &str, why: &str| log::error!("Horizon: {path}: {entry}: {why}");
    if let Some(values) = file.get_mut("values").and_then(Value::as_object_mut) {
        values.retain(|entry, raw| {
            if entry.starts_with('#') {
                refused(entry, NO_TAGS);
                return false;
            }
            let value = match raw.get("value") {
                Some(_) => &mut raw["value"],
                None => raw,
            };
            match split(value) {
                Ok(split) => *value = split,
                Err(why) => {
                    refused(entry, &why);
                    return false;
                }
            }
            true
        });
    }
    if let Some(removals) = file.get_mut("remove").and_then(Value::as_array_mut) {
        removals.retain_mut(|removal| {
            let entry = removal.as_str().or_else(|| removal["key"].as_str());
            let entry = entry.unwrap_or_default().to_owned();
            if entry.starts_with('#') {
                refused(&entry, NO_TAGS);
                return false;
            }
            let Some(remover) = removal.get_mut("remover") else {
                return true;
            };
            let Some(id) = remover.as_str().and_then(parse_identifier) else {
                refused(&entry, "a remover is a transformer id");
                return false;
            };
            *remover = Value::String(id);
            true
        });
    }
}

/// The merged values in the map's own form, as mods and clients read them.
pub(super) fn join(values: &mut BTreeMap<String, Value>) {
    for value in values.values_mut() {
        *value = Value::Object(Map::from_iter([("transformers".to_owned(), value.take())]));
    }
}

/// The named state providers a transform may point to.
fn providers(files: Option<&Definitions>) -> HashMap<&str, &Value> {
    files
        .into_iter()
        .flat_map(|files| files.entries("worldgen/block_state_provider"))
        .collect()
}

impl DataMaps {
    /// Bind the loaded map. A transform that doesn't bind, plays a sound the game lacks or can't
    /// be sent to clients is taken out of the map with an error; the others stay.
    pub(crate) fn bind_transformables(
        mut self,
        registry: &BlockRegistry,
        files: &Definitions,
        known_sound: impl Fn(&str) -> bool,
    ) -> Self {
        let Some(MapValues::Json(values)) = self
            .maps
            .get_mut(REGISTRY)
            .and_then(|maps| maps.get_mut(ID))
        else {
            return self;
        };
        let providers = providers(Some(files));
        let bound = &mut self.transformables;
        values.retain(|block, value| {
            let Some(transformers) = value["transformers"].as_object_mut() else {
                return false;
            };
            transformers.retain(|id, data| {
                let sound = data["sound"].as_str().and_then(parse_identifier);
                let result = if super::data_map_json::to_tag(data).is_err() {
                    Err("a null or an oversized number".to_owned())
                } else if let Some(sound) = sound.filter(|sound| !known_sound(sound)) {
                    Err(format!("unknown sound_event {sound}"))
                } else {
                    bound.insert(registry, &providers, block, id, data)
                };
                if let Err(why) = &result {
                    log::error!("Horizon: {ID}: {block}, {id}: {why}: left out");
                }
                result.is_ok()
            });
            !transformers.is_empty()
        });
        self
    }

    /// Bind the map a server sent, for the use a client predicts.
    pub(super) fn bind_synced_transformables(
        &mut self,
        registry: &BlockRegistry,
        files: Option<&Definitions>,
    ) {
        let Some(MapValues::Decoded(values)) =
            self.maps.get(REGISTRY).and_then(|maps| maps.get(ID))
        else {
            return;
        };
        let providers = providers(files);
        for (block, value) in values {
            let value = horizon_client::scoreboard::tag_to_json(value);
            for (id, data) in value["transformers"].as_object().into_iter().flatten() {
                let bound = self
                    .transformables
                    .insert(registry, &providers, block, id, data);
                if let Err(why) = bound {
                    log::warn!("Horizon: the server's {ID}: {block}, {id}: {why}: left out");
                }
            }
        }
    }
}

impl Game<'_> {
    /// The transforms data packs add to the world's transformers: this world's, or those the
    /// server sent.
    pub(in crate::game) fn transformables(&self) -> Option<&Transformables> {
        let maps = match &self.remote {
            Some(remote) => remote.data_maps.as_ref(),
            None => self.world_tables.as_ref().map(|tables| &tables.data_maps),
        };
        maps.map(|maps| &maps.transformables)
    }
}
