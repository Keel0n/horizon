//! NeoForge's `neoforge:block_transform_appenders`
//! (`NeoForgeDataMaps.BLOCK_TRANSFORM_APPENDERS`): transforms a pack adds to a
//! `minecraft:block_transformer` entry. A value is a bare list of
//! `BlockTransformData` entries, appended to that transformer's own list.
//! Files merge by appending lists. Each entry binds through the registry's
//! own reader, so its provider, faces, sound, particle, loot and damage all
//! count. Unlike `neoforge:transformables`, a tag key expands to that tag's
//! transformer ids, and the entry's predicates decide which clicked blocks
//! match.
use super::Game;
use super::native_data_maps::{DataMapType, DataMaps, MapValues};
use horizon_client::block_transform::BlockTransformAppenders;
use horizon_client::lan::data::world::Definitions;
use horizon_client_core::identifier::parse_identifier;
use horizon_world::registry::BlockRegistry;
use mod_api::{DataMapMerger, DataMapSync};
use serde_json::Value;
use std::collections::HashMap;

const ID: &str = "neoforge:block_transform_appenders";
const REGISTRY: &str = "minecraft:block_transformer";

/// The map's type where a file gives it values; none otherwise, so a world without one syncs
/// nothing more to its clients.
pub(crate) fn map_type(overlay: &horizon_world::loot::PackOverlay<'_>) -> Option<DataMapType> {
    overlay
        .files
        .iter()
        .any(|(path, _)| path == "data_maps/neoforge:block_transformer/block_transform_appenders")
        .then(|| {
            DataMapType::new(ID, REGISTRY)
                .merger(DataMapMerger::ListAppend)
                .sync(DataMapSync::Optional)
        })
}

/// The named state providers a transform may point to.
fn providers(files: Option<&Definitions>) -> HashMap<&str, &Value> {
    files
        .into_iter()
        .flat_map(|files| files.entries("worldgen/block_state_provider"))
        .collect()
}

/// Bind one entry. Failures name the transformer; the caller keeps siblings.
fn bind_entry(
    bound: &mut BlockTransformAppenders,
    registry: &BlockRegistry,
    providers: &HashMap<&str, &Value>,
    transformer: &str,
    data: &Value,
    known_sound: impl Fn(&str) -> bool,
    warn: bool,
) -> bool {
    let sound = data["sound"].as_str().and_then(parse_identifier);
    // JSON-to-tag conversion alone does not enforce network NBT limits (a
    // retained string past 65,535 modified UTF-8 bytes, say): check the wire
    // encoding here so one unencodable entry is left out instead of failing
    // the whole staged snapshot at publication. The aggregate snapshot limit
    // stays an atomic refusal there.
    let tag = super::data_map_json::to_tag(data);
    let result = if tag.is_err() {
        Err("a null or an oversized number".to_owned())
    } else if tag.is_ok_and(|tag| {
        horizon_core::nbt::write_network(&tag, horizon_core::nbt::Limits::network()).is_err()
    }) {
        Err("cannot be sent to clients (network NBT limits)".to_owned())
    } else if let Some(sound) = sound.filter(|sound| !known_sound(sound)) {
        Err(format!("unknown sound_event {sound}"))
    } else {
        bound.insert(registry, providers, transformer, data)
    };
    if let Err(why) = &result {
        if warn {
            log::warn!("Horizon: the server's {ID}: {transformer}: {why}: left out");
        } else {
            log::error!("Horizon: {ID}: {transformer}: {why}: left out");
        }
    }
    result.is_ok()
}

impl DataMaps {
    /// Bind the loaded map. An entry that doesn't bind, plays a sound the game
    /// lacks or can't be sent to clients is taken out with an error; the
    /// others stay. A value that is not a list is left out with an error.
    /// An empty list is valid and appends nothing.
    pub(crate) fn bind_block_transform_appenders(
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
        let bound = &mut self.block_transform_appenders;
        values.retain(|transformer, value| {
            let Some(entries) = value.as_array_mut() else {
                log::error!(
                    "Horizon: {ID}: {transformer}: expected a list of block transforms: left out"
                );
                return false;
            };
            entries.retain(|data| {
                bind_entry(
                    bound,
                    registry,
                    &providers,
                    transformer,
                    data,
                    &known_sound,
                    false,
                )
            });
            true
        });
        self
    }

    /// Bind the map a server sent, for the use a client predicts.
    pub(super) fn bind_synced_block_transform_appenders(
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
        for (transformer, value) in values {
            let value = horizon_client::scoreboard::tag_to_json(value);
            let Some(entries) = value.as_array() else {
                log::warn!(
                    "Horizon: the server's {ID}: {transformer}: expected a list of block transforms: left out"
                );
                continue;
            };
            for data in entries {
                bind_entry(
                    &mut self.block_transform_appenders,
                    registry,
                    &providers,
                    transformer,
                    data,
                    |_| true,
                    true,
                );
            }
        }
    }
}

impl Game<'_> {
    /// The appender transforms data packs add to the world's transformers:
    /// this world's, or those the server sent.
    pub(in crate::game) fn block_transform_appenders(&self) -> Option<&BlockTransformAppenders> {
        let maps = match &self.remote {
            Some(remote) => remote.data_maps.as_ref(),
            None => self.world_tables.as_ref().map(|tables| &tables.data_maps),
        };
        maps.map(|maps| &maps.block_transform_appenders)
    }
}
