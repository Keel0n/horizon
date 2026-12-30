//! Invalid recipes of content mods. Vanilla refuses a load that holds one, which stays right for a
//! world's packs. A player can't repair a mod, so a mod's file is left out alone, before any table
//! reads the pack files: the crafting tables, the stations, the book and the network copy agree.
use super::{Ingredient, Items, mod_kinds};
use crate::Result;
use horizon_items::recipe_sources::{CheckedRecipes, check_files, source_path};
use horizon_world::loot::PackOverlay;
use serde_json::Value;
use std::collections::BTreeMap;

/// One parsed recipe file as the registry load checks it, without firing any mod's recipe hook.
pub fn check_file(name: &str, file: &Value, items: &Items) -> std::result::Result<(), String> {
    let Some(kind) = file["type"].as_str() else {
        return Err(format!(
            "recipe {}: missing serializer type",
            source_path(name)
        ));
    };
    mod_kinds::recipe_type(name, kind)?;
    if kind.starts_with("minecraft:") {
        Ingredient::validate_recipe(file, items, name)?;
    }
    Ok(())
}

/// The mods' recipe files a load leaves out, by their `recipe/<ns>:<path>` key.
#[derive(Default)]
pub struct SkippedRecipes(BTreeMap<String, usize>);

impl SkippedRecipes {
    /// Checks the recipe files of `overlay` that `from_mod` says `content` (the content mods' data)
    /// supplies, and logs each invalid one with its mod.
    pub fn find(
        root: &std::path::Path,
        overlay: &PackOverlay,
        items: &Items,
        owner: impl Fn(&str, &str) -> Option<String>,
        from_mod: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::check(root, overlay, items, owner, from_mod, None)
    }

    /// Optionally keep the accepted files for initial recipe discovery.
    pub fn check(
        root: &std::path::Path,
        overlay: &PackOverlay,
        items: &Items,
        owner: impl Fn(&str, &str) -> Option<String>,
        from_mod: impl Fn(&str) -> bool,
        checked: Option<&mut CheckedRecipes>,
    ) -> Result<Self> {
        let invalid = check_files(
            root,
            overlay,
            from_mod,
            |id, file| check_file(id, file, items),
            checked,
        )?;
        Ok(Self(
            invalid
                .into_iter()
                .map(|(id, reason)| {
                    let path = source_path(&id);
                    let owner = owner(&id, &path);
                    let owner = owner.as_deref().unwrap_or("(unknown)");
                    horizon_mod_package::skipped_data::report(owner, &path, &reason);
                    (format!("recipe/{id}"), 1)
                })
                .collect(),
        ))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    pub fn record(&mut self, pass: Self) {
        for (key, count) in pass.0 {
            *self.0.entry(key).or_default() += count;
        }
    }

    pub fn count(&self, key: &str) -> usize {
        self.0.get(key).copied().unwrap_or_default()
    }

    /// Remove the invalid versions from the top of the stack.
    pub fn retain(&self, key: &str, versions: &mut Vec<Vec<u8>>) -> bool {
        versions.truncate(versions.len().saturating_sub(self.count(key)));
        !versions.is_empty()
    }
}
