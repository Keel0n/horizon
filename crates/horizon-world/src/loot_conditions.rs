use super::*;
/// A kind's overlay files over what the resource root provided: the top
/// pack's file for each id replaces the rest (`SimpleJsonResourceReloadListener`
/// sees one resource per id).
pub(super) fn overlay_map(overlay: &PackOverlay, kind: &str, out: &mut HashMap<String, Value>) {
    overlay_files(overlay, kind, out);
    out.retain(|id, value| overlay.conditions.allows_id(value, kind, id));
}

/// [`overlay_map`] for the recipes, whose load conditions may ask about the load's items and item
/// tags. Without them such a condition counts as unknown, and the recipe load refuses the world.
pub(super) fn overlay_recipes(
    overlay: &PackOverlay,
    items: &HashMap<String, ItemFacts>,
    tags: &loot_tags::Bound,
    out: &mut HashMap<String, Value>,
) {
    struct LoadedItems<'a>(&'a HashMap<String, ItemFacts>, &'a loot_tags::Bound);
    impl crate::conditions::ItemFacts for LoadedItems<'_> {
        fn item_exists(&self, id: &str) -> Option<bool> {
            Some(self.0.contains_key(id))
        }
        fn item_tag_empty(&self, tag: &str) -> Option<bool> {
            let mut members = loot_tags::members(self.1, "item", tag);
            Some(!members.any(|id| self.0.contains_key(id)))
        }
    }
    overlay_files(overlay, "recipe", out);
    let facts = LoadedItems(items, tags);
    out.retain(|id, value| {
        let conditions = overlay.conditions;
        conditions.allows_id_with_items(value, "recipe", id, Some(&facts))
    });
}

fn overlay_files(overlay: &PackOverlay, kind: &str, out: &mut HashMap<String, Value>) {
    for (id, files) in overlay.kind(kind) {
        let Ok(v) = serde_json::from_slice::<Value>(PackOverlay::top(files)) else {
            continue;
        };
        out.insert(id.to_owned(), v);
    }
}
