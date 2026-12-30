//! The biomes' attribute maps, once for every environment that has equal ones: each dimension
//! reads the same biome files, and only packs make them differ.
use horizon_world::environment_attributes::AttributeMap;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError, Weak},
};

type BiomeMaps = HashMap<String, AttributeMap>;
/// The maps in use. This keeps none of them alive.
static LIVE: Mutex<Vec<Weak<BiomeMaps>>> = Mutex::new(Vec::new());

/// The maps in use that equal `maps`, else `maps` itself.
pub(super) fn share(maps: BiomeMaps) -> Arc<BiomeMaps> {
    let same = |kept: &Arc<BiomeMaps>| {
        kept.len() == maps.len()
            && kept
                .iter()
                .all(|(id, map)| maps.get(id).is_some_and(|other| map.same_entries(other)))
    };
    let mut live = LIVE.lock().unwrap_or_else(PoisonError::into_inner);
    live.retain(|kept| kept.strong_count() > 0);
    if let Some(kept) = live.iter().filter_map(Weak::upgrade).find(same) {
        return kept;
    }
    let maps = Arc::new(maps);
    live.push(Arc::downgrade(&maps));
    maps
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_world::environment_attributes::{Entry, Value, attribute};

    fn maps(density: f32) -> BiomeMaps {
        let attribute = attribute("visual/fog_start_distance").unwrap();
        let map = AttributeMap::from_entries([(attribute, Entry::Override(Value::Float(density)))]);
        HashMap::from([("test:shared_maps".to_owned(), map)])
    }

    #[test]
    fn only_maps_equal_to_the_bit_are_shared() {
        let overworld = share(maps(0.0));
        assert!(Arc::ptr_eq(&overworld, &share(maps(0.0))));
        for other in [-0.0, f32::from_bits(1)] {
            let nether = share(maps(other));
            assert!(!Arc::ptr_eq(&overworld, &nether));
            assert!(nether["test:shared_maps"].same_entries(&maps(other)["test:shared_maps"]));
        }
        let mut longer = maps(0.0);
        longer.insert("test:another".to_owned(), AttributeMap::default());
        assert!(!Arc::ptr_eq(&overworld, &share(longer)));
    }
}
