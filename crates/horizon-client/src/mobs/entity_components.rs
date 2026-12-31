//! What a mob answers as an item's data components (`Entity.get`), which the `components` of an
//! entity predicate compares.
use super::{
    Mob, Species,
    finalize::{sound_name, variant_component},
    pack_variants::qualified,
    render::DYE_NAMES,
    villager_types,
};
use crate::entity_nbt::TROPICAL_PATTERNS;

/// The components `Wolf.get`, `Sheep.get`, `Villager.get` and the others answer: their ids and
/// values.
pub fn reported(m: &Mob) -> Vec<(&'static str, String)> {
    let species = m.species();
    let mut out: Vec<_> = variant_component(m).into_iter().collect();
    let sound = match species {
        Species::Wolf => Some("minecraft:wolf/sound_variant"),
        Species::Cat => Some("minecraft:cat/sound_variant"),
        Species::Pig => Some("minecraft:pig/sound_variant"),
        Species::Cow => Some("minecraft:cow/sound_variant"),
        Species::Chicken => Some("minecraft:chicken/sound_variant"),
        _ => None,
    };
    if let Some(id) = sound {
        let index = m.extra.sound_variant;
        let name = index.and_then(|i| sound_name(species, i));
        out.push((id, qualified(name.unwrap_or("classic"))));
    }
    let dye = |color: u8| DYE_NAMES[usize::from(color) & 15].to_owned();
    match species {
        Species::Wolf => out.push(("minecraft:wolf/collar", dye(m.extra.color))),
        Species::Cat => out.push(("minecraft:cat/collar", dye(m.extra.color))),
        Species::Sheep => out.push(("minecraft:sheep/color", dye(m.extra.color))),
        Species::Shulker => {
            // `Shulker.getColor`: none from 16 up, and `DyeColor.byId` makes a negative one white.
            let color = m.extra.color as i8;
            if color < 16 {
                out.push(("minecraft:shulker/color", dye(color.max(0) as u8)));
            }
        }
        Species::TropicalFish => {
            let pattern = TROPICAL_PATTERNS.get(usize::from(m.extra.variant));
            let pattern = (*pattern.unwrap_or(&"kob")).to_owned();
            let [base, color] = [m.extra.variant2, m.extra.variant3].map(dye);
            out.push(("minecraft:tropical_fish/pattern", pattern));
            out.push(("minecraft:tropical_fish/base_color", base));
            out.push(("minecraft:tropical_fish/pattern_color", color));
        }
        Species::Villager | Species::ZombieVillager => {
            let kind = villager_types::type_id(m).to_owned();
            out.push(("minecraft:villager/variant", kind));
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::geometry::Vec3;
    use std::sync::Arc;

    fn mob(species: Species) -> Mob {
        let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
        kind.species = species;
        Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0)
    }

    /// The values `Entity.get` gave on vanilla 26.4.1's classes, which
    /// `tools/command_exec_groups/predicate_mob_components.py` reads with predicates.
    #[test]
    fn a_mob_reports_its_colours_sound_and_type() {
        let has = |m: &Mob, wanted: &[(&str, &str)]| {
            let all = reported(m);
            for &(id, value) in wanted {
                let found: Vec<_> = all.iter().filter(|(k, _)| *k == id).collect();
                assert_eq!(found.len(), 1, "{id}: {all:?}");
                assert_eq!(found[0].1, value, "{id}");
            }
        };
        let mut wolf = mob(Species::Wolf);
        wolf.extra.color = 11;
        wolf.extra.sound_variant = Some(6);
        has(
            &wolf,
            &[
                ("minecraft:wolf/collar", "blue"),
                ("minecraft:wolf/sound_variant", "minecraft:sad"),
            ],
        );
        let mut cat = mob(Species::Cat);
        cat.extra.color = 14;
        cat.extra.sound_variant = Some(1);
        has(
            &cat,
            &[
                ("minecraft:cat/collar", "red"),
                ("minecraft:cat/sound_variant", "minecraft:royal"),
            ],
        );
        for (species, id) in [
            (Species::Pig, "minecraft:pig/sound_variant"),
            (Species::Cow, "minecraft:cow/sound_variant"),
            (Species::Chicken, "minecraft:chicken/sound_variant"),
        ] {
            has(&mob(species), &[(id, "minecraft:classic")]);
        }
        let mut sheep = mob(Species::Sheep);
        sheep.extra.color = 14;
        has(&sheep, &[("minecraft:sheep/color", "red")]);
        let mut fish = mob(Species::TropicalFish);
        fish.extra.variant = 7;
        fish.extra.variant2 = 1;
        fish.extra.variant3 = 7;
        has(
            &fish,
            &[
                ("minecraft:tropical_fish/pattern", "stripey"),
                ("minecraft:tropical_fish/base_color", "orange"),
                ("minecraft:tropical_fish/pattern_color", "gray"),
            ],
        );
        for species in [Species::Villager, Species::ZombieVillager] {
            let mut villager = mob(species);
            villager.extra.variant = 1;
            has(
                &villager,
                &[("minecraft:villager/variant", "minecraft:desert")],
            );
            villager_types::set_type(&mut villager, "example:cave");
            has(&villager, &[("minecraft:villager/variant", "example:cave")]);
        }
        let mut shulker = mob(Species::Shulker);
        // 255 is the saved byte -1.
        for (color, name) in [(14, Some("red")), (16, None), (255, Some("white"))] {
            shulker.extra.color = color;
            let found = reported(&shulker);
            let wanted = name.map(|name| ("minecraft:shulker/color", name.to_owned()));
            assert_eq!(found, Vec::from_iter(wanted));
        }
        assert!(reported(&mob(Species::Zombie)).is_empty());
    }
}
