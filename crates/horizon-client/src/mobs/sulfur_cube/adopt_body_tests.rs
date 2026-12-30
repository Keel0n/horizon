use super::*;
use crate::mobs::{Mob, Species};
use horizon_world::attributes::entity::{Catalog, EntityAttributes};
use std::sync::Arc;

const KR: &str = "minecraft:knockback_resistance";
const FRICTION: &str = "minecraft:friction_modifier";
const AIR: &str = "minecraft:air_drag_modifier";

pub(crate) fn cube(body: Option<&str>) -> Mob {
    test_archetype_items();
    let bits = |v: f64| format!("{:016x}", v.to_bits());
    let attribute = |id: &str, default: f64, min: f64, max: f64| serde_json::json!({"id": id, "default": bits(default), "min": bits(min), "max": bits(max), "syncable": id != KR});
    let catalog = Arc::new(
        Catalog::from_json(&serde_json::json!({
            "data_version": horizon_world::DATA_VERSION,
            "attributes": [
                attribute(KR, 0.0, -2.0, 1.0),
                attribute("minecraft:explosion_knockback_resistance", 0.0, 0.0, 1.0),
                attribute("minecraft:bounciness", 0.0, 0.0, 1.0),
                attribute(FRICTION, 1.0, 0.0, 2048.0),
                attribute(AIR, 1.0, 0.0, 2048.0),
            ],
            "entities": {"minecraft:sulfur_cube": {
                KR: bits(0.0),
                "minecraft:explosion_knockback_resistance": bits(0.0),
                "minecraft:bounciness": bits(0.0),
                FRICTION: bits(1.0),
                AIR: bits(1.0),
            }}
        }))
        .unwrap(),
    );
    let mut kind = (*crate::mobs::sensor_scan_tests::kind()).clone();
    kind.species = Species::SulfurCube;
    kind.id = "minecraft:sulfur_cube".into();
    let mut m = Mob::new(1, Arc::new(kind), Vec3::ZERO, 0.0);
    m.extra.set_body(body.map(Into::into));
    m.extra.armor_attributes = Some(Box::new(catalog.create("minecraft:sulfur_cube").unwrap()));
    m
}
fn map(m: &mut Mob) -> &mut EntityAttributes {
    m.extra.armor_attributes.as_deref_mut().unwrap()
}
fn value(m: &mut Mob, attribute: &str) -> f64 {
    let map = map(m);
    let key = map.catalog().id(attribute).unwrap();
    map.value(key).unwrap()
}
fn permanent(m: &mut Mob, attribute: &str) -> Vec<(String, f64)> {
    let map = map(m);
    let key = map.catalog().id(attribute).unwrap();
    map.instance(key)
        .map(|i| {
            i.permanent_modifiers()
                .iter()
                .map(|x| (x.id().to_string(), x.amount()))
                .collect()
        })
        .unwrap_or_default()
}
fn modifier(m: &mut Mob, attribute: &str, id: &str) -> Option<f64> {
    let map = map(m);
    let key = map.catalog().id(attribute).unwrap();
    map.modifier_value(key, id).ok()
}

#[test]
fn a_body_change_swaps_the_archetype_modifiers_and_its_ids_shadow_then_drop_a_permanent_one() {
    let mut m = cube(Some("minecraft:tnt"));
    // A permanent modifier with the explosive archetype's own id, before adoption.
    let key = map(&mut m).catalog().id(KR).unwrap();
    let permanent_one = Modifier::new(
        "minecraft:explosive_add_knockback_resistance",
        0.25,
        Operation::AddValue,
    )
    .unwrap();
    map(&mut m).edit(key, |i, o| i.add_permanent(permanent_one, o).unwrap());
    assert_eq!(value(&mut m, KR), 0.25);

    adopt_body(&mut m);
    // addOrUpdateTransientModifier: the archetype's -1 shadows the permanent
    // 0.25, which stays saved.
    assert_eq!(value(&mut m, KR), -1.0);
    assert_eq!(
        permanent(&mut m, KR),
        [(
            "minecraft:explosive_add_knockback_resistance".to_string(),
            0.25
        )]
    );
    assert_eq!(value(&mut m, FRICTION), 1.0 + -0.699999988079071);
    // Nothing changes without a new body.
    adopt_body(&mut m);
    assert_eq!(value(&mut m, KR), -1.0);

    m.extra.set_body(Some("minecraft:magma_block".into()));
    adopt_body(&mut m);
    // removeModifier drops the transient and the permanent entry of that id.
    assert_eq!(permanent(&mut m, KR), []);
    assert_eq!(
        modifier(
            &mut m,
            FRICTION,
            "minecraft:explosive_mul_friction_modifier"
        ),
        None
    );
    assert_eq!(
        modifier(&mut m, AIR, "minecraft:hot_mul_air_drag_modifier"),
        Some(-0.8999999985098839)
    );
    assert_eq!(value(&mut m, KR), -1.0);

    m.extra.set_body(None);
    adopt_body(&mut m);
    assert_eq!(
        modifier(&mut m, AIR, "minecraft:hot_mul_air_drag_modifier"),
        None
    );
    for (attribute, default) in [
        (KR, 0.0),
        (FRICTION, 1.0),
        (AIR, 1.0),
        ("minecraft:bounciness", 0.0),
    ] {
        assert_eq!(value(&mut m, attribute), default, "{attribute}");
    }
}

#[test]
fn the_modifier_amounts_are_the_archetype_floats_widened() {
    let by_name = |n: &str| ARCHETYPES.iter().find(|a| a.name == n).unwrap();
    // sulfur_cube_archetype/slow_bouncy.json and high_resistance.json.
    let slow_bouncy = attribute_modifiers(by_name("slow_bouncy"));
    assert_eq!(
        slow_bouncy[0].1,
        "minecraft:slow_bouncy_add_knockback_resistance"
    );
    assert_eq!(slow_bouncy[0].2, 0.4000000059604645);
    let high = attribute_modifiers(by_name("high_resistance"));
    assert_eq!(high[0].2, 0.699999988079071);
    assert_eq!(high[1].2, 0.699999988079071);
}

#[test]
fn a_cube_without_a_map_or_of_another_species_adopts_nothing() {
    let mut m = cube(Some("minecraft:tnt"));
    m.extra.armor_attributes = None;
    adopt_body(&mut m);
    assert_eq!(m.extra.adopted_body, None);
    let mut other = cube(Some("minecraft:tnt"));
    Arc::make_mut(&mut other.kind).species = Species::Slime;
    adopt_body(&mut other);
    assert_eq!(value(&mut other, KR), 0.0);
}

/// `SulfurCube.knockback` reads `getAttributeValue(KNOCKBACK_RESISTANCE)`
/// on the cube's map: the archetype transient beside a permanent
/// modifier (a save's or `/attribute`'s), each scaling the launch by
/// `1 - resistance`, not the archetype amount alone.
#[test]
fn a_permanent_knockback_modifier_scales_the_launch_beside_the_archetype() {
    fn launched(permanent: f64) -> Vec3 {
        let mut m = cube(Some("minecraft:tnt"));
        if permanent != 0.0 {
            let key = map(&mut m).catalog().id(KR).unwrap();
            let modifier = Modifier::new(
                "minecraft:test_permanent_knockback_resistance",
                permanent,
                Operation::AddValue,
            )
            .unwrap();
            map(&mut m).edit(key, |i, o| i.add_permanent(modifier, o).unwrap());
        }
        adopt_body(&mut m);
        assert!(super::knockback(
            &mut m,
            (1.0, 0.0),
            Some([1.0, 0.0, 0.0]),
            4.0,
            None,
        ));
        m.velocity
    }
    let plain = launched(0.0);
    let raised = launched(0.25);
    // Explosive archetype resistance -1 beside the permanent +0.25:
    // -0.75 against -1, so every component scales by 1.75/2.
    for (got, want) in [raised.x, raised.y, raised.z]
        .iter()
        .zip([plain.x, plain.y, plain.z])
    {
        assert!(
            (got - want * 0.875).abs() < 1e-6,
            "{got} against {want} * 0.875"
        );
    }
    assert!(plain.length_squared() > 0.0, "the launch moved the cube");
}

/// A reloaded cube's fresh map (created from the type's defaults on its
/// first tick) is seeded from what the load restored — knockback
/// resistance's permanent modifier from the finalize store beside the
/// archetype transient, another archetype attribute from its loaded
/// entry — instead of losing both at the reload.
#[test]
fn a_reloaded_cubes_map_keeps_its_saved_permanent_modifiers() {
    use horizon_core::nbt::Tag;
    let mut m = cube(Some("minecraft:tnt"));
    crate::mobs::finalize::add_modifier(
        &mut m,
        crate::mobs::finalize::Attr::KnockbackResistance,
        "minecraft:test_permanent_knockback_resistance",
        0.25,
        crate::mobs::finalize::Op::AddValue,
    );
    let saved = Tag::List(vec![Tag::compound([
        ("id", Tag::String("minecraft:friction_modifier".into())),
        ("base", Tag::Double(2.0f64.to_bits())),
        (
            "modifiers",
            Tag::List(vec![Tag::compound([
                ("id", Tag::String("minecraft:test_friction".into())),
                ("amount", Tag::Double(0.5f64.to_bits())),
                ("operation", Tag::String("add_value".into())),
            ])]),
        ),
    ])]);
    m.extra.live.load(Some(&saved), |_| true);
    let catalog = map(&mut m).catalog().clone();
    let mut fresh = catalog.create("minecraft:sulfur_cube").unwrap();
    seed_saved_attributes(&mut fresh, &m);
    m.extra.armor_attributes = Some(Box::new(fresh));
    assert_eq!(value(&mut m, FRICTION), 2.5, "the saved friction entry");
    adopt_body(&mut m);
    assert_eq!(
        super::knockback_resistance(&m),
        -0.75,
        "explosive -1 beside the saved permanent +0.25, as before the reload"
    );
}
