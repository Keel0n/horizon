//! A definition's `effects` with every id in full. A pack may leave `minecraft:` out of an id
//! (`Identifier.parse`), and what reads the effects compares whole ones.
use horizon_core::identifier::full;
use serde_json::Value;

/// `effects` with the ids of its components, of the kinds of effects, requirements and numbers
/// in them, and of the attributes, entity types and damage tags they name in full.
pub fn effects(effects: &Value) -> Value {
    match effects {
        Value::Object(components) => components
            .iter()
            .map(|(component, value)| (full(component).into_owned(), node(value)))
            .collect(),
        _ => effects.clone(),
    }
}

/// An effect, a requirement, a number, or a list of them. One of a mod's kind is the mod's to
/// read, so it stays as it is written.
fn node(value: &Value) -> Value {
    let fields = match value {
        Value::Object(fields) => fields,
        Value::Array(list) => return list.iter().map(node).collect(),
        _ => return value.clone(),
    };
    let kind = fields
        .get("type")
        .or_else(|| fields.get("condition"))
        .and_then(Value::as_str)
        .map(full);
    let kind = kind.as_deref().unwrap_or("minecraft:");
    if !kind.starts_with("minecraft:") {
        return value.clone();
    }
    fields
        .iter()
        .map(|(key, value)| {
            let value = match (key.as_str(), kind) {
                ("type" | "condition" | "attribute" | "id", _) => named(value),
                ("effect" | "effects" | "requirements" | "term" | "terms", _) => node(value),
                ("amount" | "chance", _) => node(value),
                ("predicate", "minecraft:entity_properties") => entity(value),
                ("predicate", "minecraft:damage_source_properties") => damage_source(value),
                _ => value.clone(),
            };
            (key.clone(), value)
        })
        .collect()
}

/// An id, a `#tag`, or a list of ids.
fn named(value: &Value) -> Value {
    match value {
        Value::String(id) => match id.strip_prefix('#') {
            Some(tag) => format!("#{}", full(tag)).into(),
            None => full(id).into_owned().into(),
        },
        Value::Array(list) => list.iter().map(named).collect(),
        _ => value.clone(),
    }
}

/// `DamageSourcePredicate`.
fn damage_source(predicate: &Value) -> Value {
    let Value::Object(fields) = predicate else {
        return predicate.clone();
    };
    fields
        .iter()
        .map(|(key, value)| {
            let value = match key.as_str() {
                "tags" => node(value),
                "direct_entity" | "source_entity" => entity(value),
                _ => value.clone(),
            };
            (key.clone(), value)
        })
        .collect()
}

/// `EntityPredicate`, whose keys are the ids of its parts.
fn entity(predicate: &Value) -> Value {
    let Value::Object(parts) = predicate else {
        return predicate.clone();
    };
    parts
        .iter()
        .map(|(key, value)| match &*full(key) {
            // The entity type's name before 26.1, which has no id.
            "minecraft:type" => (key.clone(), value.clone()),
            part @ "minecraft:entity_type" => (part.to_owned(), named(value)),
            part => (part.to_owned(), value.clone()),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_name_without_a_namespace_is_minecrafts() {
        let short = json!({
            "damage_protection": [{"effect": {"type": "all_of", "effects": [
                {"type": "add", "value": 4}, {"type": "test:own", "amount": {"type": "linear"}}]},
                "requirements": {"type": "inverted", "term": {"type": "damage_source_properties",
                    "predicate": {"tags": [{"id": "#is_fall", "expected": true}],
                        "source_entity": {"entity_type": ["zombie", "test:ghost"]}}}}}],
            "attributes": [{"id": "test:tall", "attribute": "scale", "operation": "add_value",
                "amount": {"type": "linear", "base": 1, "per_level_above_first": 1}}],
            "test:own": {"type": "test:own", "id": "plain"}
        });
        let long = json!({
            "minecraft:damage_protection": [{"effect": {"type": "minecraft:all_of", "effects": [
                {"type": "minecraft:add", "value": 4},
                {"type": "test:own", "amount": {"type": "linear"}}]},
                "requirements": {"type": "minecraft:inverted",
                    "term": {"type": "minecraft:damage_source_properties",
                    "predicate": {"tags": [{"id": "#minecraft:is_fall", "expected": true}],
                        "source_entity": {
                            "minecraft:entity_type": ["minecraft:zombie", "test:ghost"]}}}}}],
            "minecraft:attributes": [{"id": "test:tall", "attribute": "minecraft:scale",
                "operation": "add_value",
                "amount": {"type": "minecraft:linear", "base": 1, "per_level_above_first": 1}}],
            "test:own": {"type": "test:own", "id": "plain"}
        });
        assert_eq!(effects(&short), long);
        assert_eq!(effects(&long), long);
    }
}
