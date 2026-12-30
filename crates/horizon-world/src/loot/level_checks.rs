//! `TimeCheck` and `WeatherCheck`: the loot conditions that ask the level's
//! clocks and weather, shared by both loot engines and the predicate view.
use super::LootPlace;
use crate::dimension_type::DimensionFacts;
use serde_json::Value;
use std::{borrow::Cow, collections::HashMap};

/// An id with its namespace.
fn full(id: &str) -> Cow<'_, str> {
    if id.starts_with(':') {
        format!("minecraft{id}").into()
    } else if id.contains(':') {
        id.into()
    } else {
        format!("minecraft:{id}").into()
    }
}

/// The definition a provider reference leads to: a string names one, which may
/// name another. `None` for an unknown name or a loop.
fn definition<'a>(mut v: &'a Value, named: &'a HashMap<String, Value>) -> Option<&'a Value> {
    for _ in 0..16 {
        let Some(id) = v.as_str() else {
            return Some(v);
        };
        v = named.get(&*full(id))?;
    }
    None
}

/// An int provider that needs no loot context: a number, a constant or the
/// name of one. `None` for the others.
pub fn constant_int(v: &Value, named: &HashMap<String, Value>) -> Option<i32> {
    let mut v = definition(v, named)?;
    if v["type"]
        .as_str()
        .is_some_and(|kind| full(kind) == "minecraft:constant")
    {
        v = &v["value"];
    }
    v.as_i64().and_then(|n| i32::try_from(n).ok())
}

/// `TimeCheck.test`: `total` ticks of the condition's clock, modulo `period`
/// when it has one, inside `value` (a provider, or `min` and `max`). `number`
/// reads a bound's provider; one it cannot read fails the check.
pub fn time_check(c: &Value, total: i64, number: &mut dyn FnMut(&Value) -> Option<i32>) -> bool {
    let time = match c["period"].as_i64() {
        Some(period) => match total.checked_rem(period) {
            Some(time) => time,
            None => return false,
        },
        None => total,
    } as i32;
    let range = &c["value"];
    if range.is_number() || range.is_string() || range.get("type").is_some() {
        return number(range) == Some(time);
    }
    let mut bound = |key: &str, holds: fn(i32, i32) -> bool| {
        range[key].is_null() || number(&range[key]).is_some_and(|bound| holds(time, bound))
    };
    range.is_object()
        && bound("min", |time, min| time >= min)
        && bound("max", |time, max| time <= max)
}

/// `WeatherCheck.test`: a field left out asks for nothing.
pub fn weather_check(c: &Value, raining: bool, thundering: bool) -> bool {
    c["raining"].as_bool().is_none_or(|want| want == raining)
        && c["thundering"]
            .as_bool()
            .is_none_or(|want| want == thundering)
}

/// The clock a `time_check` names, with its namespace.
pub fn checked_clock(c: &Value) -> Option<String> {
    Some(full(c["clock"].as_str()?).into_owned())
}

/// Either check against the level a loot roll is in; a roll without one fails.
pub fn evaluate_level_check(
    c: &Value,
    place: Option<&LootPlace>,
    number: &mut dyn FnMut(&Value) -> Option<i32>,
) -> bool {
    let Some(level) = place.and_then(|place| place.level.as_ref()) else {
        return false;
    };
    if c["type"].as_str().map(full).as_deref() == Some("minecraft:weather_check") {
        return weather_check(c, level.raining, level.thundering);
    }
    let Some(clock) = checked_clock(c) else {
        return false;
    };
    // A clock a level's type holds keeps its time; one the world has not met is at 0.
    let total = DimensionFacts::fixed_time_of_clock(&clock)
        .or_else(|| {
            let (_, total) = level.clocks.iter().find(|(name, _)| *name == clock)?;
            Some(*total)
        })
        .unwrap_or(0);
    time_check(c, total, &mut |v| {
        constant_int(v, &level.int_providers)
            .or_else(|| number(definition(v, &level.int_providers)?))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loot::LootLevel;
    use serde_json::json;

    fn holds(c: Value, level: Option<LootLevel>) -> bool {
        let place = LootPlace {
            level,
            ..LootPlace::default()
        };
        evaluate_level_check(&c, Some(&place), &mut |v| v.as_i64().map(|n| n as i32))
    }

    #[test]
    fn time_checks_read_their_own_clock_and_wrap_at_the_period() {
        // Day 3 at 14000: night. The other clock stands at 5.
        let level = || {
            Some(LootLevel {
                clocks: vec![
                    ("minecraft:overworld".into(), 3 * 24000 + 14000),
                    ("test:other".into(), 5),
                ],
                ..LootLevel::default()
            })
        };
        let check = |clock: &str, period: Value, value: Value| json!({"type": "minecraft:time_check", "clock": clock, "period": period, "value": value});
        let night = json!({"min": 13000, "max": 23000});
        assert!(holds(
            check("minecraft:overworld", json!(24000), night.clone()),
            level()
        ));
        assert!(holds(
            check("overworld", json!(24000), json!(14000)),
            level()
        ));
        assert!(!holds(
            check("overworld", json!(24000), json!({"max": 13999})),
            level()
        ));
        assert!(!holds(
            check("overworld", json!(24000), json!({"min": 14001})),
            level()
        ));
        assert!(holds(
            check(":overworld", json!(24000), json!(14000)),
            level()
        ));
        // Without a period the days count on.
        assert!(!holds(
            check("overworld", json!(null), night.clone()),
            level()
        ));
        assert!(holds(
            check("overworld", json!(null), json!(86000)),
            level()
        ));
        assert!(holds(check("test:other", json!(null), json!(5)), level()));
        assert!(
            !holds(check("overworld", json!(24000), night), None),
            "no level"
        );
    }

    #[test]
    fn time_checks_take_named_and_constant_providers() {
        let level = |time: i64| {
            let named = json!({
                "test:start": {"type": "minecraft:constant", "value": 13000},
                "test:alias": "test:start",
                "test:loop": "test:loop",
            });
            Some(LootLevel {
                clocks: vec![("minecraft:overworld".into(), time)],
                int_providers: std::sync::Arc::new(
                    named.as_object().unwrap().clone().into_iter().collect(),
                ),
                ..LootLevel::default()
            })
        };
        let check = |value: Value| json!({"type": "minecraft:time_check", "clock": "overworld", "value": value});
        for exact in [
            json!("test:start"),
            json!("test:alias"),
            json!({"type": "minecraft:constant", "value": 13000}),
        ] {
            assert!(holds(check(exact.clone()), level(13000)), "{exact}");
            assert!(!holds(check(exact.clone()), level(12999)), "{exact}");
            let from = json!({"min": exact});
            assert!(holds(check(from.clone()), level(20000)), "{from}");
            assert!(!holds(check(from.clone()), level(12999)), "{from}");
        }
        // An unknown name or a loop is no 0.
        for missing in ["test:missing", "test:loop"] {
            assert!(!holds(check(json!(missing)), level(0)), "{missing}");
            assert!(
                !holds(check(json!({"min": missing})), level(0)),
                "{missing}"
            );
        }
    }

    #[test]
    fn weather_checks_compare_only_the_fields_they_give() {
        let rain = || {
            Some(LootLevel {
                raining: true,
                ..LootLevel::default()
            })
        };
        let check = |fields: Value| {
            let mut c = fields;
            c["type"] = "minecraft:weather_check".into();
            c
        };
        assert!(holds(check(json!({})), rain()));
        assert!(holds(check(json!({"raining": true})), rain()));
        assert!(holds(
            check(json!({"raining": true, "thundering": false})),
            rain()
        ));
        assert!(!holds(check(json!({"raining": false})), rain()));
        assert!(!holds(check(json!({"thundering": true})), rain()));
        assert!(!holds(check(json!({"raining": true})), None), "no level");
        // The type may leave its namespace out.
        assert!(holds(
            json!({"type": "weather_check", "raining": true}),
            rain()
        ));
    }
}
