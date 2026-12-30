//! `matches` of the triggers that test the player and little else.
//! `SimpleCriterionTrigger.trigger` tests `player` for every one of them.
use super::{Entities, EntityView, ItemView, World, conditions, full};
use serde_json::Value;

fn seen_by<'a>(entity: &'a EntityView, me: &EntityView) -> Entities<'a> {
    Entities {
        this: Some(entity),
        origin: me.position,
        tool: None,
        block_pos: None,
    }
}
fn player(c: &Value, me: &EntityView, w: &dyn World) -> bool {
    conditions(&c["player"], &seen_by(me, me), w)
}
/// `BredAnimalsTrigger.TriggerInstance.matches`: the parents in either order,
/// and the child, which an egg layer or a frog does not have.
pub fn bred_animals(
    c: &Value,
    me: &EntityView,
    parents: [&EntityView; 2],
    child: Option<&EntityView>,
    w: &dyn World,
) -> bool {
    let test = |key: &str, e: Option<&EntityView>| {
        c[key].is_null() || e.is_some_and(|e| conditions(&c[key], &seen_by(e, me), w))
    };
    let pair = |a, b| test("parent", Some(a)) && test("partner", Some(b));
    let [a, b] = parents;
    test("child", child) && (pair(a, b) || pair(b, a)) && player(c, me, w)
}
/// `ChangeDimensionTrigger.TriggerInstance.matches`, on whole level ids.
pub fn changed_dimension(c: &Value, me: &EntityView, from: &str, to: &str, w: &dyn World) -> bool {
    let is = |key: &str, id: &str| c[key].as_str().is_none_or(|want| full(want) == id);
    is("from", from) && is("to", to) && player(c, me, w)
}
/// `RecipeUnlockedTrigger.TriggerInstance.matches`, on a whole recipe id. The
/// field is required: without it, or with a malformed entry, nothing matches.
pub fn recipe_unlocked(c: &Value, me: &EntityView, recipe: &str, w: &dyn World) -> bool {
    let named = |id: &Value| id.as_str().is_some_and(|id| full(id) == recipe);
    let listed = match &c["recipes"] {
        Value::Array(list) => list.iter().any(named),
        one => named(one),
    };
    listed && player(c, me, w)
}
/// `matches` of `ItemUsedOnLocationTrigger` and the two block interaction
/// triggers: the player, and `location` at the block's centre with the `tool`.
pub fn used_on_block(
    c: &Value,
    me: &EntityView,
    pos: [i32; 3],
    tool: Option<&ItemView>,
    w: &dyn World,
) -> bool {
    let location = Entities {
        this: Some(me),
        origin: pos.map(|c| f64::from(c) + 0.5),
        tool,
        block_pos: Some(pos),
    };
    conditions(&c["location"], &location, w) && player(c, me, w)
}
