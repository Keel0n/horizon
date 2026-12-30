//! The `powder_snow_walkable` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// Edit whether `entity` can walk on powder snow at `pos`. The first listener gets the
    /// vanilla answer (walkable entity type or leather boots), later listeners get the previous
    /// answer. Falling blocks, placement and the special landing shape after a fall of more than
    /// 2.5 blocks bypass this decision. Walking still requires approaching from above without
    /// descending. Player lift uses the last powder snow contact before movement.
    /// Requires a both-side mod. Use the same rule on both sides, including replayed ticks.
    /// Beyond NeoForge (no counterpart). Diverges from upstream: new hook.
    #[notes = r#"## Powder snow walkability

- **`powder_snow_walkable(context, entity, pos, can_walk)`** edits the answer to
  `PowderSnowBlock.canEntityWalkOnPowderSnow`. A listener can grant snowshoe movement or
  make leather boots sink. The first listener sees whether the entity belongs to
  `#minecraft:powder_snow_walkable_mobs` or wears leather boots. Each subsequent listener
  sees the previous answer. Leave it unchanged when your rule does not apply.
- The hook runs on ordinary player, mob, primed TNT and dropped item movement and
  entity-aware collision queries. Placement, falling blocks and landings after a fall
  greater than 2.5 blocks use their own shapes. A positive answer still requires an entity
  above the surface that is not descending. For player lift, `pos` is the last powder snow
  contact, even if movement has carried the player over an adjacent block.
- Declare `side = "both"`. External clients keep vanilla movement without a matching server
  mod list. Prediction and replay require the same rule on both sides. Use shared inputs
  such as the block position and the incoming answer. The `EntityRef` belongs to the local
  world, so its epoch must not influence the decision. See [The loop context](#the-loop-context)."#]
    #[hook(
        side = "both",
        contract = "listen",
        context = "loop",
        cancellable = false,
        target = "horizon_client_lib::motion::native_powder_snow_walkable",
        neoforge = "none (vanilla PowderSnowBlock.canEntityWalkOnPowderSnow; NeoForge adds no event or extension for it)"
    )]
    fn powder_snow_walkable();
}
