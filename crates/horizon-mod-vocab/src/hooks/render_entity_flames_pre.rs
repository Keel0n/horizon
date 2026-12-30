//! The `render_entity_flames_pre` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// Before the flames on a burning entity are drawn, each time they are: every frame for each
    /// burning mob, armor stand and player (and a charged blaze) in view, this window's own player
    /// in third person, and each burning dropped item, arrow, trident and thrown item. The
    /// inventory's preview of this window's player asks on its own, so with the inventory open in
    /// third person the same player is asked twice a frame; answer both the same way. `id` is
    /// the entity's, `kind` its type (`minecraft:zombie`, `minecraft:player`). Set `canceled` to
    /// leave its flames out this frame, as a Java mod does by setting the render state's
    /// `displayFireAnimation` to false. Only the flames go: the entity and its shadow are drawn as
    /// before, and it keeps burning.
    ///
    /// Cancelling `render_living_pre` or `render_player_pre` keeps an entity's flames, so a mod
    /// that draws an entity its own way without them cancels both. The fire over the screen in
    /// first person is `extract_block_screen_effect`'s. With no listener nothing changes.
    /// Client-side.
    #[hook(
        side = "client",
        contract = "cancel",
        out = "canceled",
        neoforge = "none (a Java mod sets EntityRenderState.displayFireAnimation to false)"
    )]
    fn render_entity_flames_pre();
}
