//! The `player_death_message` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// `player_death_message` is asked for the message of a server player's death
    /// (`ServerPlayer.die`), once the message is built and only when it would be sent
    /// (`show_death_messages` on). `player` is the dying player; `source` and `weapon`
    /// are the killing blow, as `living_death` has them. `message` holds the text the chat and the
    /// player's death screen get: replace it, or set it to `None` to say nothing, which leaves the
    /// death screen's message empty. A text over 32 KiB as compact JSON is ignored, and the one the
    /// mod was given stays. Every mod is asked in order. Server and host.
    #[hook(
        side = "server",
        contract = "collect",
        out = "message",
        collect_validator = "crate::text::death_message::limit_death_message",
        neoforge = "none (NeoForge has no such event; Bukkit's PlayerDeathEvent.deathMessage)"
    )]
    fn player_death_message();
}
