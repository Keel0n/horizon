//! Client-side local player movement, reached by mods through [`ClientHost`].
use crate::*;

/// Local player collision-aware movement for client mods.
#[horizon_mod_api_macros::host_area]
pub trait ClientMotionClientHost {
    /// Side: client.
    /// For a client mod: moves the local player by `delta` (in blocks) through ordinary
    /// collision resolution (`Entity.move(MoverType.SELF, delta)`), keeping the player's
    /// usual collision scan, step height, ground, velocity, and movement-history effects
    /// (fall distance is updated when `applyEffectsFromBlocks` runs, as in vanilla 26.4).
    /// Returns the actual displacement made.
    ///
    /// Typically called from the local player's client-side `player_tick_pre` before the
    /// player's own movement. Sends no network packet: the normal position report carries
    /// the result, and the server-only `entity_move` hook does not fire.
    ///
    /// Returns `Ok(None)` without moving when there is no local player, when the player is
    /// dead, sleeping, or riding, or when any component of `delta` is non-finite or outside
    /// `[-64.0, 64.0]` (inclusive). Refuses with `LevelWriteError::Unavailable` outside the
    /// world phase.
    #[access(WorldOnly)]
    fn move_local_player_by(
        &mut self,
        _delta: [f64; 3],
    ) -> Result<Option<[f64; 3]>, LevelWriteError>;
    /// Side: client.
    /// How many blocks the local player has fallen (`Entity.fallDistance`), as this client
    /// counts it; the server keeps its own count, which is the one that hurts. None outside a
    /// logged-in client world. It reads this window's player and sends nothing.
    #[access(ClientSetup)]
    fn local_fall_distance(&self) -> Option<f64>;
    /// Side: client.
    /// Forgets how far the local player has fallen on this client (`Entity.resetFallDistance`),
    /// for a mod that catches the player on something the game doesn't know. Sends nothing: the
    /// server's own count is reset with `PlayerRef::hold_up` or `entity_reset_fall_distance`
    /// there. False outside a logged-in client world.
    #[access(WorldOnly)]
    fn reset_local_fall_distance(&mut self) -> bool;
}
