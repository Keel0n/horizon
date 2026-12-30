//! The `local_player_moved` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// The local player made its own move for this tick, and the server has not been told of
    /// it yet: the place to correct a player who stands on something the game doesn't know as a
    /// block or an entity (a turning platform, a train). This tick's position report carries what
    /// `move_local_player_by` and `set_local_player_on_ground` leave; `player_tick_post` runs
    /// after that report. `set_local_player_velocity` works here too, for the next tick's move:
    /// the report has no velocity.
    /// `local_is_on_ground`, `local_fall_distance` and the position read what the move left.
    ///
    /// Fires once a tick, after the moving blocks pushed the player and just before
    /// `LocalPlayer.sendChanges`, also while the player rides (it then sits where its vehicle
    /// is), sleeps or is dead, when `move_local_player_by` refuses. Not while the client still
    /// loads the level. `player` is the local player. Listen only.
    #[hook(side = "client", contract = "listen")]
    fn local_player_moved(player: PlayerRef);
}
