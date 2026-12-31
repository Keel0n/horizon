use super::Game;

impl Game<'_> {
    /// The local player's move for this tick is made and the server not told yet. What a mod
    /// moves here (`move_local_player_by`) steps and splashes as the tick's own move does.
    pub(in crate::game) fn observe_local_player_moved(&mut self) {
        if !mod_api::__private::enabled_listened(mod_api::HookId::LocalPlayerMoved) {
            return;
        }
        let Some(player) = self.local_player() else {
            return;
        };
        let before = self.player.as_ref().map(|p| p.position);
        self.native_local_player_moved(mod_api::__private::LocalPlayerMovedCall { player });
        let riding = self.riding.is_some();
        let Some(player) = &mut self.player else {
            return;
        };
        let events = std::mem::take(&mut player.events);
        // Player.tick's bound, which the tick applied before the mod's move.
        if !riding {
            player.position.x = player.position.x.clamp(-2.9999999E7, 2.9999999E7);
            player.position.z = player.position.z.clamp(-2.9999999E7, 2.9999999E7);
        }
        let moved = before != Some(player.position);
        self.play_remote_motion_events(events);
        if moved {
            self.seat_own_passengers();
        }
    }

    pub(in crate::game) fn native_local_player_moved(
        &mut self,
        call: mod_api::__private::LocalPlayerMovedCall,
    ) {
        self.fire_local_player_moved(call);
    }
}
