//! `player_hide_messages` and `player_hidden_messages`: the server lines a player asked not to be sent.
use super::Game;
use horizon_client::lan::SystemLine;
use mod_api::{PlayerMessageKind, PlayerRef};

impl Game<'_> {
    /// Stops the server sending `player` the lines of `kinds` (replacing what was set): the hubs
    /// of every region read it by UUID. False, changing nothing, for a stale or offline player, or no
    /// server list.
    pub(super) fn player_hide_messages(
        &mut self,
        player: PlayerRef,
        kinds: &[PlayerMessageKind],
    ) -> bool {
        let Some(uuid) = self.message_player_uuid(player) else {
            return false;
        };
        let Some(host) = self.lan.as_ref() else {
            return false;
        };
        let mut mask = 0;
        for kind in kinds {
            let line = match kind {
                PlayerMessageKind::Join => SystemLine::Join,
                PlayerMessageKind::Leave => SystemLine::Leave,
                PlayerMessageKind::Death => SystemLine::Death,
                PlayerMessageKind::Advancement => SystemLine::Advancement,
                PlayerMessageKind::Whisper => SystemLine::Whisper,
                _ => return false,
            };
            mask |= line.bit();
        }
        host.hub.lan.shared.set_hidden_lines(uuid, mask);
        true
    }

    /// The kinds `player_hide_messages` set; the outer None is a stale or offline player, or no server list.
    pub(super) fn player_hidden_messages(
        &self,
        player: PlayerRef,
    ) -> Option<Vec<PlayerMessageKind>> {
        let uuid = self.message_player_uuid(player)?;
        let host = self.lan.as_ref()?;
        let mask = host.hub.lan.shared.hidden_lines_of(uuid);
        Some(
            SystemLine::ALL
                .into_iter()
                .filter(|line| mask & line.bit() != 0)
                .map(|line| match line {
                    SystemLine::Join => PlayerMessageKind::Join,
                    SystemLine::Leave => PlayerMessageKind::Leave,
                    SystemLine::Death => PlayerMessageKind::Death,
                    SystemLine::Advancement => PlayerMessageKind::Advancement,
                    SystemLine::Whisper => PlayerMessageKind::Whisper,
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::native_guest_turn_tests::with_guests;
    use mod_api::PlayerMessageKind::{Death, Join};

    /// What `player_hide_messages` sets reads back for that player only.
    #[test]
    #[ignore = "daily"]
    fn hidden_messages_read_back_for_that_player_only() {
        with_guests(|game| {
            let a = game.player(12).unwrap();
            let b = game.player(13).unwrap();
            assert_eq!(game.player_hidden_messages(a), Some(vec![]));
            assert!(game.player_hide_messages(a, &[Death, Join]));
            assert_eq!(game.player_hidden_messages(a), Some(vec![Join, Death]));
            assert_eq!(game.player_hidden_messages(b), Some(vec![]));
            assert!(game.player_hide_messages(a, &[]));
            assert_eq!(game.player_hidden_messages(a), Some(vec![]));
        });
    }
}
