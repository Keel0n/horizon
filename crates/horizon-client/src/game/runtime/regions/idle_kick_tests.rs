//! `player-idle-timeout` in a region: its own tick kicks its own players.
use super::tests::with_worker_region;
use super::*;
use horizon_client::server::user_lists::{BanList, IpBanList, OpList, WhiteList};
use std::sync::Mutex;

/// `ServerGamePacketListenerImpl.tick`: a player idle for longer than the minutes set is kicked; one who acted
/// exactly that long ago is not. `/setidletimeout 0` stops it.
#[test]
#[ignore = "daily"]
fn a_region_kicks_its_own_idle_players() {
    with_worker_region(Dim::Overworld, |game, _| {
        let dir = std::env::temp_dir().join(format!("region-idle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lists = Arc::new(Mutex::new(crate::game::dedicated::Lists {
            ops: OpList::new(dir.join("ops.json")),
            white: WhiteList::new(dir.join("whitelist.json")),
            bans: BanList::new(dir.join("banned-players.json")),
            ip_bans: IpBanList::new(dir.join("banned-ips.json")),
            use_whitelist: false,
            enforce_whitelist: false,
            op_level: 4,
            player_idle_timeout: 0,
            stop: false,
            autosave: true,
            whitelist_bypass: Vec::new(),
        }));
        game.server_lists = Some(Arc::clone(&lists));
        // Two minutes of ticks: at the end of the next tick player 12 has been idle for 2401, player 13 for 2400.
        let hub = &mut game.lan.as_mut().unwrap().hub;
        hub.ticks = 10_000;
        hub.update_guest(12, |g| g.last_action_tick = 10_001 - 2401);
        hub.update_guest(13, |g| g.last_action_tick = 10_001 - 2400);
        let gone = |game: &Game<'_>| {
            [12, 13].map(|conn| {
                let guest = game.lan.as_ref().unwrap().hub.guest(conn);
                guest.is_none_or(|g| !g.left_reason.is_empty())
            })
        };

        game.tick_region_phases().unwrap();
        assert_eq!(gone(game), [false, false], "no timeout is set");

        game.lan.as_mut().unwrap().hub.ticks = 10_000;
        // As `/setidletimeout` does it.
        game.set_player_idle_timeout(&lists, 2);
        game.tick_region_phases().unwrap();
        assert_eq!(gone(game), [true, false]);
        game.tick_region_phases().unwrap();
        assert_eq!(gone(game), [true, true], "a tick later the other one too");
        let _ = std::fs::remove_dir_all(dir);
    });
}
