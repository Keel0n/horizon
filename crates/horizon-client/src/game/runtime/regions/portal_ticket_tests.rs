//! A portal's ticket (`PORTAL`, #27808) goes with the ground it is on, from game to game.
use super::tests::{region_of_two_far_players, spare_game};
use super::*;
use horizon_client::ticket_levels::PortalTicket;

/// The chunk and remaining ticks of each `PORTAL` ticket in `tickets`, by chunk.
fn sorted(tickets: &[PortalTicket]) -> Vec<((i32, i32), i64)> {
    let mut all: Vec<_> = tickets.iter().map(|t| (t.chunk, t.ticks_left)).collect();
    all.sort_unstable();
    all
}

fn held(game: &Game<'_>) -> Vec<((i32, i32), i64)> {
    sorted(game.tickets.portal_tickets())
}

fn count_down(game: &mut Game<'_>, ticks: usize) {
    for _ in 0..ticks {
        game.tickets.tick_portal(|_| true);
    }
}

/// A split takes the ticket on its ground along, a merge and a landing bring it back, each time with the ticks it
/// has left, and nobody keeps a copy.
#[test]
#[ignore = "daily"]
fn a_portals_ticket_follows_its_ground_through_a_split_a_merge_and_a_landing() {
    crate::game::region_teleport_tests::on_server_stack(|| {
        region_of_two_far_players(|a, spare, shared, spares| {
            let mut server = spare_game(a);
            server.dim = a.dim;
            a.tickets.add_portal((0, 0));
            a.tickets.add_portal((300, 0));
            count_down(a, 10);

            spares.give(spare);
            let mut born = a.region_topology().born.into_iter().next().unwrap();
            // The server's settings before its first tick bring no ticket of ground elsewhere.
            let mut other = spare_game(a);
            other.tickets.add_portal((600, 0));
            born.game.copy_tick_settings_from(&other);
            assert_eq!(held(a), [((0, 0), 290)], "the region that split");
            assert_eq!(held(&born.game), [((300, 0), 290)], "the new region");

            count_down(&mut born.game, 5);
            let link = a.regions.link.clone().unwrap();
            shared.map.reassign(born.id, link.id);
            a.absorb_region(&mut born.game);
            assert_eq!(held(a), [((0, 0), 290), ((300, 0), 285)], "after the merge");
            assert_eq!(held(&born.game), [], "the region that ended");

            let chunks = chunks_of(a);
            server.take_region_back(a, &chunks);
            assert_eq!(
                held(&server),
                [((0, 0), 290), ((300, 0), 285)],
                "after the landing"
            );
            assert_eq!(held(a), [], "the region that landed");
        });
    });
}

/// The server's ticket on ground a region owns goes to that region, which alone counts it down; the one on ground
/// no region owns stays. The server's save has both, whether the region is in its tick or not.
#[test]
#[ignore = "daily"]
fn the_servers_portal_ticket_goes_to_the_region_on_its_ground_and_is_saved() {
    crate::game::region_teleport_tests::on_server_stack(|| {
        region_of_two_far_players(|server, mut region, shared, _| {
            let world = tempfile::tempdir().unwrap();
            server.save = Arc::new(horizon_client::save::SaveDir::new(
                world.path().to_path_buf(),
                horizon_client::save::LevelShape::OVERWORLD,
            ));
            let link = server.regions.link.take().unwrap();
            let id = link.id;
            server.regions.worker = false;
            region.dim = server.dim;
            region.save = Arc::clone(&server.save);
            region.regions.worker = true;
            region.regions.link = Some(link);
            region.regions.area = std::mem::take(&mut server.regions.area);
            region.lan = Some(server.lan.as_ref().unwrap().region_shell());
            server.tickets.add_portal((300, 0));
            server.tickets.add_portal((900, 0));

            let set = ResidentSet {
                games: vec![Slot::new(region, id)],
                lent: Arc::default(),
                shared,
            };
            let set = server.resident_turn(set, true).unwrap();
            assert_eq!(held(server), [((900, 0), 300)], "the server's own");
            server.regions.resident.insert(server.dim, set);
            // The chunk is not loaded there, so the ticket waits with all its ticks.
            let both = [((300, 0), 300), ((900, 0), 300)];
            server.save_chunk_tickets().unwrap();
            assert_eq!(sorted(&server.save.load_portal_tickets()), both, "ticking");

            let set = server.regions.resident.get_mut(&server.dim).unwrap();
            assert_eq!(set.games[0].home(None), Ok(true));
            let region = set.games[0].game.as_deref().unwrap();
            assert_eq!(held(region), [((300, 0), 300)], "the region's");
            server.save_chunk_tickets().unwrap();
            assert_eq!(sorted(&server.save.load_portal_tickets()), both, "at rest");

            // One more on that ground, which waits for the region's next turn: saved as one, the longer.
            server.tickets.add_portal((300, 0));
            count_down(server, 10);
            let both = [((300, 0), 300), ((900, 0), 290)];
            server.save_chunk_tickets().unwrap();
            assert_eq!(sorted(&server.save.load_portal_tickets()), both, "twice");
        });
    });
}
