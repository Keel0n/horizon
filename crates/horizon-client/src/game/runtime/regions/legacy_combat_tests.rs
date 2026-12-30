//! The server's 1.8.9 combat rule (`[combat] legacy` in `server.toml`) in its regions.
use super::tests::region_of_two_far_players;
use super::*;
use horizon_hooks::server_rules;

/// The damage and the attack strength of guest `conn`'s next hit with a diamond sword, right after another one.
fn quick_hit(game: &mut Game<'_>, conn: u32) -> (f32, f32) {
    game.as_guest(conn, |g| {
        g.inventory[g.selected] = Some(horizon_client::items::ItemStack::new(
            "minecraft:diamond_sword",
            1,
        ));
        let ((damage, strength, _, _), _) =
            g.melee_damage_with_admission("minecraft:cow", true, None);
        (damage, strength)
    })
    .unwrap()
}

/// A region reads the rule at the start of each of its ticks, one that was made after the rule was set too. A
/// diamond sword did 8 in 1.8.9 (1 and the sword's 7) however soon after the last hit; 26.3's does 7 at most.
#[test]
#[ignore = "daily"]
fn hits_in_a_region_follow_the_servers_combat_rule() {
    crate::game::region_teleport_tests::on_server_stack(|| {
        region_of_two_far_players(|a, spare, _, spares| {
            server_rules::set_legacy_combat(false);
            a.tick_region_phases().unwrap();
            assert!(quick_hit(a, 12).0 <= 7.0);

            server_rules::set_legacy_combat(true);
            assert!(quick_hit(a, 12).0 <= 7.0, "from the next tick on");
            a.tick_region_phases().unwrap();
            assert_eq!(quick_hit(a, 12), (8.0, 1.0));

            spares.give(spare);
            let mut born = a.region_topology().born.into_iter().next().unwrap();
            born.game.tick_region_phases().unwrap();
            assert_eq!(quick_hit(&mut born.game, 13), (8.0, 1.0), "a new region");

            server_rules::set_legacy_combat(false);
            a.tick_region_phases().unwrap();
            born.game.tick_region_phases().unwrap();
            assert!(quick_hit(a, 12).0 <= 7.0, "switched off again");
            assert!(quick_hit(&mut born.game, 13).0 <= 7.0, "in every region");
        });
    });
}
