//! `player_death_message`: a mod reads the killing blow and replaces the message of a server
//! player's death, or says nothing, before the chat and the death screen get it.
#![cfg(test)]
use super::Game;
use super::native_entity_refs::tests::with_game;
use super::native_item_places::tests::open_to_lan;
use super::native_sound_refs::tests::guest;
use horizon_client::health::HealthEvent;
use horizon_client::lan::Out;
use horizon_client::motion::{MotionEvent, PlayerMotion};
use horizon_client::text::Text;
use horizon_core::geometry::Vec3;
use horizon_protocol::packets::play::Clientbound as C;
use mod_api::{Hooks, ModEntry, PlayerDeathMessageEvent};
use std::sync::{Arc, Mutex};

const CONN: u32 = 31;
const AT: [f64; 3] = [0.5, 70.0, 0.5];

/// What a listener was told: the dying player, the blow and vanilla's message.
type Asked = (u128, String, i32, String);

struct Rewriter {
    asked: Arc<Mutex<Vec<Asked>>>,
    message: Option<mod_api::Text>,
}

#[mod_api::__subscriptions]
impl Hooks for Rewriter {
    fn player_death_message(
        &self,
        _: &mut dyn mod_api::ServerHost,
        event: &mut PlayerDeathMessageEvent<'_>,
    ) {
        self.asked.lock().unwrap().push((
            event.player.uuid(),
            event.source.damage_type.to_owned(),
            event.source.causing,
            event.message.as_ref().expect("vanilla's message").plain(),
        ));
        event.message.clone_from(&self.message);
    }
}

/// Kills a player with a mob's blow while `Rewriter` leaves `message`, and answers what it was
/// asked, the death screen's text and every chat line.
fn die(message: Option<mod_api::Text>, messages_on: bool) -> (Vec<Asked>, String, Vec<String>) {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let listener = Rewriter {
        asked: asked.clone(),
        message,
    };
    let mods = vec![ModEntry::new("death-message", Box::new(listener))].into();
    let mut told = None;
    mod_platform::testing::with_mods(mods, || {
        with_game(|game| told = Some(kill(game, messages_on)));
    });
    let (screen, chat) = told.unwrap();
    let asked = asked.lock().unwrap().clone();
    (asked, screen, chat)
}

fn kill(game: &mut Game<'_>, messages_on: bool) -> (String, Vec<String>) {
    open_to_lan(game);
    game.build_registries();
    assert!(game.ui.rules.set(
        "show_death_messages",
        horizon_client::gamerules::Value::Bool(messages_on)
    ));
    let (mut victim, rx) = guest(CONN, 21, AT);
    victim.loaded = true;
    victim.health = 0.0;
    let [x, y, z] = AT;
    victim.motion = Some(Box::new(
        PlayerMotion::new(game.motion, Vec3::new(x, y, z)).unwrap(),
    ));
    let source = game
        .health_resources
        .damage
        .id("minecraft:mob_attack")
        .unwrap();
    let mut tracker = game.guest_combat.remove(&CONN).unwrap_or_default();
    std::mem::swap(&mut game.combat, &mut tracker);
    game.note_named_attacker("minecraft:mob_attack", 999, Text::literal("Killer"));
    game.record_combat(&[MotionEvent::Health(HealthEvent::RecordedDamage {
        source,
        amount: 5.0,
    })]);
    std::mem::swap(&mut game.combat, &mut tracker);
    game.guest_combat.insert(CONN, tracker);
    game.lan.as_mut().unwrap().hub.guests.push(victim);
    game.guest_die(0, CONN);
    let text = |tag: &horizon_core::nbt::Tag| {
        Text::from(horizon_core::json_nbt::tag_to_json(tag).unwrap()).plain()
    };
    let (mut screen, mut chat) = (None, Vec::new());
    for body in rx.try_iter().flat_map(|out| match out {
        Out::Packet(body) => vec![body],
        Out::Packets(bodies) => bodies,
        Out::Disconnect(_) => panic!("unexpected disconnect"),
    }) {
        let mut reader = horizon_protocol::buf::Reader::new(&body);
        let id = reader.varint().unwrap();
        match C::decode(id, reader.rest()) {
            Ok(C::PlayerCombatKill(packet)) => screen = Some(text(&packet.message)),
            Ok(C::SystemChat(packet)) => chat.push(text(&packet.content)),
            _ => {}
        }
    }
    (screen.expect("the dying player's kill packet"), chat)
}

#[test]
#[ignore = "daily"]
fn a_mod_replaces_a_players_death_message() {
    let (asked, screen, chat) = die(Some(mod_api::Text::literal("Custom death")), true);
    let [(player, damage_type, causing, vanilla)] = &asked[..] else {
        panic!("asked once: {asked:?}");
    };
    assert_eq!(
        (*player, damage_type.as_str(), *causing),
        (21, "minecraft:mob_attack", 999)
    );
    // Not translated yet: `plain` gives a translation's key.
    assert_eq!(vanilla, "death.attack.mob");
    assert_eq!(screen, "Custom death");
    assert_eq!(chat, ["Custom death"]);
}

#[test]
#[ignore = "daily"]
fn a_mod_silences_a_players_death_message() {
    let (asked, screen, chat) = die(None, true);
    assert_eq!(asked.len(), 1);
    assert_eq!(screen, "");
    assert!(chat.is_empty(), "{chat:?}");
}

/// A text too large to send is not sent: the chat would disconnect whoever got it.
#[test]
#[ignore = "daily"]
fn an_oversized_death_message_keeps_vanillas() {
    let (asked, screen, chat) = die(Some(mod_api::Text::literal("x".repeat(40_000))), true);
    assert_eq!(asked.len(), 1);
    assert_eq!(screen, "guest31 was slain by Killer");
    assert_eq!(chat, [screen]);
}

/// Small enough for the size limit, but nested past the depth a client reads.
#[test]
#[ignore = "daily"]
fn a_death_message_the_network_refuses_keeps_vanillas() {
    let mut nested = mod_api::Text::literal("x");
    for _ in 0..260 {
        nested = mod_api::Text::literal("x").append(nested);
    }
    let (_, screen, chat) = die(Some(nested), true);
    assert_eq!(screen, "guest31 was slain by Killer");
    assert_eq!(chat, [screen]);
}

/// With `show_death_messages` off there is no message to change.
#[test]
#[ignore = "daily"]
fn a_death_without_a_message_asks_no_mod() {
    let (asked, screen, chat) = die(Some(mod_api::Text::literal("Custom death")), false);
    assert!(asked.is_empty(), "{asked:?}");
    assert_eq!(screen, "");
    assert!(chat.is_empty(), "{chat:?}");
}
