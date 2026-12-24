//! The size limit on a mod's death message, checked at the listener boundary.
use super::Text;
use std::collections::HashSet;
use std::sync::{Mutex, PoisonError};

/// The most a death message may take as compact JSON. It goes to every player's chat, and a
/// client that reads a component past the network NBT quota drops the connection.
const MAX_DEATH_MESSAGE_BYTES: usize = 32 * 1024;

/// `player_death_message`'s per-listener validator: a message over the limit is dropped and the
/// one the listener was given (vanilla's, unless an earlier mod changed it) is kept.
pub(crate) fn limit_death_message(
    owner: &'static str,
    previous: &Option<Text>,
    message: &mut Option<Text>,
) {
    let too_long = message
        .as_ref()
        .is_some_and(|text| super::json::compact_json_len(text) > MAX_DEATH_MESSAGE_BYTES);
    if too_long {
        // Once per mod: a mod that does it does it at every death.
        static WARNED: Mutex<Option<HashSet<&str>>> = Mutex::new(None);
        let mut warned = WARNED.lock().unwrap_or_else(PoisonError::into_inner);
        if warned.get_or_insert_default().insert(owner) {
            log::warn!(
                "Horizon: mod {owner}'s death message is over {MAX_DEATH_MESSAGE_BYTES} bytes; ignored"
            );
        }
        message.clone_from(previous);
    }
}
