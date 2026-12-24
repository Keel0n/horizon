//! The invisible and glowing flags of an entity a client sees (`ClientHost::client_entity_flags`):
//! read from the entity data the server sent this client, the same data the entity is drawn from.
use super::Game;
use horizon_protocol::entity_data::Value;
use mod_api::{ClientEntityFlags, EntityRef};

/// `Entity.DATA_SHARED_FLAGS_ID`.
const DATA_SHARED_FLAGS: u8 = 0;
/// `Entity.FLAG_INVISIBLE`.
const FLAG_INVISIBLE: i8 = 1 << 5;
/// `Entity.FLAG_GLOWING`.
const FLAG_GLOWING: i8 = 1 << 6;

/// The flags in an entity's data: the byte the server sent, else the default, none set
/// (`SynchedEntityData.getNonDefaultValues` leaves a default entry out).
fn shared_flags(data: Option<&[(u8, i32, Value)]>) -> ClientEntityFlags {
    let flags = data
        .into_iter()
        .flatten()
        .find_map(|(index, _, value)| match value {
            Value::Byte(flags) if *index == DATA_SHARED_FLAGS => Some(*flags),
            _ => None,
        })
        .unwrap_or(0);
    ClientEntityFlags::new(flags & FLAG_INVISIBLE != 0, flags & FLAG_GLOWING != 0)
}

impl Game<'_> {
    /// The synced invisible and glowing flags of a tracked entity; `None` for a stale handle, an
    /// entity this client is not shown (the local player included), or no client world.
    pub(super) fn client_entity_flags(&self, entity: EntityRef) -> Option<ClientEntityFlags> {
        self.native_client_tracked(entity)?;
        let id = super::entity_id_to_wire(entity.id());
        Some(shared_flags(self.remote.as_ref()?.entity_mirror.data(id)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(byte: i8) -> (bool, bool) {
        let f = shared_flags(Some(&[(0, 0, Value::Byte(byte))]));
        (f.invisible, f.glowing)
    }

    #[test]
    fn the_shared_flags_byte_reads_invisible_and_glowing() {
        // Vanilla's bits: on fire 0, crouching 1, sprinting 3, swimming 4, invisible 5,
        // glowing 6, fall flying 7.
        assert_eq!(flags(0x20), (true, false));
        assert_eq!(flags(0x40), (false, true));
        assert_eq!(flags(0x60), (true, true));
        assert_eq!(flags(0x01 | 0x02 | 0x08), (false, false));
        assert_eq!(flags(-128), (false, false), "fall flying is bit 7");
    }

    #[test]
    fn no_flags_sent_reads_neither() {
        assert_eq!(shared_flags(None), ClientEntityFlags::new(false, false));
        let other = [(8, 7, Value::Int(3))];
        assert_eq!(
            shared_flags(Some(&other)),
            ClientEntityFlags::new(false, false)
        );
    }
}
