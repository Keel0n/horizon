//! The stack of a dropped item a client sees (`ClientHost::client_item_entity_stack`): the stack
//! the item is drawn from.
use super::Game;
use horizon_client::entities::ItemEntity;
use horizon_client::items::ItemStack;
use horizon_protocol::{entity_data::Value, item::Stack};
use mod_api::EntityRef;

/// `ItemEntity.DATA_ITEM`.
const DATA_ITEM: u8 = 8;

/// The wire stack a dropped item's entity data holds; `None` for another kind of entity, or
/// before the server sent one (the default, an empty stack, is left out).
fn dropped_item_stack(kind: &str, data: Option<&[(u8, i32, Value)]>) -> Option<Option<Stack>> {
    if kind != "minecraft:item" {
        return None;
    }
    data.into_iter()
        .flatten()
        .find_map(|(index, _, value)| match value {
            Value::Item(stack) if *index == DATA_ITEM => Some(stack.clone()),
            _ => None,
        })
}

/// The drawn stack, unless the last one sent is empty or unreadable: the item keeps being drawn
/// as it was then, but that is no longer its stack. `sent` is `None` when nothing was sent.
fn read_stack(sent: Option<Option<ItemStack>>, drawn: Option<ItemStack>) -> Option<ItemStack> {
    match sent {
        Some(None) => None,
        sent => drawn.or_else(|| sent.flatten()),
    }
}

/// The stack of the dropped item `id` as it is drawn.
fn drawn_stack<'a>(
    mut dropped: impl Iterator<Item = &'a ItemEntity>,
    id: u32,
) -> Option<ItemStack> {
    dropped.find(|d| d.id == id).map(|d| d.stack.clone())
}

impl Game<'_> {
    /// `ItemEntity.getItem` as this client holds it. `None` for a stale handle, an entity this
    /// client is not shown, another kind of entity, an empty stack, or one it cannot read.
    pub(super) fn client_item_entity_stack(&self, entity: EntityRef) -> Option<ItemStack> {
        let (kind, _) = self.native_client_tracked(entity)?;
        if kind != "minecraft:item" {
            return None;
        }
        let id = super::entity_id_to_wire(entity.id());
        let data = self.remote.as_ref().and_then(|r| r.entity_mirror.data(id));
        let sent = dropped_item_stack(kind, data).map(|stack| self.to_stack(&stack));
        // Vanilla has one `ItemEntity.getItem` stack: what the client changes in the drawn one
        // is what the item holds.
        read_stack(sent, drawn_stack(self.dropped.iter(), id as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_item_reads_the_stack_the_server_sent() {
        let data = [
            (0, 0, Value::Byte(0)),
            (8, 7, Value::Item(Some(Stack::new(1, 5)))),
        ];
        let stack = dropped_item_stack("minecraft:item", Some(&data)).unwrap();
        assert_eq!(stack.map(|s| s.count), Some(5));
    }

    #[test]
    fn a_drawn_drop_is_read_by_its_entity_id() {
        let drop = ItemEntity::new(
            9,
            ItemStack::new("minecraft:stone", 3),
            Default::default(),
            Default::default(),
            0.0,
        );
        let dropped = [drop];
        assert_eq!(drawn_stack(dropped.iter(), 9).map(|s| s.count), Some(3));
        assert!(drawn_stack(dropped.iter(), 10).is_none());
    }

    #[test]
    fn an_empty_replacement_hides_the_item_still_drawn() {
        let drawn = || Some(ItemStack::new("minecraft:stone", 3));
        assert!(read_stack(Some(None), drawn()).is_none());
        // A valid stack sent: the drawn count wins where the two differ.
        let sent = Some(Some(ItemStack::new("minecraft:stone", 5)));
        assert_eq!(read_stack(sent, drawn()).map(|s| s.count), Some(3));
        assert_eq!(read_stack(None, drawn()).map(|s| s.count), Some(3));
    }

    #[test]
    fn no_item_data_sent_reads_nothing() {
        let data = [(0, 0, Value::Byte(0))];
        assert!(dropped_item_stack("minecraft:item", Some(&data)).is_none());
        assert!(dropped_item_stack("minecraft:item", None).is_none());
    }

    #[test]
    fn another_kind_of_entity_has_no_item_stack() {
        let data = [(8, 7, Value::Item(Some(Stack::new(1, 5))))];
        assert!(dropped_item_stack("minecraft:snowball", Some(&data)).is_none());
    }
}
