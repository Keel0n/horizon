//! `BundleMouseActions`: the wheel over a bundle in a container screen selects
//! one of the items it shows, which a click that takes one out of it then takes
//! (`BundleContents.Mutable.removeOne`). Moving off the bundle clears the
//! selection. On a server the selection is sent to it (`ServerboundSelectBundleItemPacket`).
use super::{Game, Screen};
use horizon_client::{
    bundle::{number_of_items_to_show, toggle_selected},
    mouse::ScrollWheelHandler,
};
use horizon_protocol::packets::play::{self, Serverbound as S};

#[derive(Default)]
pub(super) struct BundleMouse {
    wheel: ScrollWheelHandler,
    /// The slot under the cursor at the last tick (`AbstractContainerScreen.hoveredSlot`).
    hovered: Option<usize>,
}

/// Whether `screen` is an `AbstractContainerScreen`, whose `mouseScrolled` first offers
/// the wheel to the hovered slot's `ItemSlotMouseAction`s (the bundle's), and whose
/// `onStopHovering` clears the selection: the inventory and container menus, and
/// `CreativeModeInventoryScreen`, which scrolls its items only when no bundle took
/// the wheel.
pub(super) fn takes_bundle_wheel(screen: Screen) -> bool {
    matches!(screen, Screen::Inventory | Screen::Creative)
}

impl Game<'_> {
    /// A slot a bundle can be selected in: the player's inventory and off hand in any
    /// menu (#4436: a crafting table's, an enchanting table's...), and a container's own
    /// slots. A server only knows those in chest-like menus.
    fn bundle_slot(&mut self, slot: usize) -> bool {
        slot < 36
            || slot == 564
            || ((300..560).contains(&slot)
                && (self.remote.is_none() || self.remote_storage_open())
                && self.slots().contains(&slot))
    }

    /// `BundleMouseActions.matches` uses the server's item tag for every mouse action.
    fn hovered_bundle(&mut self, slot: usize) -> Option<horizon_client::items::ItemStack> {
        if !self.bundle_slot(slot) {
            return None;
        }
        self.slot_view(slot)
            .filter(|stack| self.items().item_in_tag("minecraft:bundles", &stack.item))
    }

    /// `BundleMouseActions.onMouseScrolled`: the wheel over a bundle moves the selection
    /// through the items its tooltip shows. True when the bundle took the wheel.
    pub(super) fn bundle_scroll(&mut self, x: f64, y: f64) -> bool {
        let Some(slot) = self.inventory_target().0 else {
            return false;
        };
        self.bundle_scroll_at(slot, x, y)
    }

    fn bundle_scroll_at(&mut self, slot: usize, x: f64, y: f64) -> bool {
        let Some(bundle) = self.hovered_bundle(slot) else {
            return false;
        };
        let shown = number_of_items_to_show(self.items(), &bundle);
        if shown == 0 {
            return false;
        }
        let (wheel_x, wheel_y) = self.bundle_mouse.wheel.on_mouse_scroll(x, y);
        let wheel = if wheel_y == 0 { -wheel_x } else { wheel_y };
        if wheel != 0 {
            let selected = bundle.data().map_or(-1, |d| d.bundle_selected.0);
            let next = ScrollWheelHandler::next_selection(f64::from(wheel), selected, shown as i32);
            if next != selected {
                self.select_bundle(slot, next);
            }
        }
        true
    }

    /// `BundleMouseActions.toggleSelectedBundleItem`: the stack here and, on a server, there.
    fn select_bundle(&mut self, slot: usize, index: i32) {
        if let Some(stack) = self.slot_mut(slot) {
            toggle_selected(stack, index);
        }
        if self.remote.is_some() {
            let (_, menu) = self.remote_menu();
            if let Some(menu_slot) = Self::menu_slot_index(&menu, slot) {
                self.send(S::SelectBundleItem(play::SelectBundleItem {
                    slot: menu_slot as i32,
                    index,
                }));
            }
        }
    }

    /// `BundleMouseActions.unselectedBundleItem` sends a reset even if nothing was selected.
    pub(super) fn unselect_bundle(&mut self, slot: usize) {
        if self.hovered_bundle(slot).is_some() {
            self.select_bundle(slot, -1);
        }
    }

    /// `AbstractContainerScreen.onStopHovering` (and `onClose`): leaving a slot, or the
    /// screen, clears the bundle's selection.
    pub(super) fn tick_bundle_hover(&mut self) {
        let now = if takes_bundle_wheel(self.screen) {
            self.inventory_target().0
        } else {
            None
        };
        if let Some(left) = std::mem::replace(&mut self.bundle_mouse.hovered, now)
            && Some(left) != now
        {
            self.unselect_bundle(left);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `CreativeModeInventoryScreen.mouseScrolled` calls `AbstractContainerScreen`'s
    /// first: a bundle under the cursor takes the wheel there too (#3211).
    #[test]
    fn container_screens_offer_the_wheel_to_bundles() {
        assert!(takes_bundle_wheel(Screen::Inventory));
        assert!(takes_bundle_wheel(Screen::Creative));
        for screen in [
            Screen::Playing,
            Screen::Chat,
            Screen::Paused,
            Screen::Options,
        ] {
            assert!(!takes_bundle_wheel(screen));
        }
    }

    #[test]
    #[ignore = "daily"]
    fn a_servers_bundle_tag_routes_the_wheel_to_the_selected_stack() {
        use horizon_client::items::ItemStack;
        use horizon_protocol::packets::configuration::{RegistryTags, TagEntry, UpdateTags};

        crate::game::native_entity_refs::tests::with_client_game(|game| {
            let (mut reader, _writer) = crate::game::remote::tests::connect_menu_test(game);
            game.screen = Screen::Inventory;
            let ids = game
                .remote
                .as_ref()
                .unwrap()
                .builtin
                .get("minecraft:item")
                .unwrap();
            let stick = ids.id("minecraft:stick").unwrap();
            game.remote_update_tags(&UpdateTags {
                registries: vec![RegistryTags {
                    registry: "minecraft:item".into(),
                    tags: vec![TagEntry {
                        name: "minecraft:bundles".into(),
                        ids: vec![stick],
                    }],
                }],
            });
            let filled = |id| {
                let mut stack = ItemStack::new(id, 1);
                stack.data_mut().bundle_contents = vec![
                    ItemStack::new("minecraft:stone", 1),
                    ItemStack::new("minecraft:dirt", 1),
                ];
                stack
            };
            let mut untagged = filled("minecraft:bundle");
            toggle_selected(&mut untagged, 0);
            game.inventory[0] = Some(untagged);
            assert!(!game.bundle_scroll_at(0, 0.0, 1.0), "the tag was replaced");
            game.unselect_bundle(0);
            game.inventory[0] = Some(ItemStack::new("minecraft:stick", 1));
            assert!(!game.bundle_scroll_at(0, 0.0, 1.0), "nothing to select");
            game.inventory[0] = Some(filled("minecraft:stick"));
            assert!(game.bundle_scroll_at(0, 0.0, 1.0));
            let selected = game.inventory[0].as_ref().unwrap();
            assert_eq!(selected.data().unwrap().bundle_selected.0, 1);
            game.unselect_bundle(0);
            // Leaving a tagged slot sends a reset even without a current selection.
            game.unselect_bundle(0);
            for expected in [1, -1, -1] {
                let (id, body) = reader.recv().unwrap();
                let S::SelectBundleItem(packet) = S::decode(id, &body).unwrap() else {
                    panic!("expected a bundle selection");
                };
                println!(
                    "SelectBundleItem slot={} index={}",
                    packet.slot, packet.index
                );
                assert_eq!((packet.slot, packet.index), (36, expected));
            }
        });
    }
}
