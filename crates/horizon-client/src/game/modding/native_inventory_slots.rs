//! Server-authoritative inventory mod slots (`horizon:menu_extra` revision 2, shift-clicks 3).
//! Registered slots are resolved per player, synchronized over `horizon:menu_extra`,
//! and mutated transactionally on click requests without using window-0 slot indices.
use super::Game;
use super::api_values::TryIntoEngine;
use crate::game::lan_actions::PlayerObservation;
use horizon_client::items::ItemStack;
use horizon_protocol::{
    menu_extra,
    menu_extra_inventory::{self, Snapshot},
    packets::{custom_payload::CustomPayload, play::Clientbound as C},
};
use mod_api::{
    HostTransaction, InventorySlot, ItemPlace, MenuRef, ModPlace, PlayerRef, ServerHost,
};

/// Internal slot index base for mod inventory slots (`2000..2064`, above `Creative::DISPLAY` and
/// 255-slot mount chests at `710..965`, and never mapped as window-0 slots).
pub(in crate::game) const INVENTORY_EXTRA_SLOT_BASE: usize = 2000;

/// What a client's click on a mod inventory slot asks for.
#[derive(Clone, Copy, PartialEq)]
enum ExtraClick {
    Pickup { right: bool },
    QuickMove,
}

/// A client-side mod inventory slot received from the server over `horizon:menu_extra`.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::game) struct ClientInventoryExtraSlot {
    pub id: String,
    pub x: i16,
    pub y: i16,
    pub empty_sprite: Option<String>,
    pub stack: Option<ItemStack>,
}

/// Resolve a namespaced GUI sprite identifier (`packs:slot/backpack` or
/// `packs:gui/sprites/slot/backpack`) against the loaded GUI atlas.
pub(in crate::game) fn resolve_gui_sprite(
    atlas: &horizon_client::hud::HudAtlas,
    sprite: &str,
) -> Option<String> {
    let (ns, path) = match sprite.split_once(':') {
        Some(("minecraft", path)) => ("", path),
        Some((ns, path)) => (ns, path),
        None => ("", sprite),
    };
    let direct = if ns.is_empty() {
        path.to_owned()
    } else {
        format!("{ns}:{path}")
    };
    if !path.starts_with("gui/sprites/") {
        let prefixed = if ns.is_empty() {
            format!("gui/sprites/{path}")
        } else {
            format!("{ns}:gui/sprites/{path}")
        };
        if atlas.sprites.contains_key(&prefixed) {
            return Some(prefixed);
        }
    }
    atlas.sprites.contains_key(&direct).then_some(direct)
}

impl Game<'_> {
    /// Whether survival-inventory mod slots are currently active and visible on this client.
    pub(in crate::game) fn shows_inventory_extra_slots(&self) -> bool {
        self.screen == super::Screen::Inventory
            && self.container.is_none()
            && self.craft_size == 2
            && !self.mount_active()
            && self.station.is_none()
            && self.remote.as_ref().is_some_and(|r| {
                r.registries.menu_extra_revision >= 2 && !r.inventory_extra_slots.is_empty()
            })
    }

    pub(in crate::game) fn is_inventory_extra_slot(slot: usize) -> bool {
        (INVENTORY_EXTRA_SLOT_BASE
            ..INVENTORY_EXTRA_SLOT_BASE + horizon_protocol::menu_extra_inventory::MAX_SLOTS)
            .contains(&slot)
    }

    pub(in crate::game) fn inventory_extra_slot_count(&self) -> usize {
        if !self.shows_inventory_extra_slots() {
            return 0;
        }
        self.remote
            .as_ref()
            .map_or(0, |r| r.inventory_extra_slots.len())
    }

    pub(in crate::game) fn inventory_extra_slot(
        &self,
        internal: usize,
    ) -> Option<&ClientInventoryExtraSlot> {
        if !self.shows_inventory_extra_slots() {
            return None;
        }
        let idx = internal.checked_sub(INVENTORY_EXTRA_SLOT_BASE)?;
        self.remote.as_ref()?.inventory_extra_slots.get(idx)
    }

    pub(in crate::game) fn inventory_extra_geometry_rev(&self) -> Option<u64> {
        self.shows_inventory_extra_slots().then(|| {
            self.remote
                .as_ref()
                .map_or(0, |r| r.inventory_extra_geometry_rev)
        })
    }
    /// Send the current inventory mod-slot snapshot to `conn` if it negotiated revision 2 and
    /// either `force` is set (when non-empty) or the resolved snapshot differs from the last sent.
    pub(in crate::game) fn sync_guest_inventory_extra_slots(&mut self, conn: u32, force: bool) {
        if self.lan_acting_uuid.is_some() {
            return;
        }
        let Some((uuid, rev, here)) = self.lan.as_ref().and_then(|lan| {
            let g = lan.hub.guest(conn)?;
            Some((
                g.uuid,
                g.sender.menu_extra_rev,
                g.placed && g.dimension == self.dim.id(),
            ))
        }) else {
            return;
        };
        if rev < 2 || !here {
            return;
        }
        let defs = mod_api::__private::parts_installation::inventory_slots();
        let prev_empty = self
            .lan
            .as_ref()
            .and_then(|lan| lan.menus.get(&conn)?.inventory_extra_slots.as_ref())
            .is_none_or(Vec::is_empty);
        if defs.is_empty() && prev_empty {
            return;
        }
        let Some(player) = self.player(uuid) else {
            return;
        };
        let mut resolved = Vec::with_capacity(defs.len());
        let mut bindings = Vec::with_capacity(defs.len());
        for (id, def) in defs {
            let Some(ModPlace { provider, key, .. }) = def.behavior.place(self, player) else {
                continue;
            };
            bindings.push((
                id.clone(),
                provider,
                key,
                def.behavior.provenance_place(self, player),
            ));
            let stack = ItemPlace::Mod { provider, key }
                .stack(self)
                .and_then(|s| s.try_into_engine(self.items()).ok());
            let net_stack =
                stack.and_then(|s| self.lan.as_mut().and_then(|lan| lan.hub.stack(&Some(s))));
            resolved.push(menu_extra_inventory::Slot {
                id,
                x: def.position[0],
                y: def.position[1],
                empty_sprite: def.empty_sprite.clone(),
                stack: net_stack,
            });
        }
        let fits = menu_extra_inventory::fitting(&resolved);
        let hidden = fits.iter().filter(|fits| !**fits).count();
        let mut keep = fits.iter();
        resolved.retain(|_| keep.next() == Some(&true));
        let mut keep = fits.iter();
        bindings.retain(|_| keep.next() == Some(&true));
        let Some(lan) = self.lan.as_mut() else {
            return;
        };
        let menu = lan.menus.entry(conn).or_default();
        let bindings_changed = menu.inventory_extra_bindings.as_ref() != Some(&bindings);
        let changed = menu.inventory_extra_slots.as_ref() != Some(&resolved) || bindings_changed;
        let generation = if bindings_changed && menu.inventory_extra_bindings.is_some() {
            menu.inventory_extra_generation.wrapping_add(1)
        } else {
            menu.inventory_extra_generation
        };
        let should_send = if force {
            !resolved.is_empty() || !prev_empty
        } else {
            changed
        };
        if !should_send {
            return;
        }
        if hidden > 0 {
            log::warn!(
                "Horizon: {hidden} inventory extra slot(s) too large to send to conn {conn}"
            );
        }
        let snapshot = Snapshot {
            generation,
            slots: resolved,
        };
        let (data, sent_slots) = match menu_extra_inventory::encode_snapshot(&snapshot) {
            Ok(data) => (data, snapshot.slots),
            Err(err) => {
                log::warn!(
                    "Horizon: failed to encode inventory extra snapshot for conn {conn}: {err}"
                );
                if prev_empty {
                    return;
                }
                let empty = Snapshot {
                    generation,
                    slots: Vec::new(),
                };
                let Ok(data) = menu_extra_inventory::encode_snapshot(&empty) else {
                    return;
                };
                (data, Vec::new())
            }
        };
        if let Some(g) = lan.hub.guest(conn) {
            g.send(&C::CustomPayload(CustomPayload {
                channel: menu_extra::CHANNEL.into(),
                data,
            }));
        }
        let menu = lan.menus.entry(conn).or_default();
        menu.inventory_extra_generation = generation;
        menu.inventory_extra_bindings = Some(if sent_slots.is_empty() {
            Vec::new()
        } else {
            bindings
        });
        menu.inventory_extra_slots = Some(sent_slots);
    }

    /// Sync inventory mod slots for all guests in this level that negotiated revision 2.
    pub(in crate::game) fn flush_inventory_extra_slots(&mut self) {
        if self.lan_acting_uuid.is_some() {
            return;
        }
        let has_defs = !mod_api::__private::parts_installation::inventory_slots().is_empty();
        let Some(lan) = self.lan.as_ref() else {
            return;
        };
        let any_sent = lan.menus.values().any(|m| {
            m.inventory_extra_slots
                .as_ref()
                .is_some_and(|slots| !slots.is_empty())
        });
        if !has_defs && !any_sent {
            return;
        }
        let dim = self.dim.id();
        let conns: Vec<u32> = lan
            .hub
            .guests
            .iter()
            .filter(|g| g.placed && g.dimension == dim && g.sender.menu_extra_rev >= 2)
            .map(|g| g.conn)
            .collect();
        for conn in conns {
            self.sync_guest_inventory_extra_slots(conn, false);
        }
    }

    /// Handle a client's `horizon:menu_extra` pickup or shift-click on an inventory mod slot.
    pub(in crate::game) fn inventory_extra_slot_pickup(&mut self, conn: u32, payload: &[u8]) {
        let Some((uuid, rev, dead, spectator, carried_before)) =
            self.lan.as_ref().and_then(|lan| {
                let g = lan.hub.guest(conn)?;
                Some((
                    g.uuid,
                    g.sender.menu_extra_rev,
                    g.dead,
                    g.spectator(),
                    g.carried.clone(),
                ))
            })
        else {
            return;
        };
        if rev < 2 || dead || spectator {
            return;
        }
        // The two layouts differ in length after the same prefix, so a payload reads as one only.
        let (id, generation, click) = if let Ok(p) = menu_extra_inventory::decode_pickup(payload) {
            (p.id, p.generation, ExtraClick::Pickup { right: p.right })
        } else if rev >= 3
            && let Ok(q) = menu_extra_inventory::decode_quick_move(payload)
        {
            (q.id, q.generation, ExtraClick::QuickMove)
        } else {
            log::debug!("Horizon: malformed inventory extra click from conn {conn}");
            return;
        };
        if self.guest_window_open(conn) {
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        }
        // As in `AbstractContainerMenu.doClick`: the next click of a drag only ends it.
        if let Some(lan) = self.lan.as_mut()
            && let Some(menu) = (lan.menus.get_mut(&conn))
                .and_then(|menus| menus.crafting.inventory.as_mut())
                .filter(|menu| menu.quick_crafting())
        {
            menu.reset_quick_craft();
            if let Some(gi) = lan.hub.guests.connection_index(conn) {
                lan.hub.send_inventory(gi);
            }
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        }
        let Some((_, def)) = mod_api::__private::parts_installation::inventory_slots()
            .into_iter()
            .find(|(slot, _)| *slot == id)
        else {
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        };
        let Some(player) = self.player(uuid) else {
            return;
        };
        let Some(menu) = self.player_container_menu(player) else {
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        };
        let Some(ModPlace { provider, key, .. }) = def.behavior.place(self, player) else {
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        };
        let backing = def.behavior.provenance_place(self, player);
        let advertised = self
            .lan
            .as_ref()
            .and_then(|lan| lan.menus.get(&conn))
            .is_some_and(|menu| {
                menu.inventory_extra_generation == generation
                    && menu
                        .inventory_extra_bindings
                        .as_ref()
                        .is_some_and(|bindings| {
                            bindings.iter().any(|(slot, p, k, b)| {
                                slot == &id && *p == provider && *k == key && *b == backing
                            })
                        })
            });
        if !advertised {
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        }
        let slot_stack = match (ItemPlace::Mod { provider, key }).stack(self) {
            Some(stack) => match stack.try_into_engine(self.items()) {
                Ok(stack) => Some(stack),
                Err(_) => {
                    // A stack that cannot be checked must not bypass quarantine.
                    self.sync_guest_inventory_extra_slots(conn, true);
                    return;
                }
            },
            None => None,
        };
        let quarantined = carried_before
            .as_ref()
            .is_some_and(|stack| self.quarantine_holds(stack))
            || slot_stack
                .as_ref()
                .is_some_and(|stack| self.quarantine_holds(stack));
        if quarantined {
            if let Some(lan) = self.lan.as_mut()
                && let Some(gi) = lan.hub.guests.connection_index(conn)
            {
                lan.hub.send_inventory(gi);
            }
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        }
        let at = ItemPlace::Mod { provider, key };
        let was = at.resource(self);
        let mut observation = self.provenance_player_before(conn, None);
        if let Some(before) = observation.as_mut()
            && !self.provenance_backing_before(before, player, backing.as_ref(), &at)
        {
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        }
        let max = slot_stack
            .as_ref()
            .map_or(0, |stack| stack.max_stack_size(self.items()));
        let act = |host: &mut dyn ServerHost| match click {
            ExtraClick::Pickup { right } => {
                click_inventory_extra_pickup(
                    host,
                    player,
                    menu,
                    &*def.behavior,
                    provider,
                    key,
                    right,
                );
            }
            ExtraClick::QuickMove => {
                quick_move_to_inventory(host, uuid, &at, backing.as_ref(), max)
            }
        };
        let done = if observation.is_some() {
            let place = backing.as_ref().expect("validated provenance backing");
            let concrete = match place.stack(self) {
                Some(stack) => match stack.try_into_engine(self.items()) {
                    Ok(stack) => Some(stack),
                    Err(_) => {
                        self.sync_guest_inventory_extra_slots(conn, true);
                        return;
                    }
                },
                None => None,
            };
            if concrete
                .as_ref()
                .is_some_and(|stack| self.quarantine_holds(stack))
            {
                self.sync_guest_inventory_extra_slots(conn, true);
                return;
            }
            contain_slot_call(&id, || {
                self.transaction(|host, _| {
                    act(host);
                    if matching_provenance_stacks(host, place, &ItemPlace::Mod { provider, key }) {
                        Ok(())
                    } else {
                        Err(())
                    }
                })
                .ok();
            })
        } else {
            contain_slot_call(&id, || act(self))
        };
        if done.is_none() {
            // Nothing moved; the client may have predicted that it did.
            if let Some(lan) = self.lan.as_mut()
                && let Some(gi) = lan.hub.guests.connection_index(conn)
            {
                lan.hub.send_inventory(gi);
            }
            self.sync_guest_inventory_extra_slots(conn, true);
            return;
        }
        if let Some(observation) = observation {
            self.provenance_player_after(
                observation,
                horizon_core::provenance::Cause::Click {
                    menu: 0,
                    mode: u8::from(click == ExtraClick::QuickMove),
                },
                None,
            );
        }
        if was.is_some() && at.resource(self) != was {
            self.close_menus_bound_to_mod_place(provider, key);
        }
        let carried_after = self
            .lan
            .as_ref()
            .and_then(|lan| lan.hub.guest(conn).map(|g| g.carried.clone()));
        if let Some(carried_after) = carried_after
            && (click == ExtraClick::QuickMove || carried_after != carried_before)
            && let Some(lan) = self.lan.as_mut()
            && let Some(gi) = lan.hub.guests.connection_index(conn)
        {
            lan.hub.send_inventory(gi);
        }
        self.sync_guest_inventory_extra_slots(conn, false);
    }

    /// Whether `backing` is a place the ledger can follow and holds the same stack as the mod
    /// place `at`. Adds a backing block's slots to `observation`.
    fn provenance_backing_before(
        &mut self,
        observation: &mut PlayerObservation,
        player: PlayerRef,
        backing: Option<&ItemPlace>,
        at: &ItemPlace,
    ) -> bool {
        match backing {
            Some(
                place @ ItemPlace::PlayerSlot {
                    player: owner,
                    slot,
                },
            ) if *owner == player.uuid() && matches!(slot, 0..=35 | 100..=103 | -106) => {
                matching_provenance_stacks(self, place, at)
            }
            Some(
                place @ ItemPlace::BlockEntity {
                    level,
                    pos,
                    side: None,
                    slot,
                },
            ) if player.level(self) == Some(*level) => {
                matching_provenance_stacks(self, place, at)
                    && self.provenance_inventory_block_before(observation, *pos, *slot)
            }
            _ => false,
        }
    }

    /// A shift-click on main inventory or hotbar slot `slot` of the inventory menu: the stack goes
    /// into the first empty registered slot that takes it, as much of it as the slot holds. False
    /// leaves the click to `InventoryMenu.quickMoveStack`: for a stack vanilla would equip in an
    /// empty armour or off-hand slot, and when no registered slot takes it. Worn armour and the
    /// off hand always stay with vanilla, whose slots decide whether their stack may leave.
    pub(in crate::game) fn quick_move_into_inventory_extra(
        &mut self,
        conn: u32,
        slot: i16,
    ) -> bool {
        let Some(bindings) = self
            .lan
            .as_ref()
            .and_then(|lan| lan.menus.get(&conn)?.inventory_extra_bindings.as_ref())
            .filter(|bindings| !bindings.is_empty())
            .cloned()
        else {
            return false;
        };
        let index = match slot {
            9..=35 => slot as usize,
            36..=44 => slot as usize - 36,
            _ => return false,
        };
        let Some((uuid, stack)) = self.lan.as_ref().and_then(|lan| {
            let g = lan.hub.guest(conn)?;
            if g.sender.menu_extra_rev < 3 || g.dead || g.spectator() {
                return None;
            }
            // The next click of a drag only ends it.
            let menu = lan.menus.get(&conn)?.crafting.inventory.as_ref();
            if menu.is_some_and(|menu| menu.quick_crafting()) {
                return None;
            }
            let stack = g.inventory.get(index)?.clone()?;
            // As `InventoryMenu`'s own shift-click asks: a mod may hold the stack in its slot.
            let gives_up = horizon_client::menu::apply_menu_slot_pickup(
                Some(&*self),
                horizon_client::menu::PLAYER_INVENTORY_MENU,
                index,
                &stack,
                horizon_client::menu::SlotContext {
                    player: Some(g.uuid),
                    pos: None,
                    container: mod_api::MenuContainer::Player,
                    slots: &[],
                    main_crafting: None,
                    grid: &g.craft_grid,
                    result: std::slice::from_ref(&g.craft_result),
                    snapshot: None,
                },
            );
            if !gives_up {
                return None;
            }
            let equips =
                match horizon_client::item_sync::equippable_slot(&stack, self.items()).as_deref() {
                    Some("head") => g.armor[0].is_none(),
                    Some("chest") => g.armor[1].is_none(),
                    Some("legs") => g.armor[2].is_none(),
                    Some("feet") => g.armor[3].is_none(),
                    Some("offhand") => g.offhand.is_none(),
                    _ => false,
                };
            (!equips).then_some((g.uuid, stack))
        }) else {
            return false;
        };
        if self.quarantine_holds(&stack) {
            return false;
        }
        let Some(player) = self.player(uuid) else {
            return false;
        };
        let source = ItemPlace::PlayerSlot {
            player: uuid,
            slot: index as i32,
        };
        let Some(offered) = source.stack(self) else {
            return false;
        };
        for (id, def) in mod_api::__private::parts_installation::inventory_slots() {
            let Some(ModPlace { provider, key, .. }) = def.behavior.place(self, player) else {
                continue;
            };
            let backing = def.behavior.provenance_place(self, player);
            let at = ItemPlace::Mod { provider, key };
            // Only a slot the player was shown, still backed by the same storage.
            if !bindings
                .iter()
                .any(|(i, p, k, b)| *i == id && *p == provider && *k == key && *b == backing)
                || at.stack(self).is_some()
                || !contain_slot_call(&id, || def.behavior.may_place(self, player, &offered))
                    .unwrap_or(false)
            {
                continue;
            }
            let mut observation = self.provenance_player_before(conn, None);
            if let Some(before) = observation.as_mut()
                && !self.provenance_backing_before(before, player, backing.as_ref(), &at)
            {
                continue;
            }
            let ledger_place = observation.as_ref().and(backing.as_ref());
            let moved = contain_slot_call(&id, || {
                quick_move_into_slot(self, &source, &at, ledger_place)
            })
            .unwrap_or(false);
            if let Some(observation) = observation {
                self.provenance_player_after(
                    observation,
                    horizon_core::provenance::Cause::Click { menu: 0, mode: 1 },
                    None,
                );
            }
            if moved {
                // The client predicted vanilla's quick move.
                if let Some(lan) = self.lan.as_mut()
                    && let Some(gi) = lan.hub.guests.connection_index(conn)
                {
                    lan.hub.send_inventory(gi);
                }
                self.sync_guest_inventory_extra_slots(conn, false);
                return true;
            }
        }
        false
    }
}

/// Run a click's calls into the mod behind slot `id`. As for `menu_slot_rules`, a mod that panics
/// fails the click, not the server: the panic is logged, the transaction it left is rolled back
/// as it unwinds, and the answer is `None`.
fn contain_slot_call<T>(id: &str, call: impl FnOnce() -> T) -> Option<T> {
    horizon_client::crash::contain(call)
        .inspect_err(|error| {
            log::error!("inventory slot {id}: the mod failed a click ({error}); nothing moved");
        })
        .ok()
}

// Compare the saved representation, including provenance IDs; ordinary SDK equality
// deliberately compares only the visible stack value.
fn matching_provenance_stacks(host: &mut dyn ServerHost, a: &ItemPlace, b: &ItemPlace) -> bool {
    match (a.stack(host), b.stack(host)) {
        (None, None) => true,
        (Some(a), Some(b)) => match (a.to_saved_nbt(host), b.to_saved_nbt(host)) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        },
        _ => false,
    }
}

fn check_stack(stack: &mod_api::ItemStack, right: bool) -> mod_api::ItemStack {
    let mut checked = stack.clone();
    if right {
        let _ = checked.set_count(1);
    }
    checked
}

/// Execute an authoritative left/right pickup, placement, merge, or swap on a mod inventory slot.
///
/// `PlaceProvider::insert` may redirect overflow into other storage (such as the player's
/// inventory). Every insert verifies that the mod place itself absorbed the exact reported count;
/// if less landed directly in the mod place, the transaction rolls back and retries with only
/// the amount that actually fits in the mod place.
fn click_inventory_extra_pickup(
    host: &mut dyn ServerHost,
    player: PlayerRef,
    menu: MenuRef,
    behavior: &dyn InventorySlot,
    provider: &'static str,
    key: u64,
    right: bool,
) {
    let cursor = menu.cursor();
    let at = ItemPlace::Mod { provider, key };
    let retry_amount = host.transaction(|host, tx| -> Result<Option<u32>, Option<u32>> {
        let Some(held) = cursor.resource(host) else {
            let Some(here) = at.resource(host) else {
                return Ok(None);
            };
            let have = at.amount(host);
            let want = if right { have.div_ceil(2) } else { have };
            if want == 0 {
                return Ok(None);
            }
            let out = at.extract(host, tx, &here, want);
            if out == 0 {
                return Err(None);
            }
            if at.amount(host) != have.saturating_sub(out) {
                return Err(None);
            }
            if cursor.insert(host, tx, &here, out) != out
                || cursor.resource(host) != Some(here)
                || cursor.amount(host) != out
            {
                return Err(None);
            }
            return Ok(None);
        };
        let Some(cursor_stack) = cursor.stack(host) else {
            return Ok(None);
        };
        let carried = cursor.amount(host);
        let want = if right { 1 } else { carried };
        match at.resource(host) {
            None => {
                let checked = check_stack(&cursor_stack, right);
                if !behavior.may_place(host, player, &checked) {
                    return Ok(None);
                }
                let put = at.insert(host, tx, &held, want);
                if put == 0 {
                    // Roll back: the provider may have written elsewhere first.
                    return Err(None);
                }
                let landed = if at.resource(host) == Some(held.clone()) {
                    at.amount(host)
                } else {
                    0
                };
                if landed != put {
                    return Err((landed > 0 && landed < put).then_some(landed));
                }
                if cursor.extract(host, tx, &held, put) != put {
                    return Err(None);
                }
                Ok(None)
            }
            Some(here) if here == held => {
                let checked = check_stack(&cursor_stack, right);
                if !behavior.may_place(host, player, &checked) {
                    return Ok(None);
                }
                let have = at.amount(host);
                let put = at.insert(host, tx, &held, want);
                if put == 0 {
                    return Err(None);
                }
                let after = if at.resource(host) == Some(held.clone()) {
                    at.amount(host)
                } else {
                    0
                };
                let landed = after.saturating_sub(have);
                if after < have || landed != put {
                    return Err((landed > 0 && landed < put).then_some(landed));
                }
                if cursor.extract(host, tx, &held, put) != put {
                    return Err(None);
                }
                Ok(None)
            }
            Some(here) => {
                if !behavior.may_place(host, player, &cursor_stack) {
                    return Ok(None);
                }
                let have = at.amount(host);
                if have == 0 {
                    return Err(None);
                }
                if at.extract(host, tx, &here, have) != have || at.resource(host).is_some() {
                    return Err(None);
                }
                if cursor.extract(host, tx, &held, carried) != carried {
                    return Err(None);
                }
                if at.insert(host, tx, &held, carried) != carried
                    || at.resource(host) != Some(held)
                    || at.amount(host) != carried
                {
                    return Err(None);
                }
                if cursor.insert(host, tx, &here, have) != have
                    || cursor.resource(host) != Some(here)
                    || cursor.amount(host) != have
                {
                    return Err(None);
                }
                Ok(None)
            }
        }
    });
    if let Err(Some(exact)) = retry_amount
        && exact > 0
    {
        let _ = host.transaction(|host, tx| -> Result<(), ()> {
            let Some(held) = cursor.resource(host) else {
                return Err(());
            };
            let Some(cursor_stack) = cursor.stack(host) else {
                return Err(());
            };
            if !behavior.may_place(host, player, &check_stack(&cursor_stack, right)) {
                return Err(());
            }
            let have = match at.resource(host) {
                None => 0,
                Some(here) if here == held => at.amount(host),
                Some(_) => return Err(()),
            };
            if at.insert(host, tx, &held, exact) != exact
                || at.resource(host) != Some(held.clone())
                || at.amount(host) != have + exact
                || cursor.extract(host, tx, &held, exact) != exact
            {
                return Err(());
            }
            Ok(())
        });
    }
}

/// Move the stack at the mod place `at` into the player's inventory as `moveItemStackTo(9, 45)`
/// does: onto matching stacks, then into empty slots, main inventory before hotbar. What finds
/// no room stays at `at`. `backing` is where `at` keeps its stack, which is no destination when
/// it is a player slot itself; `max` is the stack's largest size.
fn quick_move_to_inventory(
    host: &mut dyn ServerHost,
    player: u128,
    at: &ItemPlace,
    backing: Option<&ItemPlace>,
    max: u32,
) {
    let _ = host.transaction(|host, tx| -> Result<(), ()> {
        let held = at.resource(host).ok_or(())?;
        let have = at.amount(host);
        if have == 0 || at.extract(host, tx, &held, have) != have || at.resource(host).is_some() {
            return Err(());
        }
        let mut left = have;
        for merge in [true, false] {
            for slot in (9..36).chain(0..9) {
                let place = ItemPlace::PlayerSlot { player, slot };
                if backing == Some(&place) {
                    continue;
                }
                let here = place.resource(host);
                if here.is_some() != merge || here.is_some_and(|here| here != held) {
                    continue;
                }
                // Only what fits: a player's place passes the rest on to other slots, or drops it.
                let put = left.min(max.saturating_sub(place.amount(host)));
                if put > 0 {
                    if place.insert(host, tx, &held, put) != put {
                        return Err(());
                    }
                    left -= put;
                }
            }
        }
        if left == have {
            return Err(());
        }
        if left > 0
            && (at.insert(host, tx, &held, left) != left
                || at.resource(host) != Some(held)
                || at.amount(host) != left)
        {
            return Err(());
        }
        Ok(())
    });
}

/// Move what fits of the stack at `source` into the empty mod place `at`. As for a pickup, a
/// provider that puts part of it elsewhere is rolled back and asked for the part that landed.
/// `ledger_place`, when provenance is tracked, must hold the same stack as `at` afterwards.
fn quick_move_into_slot(
    host: &mut dyn ServerHost,
    source: &ItemPlace,
    at: &ItemPlace,
    ledger_place: Option<&ItemPlace>,
) -> bool {
    let Some(held) = source.resource(host) else {
        return false;
    };
    let have = source.amount(host);
    let mut attempt = |want: u32| {
        host.transaction(|host, tx| -> Result<(), u32> {
            let put = at.insert(host, tx, &held, want);
            let landed = if at.resource(host).as_ref() == Some(&held) {
                at.amount(host)
            } else {
                0
            };
            if put == 0 || landed != put {
                return Err(if landed < put { landed } else { 0 });
            }
            if source.extract(host, tx, &held, put) != put
                || ledger_place.is_some_and(|place| !matching_provenance_stacks(host, place, at))
            {
                return Err(0);
            }
            Ok(())
        })
    };
    match attempt(have) {
        Ok(()) => true,
        Err(0) => false,
        Err(landed) => attempt(landed).is_ok(),
    }
}

#[cfg(test)]
#[path = "native_inventory_slots/tests.rs"]
mod tests;
