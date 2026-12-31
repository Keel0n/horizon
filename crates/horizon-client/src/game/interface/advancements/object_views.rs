//! What an entity predicate sees of an entity that is no player and no mob: an armor stand, a
//! vehicle, a dropped item, a projectile, a display (`EntityPredicate.matches` reads any
//! `Entity`), and who rides an entity.
use super::*;
use crate::game::commands::Target;
use crate::game::entity::{Entity as _, with_entity};
use crate::game::minecarts::CART_KEY_Y;
use horizon_client::entities::ArmorStand;
use horizon_items::equipment::{BODY, CHEST, FEET, HEAD, LEGS, MAINHAND, OFFHAND, SADDLE};

impl Game<'_> {
    /// The entity `t`, without its vehicle and passengers.
    pub(super) fn object_entity(&self, t: Target) -> EntityView {
        let known = match t {
            Target::Stand(id) => self
                .armor_stands
                .iter()
                .find(|a| a.id == id)
                .map(|a| self.stand_entity(a)),
            Target::Boat(id) => self
                .boats
                .iter()
                .find(|b| b.id == id)
                .map(|b| self.boat_entity(b)),
            Target::Cart(id) => self
                .carts
                .iter()
                .find(|c| c.id == id)
                .map(|c| self.cart_entity(c)),
            Target::Item(id) => self
                .dropped
                .iter()
                .find(|i| i.id == id)
                .map(|i| self.item_entity_view(i)),
            _ => None,
        };
        let mut view = known.unwrap_or_else(|| EntityView {
            kind: self.target_type(t),
            position: self.target_position(t).unwrap_or_default(),
            ..EntityView::default()
        });
        let Some(id) = crate::game::native_entities::target_id(t) else {
            return view;
        };
        view.on_fire = self.read_entity_base(t).is_some_and(|e| e.is_on_fire());
        if let Some(entity) = self.native_walk_entity(id) {
            view.on_ground = with_entity!(self, entity, e => e.on_ground());
        }
        if view.movement.is_none() {
            view.movement = self.object_movement(t, id);
        }
        view.custom_name = self.object_name(t);
        view.team = self.stand_team(id).map(|team| team.name.clone());
        if view.slots.is_empty() {
            view.slots = self.object_slots(t);
        }
        view
    }
    /// An armor stand as the predicates see it: a `LivingEntity` with equipment and effects, and
    /// a baby while it is small (`ArmorStand.isBaby`).
    fn stand_entity(&self, stand: &ArmorStand) -> EntityView {
        let defaults = &self.items().component_defaults;
        let worn = |slot: usize| {
            let stack = stand.equipment.get(slot);
            stack.map_or_else(empty_item_view, |s| slot_item_view(s, defaults))
        };
        let equipment = [MAINHAND, OFFHAND, HEAD, CHEST, LEGS, FEET, BODY];
        let slots = [
            (98, MAINHAND),
            (99, OFFHAND),
            (100, FEET),
            (101, LEGS),
            (102, CHEST),
            (103, HEAD),
            (105, BODY),
            (106, SADDLE),
        ];
        let effect = |effect: &horizon_client::mobs::StoredEffect| adv::EffectView {
            id: horizon_client::brewing::namespaced(effect.id).to_owned(),
            amplifier: effect.amplifier,
            duration: effect.duration,
            ambient: stand.ambient_effects.contains(&effect.id),
            visible: !stand.hidden_effects.contains(&effect.id),
        };
        EntityView {
            kind: "minecraft:armor_stand".into(),
            position: [stand.position.x, stand.position.y, stand.position.z],
            baby: stand.small,
            fall_flying: stand.fall_flying,
            tick_count: Some(stand.age),
            equipment: equipment.map(|slot| Some(worn(slot))),
            slots: slots.map(|(id, slot)| (id, worn(slot))).into(),
            effects: stand.effects.iter().map(effect).collect(),
            ..EntityView::default()
        }
    }
    /// `Entity.getKnownMovement`: its own velocity. Of an entity Horizon does not move, that is
    /// the `Motion` it was loaded with. `None` for the dragon and a fishing hook, whose velocity
    /// is kept elsewhere.
    fn object_movement(&self, t: Target, id: u32) -> Option<adv::MovementView> {
        if let Some(entity) = self.native_walk_entity(id) {
            let (v, fall_distance) =
                with_entity!(self, entity, e => (e.velocity(), e.current_fall_distance()));
            return Some(adv::MovementView {
                per_tick: [v.x, v.y, v.z],
                fall_distance,
            });
        }
        if matches!(t, Target::Dragon(_) | Target::Hook(_)) {
            return None;
        }
        let motion = self.saved_entity(t).and_then(|tag| tag.get("Motion"));
        Some(adv::MovementView {
            per_tick: motion.and_then(read_vec3).unwrap_or_default(),
            fall_distance: 0.0,
        })
    }
    /// `Entity.getCustomName`, as the `minecraft:custom_name` component.
    fn object_name(&self, t: Target) -> Option<Value> {
        let live = match t {
            Target::Stand(id) => {
                let stand = self.armor_stands.iter().find(|a| a.id == id)?;
                return stand.custom_name.as_ref().map(Text::component);
            }
            Target::General(id) => {
                let name = self.general_row(id)?.custom_name.as_ref();
                return name.map(Text::component);
            }
            Target::Frame(id) => self
                .item_frames
                .iter()
                .find(|f| f.id == id)
                .and_then(|f| f.custom_name.as_ref()),
            Target::Cushion(id) => self
                .cushions
                .iter()
                .find(|c| c.id == id)
                .and_then(|c| c.custom_name.as_ref()),
            _ => None,
        };
        live.or_else(|| self.saved_entity(t)?.get("CustomName"))
            .map(horizon_client::scoreboard::tag_to_json)
    }
    /// `Entity.getSlot`: the item of a frame, a dropped item or an item display, and the
    /// contents of a chest or hopper minecart and of a chest boat (`getChestVehicleSlot`).
    /// Loot that was not rolled yet is not: vanilla rolls it for the predicate.
    fn object_slots(&self, t: Target) -> BTreeMap<i32, ItemView> {
        let defaults = &self.items().component_defaults;
        let slot = |stack: Option<&ItemStack>| {
            stack.map_or_else(empty_item_view, |s| slot_item_view(s, defaults))
        };
        let (id, items) = match t {
            Target::Frame(id) => {
                let Some(frame) = self.item_frames.iter().find(|f| f.id == id) else {
                    return BTreeMap::new();
                };
                return BTreeMap::from([(0, slot(frame.item.as_ref()))]);
            }
            Target::Item(id) => {
                let Some(item) = self.dropped.iter().find(|i| i.id == id) else {
                    return BTreeMap::new();
                };
                return BTreeMap::from([(0, slot(Some(&item.stack)))]);
            }
            Target::Other(_) if self.target_type(t) == "minecraft:item_display" => {
                let item = self.saved_entity(t).and_then(|tag| tag.get("item"));
                let item = item.and_then(horizon_client::save::item_from_nbt);
                return BTreeMap::from([(0, slot(item.as_ref()))]);
            }
            Target::Cart(id) => {
                let cart = self.carts.iter().find(|c| c.id == id);
                let cart = cart.filter(|c| c.kind.slots() > 0);
                (id, cart.map(|c| &c.items))
            }
            Target::Boat(id) => {
                let boat = self.boats.iter().find(|b| b.id == id && b.chest);
                (id, boat.map(|b| &b.items))
            }
            _ => return BTreeMap::new(),
        };
        let Some(items) = items else {
            return BTreeMap::new();
        };
        // The items are in the menu's copy while somebody has it open.
        let key = (i32::MAX - 15, CART_KEY_Y, id as i32);
        let items = match self.world.block_entities.get(&key) {
            Some(crate::game::BlockEntity::Chest(open)) => open,
            _ => items,
        };
        (0..).zip(items.iter().map(|s| slot(s.as_ref()))).collect()
    }
    /// `Entity.getPassengers` as the predicates see them, each with its own passengers.
    pub(super) fn passenger_views(&self, vehicle: u32) -> Vec<EntityView> {
        let mut views: Vec<EntityView> = self
            .ordered_live_passengers(vehicle)
            .into_iter()
            .filter_map(|id| self.level_entity(id as i32))
            .map(|rider| self.unmounted_view_of(rider, true))
            .collect();
        for (_, id, player) in self.seated_passengers(vehicle) {
            if !player {
                continue;
            }
            if id == self.lan_acting_entity.unwrap_or(0) {
                views.extend(self.rider_entity(vehicle, true));
            } else if let Some(host) = &self.lan
                && let Some(guest) = host.hub.guests.find_entity(id as i32, |_| true)
            {
                views.push(self.unmounted_view_of(Target::Guest(guest.conn), true));
            }
        }
        views
    }
}
