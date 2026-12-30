//! A mod's entity with mobs on it, in a cart that goes through a Nether portal.
use super::*;
use crate::game::general::save_load_tests::{record_tag, with_types};
use crate::game::{
    minecarts::{CartKind, Minecart},
    region_teleport_tests::on_server_stack,
    regions::tests as regions_tests,
};
use horizon_client::{
    chunk::Chunk,
    entity_nbt::{kind, uuid},
    items::ItemStack,
    mobs::Mob,
    save::{LevelShape, SaveDir},
};
use std::sync::Arc;

type Uuid = [i32; 4];
const CART: Uuid = [6, 0, 0, 9];
const ROBOT: Uuid = [6, 0, 0, 1];
const PIG: Uuid = [6, 0, 0, 2];
const PASSENGER: Uuid = [6, 0, 0, 3];
const LAST: Uuid = [6, 0, 0, 4];

/// A world that is open, with one chunk.
fn open(g: &mut Game<'_>) {
    g.build_registries();
    g.options.dedicated = Some(Vec::new());
    g.native_lifecycle.world_open_ready().unwrap();
    (g.world.chunks).insert((0, 0), Arc::new(Chunk::empty(0, 0)));
}

fn at() -> Vec3 {
    Vec3::new(8.5, 70.0, 8.5)
}

fn robot(g: &mut Game<'_>, uuid: Uuid, payload: &[u8]) -> u32 {
    let tag = record_tag("mymod:robot", uuid, payload, Vec::new());
    g.load_listed("mymod:robot", None, None, tag).unwrap();
    let row = g.resident_entities.general.rows.len() - 1;
    g.resident_entities.general.rows[row].position = at();
    g.resident_entities.general.rows[row].id
}

fn pig(g: &mut Game<'_>, uuid: Uuid, item: &str) -> u32 {
    let pig = g.take_entity_id();
    let kind = g.res.mob_types().get("minecraft:pig").unwrap().clone();
    let mut mob = Mob::new(pig, kind, at(), 0.0);
    mob.extra.equipment[0] = Some(ItemStack::new(item, 1));
    g.mobs.push(mob);
    g.persist.uuids.insert(pig, uuid);
    pig
}

fn mounts(g: &mut Game<'_>, rider: u32, vehicle: u32) {
    let (rider, vehicle) = (g.entity(rider).unwrap(), g.entity(vehicle).unwrap());
    assert!(g.entity_start_riding(rider, vehicle, true));
}

/// A cart in the Overworld that a robot rides, and on it a pig with a diamond: the cart's and the robot's ID.
fn ready(g: &mut Game<'_>) -> (u32, u32) {
    open(g);
    let cart = g.take_entity_id();
    (g.carts).push(Minecart::new(cart, CartKind::Rideable, at()));
    let robot = robot(g, ROBOT, b"cargo");
    let pig = pig(g, PIG, "minecraft:diamond");
    mounts(g, robot, cart);
    mounts(g, pig, robot);
    (cart, robot)
}

/// The cart goes through a portal at its place.
fn departs(g: &mut Game<'_>, cart: u32) {
    let at = g.carts.iter().find(|c| c.id == cart).unwrap().position;
    let entry = BlockPos::new(
        at.x.floor() as i32,
        at.y.floor() as i32,
        at.z.floor() as i32,
    );
    let registry = &g.pack.assets.registry;
    let portal = registry.default_state("minecraft:nether_portal").unwrap();
    g.world.set(entry.x, entry.y, entry.z, portal).unwrap();
    g.send_through_portal(cart, entry);
    assert_eq!(g.portals.arrivals.len(), 1);
    assert!(g.carts.is_empty());
}

/// It lands in the level it is on its way to, which is the level in place afterwards: its new ID.
fn lands(g: &mut Game<'_>) -> u32 {
    let plan = g.portals.arrivals[0].plan;
    g.enter_level(plan.dim).unwrap();
    let (cx, cz) = (plan.approximate.x >> 4, plan.approximate.z >> 4);
    for z in cz - 1..=cz + 1 {
        for x in cx - 1..=cx + 1 {
            if !g.streaming.is_lit(x, z) {
                (g.streaming).insert_remote(&mut g.world, Chunk::empty(x, z));
            }
        }
    }
    g.land_portal_arrivals();
    assert!(g.portals.arrivals.is_empty());
    assert_eq!(g.carts.len(), 1);
    g.carts[0].id
}

/// The server stops with the cart on its way: the game that opens the world next.
fn stops(g: &mut Game<'_>) -> Box<Game<'static>> {
    g.save_portal_arrivals(true);
    let mut opened = regions_tests::spare_game(g);
    opened.world_root = g.world_root.clone();
    opened.build_registries();
    (opened.native_lifecycle).share_world_from(&g.native_lifecycle);
    opened.load_portal_arrivals();
    assert_eq!(opened.portals.arrivals.len(), 1);
    opened
}

/// The mobs in the level: each one's UUID, what it holds and what it rides.
fn mobs(g: &Game<'_>) -> Vec<(Uuid, String, Option<u32>)> {
    (g.mobs.iter())
        .map(|m| {
            let stack = m.extra.equipment[0].as_ref().expect("lost its stack");
            (
                g.persist.uuids[&m.id],
                stack.item.to_string(),
                m.extra.mount,
            )
        })
        .collect()
}

#[test]
#[ignore = "daily"]
fn a_mob_on_a_mods_entity_lands_after_a_stop_on_the_way() {
    on_server_stack(|| {
        with_types(|g| {
            let world = tempfile::tempdir().unwrap();
            g.world_root = world.path().to_path_buf();
            let (cart, _) = ready(g);
            departs(g, cart);
            let mut g = stops(g);
            let cart = lands(&mut g);
            let rows = &g.resident_entities.general.rows;
            assert_eq!(rows.len(), 1, "the robot");
            assert_eq!((rows[0].uuid, rows[0].mount), (ROBOT, Some(cart)));
            assert_eq!(rows[0].payload_bytes, b"cargo");
            assert_eq!(
                mobs(&g),
                [(PIG, "minecraft:diamond".into(), Some(rows[0].id))]
            );
            let (pig, cart) = (g.mobs[0].position, g.carts[0].position);
            assert!(
                (pig.x - cart.x).abs() < 1.0 && (pig.z - cart.z).abs() < 1.0,
                "the pig at {pig:?}, the cart at {cart:?}"
            );
        });
    });
}

/// Mobs and other riders of a mod's entity are saved apart: after a trip each has its own things and its place.
#[test]
#[ignore = "daily"]
fn whoever_rides_a_mods_entity_keeps_their_own_things_through_a_portal() {
    fn arrives(g: &mut Game<'_>, stop: bool) {
        let cart = lands(g);
        let rows = &g.resident_entities.general.rows;
        let row = |uuid: Uuid| rows.iter().find(|r| r.uuid == uuid).expect("not there");
        let (robot, passenger) = (row(ROBOT), row(PASSENGER));
        assert_eq!(rows.len(), 2);
        assert_eq!(
            (robot.mount, &robot.payload_bytes[..]),
            (Some(cart), &b"cargo"[..])
        );
        assert_eq!(
            (passenger.mount, &passenger.payload_bytes[..]),
            (Some(robot.id), &b"other"[..])
        );
        let (robot, between) = (robot.id, passenger.vehicle_order);
        let mut there = mobs(g);
        there.sort();
        assert_eq!(
            there,
            [
                (PIG, "minecraft:diamond".into(), Some(robot)),
                (LAST, "minecraft:emerald".into(), Some(robot)),
            ],
            "after a stop: {stop}"
        );
        if !stop {
            // A live trip also keeps the order they boarded in.
            let boarded = |uuid: Uuid| {
                let mob = g.mobs.iter().find(|m| g.persist.uuids[&m.id] == uuid);
                mob.unwrap().extra.vehicle_order
            };
            assert!(boarded(PIG) < between && between < boarded(LAST));
        }
    }
    on_server_stack(|| {
        for stop in [false, true] {
            with_types(|g| {
                let world = tempfile::tempdir().unwrap();
                g.world_root = world.path().to_path_buf();
                let (cart, robot_id) = ready(g);
                let passenger = robot(g, PASSENGER, b"other");
                mounts(g, passenger, robot_id);
                let last = pig(g, LAST, "minecraft:emerald");
                mounts(g, last, robot_id);
                departs(g, cart);
                match stop {
                    true => arrives(&mut stops(g), stop),
                    false => arrives(g, stop),
                }
            });
        }
    });
}

/// The entity of a mod that is not there is not in the level: its saved record rides the cart, and in it the
/// pig and another entity.
#[test]
#[ignore = "daily"]
fn a_mob_in_the_record_of_a_missing_mods_entity_stays_there_through_a_portal() {
    a_record_goes_through_a_portal("gone:robot");
}

/// The same for an entity whose own mod is there, but not that of one riding it.
#[test]
#[ignore = "daily"]
fn a_mob_beside_a_missing_mods_entity_stays_through_a_portal() {
    a_record_goes_through_a_portal("mymod:robot");
}

fn a_record_goes_through_a_portal(robot: &'static str) {
    /// The robot's riders by the key they are under: each one's UUID, and what it holds or carries.
    fn riders(tag: &Tag, found: &mut Vec<(&'static str, Uuid, Option<Tag>)>) {
        for key in ["Passengers", "HorizonMobPassengers"] {
            if let Some(Tag::List(list)) = tag.get(key) {
                for rider in list {
                    let held = rider.get("equipment").and_then(|e| e.get("mainhand"));
                    let own = held.map_or(rider.get("Payload"), |stack| stack.get("id"));
                    if uuid(tag) == Some(ROBOT) {
                        found.push((key, uuid(rider).unwrap(), own.cloned()));
                    }
                    riders(rider, found);
                }
            }
        }
    }
    fn arrives(g: &mut Game<'_>, case: &str) {
        let diamond = Tag::String("minecraft:diamond".into());
        let other = Tag::ByteArray(b"other".to_vec());
        let both = [
            ("Passengers", PASSENGER, Some(other)),
            ("HorizonMobPassengers", PIG, Some(diamond)),
        ];
        let cart = lands(g);
        let there = g
            .command_target_nbt(crate::game::commands::Target::Cart(cart))
            .unwrap();
        let mut found = Vec::new();
        riders(&there, &mut found);
        assert_eq!(found, both, "in the level, {case}");

        let place = Game::chunk_of(g.carts[0].position);
        g.save_entities(true).unwrap();
        g.save.flush().unwrap();
        let disk = SaveDir::new(g.save.root.clone(), LevelShape::NETHER);
        let stored = disk.load_entities(place.0, place.1);
        let mut found = Vec::new();
        stored.iter().for_each(|t| riders(t, &mut found));
        assert_eq!(found, both, "in the record, {case}");
        assert_eq!(kind(&stored[0]).as_deref(), Some("minecraft:minecart"));

        let mut opened = regions_tests::spare_game(g);
        (opened.world.chunks).insert(place, Arc::new(Chunk::empty(place.0, place.1)));
        opened.world.queue_entity_nbt(place, stored);
        opened.spawn_loaded_entities();
        let cart = opened.carts[0].id;
        let there = opened
            .command_target_nbt(crate::game::commands::Target::Cart(cart))
            .unwrap();
        let mut found = Vec::new();
        riders(&there, &mut found);
        assert_eq!(found, both, "after a reopen, {case}");
    }
    on_server_stack(move || {
        for stop in [false, true] {
            with_types(|g| {
                let world = tempfile::tempdir().unwrap();
                g.world_root = world.path().to_path_buf();
                open(g);
                let doubles =
                    |at: [f64; 3]| Tag::List(at.map(|v| Tag::Double(v.to_bits())).to_vec());
                let pig = Tag::compound([
                    ("id", Tag::String("minecraft:pig".into())),
                    ("UUID", Tag::IntArray(PIG.to_vec())),
                    ("Pos", doubles([8.5, 70.0, 8.5])),
                    (
                        "equipment",
                        Tag::compound([(
                            "mainhand",
                            Tag::compound([
                                ("id", Tag::String("minecraft:diamond".into())),
                                ("count", Tag::Int(1)),
                            ]),
                        )]),
                    ),
                ]);
                let other = record_tag("gone:rider", PASSENGER, b"other", Vec::new());
                let mut record = record_tag(robot, ROBOT, b"cargo", vec![other]);
                if let Tag::Compound(fields) = &mut record {
                    fields.insert("HorizonMobPassengers".into(), Tag::List(vec![pig]));
                }
                let cart = Tag::compound([
                    ("id", Tag::String("minecraft:minecart".into())),
                    ("UUID", Tag::IntArray(CART.to_vec())),
                    ("Pos", doubles([8.5, 70.0, 8.5])),
                    ("Passengers", Tag::List(vec![record])),
                ]);
                g.world.queue_entity_nbt((0, 0), vec![cart]);
                g.spawn_loaded_entities();
                assert_eq!(g.carts.len(), 1);
                assert!(g.mobs.is_empty() && g.resident_entities.general.rows.is_empty());
                let cart = g.carts[0].id;
                departs(g, cart);
                let case = format!("{robot}, after a stop: {stop}");
                match stop {
                    true => arrives(&mut stops(g), &case),
                    false => arrives(g, &case),
                }
            });
        }
    });
}
