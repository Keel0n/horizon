//! Unchanged chunks over a real connection (arismoko/horizon#26733): a host (`Lan` and `Hub`) and a
//! client (`net::Session`) on loopback. A rejoin takes references for what is unchanged and ends
//! with the chunk packets a client with nothing cached is sent. No prepared resources are needed.
extern crate horizon_client_lib as horizon_client;
use horizon_client::{
    chunk::{Chunk, MIN_Y},
    chunk_ref_net::{MISSED, REFERENCED},
    chunk_store::Store,
    lan::{
        Lan, NetConfig,
        chunks::ChunkEncoder,
        data::SyncData,
        hub::{HostEvent, Hub, HubConfig, TickCtx},
    },
    net::{Event, Session},
    world::World,
};
use horizon_protocol::packets::{
    Empty,
    configuration::ClientInformation,
    play::{self, Clientbound as C, Serverbound as S},
};
use horizon_world::{
    item_defaults::ItemData,
    native_load_context::{DataLoadOrigin, LoadContext, LoadInputs},
    registry::BlockStateId,
};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, atomic::Ordering::Relaxed},
    time::{Duration, Instant},
};

const STONE: u32 = 1;

fn flat_world() -> World {
    let mut world = World::new(BlockStateId(0), 0);
    for cz in -4..=4 {
        for cx in -4..=4 {
            let mut chunk = Chunk::empty(cx, cz);
            for z in 0..16 {
                for x in 0..16 {
                    chunk.set(x, MIN_Y + 4, z, STONE);
                }
            }
            chunk.lit = true;
            world.chunks.insert((cx, cz), Arc::new(chunk));
        }
    }
    world
}

/// A hub over an flat world, ticked by the test as the game loop would.
struct Host {
    hub: Hub,
    world: World,
    next_entity: u32,
}

impl Host {
    fn start() -> Self {
        let sync = Arc::new(SyncData::empty());
        let net = NetConfig {
            announce: false,
            ..NetConfig::loopback(0, "Chunk references".into(), 8)
        };
        let lan = Lan::start_with(sync.clone(), net).unwrap();
        let world_dir =
            std::env::temp_dir().join(format!("horizon-chunk-join-{}", std::process::id()));
        lan.shared.chunk_refs.open(&world_dir);
        let encoder = ChunkEncoder::new(
            ["minecraft:air", "minecraft:stone"].map(|n| (Arc::<str>::from(n), false)),
            &horizon_protocol::registry::Builtin::default(),
            &[],
            &[],
        );
        let config = HubConfig {
            allow_flight: false,
            default_game_mode: 0,
            guest_commands: false,
            force_game_mode: false,
            hardcore: false,
            view_distance: 3,
            simulation_distance: 3,
            integrated: true,
            dimension: "minecraft:overworld".into(),
            seed: 1,
            max_players: 8,
            levels: Default::default(),
            level_seeds: Default::default(),
        };
        let load = Arc::new(
            load_context(DataLoadOrigin::ServerDataLoad)
                .loop_context(horizon_world::native_load_context::LoopSide::Server, []),
        );
        Self {
            hub: Hub::new(lan, sync, encoder, config, load),
            world: flat_world(),
            next_entity: 100,
        }
    }

    fn port(&self) -> u16 {
        self.hub.lan.port
    }

    fn tick(&mut self) {
        let mut ctx = TickCtx {
            sea_level: 63,
            world: &mut self.world,
            entities: &[],
            next_entity: &mut self.next_entity,
            spawn: [8.5, f64::from(MIN_Y + 5), 8.5],
            spawn_angle: [0.0; 2],
            spawn_dimension: "minecraft:overworld",
            difficulty: 2,
            difficulty_locked: false,
            clock_rate: 1.0,
            tick_rate: 20.0,
            tick_frozen: false,
            tick_steps: Default::default(),
            collision: None,
            border: &horizon_client::worldborder::WorldBorder::default(),
            streaming: None,
        };
        for event in self.hub.tick(&mut ctx) {
            if let HostEvent::Joined(conn) = event {
                self.hub.place_new_player(conn, &mut ctx);
            }
        }
    }
}

fn load_context(origin: DataLoadOrigin) -> LoadContext {
    LoadContext::new(
        origin,
        Arc::new(LoadInputs::new(BTreeMap::new(), Default::default())),
        [],
    )
}

/// A folder with the empty item data a client session loads, removed when dropped.
struct Resources(std::path::PathBuf);

impl Resources {
    fn new(name: &str) -> (Self, Arc<ItemData>) {
        let root = std::env::temp_dir().join(format!(
            "horizon-chunk-ref-join-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("items.json"), "{}").unwrap();
        let data = ItemData::load(&root, load_context(DataLoadOrigin::ClientPreload)).unwrap();
        (Self(root), Arc::new(data))
    }
}

impl Drop for Resources {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Join, and take every chunk of the view as the game would be handed it.
fn join(host: &mut Host, data: &Arc<ItemData>) -> BTreeMap<(i32, i32), Vec<u8>> {
    let mut session = Session::connect(
        &format!("127.0.0.1:{}", host.port()),
        "Alex",
        None,
        ClientInformation::new(8),
        Arc::new(Default::default()),
        Arc::clone(data),
    );
    let mut columns = BTreeMap::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    // At view distance three even the four corners of this 9×9 world are tracked.
    // A quiet socket can also mean the next batch has yet to arrive.
    let expected = host.world.chunks.len();
    while columns.len() < expected {
        assert!(Instant::now() < deadline, "{} columns", columns.len());
        host.tick();
        for receipt in session.poll() {
            let (event, _credit) = receipt.into_parts();
            let packets = match event {
                Event::Packet(p) => vec![*p],
                Event::Bundle(events) => events
                    .into_iter()
                    .filter_map(|e| match e {
                        Event::Packet(p) => Some(*p),
                        _ => None,
                    })
                    .collect(),
                Event::Disconnected { reason, .. } => panic!("disconnected: {reason}"),
                _ => Vec::new(),
            };
            for packet in packets {
                match packet {
                    C::PlayerPosition(p) => {
                        session.send(S::AcceptTeleportation(play::AcceptTeleportation {
                            id: p.teleport,
                            x: p.position[0],
                            y: p.position[1],
                            z: p.position[2],
                            yaw: 0.0,
                            pitch: 0.0,
                        }));
                        session.send(S::PlayerLoaded(Empty));
                    }
                    C::ChunkBatchFinished(_) => {
                        session.send(S::ChunkBatchReceived(play::ChunkBatchReceived {
                            chunks_per_tick: 64.0,
                        }));
                    }
                    C::LevelChunkWithLight(p) => {
                        columns.insert((p.x, p.z), C::LevelChunkWithLight(p).encode());
                    }
                    _ => {}
                }
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    session.disconnect();
    // Let the server see the disconnect before the next login with the same name.
    let deadline = Instant::now() + Duration::from_secs(30);
    while host.hub.online_count() != 0 {
        assert!(Instant::now() < deadline, "guest did not disconnect");
        host.tick();
        std::thread::sleep(Duration::from_millis(5));
    }
    Store::open(Path::new(""), "", 0, 0).flush();
    columns
}

fn cached_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.path().is_dir() {
            files.extend(cached_files(&entry.path()));
        } else {
            files.push(entry.path());
        }
    }
    files
}

fn taken() -> (u64, u64) {
    (REFERENCED.load(Relaxed), MISSED.load(Relaxed))
}

#[test]
fn a_rejoin_takes_references_and_ends_with_the_same_chunks() {
    let (_resources, data) = Resources::new("rejoin");
    let cache = std::env::current_dir().unwrap().join("chunk-cache");
    let _ = std::fs::remove_dir_all(&cache);
    let mut host = Host::start();
    let first = join(&mut host, &data);
    let columns = first.len() as u64;
    assert_eq!(columns, 81);
    assert!(first.keys().all(|key| host.world.chunks.contains_key(key)));
    assert_eq!(taken(), (0, 0));
    assert_eq!(cached_files(&cache).len() as u64, columns);

    let again = join(&mut host, &data);
    assert_eq!(taken(), (columns, 0));
    assert_eq!(again, first);

    // A block placed since: that column alone comes in full.
    host.world
        .set(2, MIN_Y + 8, 2, BlockStateId(STONE))
        .unwrap();
    let changed = join(&mut host, &data);
    assert_eq!(taken(), (2 * columns - 1, 0));
    assert_ne!(changed[&(0, 0)], first[&(0, 0)]);

    // Damaged entries are asked for again, and the chunks end the same.
    for file in cached_files(&cache) {
        std::fs::write(file, b"damaged").unwrap();
    }
    let mended = join(&mut host, &data);
    assert_eq!(taken().0, 2 * columns - 1);
    assert_eq!(taken().1, columns);
    assert_eq!(mended, changed);

    // And they are what a client with nothing cached is sent.
    std::fs::remove_dir_all(&cache).unwrap();
    assert_eq!(join(&mut host, &data), changed);
    let _ = std::fs::remove_dir_all(&cache);
}
