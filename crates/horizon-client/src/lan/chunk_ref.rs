//! The server's side of unchanged chunks (`horizon_protocol::chunk_ref`, arismoko/horizon#26733):
//! the hash of what each column's chunk packet says, and what each player holds.
//!
//! A hash is over the packet body without its block entity list, which a reference carries
//! again, so a block entity's tag never goes stale. Everything else in the body (blocks, biomes,
//! light, heightmaps) comes from the column's sections and from which of its neighbours' sections
//! have blocks. Sections are immutable behind `Arc` (an edit moves a section, `chunks::Encoded`),
//! so a hash holds while the column has the same sections and the same neighbour mask: it is
//! computed once per version and shared by every player, and nothing has to invalidate it.
//!
//! An unload keeps the hash. A column loaded again has new sections, so its stored form is
//! fingerprinted once and compared with the one the hash was made of; a match ties the hash to
//! the new sections without encoding anything. The hashes are not saved: after a restart each
//! column is encoded once more.

use std::{
    hash::Hash,
    path::Path,
    sync::{Arc, Mutex, OnceLock, Weak, atomic::Ordering},
};

use horizon_protocol::{
    buf::{Codec, List, Writer},
    chunk::BlockEntityInfo,
    chunk_ref::{self, Message},
    packets::{configuration::CustomPayload, play},
};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::Xxh3;

use super::{chunk_cache::stats, chunks::ChunkEncoder};
use crate::{
    chunk::{Chunk, Section},
    chunk_store,
    fast_hash::{FxHashMap, FxHashSet},
    section_mask::SectionMask,
    world::World,
};

/// Hashes a player holds that the server remembers: what the client answered with, and what it
/// was sent since. Past this, later chunks are sent in full again.
const MAX_HOLDS: usize = 1 << 16;
/// Entries stored between sweeps that let go of unloaded columns' sections.
const SWEEP: usize = 4096;
/// Columns remembered in one level before it starts again.
const MAX_COLUMNS: usize = 1 << 17;

/// The chunk hashes a player's client holds, as [`chunk_ref::short`] gives them.
pub struct Holds(Mutex<FxHashSet<u32>>);

impl Holds {
    /// Whether the client holds nothing of this world.
    pub(super) fn is_empty(&self) -> bool {
        self.0.lock().unwrap().is_empty()
    }
    fn has(&self, hash: u64) -> bool {
        self.0.lock().unwrap().contains(&chunk_ref::short(hash))
    }
    fn add(&self, hash: u64) {
        let mut held = self.0.lock().unwrap();
        if held.len() < MAX_HOLDS {
            held.insert(chunk_ref::short(hash));
        }
    }
    fn remove(&self, hash: u64) {
        self.0.lock().unwrap().remove(&chunk_ref::short(hash));
    }
}

/// A connection's `horizon:chunk_cache` answer in configuration.
#[derive(Default)]
pub struct Capability {
    asked: bool,
    held: Option<Vec<u32>>,
}

impl Capability {
    /// The query for a server's `world`, marking it asked.
    pub fn query(&mut self, world: u64) -> CustomPayload {
        self.asked = true;
        CustomPayload {
            channel: chunk_ref::CHANNEL.into(),
            data: chunk_ref::query(world),
        }
    }
    pub fn receive(&mut self, data: &[u8]) -> Result<(), String> {
        if !self.asked || self.held.is_some() {
            return Err("chunk cache: an answer nobody asked for".into());
        }
        self.held = Some(chunk_ref::read_answer(data).map_err(|e| e.to_string())?);
        Ok(())
    }
    /// What the player holds; none for a client that did not answer.
    pub fn holds(&self) -> Option<Arc<Holds>> {
        let held = self.held.as_ref()?;
        Some(Arc::new(Holds(Mutex::new(held.iter().copied().collect()))))
    }
}

/// What a column's chunk packet says, while its sections and neighbour mask are the same.
struct Entry {
    /// The column's sections, while it is loaded: empty once a sweep found it gone.
    sections: Vec<Weak<Section>>,
    /// [`fingerprint`] of those sections' stored form.
    content: u64,
    around: SectionMask,
    hash: u64,
    /// What a reference lets the client check its entry by.
    digest: u64,
    /// Where the block entity list starts in the body, and the bytes after it (the light).
    tags_at: usize,
    after_tags: usize,
    /// The section, cell and state of each block that may have a block entity.
    candidates: Arc<[(u16, u16, u32)]>,
}

impl Entry {
    fn same_sections(&self, chunk: &Chunk) -> bool {
        self.sections.len() == chunk.sections.len()
            && self
                .sections
                .iter()
                .zip(&chunk.sections)
                .all(|(w, s)| std::ptr::eq(w.as_ptr(), Arc::as_ptr(s)))
    }

    fn known(&self) -> Known {
        Known {
            hash: self.hash,
            digest: self.digest,
            tags_at: self.tags_at,
            after_tags: self.after_tags,
            candidates: self.candidates.clone(),
        }
    }
}

/// What an [`Entry`] says about the column's packet, taken out of the lock.
struct Known {
    hash: u64,
    digest: u64,
    tags_at: usize,
    after_tags: usize,
    candidates: Arc<[(u16, u16, u32)]>,
}

/// A hash of the column's sections as they are stored: cheap to take beside encoding them, and
/// equal for a column loaded twice from the same save.
fn fingerprint(chunk: &Chunk, key: u64) -> u64 {
    let mut state = Xxh3::with_seed(key);
    for section in &chunk.sections {
        section.blocks.hash_storage(&mut state);
        section.biomes.hash_storage(&mut state);
        section.light.hash(&mut state);
    }
    state.digest()
}

#[derive(Default)]
struct Hashes {
    levels: FxHashMap<String, FxHashMap<(i32, i32), Entry>>,
    stored: usize,
}

/// The file in the world folder holding two random secrets, neither ever sent: the one the world's
/// name for each player is made of ([`Server::world`]), then the key of its chunk hashes. Neither
/// has anything to do with the seed.
const ID_FILE: &str = "horizon_chunk_cache.id";

/// The world's secrets, made on first use. A world whose file is missing or unreadable makes
/// new ones, which only costs its clients their cached chunks.
fn identity(root: &Path) -> ([u8; 16], u64) {
    let path = root.join(ID_FILE);
    let stored: Option<[u8; 24]> = std::fs::read(&path).ok().and_then(|b| b.try_into().ok());
    let bytes = stored.unwrap_or_else(|| {
        let mut bytes = [0; 24];
        getrandom::fill(&mut bytes).expect("OS random generator");
        if let Err(e) = std::fs::create_dir_all(root).and_then(|()| std::fs::write(&path, bytes)) {
            log::warn!("[chunk-cache] {}: {e}", path.display());
        }
        bytes
    });
    let (name, key) = bytes.split_at(16);
    (
        name.try_into().unwrap(),
        u64::from_le_bytes(key.try_into().unwrap()),
    )
}

/// The server's: shared by every hub and player.
#[derive(Default)]
pub struct Server {
    /// [`identity`]: the secret of the world's names, and the hashes' key.
    world: OnceLock<([u8; 16], u64)>,
    hashes: Mutex<Hashes>,
}

impl Server {
    /// Name the world saved at `root`; until then no client is asked what it holds.
    pub fn open(&self, root: &Path) {
        self.world.get_or_init(|| identity(root));
    }

    /// What names the world in the query to `player`: another for each, so that a server which
    /// learned its own name for the world cannot open the store a player has of it.
    pub fn world(&self, player: u128) -> Option<u64> {
        let digest = Sha256::new()
            .chain_update(self.world.get()?.0)
            .chain_update(player.to_le_bytes())
            .finalize();
        digest.first_chunk().map(|b| u64::from_le_bytes(*b))
    }

    /// What is known of the column as it is, if its hash is `wanted`: by its sections'
    /// addresses, or for a column loaded again by their content, after which the addresses are
    /// its new ones. The content is fingerprinted outside the lock, which every level shares.
    fn known(
        &self,
        level: &str,
        chunk: &Chunk,
        around: SectionMask,
        key: u64,
        wanted: impl Fn(u64) -> bool,
    ) -> Option<Known> {
        let at = (chunk.x, chunk.z);
        let content = {
            let hashes = self.hashes.lock().unwrap();
            let e = hashes.levels.get(level)?.get(&at)?;
            if e.around != around || !wanted(e.hash) {
                return None;
            }
            if e.same_sections(chunk) {
                return Some(e.known());
            }
            e.content
        };
        if fingerprint(chunk, key) != content {
            return None;
        }
        let mut hashes = self.hashes.lock().unwrap();
        let e = hashes.levels.get_mut(level)?.get_mut(&at)?;
        // Another thread may have replaced it meanwhile.
        if e.around != around || e.content != content || !wanted(e.hash) {
            return None;
        }
        stats().ref_reloads.fetch_add(1, Ordering::Relaxed);
        e.sections = chunk.sections.iter().map(Arc::downgrade).collect();
        Some(e.known())
    }

    /// The column's hash and where its tags are, computed from `body`, its packet's payload as
    /// `encoder` wrote it now, unless it is known. None for a body that cannot be read.
    pub(super) fn hash(
        &self,
        level: &str,
        encoder: &ChunkEncoder,
        chunk: &Chunk,
        around: SectionMask,
        body: &[u8],
    ) -> Option<(u64, std::ops::Range<usize>)> {
        let key = self.world.get()?.1;
        if let Some(k) = self.known(level, chunk, around, key, |_| true) {
            return Some((k.hash, k.tags_at..body.len().checked_sub(k.after_tags)?));
        }
        let started = std::time::Instant::now();
        let tags = chunk_ref::tags_range(body).ok()?;
        let mut hasher = Xxh3::with_seed(key);
        hasher.update(&body[..tags.start]);
        hasher.update(&body[tags.end..]);
        let hash = hasher.digest();
        let entry = Entry {
            sections: chunk.sections.iter().map(Arc::downgrade).collect(),
            content: fingerprint(chunk, key),
            around,
            hash,
            digest: chunk_store::digest(&body[..tags.start], &body[tags.end..]),
            tags_at: tags.start,
            after_tags: body.len() - tags.end,
            candidates: encoder.entity_candidates(chunk).into(),
        };
        stats().ref_hashes.fetch_add(1, Ordering::Relaxed);
        stats()
            .ref_hash_ns
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut hashes = self.hashes.lock().unwrap();
        hashes.stored += 1;
        if hashes.stored.is_multiple_of(SWEEP) {
            for level in hashes.levels.values_mut() {
                for e in level.values_mut() {
                    if e.sections.iter().all(|w| w.strong_count() == 0) {
                        e.sections = Vec::new();
                    }
                }
            }
        }
        let columns = hashes.levels.entry(level.to_owned()).or_default();
        if columns.len() >= MAX_COLUMNS {
            columns.clear();
        }
        columns.insert((chunk.x, chunk.z), entry);
        Some((hash, tags))
    }

    /// The reference to send, and its hash, for a column `holds` has, without encoding it: none when its hash is
    /// not known or the client does not hold it.
    pub(super) fn reference(
        &self,
        level: &str,
        encoder: &ChunkEncoder,
        chunk: &Chunk,
        world: &World,
        around: SectionMask,
        holds: &Holds,
    ) -> Option<(u64, Vec<u8>)> {
        let key = self.world.get()?.1;
        let Known {
            hash,
            digest,
            candidates,
            ..
        } = self.known(level, chunk, around, key, |hash| holds.has(hash))?;
        let mut entities: Vec<BlockEntityInfo> = candidates
            .iter()
            .filter_map(|&(section, cell, state)| {
                encoder.chunk_entity_info(
                    chunk,
                    &world.block_entities,
                    usize::from(section),
                    cell,
                    state,
                )
            })
            .collect();
        ChunkEncoder::order_chunk_entities(chunk, &mut entities);
        let mut tags = Writer::new();
        List::<BlockEntityInfo>::write(&entities, &mut tags);
        (tags.data.len() <= chunk_ref::MAX_TAGS).then(|| {
            stats().references.fetch_add(1, Ordering::Relaxed);
            let at = chunk_ref::Chunk {
                x: chunk.x,
                z: chunk.z,
                hash,
            };
            (hash, payload(&Message::Reference(at, digest, tags.data)))
        })
    }

    /// What goes before a full chunk, and records that the client now holds it.
    pub(super) fn store(
        &self,
        chunk: &Chunk,
        holds: &Holds,
        (hash, tags): (u64, std::ops::Range<usize>),
    ) -> Vec<u8> {
        holds.add(hash);
        payload(&Message::Store(
            chunk_ref::Chunk {
                x: chunk.x,
                z: chunk.z,
                hash,
            },
            tags,
        ))
    }

    /// The client has `hash`.
    pub(super) fn holds(holds: &Holds, hash: u64) -> bool {
        holds.has(hash)
    }

    /// The client's entry was gone.
    pub(super) fn lost(holds: &Holds, hash: u64) {
        holds.remove(hash);
    }
}

fn payload(message: &Message) -> Vec<u8> {
    play::Clientbound::CustomPayload(CustomPayload {
        channel: chunk_ref::CHANNEL.into(),
        data: chunk_ref::encode(message),
    })
    .encode()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Light;
    use horizon_protocol::registry::Builtin;

    #[test]
    fn a_hash_holds_until_what_the_packet_says_changes() {
        let states = [("minecraft:air", false), ("minecraft:stone", false)]
            .map(|(n, fluid)| (Arc::<str>::from(n), fluid));
        let biomes = ["a".to_owned(), "b".to_owned()];
        let encoder = ChunkEncoder::new(states, &Builtin::default(), &biomes, &biomes);
        let server = Server::default();
        let root = std::env::temp_dir().join(format!("horizon-chunk-ref-{}", std::process::id()));
        server.open(&root);
        let world = World::new(horizon_world::registry::BlockStateId(0), 0);
        let mut chunk = Chunk::empty(2, -7);
        chunk.set(1, 4, 1, 1);
        let holds = Holds(Mutex::default());
        // Every neighbour has blocks: every light layer is in the packet.
        let around = SectionMask::ALL;
        // The hash of the column as it is, after which the client holds it.
        let sent = |chunk: &Chunk, around| {
            let body = encoder.body_with(chunk, &world, &|_, _| Some(SectionMask::ALL));
            let (hash, tags) = server
                .hash("minecraft:overworld", &encoder, chunk, around, &body[1..])
                .unwrap();
            holds.add(hash);
            assert!(tags.end < body.len());
            hash
        };
        let unchanged = |chunk: &Chunk, around| {
            server
                .reference(
                    "minecraft:overworld",
                    &encoder,
                    chunk,
                    &world,
                    around,
                    &holds,
                )
                .is_some()
        };
        let mut hash = sent(&chunk, around);
        assert!(unchanged(&chunk, around));
        // Which neighbours have blocks decides which light layers the packet has.
        assert!(!unchanged(&chunk, SectionMask::EMPTY));
        type Edit = fn(&mut Chunk);
        let edits: [(&str, Edit); 3] = [
            ("a block", |c| {
                c.set(3, 4, 3, 1);
            }),
            ("light alone", |c| {
                Arc::make_mut(&mut c.sections[4]).light = Light::Uniform(0x3A);
            }),
            ("a biome alone", |c| {
                Arc::make_mut(&mut c.sections[2]).biomes.set(0, 1);
            }),
        ];
        for (what, edit) in edits {
            edit(&mut chunk);
            assert!(!unchanged(&chunk, around), "{what}");
            let next = sent(&chunk, around);
            assert_ne!(next, hash, "{what}");
            assert!(unchanged(&chunk, around), "{what}");
            hash = next;
        }
        // Unloaded and loaded again as it was: new sections, the same hash, nothing encoded.
        let mut loaded = Chunk::empty(2, -7);
        for (to, from) in loaded.sections.iter_mut().zip(&chunk.sections) {
            *to = Arc::new(Section::clone(from));
        }
        drop(chunk);
        assert!(unchanged(&loaded, around), "loaded again");
        // And not when it comes back different.
        let mut edited = Chunk::empty(2, -7);
        for (to, from) in edited.sections.iter_mut().zip(&loaded.sections) {
            *to = Arc::new(Section::clone(from));
        }
        drop(loaded);
        edited.set(5, 4, 5, 1);
        assert!(!unchanged(&edited, around), "loaded again, changed");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_world_keeps_its_name_and_two_worlds_differ() {
        let root = std::env::temp_dir().join(format!("horizon-chunk-id-{}", std::process::id()));
        let name = |dir: &str| {
            let server = Server::default();
            server.open(&root.join(dir));
            assert_ne!(server.world(1), server.world(2), "to two players");
            server.world(1).unwrap()
        };
        let first = name("a");
        assert_eq!(name("a"), first, "after a restart");
        assert_ne!(name("b"), first);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_answer_is_taken_once_and_only_when_asked() {
        let answer = chunk_ref::answer(&[4, 5]);
        let mut capability = Capability::default();
        assert!(capability.receive(&answer).is_err(), "unasked");
        capability.query(1);
        assert!(capability.holds().is_none(), "no answer, no references");
        capability.receive(&answer).unwrap();
        assert!(capability.receive(&answer).is_err(), "twice");
        let holds = capability.holds().unwrap();
        assert!(holds.has(4) && !holds.has(6));
    }
}
