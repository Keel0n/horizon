//! The hub's part of unchanged chunks (`lan::chunk_ref`, arismoko/horizon#26733): what of a
//! player's batch goes as a reference, and a client that lost one.

use std::{ops::Range, sync::Arc};

use horizon_protocol::{buf::varint_size, chunk_ref::Message, ids::play::clientbound as ids};

use super::{Body, Hub, requeue_ring, tracked};
use crate::{chunk::Chunk, lan::chunk_ref::Holds, section_mask::SectionMask, world::World};

type Protos<'a> = &'a dyn Fn(i32, i32) -> Option<SectionMask>;

impl Hub {
    /// What the player's client holds, when it may be sent references: not under anti-xray
    /// rules, which make a body of its own, nor while a mod rules on chunk packets.
    pub(super) fn chunk_holds(&self, i: usize) -> Option<Arc<Holds>> {
        let g = &self.guests[i];
        let holds = g.sender.chunk_holds.as_ref()?;
        let ruled = crate::lan::outgoing_watch::any()
            && crate::lan::outgoing_watch::watched_body(&[ids::LEVEL_CHUNK_WITH_LIGHT as u8]);
        (!ruled && self.terrain_rules(g.conn).is_none()).then(|| holds.clone())
    }

    /// The reference in place of a column the client holds as it is now, and its hash.
    pub(super) fn chunk_reference(
        &self,
        chunk: &Chunk,
        world: &World,
        protos: Protos,
        holds: &Holds,
    ) -> Option<(u64, Vec<u8>)> {
        let around = self.encoder.around(chunk, world, protos);
        self.lan.shared.chunk_refs.reference(
            &self.config.dimension,
            &self.encoder,
            chunk,
            world,
            around,
            holds,
        )
    }

    /// The hash of `body`, the column's packet as encoded now, id included.
    pub(super) fn chunk_hash(
        &self,
        chunk: &Chunk,
        world: &World,
        protos: Protos,
        body: &[u8],
    ) -> Option<(u64, Range<usize>)> {
        let payload = body.get(varint_size(ids::LEVEL_CHUNK_WITH_LIGHT)..)?;
        let around = self.encoder.around(chunk, world, protos);
        self.lan.shared.chunk_refs.hash(
            &self.config.dimension,
            &self.encoder,
            chunk,
            around,
            payload,
        )
    }

    /// Each body of a player's batch with what goes before it: a column sent in full is tagged
    /// with its hash, or becomes a reference when the client turns out to hold it.
    pub(super) fn tag_chunks(
        &self,
        i: usize,
        batch: Vec<Body>,
        chunks: &[&Chunk],
        hashes: &[Option<(u64, Range<usize>)>],
        world: &World,
        protos: Protos,
    ) -> Vec<(Option<Vec<u8>>, Body)> {
        let holds = self.chunk_holds(i);
        batch
            .into_iter()
            .map(|body| {
                let (Some(holds), Body::Level(j)) = (holds.as_deref(), &body) else {
                    return (None, body);
                };
                let Some(hash) = hashes[*j].clone() else {
                    return (None, body);
                };
                let chunk = chunks[*j];
                if crate::lan::chunk_ref::Server::holds(holds, hash.0)
                    && let Some((hash, reference)) =
                        self.chunk_reference(chunk, world, protos, holds)
                {
                    return (None, Body::Reference((chunk.x, chunk.z), hash, reference));
                }
                let tag = self.lan.shared.chunk_refs.store(chunk, holds, hash);
                (Some(tag), body)
            })
            .collect()
    }

    /// The client could not use a reference: the column is sent again, first. Once for each
    /// reference it was sent, so that a client cannot have columns sent over and over.
    pub(super) fn chunk_miss(&mut self, i: usize, data: &[u8]) {
        let Ok(Message::Miss(miss)) = horizon_protocol::chunk_ref::decode(data) else {
            return;
        };
        let Some(holds) = self.guests[i].sender.chunk_holds.clone() else {
            return;
        };
        let key = (miss.x, miss.z);
        let reach = self.reach(&self.guests[i]);
        self.guests.update(i, |g| {
            if g.referenced.get(&key) != Some(&miss.hash) {
                return;
            }
            g.referenced.remove(&key);
            crate::lan::chunk_ref::Server::lost(&holds, miss.hash);
            if !g.sent_chunks.remove(&key) {
                return;
            }
            g.far_sent_chunks.remove(&key);
            // A move before it is sent again forgets only sent columns: end the watch here.
            crate::lan::chunk_watch::unwatch(&mut self.chunk_watches, g, key);
            match g.center {
                // The player moved on, and it is a column of the far ring now.
                Some((cx, cz)) if !tracked(cx, cz, g.view_distance, key.0, key.1) => {
                    requeue_ring(
                        &mut g.far_queue,
                        &g.sent_chunks,
                        (cx, cz),
                        g.view_distance,
                        reach,
                    );
                    g.far_cursor = 0;
                    g.far_retry = None;
                    g.far_retry_deferred = false;
                }
                _ => g.chunk_queue.insert(0, key),
            }
        });
    }
}
