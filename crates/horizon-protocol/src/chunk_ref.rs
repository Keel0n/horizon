//! Unchanged chunks (arismoko/horizon#26733): a client that keeps the chunks a server sent it, so
//! that the server sends a short reference for each one it still holds. One engine channel,
//! [`CHANNEL`].
//!
//! **Configuration**: the server asks a client whose `minecraft:brand` is Horizon's, [`query`]
//! (`[0, REVISION, world]`, `world` naming the server's world). A client that knows the channel
//! answers [`answer`] (`[1, REVISION, count, count × hash]`), the hashes of the chunks of that
//! world it holds (the low 32 bits of each), at most [`MAX_HELD`], before it acknowledges `FinishConfiguration`. No answer
//! means the client is sent every chunk, as a vanilla client, which is never asked.
//!
//! **Play**: [`Message::Store`] comes right before a full chunk and gives it a hash and where its
//! block entity list is. The client keeps the packet without that list. [`Message::Reference`]
//! stands for a chunk the client holds: the list is sent again, as block entity tags are live,
//! and a digest of the rest lets the client check what it kept.
//! A client that lost the entry, or whose entry has another digest, answers [`miss`] and is sent the full chunk.
//!
//! The hash is opaque to the client: the server's own, over the packet's payload without the list,
//! under a key it never sends. The digest has no key. Every position is in the payload, after the
//! packet id.

use crate::{
    Error, Result,
    buf::{Codec, List, Reader, Writer},
    chunk::{BlockEntityInfo, Heightmaps},
};
use std::ops::Range;

pub const CHANNEL: &str = "horizon:chunk_cache";
pub const REVISION: u8 = 1;
/// The most hashes a client answers with.
pub const MAX_HELD: usize = 4000;

/// What an answer says of a hash: its low half. The upload delays a join on a slow link, and a
/// false match costs one [`Message::Miss`].
pub fn short(hash: u64) -> u32 {
    hash as u32
}
/// A block entity list larger than this is not worth a reference.
pub const MAX_TAGS: usize = 1 << 19;

const QUERY: u8 = 0;
const ANSWER: u8 = 1;
const STORE: u8 = 2;
const REFERENCE: u8 = 3;
const MISS: u8 = 4;

pub fn query(world: u64) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(QUERY);
    w.u8(REVISION);
    w.i64(world as i64);
    w.data
}

/// The world a query names, or none for another revision.
pub fn read_query(data: &[u8]) -> Result<Option<u64>> {
    let mut r = Reader::new(data);
    if r.u8()? != QUERY {
        return Err(Error::new("chunk cache: not a query"));
    }
    if r.u8()? != REVISION {
        return Ok(None);
    }
    let world = r.i64()? as u64;
    end(&r)?;
    Ok(Some(world))
}

pub fn answer(held: &[u64]) -> Vec<u8> {
    let held = &held[..held.len().min(MAX_HELD)];
    let mut w = Writer::new();
    w.u8(ANSWER);
    w.u8(REVISION);
    w.varint(held.len() as i32);
    for &hash in held {
        w.i32(short(hash) as i32);
    }
    w.data
}

pub fn read_answer(data: &[u8]) -> Result<Vec<u32>> {
    let mut r = Reader::new(data);
    if r.u8()? != ANSWER || r.u8()? != REVISION {
        return Err(Error::new("chunk cache: not an answer"));
    }
    let count = usize::try_from(r.varint()?).unwrap_or(usize::MAX);
    if count > MAX_HELD || r.remaining() != count * 4 {
        return Err(Error::new("chunk cache: wrong count"));
    }
    (0..count).map(|_| Ok(r.i32()? as u32)).collect()
}

/// A play message's chunk and hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub x: i32,
    pub z: i32,
    pub hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    /// Clientbound: the next chunk packet of this column is kept under the hash; `tags` is where
    /// its block entity list is.
    Store(Chunk, Range<usize>),
    /// Clientbound: the chunk the client holds under the hash, the digest of what it kept, and the
    /// block entity list to put in.
    Reference(Chunk, u64, Vec<u8>),
    /// Serverbound: the client does not hold the chunk a reference named.
    Miss(Chunk),
}

pub fn encode(message: &Message) -> Vec<u8> {
    let mut w = Writer::new();
    let (kind, chunk) = match message {
        Message::Store(chunk, _) => (STORE, chunk),
        Message::Reference(chunk, ..) => (REFERENCE, chunk),
        Message::Miss(chunk) => (MISS, chunk),
    };
    w.u8(kind);
    w.i32(chunk.x);
    w.i32(chunk.z);
    w.i64(chunk.hash as i64);
    match message {
        Message::Store(_, tags) => {
            w.varint(tags.start as i32);
            w.varint(tags.len() as i32);
        }
        Message::Reference(_, digest, tags) => {
            w.i64(*digest as i64);
            w.byte_array(tags);
        }
        Message::Miss(_) => {}
    }
    w.data
}

pub fn decode(data: &[u8]) -> Result<Message> {
    let mut r = Reader::new(data);
    let kind = r.u8()?;
    let chunk = Chunk {
        x: r.i32()?,
        z: r.i32()?,
        hash: r.i64()? as u64,
    };
    let message = match kind {
        STORE => {
            let start =
                usize::try_from(r.varint()?).map_err(|_| Error::new("chunk cache: tags"))?;
            let len = usize::try_from(r.varint()?).map_err(|_| Error::new("chunk cache: tags"))?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| Error::new("chunk cache: tags"))?;
            Message::Store(chunk, start..end)
        }
        REFERENCE => Message::Reference(chunk, r.i64()? as u64, r.byte_array(MAX_TAGS)?),
        MISS => Message::Miss(chunk),
        _ => return Err(Error::new("chunk cache: unknown message")),
    };
    end(&r)?;
    Ok(message)
}

fn end(r: &Reader) -> Result<()> {
    if r.remaining() > 0 {
        return Err(Error::new("chunk cache: trailing bytes"));
    }
    Ok(())
}

/// Where the block entity list is in a `LevelChunkWithLight` packet's payload (after the id).
pub fn tags_range(payload: &[u8]) -> Result<Range<usize>> {
    let mut r = Reader::new(payload);
    r.i32()?;
    r.i32()?;
    Heightmaps::read(&mut r)?;
    let buffer = usize::try_from(r.varint()?).map_err(|_| Error::new("chunk cache: buffer"))?;
    r.bytes(buffer)?;
    let start = r.position();
    <List<BlockEntityInfo>>::read(&mut r)?;
    Ok(start..r.position())
}

/// A chunk packet payload without its block entity list, as the client keeps it, with `tags` put in
/// at `at`. None when `at` is past the end.
pub fn splice(stripped: &[u8], at: usize, tags: &[u8]) -> Option<Vec<u8>> {
    let (head, tail) = stripped.split_at_checked(at)?;
    Some([head, tags, tail].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_are_bounded_and_checked() {
        let held = vec![1, u64::MAX, 7];
        assert_eq!(read_answer(&answer(&held)).unwrap(), [1, u32::MAX, 7]);
        assert_eq!(
            read_answer(&answer(&vec![3; MAX_HELD + 9])).unwrap().len(),
            MAX_HELD
        );
        let mut short = answer(&held);
        short.pop();
        assert!(read_answer(&short).is_err());
        // A count past the cap, or one the bytes don't match.
        assert!(read_answer(&[ANSWER, REVISION, 0xff, 0xff, 0x7f]).is_err());
        assert!(read_answer(&[ANSWER, REVISION, 2, 0, 0, 0, 0]).is_err());
        assert_eq!(read_query(&query(9)).unwrap(), Some(9));
    }

    #[test]
    fn messages_round_trip() {
        let chunk = Chunk {
            x: -3,
            z: 9,
            hash: u64::MAX - 1,
        };
        for message in [
            Message::Store(chunk, 40..41),
            Message::Reference(chunk, u64::MAX - 2, vec![0]),
            Message::Miss(chunk),
        ] {
            assert_eq!(decode(&encode(&message)).unwrap(), message);
        }
        assert!(decode(&[STORE]).is_err());
    }

    #[test]
    fn a_stored_body_splices_back() {
        let body = [1, 2, 3, 9, 9, 4];
        let stripped = [&body[..3], &body[5..]].concat();
        assert_eq!(splice(&stripped, 3, &body[3..5]).unwrap(), body);
        assert!(splice(&stripped, 5, &[]).is_none());
    }
}
