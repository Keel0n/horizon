//! Configuration-phase mod compatibility. Only both-side ids and versions cross
//! [`CHANNEL`]; client-only and server-only mods stay private. Content identity
//! is checked separately. A vanilla client never hears the channel.
use crate::{
    Error, Result,
    buf::{Reader, Writer},
};
use std::sync::OnceLock;

/// The custom payload channel, both ways.
pub const CHANNEL: &str = "horizon:mod_list";
/// Mods in a list at most; a list with more is refused whole. Large packs have
/// hundreds (All the Mods 10: 273), and every one of them crosses here.
pub const MAX_ENTRIES: usize = 1024;
/// Characters in a mod's id or version at most.
pub const MAX_TEXT: usize = 64;

/// Where a mod runs (a manifest's `side`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Both halves must have it: it changes what the world holds.
    Both,
    /// Only the server needs it.
    Server,
    /// Only the player's game: a HUD, keys, a minimap. Any server accepts it.
    Client,
}

/// A mod that is on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: String,
    pub version: String,
    pub side: Side,
}

/// The mods this game has on, set once when they load (`game/modding/mods/mod.rs`), like
/// the registries they fill, and read when a connection is set up, whatever
/// side of it this game is.
static LOCAL: OnceLock<Vec<Entry>> = OnceLock::new();

/// Sets the mods this game has on; false when they were set already (a pack
/// reload builds another root, the registries keep the first).
pub fn set_local(mut entries: Vec<Entry>) -> bool {
    entries.sort_by(|a, b| a.id.cmp(&b.id));
    LOCAL.set(entries).is_ok()
}

/// Whether `set_local` has run: a pack reload keeps the first list.
pub fn is_set() -> bool {
    LOCAL.get().is_some()
}

/// The mods this game has on, by id.
pub fn local() -> Vec<Entry> {
    LOCAL.get().cloned().unwrap_or_default()
}

/// Both-side ids and versions as a payload. Never truncate an identity or list:
/// the receiver refuses an oversized list rather than comparing a partial one.
pub fn encode(entries: &[Entry]) -> Vec<u8> {
    let shared: Vec<_> = entries.iter().filter(|e| e.side == Side::Both).collect();
    let mut w = Writer::new();
    w.varint(shared.len() as i32);
    for e in shared {
        w.string(&e.id);
        w.string(&e.version);
    }
    w.data
}

/// A payload's list; an error for one that breaks a cap.
pub fn decode(data: &[u8]) -> Result<Vec<Entry>> {
    let mut r = Reader::new(data);
    let count = r.varint()?;
    if !(0..=MAX_ENTRIES as i32).contains(&count) {
        return Err(Error::new(format!("mod list: {count} mods")));
    }
    let mut ids = std::collections::BTreeSet::new();
    let entries = (0..count)
        .map(|_| {
            let id = r.string(MAX_TEXT)?;
            let version = r.string(MAX_TEXT)?;
            // These end up in the server's log: a line break would make lines of its own.
            if id.chars().chain(version.chars()).any(char::is_control) {
                return Err(Error::new("mod list: control character"));
            }
            if id.is_empty() || version.is_empty() || !ids.insert(id.clone()) {
                return Err(Error::new("mod list: empty identity or duplicate id"));
            }
            Ok(Entry {
                id,
                version,
                side: Side::Both,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if r.remaining() > 0 {
        return Err(Error::new("mod list: trailing bytes"));
    }
    Ok(entries)
}

/// How a client's mods differ from a server's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Difference {
    /// The server has it on and the client does not: `id version`.
    pub missing: Vec<String>,
    /// The client has it on, the server does not, and it changes the world.
    pub extra: Vec<String>,
    /// Both have it, at different versions.
    pub changed: Vec<VersionDifference>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionDifference {
    pub id: String,
    pub server: String,
    pub client: String,
}

impl Difference {
    pub fn is_empty(&self) -> bool {
        self.missing.is_empty() && self.extra.is_empty() && self.changed.is_empty()
    }
}

/// What a client must change to join a server. Only `Both` mods count, on
/// either side: a `Server` mod is the server's business, a `Client` one the
/// player's.
pub fn compare(server: &[Entry], client: &[Entry]) -> Difference {
    let mut difference = Difference::default();
    for s in server.iter().filter(|s| s.side == Side::Both) {
        match client.iter().find(|c| c.side == Side::Both && c.id == s.id) {
            None => difference.missing.push(format!("{} {}", s.id, s.version)),
            Some(c) if s.version != c.version => difference.changed.push(VersionDifference {
                id: s.id.clone(),
                server: s.version.clone(),
                client: c.version.clone(),
            }),
            Some(_) => {}
        }
    }
    for c in client.iter().filter(|c| c.side == Side::Both) {
        if !server.iter().any(|s| s.side == Side::Both && s.id == c.id) {
            difference.extra.push(format!("{} {}", c.id, c.version));
        }
    }
    difference
}

/// Vanilla 26.4's diagnostic mod-list channel (`ModListPayload`): every
/// vanilla client sends it once, right after brand at login-finished, always
/// with an empty entry map. This channel is a read-only mirror for servers:
/// Horizon's own [`CHANNEL`] join check above stays authoritative and this
/// one never gates a join.
pub const VANILLA_CHANNEL: &str = "minecraft:mod_list";
/// `ModListPayload.MAX_MOD_ENTRY_COUNT`.
pub const VANILLA_MAX_ENTRIES: usize = 8192;
/// `ModListPayload.MAX_MOD_ID_SIZE`.
pub const VANILLA_MAX_ID_SIZE: usize = 256;
/// `PropertyMap.MAX_PROPERTY_COUNT`.
pub const VANILLA_MAX_PROP_COUNT: usize = 32;
/// `PropertyMap.MAX_PROPERTY_ID_SIZE`.
pub const VANILLA_MAX_PROP_ID_SIZE: usize = 64;
/// `PropertyMap.MAX_PROPERTY_VALUE_SIZE`.
pub const VANILLA_MAX_PROP_VALUE_SIZE: usize = 128;

/// One entry of vanilla's mod list: a mod identifier and its properties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VanillaEntry {
    pub id: String,
    pub properties: Vec<(String, String)>,
}

/// Vanilla's identifier rules (`Identifier.parse`): at most one colon,
/// lowercase/digits/`_.-` in the namespace and those plus `/` in the path. An
/// absent or empty namespace defaults to `minecraft` on decode. Vanilla's
/// parser permits an empty path, too.
fn valid_vanilla_identifier(value: &str) -> bool {
    let (namespace, path) = match value.split_once(':') {
        Some((namespace, path)) => {
            if path.contains(':') {
                return false;
            }
            (namespace, path)
        }
        None => ("", value),
    };
    namespace != ".."
        && namespace
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"_.-".contains(&c))
        && path
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"_.-/".contains(&c))
}

fn read_vanilla_identifier(r: &mut Reader, max: usize) -> Result<String> {
    let value = r.string(max)?;
    canonical_vanilla_identifier(&value)
        .ok_or_else(|| Error::new("vanilla mod list: invalid identifier"))
}

fn canonical_vanilla_identifier(value: &str) -> Option<String> {
    if !valid_vanilla_identifier(value) {
        return None;
    }
    let (namespace, path) = value.split_once(':').unwrap_or(("", value));
    Some(if namespace.is_empty() {
        format!("minecraft:{path}")
    } else {
        value.to_owned()
    })
}

/// A vanilla mod list as payload bytes: a varint entry count, then per entry
/// the mod identifier and its property map (varint count, identifier keys,
/// string values). The empty list is the single byte `0x00`, exactly what a
/// vanilla client sends. Valid identifiers are written in vanilla's canonical
/// form, while invalid values remain encodable so [`decode_vanilla`] can test
/// their rejection.
pub fn encode_vanilla(entries: &[VanillaEntry]) -> Vec<u8> {
    let mut w = Writer::new();
    w.varint(entries.len() as i32);
    for entry in entries {
        w.string(&canonical_vanilla_identifier(&entry.id).unwrap_or_else(|| entry.id.clone()));
        w.varint(entry.properties.len() as i32);
        for (key, value) in &entry.properties {
            w.string(&canonical_vanilla_identifier(key).unwrap_or_else(|| key.clone()));
            w.string(value);
        }
    }
    w.data
}

/// A vanilla mod list payload's entries, or an error for anything outside
/// vanilla's limits (entry count, identifier sizes and validity, property
/// count and value size, all counted in UTF-16 units like vanilla's
/// `stringUtf8`).
pub fn decode_vanilla(data: &[u8]) -> Result<Vec<VanillaEntry>> {
    let mut r = Reader::new(data);
    let count = r.varint()?;
    if !(0..=VANILLA_MAX_ENTRIES as i32).contains(&count) {
        return Err(Error::new(format!("vanilla mod list: {count} entries")));
    }
    let mut entries = std::collections::BTreeMap::new();
    for _ in 0..count {
        let id = read_vanilla_identifier(&mut r, VANILLA_MAX_ID_SIZE)?;
        let prop_count = r.varint()?;
        if !(0..=VANILLA_MAX_PROP_COUNT as i32).contains(&prop_count) {
            return Err(Error::new(format!(
                "vanilla mod list: {prop_count} properties"
            )));
        }
        let mut properties = std::collections::BTreeMap::new();
        for _ in 0..prop_count {
            let key = read_vanilla_identifier(&mut r, VANILLA_MAX_PROP_ID_SIZE)?;
            let value = r.string(VANILLA_MAX_PROP_VALUE_SIZE)?;
            properties.insert(key, value);
        }
        entries.insert(id, properties);
    }
    if r.remaining() > 0 {
        return Err(Error::new("vanilla mod list: trailing bytes"));
    }
    Ok(entries
        .into_iter()
        .map(|(id, properties)| VanillaEntry {
            id,
            properties: properties.into_iter().collect(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, version: &str, side: Side) -> Entry {
        Entry {
            id: id.into(),
            version: version.into(),
            side,
        }
    }

    #[test]
    fn a_line_break_in_a_mod_list_is_refused() {
        let forged = "x\n[12:00:00] [Server thread/INFO]: Stopping server";
        for (id, version) in [
            (forged, "1.0"),
            ("ruby", "1.0\r\nop Kim"),
            ("ruby", "1\u{7}"),
        ] {
            assert!(decode(&encode(&[entry(id, version, Side::Both)])).is_err());
        }
        assert!(decode(&encode(&[entry("ruby", "1.0-β", Side::Both)])).is_ok());
    }

    #[test]
    fn only_shared_mods_are_sent() {
        let list = [
            entry("ruby", "1.0", Side::Both),
            entry("minimap", "2.0", Side::Client),
            entry("admin", "3.0", Side::Server),
        ];
        let sent = decode(&encode(&list)).unwrap();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].id, "ruby");
        assert!(compare(&list, &sent).is_empty());
    }

    #[test]
    fn a_list_round_trips() {
        let list = vec![entry("ruby", "1.2.0", Side::Both)];
        assert_eq!(decode(&encode(&list)).unwrap(), list);
        assert_eq!(decode(&encode(&[])).unwrap(), []);
    }

    /// A modpack's list crosses whole: All the Mods 10 has 273 mods.
    #[test]
    fn a_large_packs_list_round_trips() {
        let mods: Vec<_> = (0..273)
            .map(|i| entry(&format!("mod_{i}"), "1.0.0", Side::Both))
            .collect();
        assert_eq!(decode(&encode(&mods)).unwrap(), mods);
    }

    #[test]
    fn lists_over_the_caps_are_refused() {
        let mut w = Writer::new();
        w.varint(MAX_ENTRIES as i32 + 1);
        assert!(decode(&w.data).is_err());
        let mut w = Writer::new();
        w.varint(1);
        w.string(&"x".repeat(MAX_TEXT + 1));
        assert!(decode(&w.data).is_err());
        let mut w = Writer::new();
        w.varint(1);
        w.string("a");
        w.string("");
        assert!(decode(&w.data).is_err());
        let duplicate = entry("a", "1", Side::Both);
        assert!(decode(&encode(&[duplicate.clone(), duplicate])).is_err());
        let mut trailing = encode(&[]);
        trailing.push(0);
        assert!(decode(&trailing).is_err());
        assert!(decode(&[0xFF]).is_err());
    }

    #[test]
    fn the_same_mods_match_whatever_the_order() {
        let a = entry("a", "1", Side::Both);
        let b = entry("b", "2", Side::Both);
        assert!(compare(&[a.clone(), b.clone()], &[b, a]).is_empty());
    }

    #[test]
    fn each_kind_of_difference_is_named() {
        let server = [
            entry("ruby", "1.0", Side::Both),
            entry("pipes", "2.0", Side::Both),
            entry("glass", "1.0", Side::Both),
        ];
        let client = [
            entry("ruby", "1.0", Side::Both),
            entry("pipes", "2.0", Side::Both),
            entry("glass", "0.9", Side::Both),
            entry("xray_blocks", "1.0", Side::Both),
        ];
        let d = compare(&server, &client);
        assert_eq!(d.missing, Vec::<String>::new());
        assert_eq!(d.extra, ["xray_blocks 1.0"]);
        assert_eq!(d.changed.len(), 1);
        assert_eq!(d.changed[0].id, "glass");
        assert_eq!(d.changed[0].server, "1.0");
        assert_eq!(d.changed[0].client, "0.9");
        let d = compare(&server, &client[..1]);
        assert_eq!(d.missing, ["pipes 2.0", "glass 1.0"]);
    }

    #[test]
    fn client_only_and_server_only_mods_never_block_a_join() {
        let server = [
            entry("anti_grief", "1", Side::Server),
            entry("ruby", "1", Side::Both),
        ];
        let client = [
            entry("minimap", "3", Side::Client),
            entry("ruby", "1", Side::Both),
        ];
        assert!(compare(&server, &client).is_empty());
        assert!(compare(&[], &[entry("minimap", "3", Side::Client)]).is_empty());
    }

    #[test]
    fn a_client_only_identity_cannot_satisfy_a_both_side_requirement() {
        assert_eq!(
            compare(
                &[entry("ruby", "1", Side::Both)],
                &[entry("ruby", "1", Side::Client)]
            )
            .missing,
            ["ruby 1"]
        );
        assert_eq!(
            compare(&[], &[entry("ruby", "1", Side::Both)]).extra,
            ["ruby 1"]
        );
    }

    #[test]
    fn every_missing_mod_is_reported() {
        let server: Vec<_> = (0..9)
            .map(|i| entry(&format!("m{i}"), "1", Side::Both))
            .collect();
        assert_eq!(
            compare(&server, &[]).missing,
            [
                "m0 1", "m1 1", "m2 1", "m3 1", "m4 1", "m5 1", "m6 1", "m7 1", "m8 1"
            ]
        );
    }

    fn vanilla_entry(id: &str, properties: &[(&str, &str)]) -> VanillaEntry {
        VanillaEntry {
            id: id.into(),
            properties: properties
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
        }
    }

    #[test]
    fn vanilla_empty_list_is_one_zero_byte() {
        assert_eq!(encode_vanilla(&[]), vec![0]);
        assert_eq!(decode_vanilla(&[0]).unwrap(), []);
    }

    #[test]
    fn vanilla_entries_round_trip_with_properties() {
        let entries = vec![
            vanilla_entry(
                "example:ruby",
                &[
                    ("minecraft:authors", "someone"),
                    ("minecraft:version", "1.2.0"),
                ],
            ),
            vanilla_entry("minecraft:plain", &[]),
        ];
        assert_eq!(decode_vanilla(&encode_vanilla(&entries)).unwrap(), entries);
    }

    #[test]
    fn vanilla_maps_canonicalize_and_keep_the_last_value() {
        let mut wire = Writer::new();
        wire.varint(2);
        wire.string("mod");
        wire.varint(2);
        wire.string("version");
        wire.string("v1");
        wire.string("minecraft:version");
        wire.string("v2");
        wire.string("minecraft:mod");
        wire.varint(1);
        wire.string("minecraft:version");
        wire.string("v3");

        assert_eq!(
            decode_vanilla(&wire.data).unwrap(),
            [vanilla_entry(
                "minecraft:mod",
                &[("minecraft:version", "v3")]
            )]
        );
    }

    #[test]
    fn vanilla_limits_are_refused() {
        let mut w = Writer::new();
        w.varint(VANILLA_MAX_ENTRIES as i32 + 1);
        assert!(decode_vanilla(&w.data).is_err());
        let long_id = vanilla_entry(&"a".repeat(VANILLA_MAX_ID_SIZE + 1), &[]);
        assert!(decode_vanilla(&encode_vanilla(&[long_id])).is_err());
        let many_props: Vec<(String, String)> = (0..VANILLA_MAX_PROP_COUNT + 1)
            .map(|i| (format!("p{i}"), String::new()))
            .collect();
        let many = VanillaEntry {
            id: "ruby".into(),
            properties: many_props,
        };
        assert!(decode_vanilla(&encode_vanilla(&[many])).is_err());
        let long_key = vanilla_entry("ruby", &[(&"p".repeat(VANILLA_MAX_PROP_ID_SIZE + 1), "1")]);
        assert!(decode_vanilla(&encode_vanilla(&[long_key])).is_err());
        let long_value = vanilla_entry(
            "ruby",
            &[("version", &"v".repeat(VANILLA_MAX_PROP_VALUE_SIZE + 1))],
        );
        assert!(decode_vanilla(&encode_vanilla(&[long_value])).is_err());
        let invalid = vanilla_entry("Bad Id", &[]);
        assert!(decode_vanilla(&encode_vanilla(&[invalid])).is_err());
        let mut trailing = encode_vanilla(&[]);
        trailing.push(0);
        assert!(decode_vanilla(&trailing).is_err());
    }

    #[test]
    fn vanilla_identifier_matches_parser_boundaries() {
        for value in ["ruby", ":ruby", "minecraft:"] {
            assert!(valid_vanilla_identifier(value), "{value}");
        }
        for value in ["..:ruby", "bad:id:again"] {
            assert!(!valid_vanilla_identifier(value), "{value}");
        }
    }
}
