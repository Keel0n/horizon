//! Region-bucketed persistent disk store for compressed `Brick32` data.
//!
//! Layout on disk:
//! `<world_dir>/horizon_voxel_lod/L{level}/r.{rx}.{rz}.hvxl`
//!
//! Each region file stores a versioned header protected by xxHash32 followed by
//! sorted brick entries containing their own compressed `HVB2` payload (reading
//! legacy `HVB1` transparently) and checksum.
//! Writes are performed atomically via temp file + sync + rename.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use xxhash_rust::xxh32::xxh32;

use crate::brick::Brick32;
use crate::coords::{BrickKey, RegionKey};

/// Magic bytes for a region bucket file.
pub const REGION_MAGIC: [u8; 4] = *b"HVXL";

/// Current region file format version.
pub const REGION_FORMAT_VERSION: u16 = 1;

/// Fixed size of the region file header in bytes.
const REGION_HEADER_LEN: usize = 24;

/// Fixed size of each brick record header in bytes.
const ENTRY_HEADER_LEN: usize = 20;

/// Root directory name created inside the world folder.
pub const STORE_DIR_NAME: &str = "horizon_voxel_lod";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct LoadedRegion {
    bricks: HashMap<BrickKey, Vec<u8>>,
    dirty: bool,
}

/// Pure-Rust region-bucketed persistent store for `Brick32` bricks.
pub struct VoxelLodStore {
    root: PathBuf,
    regions: HashMap<RegionKey, LoadedRegion>,
}

impl VoxelLodStore {
    /// Opens or creates a voxel LOD store rooted at `<world_dir>/horizon_voxel_lod`.
    pub fn open(world_dir: impl AsRef<Path>) -> io::Result<Self> {
        let root = world_dir.as_ref().join(STORE_DIR_NAME);
        fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            regions: HashMap::new(),
        })
    }

    /// Returns the root directory path (`<world_dir>/horizon_voxel_lod`).
    #[inline]
    pub fn root_dir(&self) -> &Path {
        &self.root
    }

    /// Returns the on-disk path for a region bucket file.
    pub fn region_path(&self, key: RegionKey) -> PathBuf {
        self.root
            .join(format!("L{}", key.level))
            .join(key.file_name())
    }

    /// Returns `true` if the store contains an entry for `key` without decoding it.
    pub fn contains_brick(&mut self, key: BrickKey) -> io::Result<bool> {
        let region_key = key.region_key();
        let region = self.ensure_region_loaded(region_key)?;
        Ok(region.bricks.contains_key(&key))
    }

    /// Returns `true` if `key` exists in the store and its encoded header is non-empty,
    /// without decompressing the brick payload.
    pub fn contains_non_empty_brick(&mut self, key: BrickKey) -> io::Result<bool> {
        let region_key = key.region_key();
        let region = self.ensure_region_loaded(region_key)?;
        Ok(region
            .bricks
            .get(&key)
            .is_some_and(|bytes| !Brick32::encoded_is_empty(bytes)))
    }

    /// Loads and decodes a brick from the store, returning `Ok(None)` if absent
    /// or if the stored entry cannot be decoded cleanly.
    pub fn get_brick(&mut self, key: BrickKey) -> io::Result<Option<Brick32>> {
        let region_key = key.region_key();
        let region = self.ensure_region_loaded(region_key)?;
        let Some(encoded) = region.bricks.get(&key) else {
            return Ok(None);
        };
        match Brick32::decode(encoded) {
            Ok(brick) => Ok(Some(brick)),
            Err(_) => Ok(None),
        }
    }

    /// Encodes and stores a brick in its region bucket, marking the region dirty.
    pub fn put_brick(&mut self, key: BrickKey, brick: &Brick32) -> io::Result<()> {
        let region_key = key.region_key();
        let region = self.ensure_region_loaded(region_key)?;
        region.bricks.insert(key, brick.encode());
        region.dirty = true;
        Ok(())
    }

    /// Removes a brick from its region bucket, returning `true` if it was present.
    pub fn remove_brick(&mut self, key: BrickKey) -> io::Result<bool> {
        let region_key = key.region_key();
        let region = self.ensure_region_loaded(region_key)?;
        let removed = region.bricks.remove(&key).is_some();
        if removed {
            region.dirty = true;
        }
        Ok(removed)
    }

    /// Atomically flushes a single region bucket to disk if it has pending changes.
    pub fn flush_region(&mut self, region_key: RegionKey) -> io::Result<()> {
        let path = self.region_path(region_key);
        let Some(region) = self.regions.get_mut(&region_key) else {
            return Ok(());
        };
        if !region.dirty {
            return Ok(());
        }

        if region.bricks.is_empty() {
            if path.exists() {
                fs::remove_file(&path)?;
            }
            region.dirty = false;
            return Ok(());
        }

        let dir = path
            .parent()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid region path"))?;
        fs::create_dir_all(dir)?;

        let bytes = encode_region(region_key, &region.bricks);
        atomic_write(&path, &bytes)?;
        region.dirty = false;
        Ok(())
    }

    /// Atomically flushes all dirty region buckets to disk.
    pub fn flush(&mut self) -> io::Result<()> {
        let dirty_keys: Vec<RegionKey> = self
            .regions
            .iter()
            .filter_map(|(&k, r)| if r.dirty { Some(k) } else { None })
            .collect();
        for key in dirty_keys {
            self.flush_region(key)?;
        }
        Ok(())
    }

    /// Enumerates all existing `L*/*.hvxl` region keys currently stored on disk.
    pub fn list_region_keys(&self) -> Vec<RegionKey> {
        let mut out = Vec::new();
        let Ok(level_dirs) = fs::read_dir(&self.root) else {
            return out;
        };
        for level in level_dirs.flatten() {
            let lpath = level.path();
            if !lpath.is_dir() {
                continue;
            }
            let Some(level_num) = lpath
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|s| s.strip_prefix('L'))
                .and_then(|s| s.parse::<u8>().ok())
            else {
                continue;
            };
            let Ok(entries) = fs::read_dir(&lpath) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) != Some("hvxl") {
                    continue;
                }
                let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let mut parts = stem.split('.');
                if parts.next() != Some("r") {
                    continue;
                }
                let (Some(rx_s), Some(rz_s), None) = (parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                let (Ok(rx), Ok(rz)) = (rx_s.parse::<i32>(), rz_s.parse::<i32>()) else {
                    continue;
                };
                out.push(RegionKey::new(level_num, rx, rz));
            }
        }
        out
    }

    /// Loads and decodes all valid bricks belonging to `region_key` from disk.
    pub fn load_region_bricks(
        &mut self,
        region_key: RegionKey,
    ) -> io::Result<Vec<(BrickKey, Brick32)>> {
        let region = self.ensure_region_loaded(region_key)?;
        let mut out = Vec::with_capacity(region.bricks.len());
        for (&key, encoded) in &region.bricks {
            if let Ok(brick) = Brick32::decode(encoded) {
                out.push((key, brick));
            }
        }
        Ok(out)
    }

    /// Loads and decodes all valid bricks for `region_key` only if the region is
    /// already cached in memory or its `.hvxl` file exists on disk (avoids
    /// inserting empty placeholder entries for absent regions).
    pub fn load_existing_region_bricks(
        &mut self,
        region_key: RegionKey,
    ) -> io::Result<Vec<(BrickKey, Brick32)>> {
        if !self.regions.contains_key(&region_key) && !self.region_path(region_key).exists() {
            return Ok(Vec::new());
        }
        self.load_region_bricks(region_key)
    }

    /// Walks `<root>/L*/*.hvxl` and returns `(file_count, total_bytes)`.
    pub fn disk_stats(&self) -> (usize, u64) {
        let mut files = 0usize;
        let mut bytes = 0u64;
        let Ok(level_dirs) = fs::read_dir(&self.root) else {
            return (0, 0);
        };
        for level in level_dirs.flatten() {
            let lpath = level.path();
            if !lpath.is_dir() {
                continue;
            }
            let Ok(entries) = fs::read_dir(&lpath) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("hvxl")
                    && let Ok(meta) = entry.metadata()
                {
                    files += 1;
                    bytes += meta.len();
                }
            }
        }
        (files, bytes)
    }

    fn ensure_region_loaded(&mut self, region_key: RegionKey) -> io::Result<&mut LoadedRegion> {
        if !self.regions.contains_key(&region_key) {
            let path = self.region_path(region_key);
            let loaded = match fs::read(&path) {
                Ok(data) => {
                    let bricks = decode_region(region_key, &data).unwrap_or_default();
                    LoadedRegion {
                        bricks,
                        dirty: false,
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => LoadedRegion::default(),
                Err(e) => return Err(e),
            };
            self.regions.insert(region_key, loaded);
        }
        Ok(self.regions.get_mut(&region_key).unwrap())
    }
}

fn encode_region(region_key: RegionKey, bricks: &HashMap<BrickKey, Vec<u8>>) -> Vec<u8> {
    let mut keys: Vec<&BrickKey> = bricks.keys().collect();
    keys.sort();

    let total_payload: usize = keys.iter().map(|k| bricks[*k].len()).sum();
    let mut out =
        Vec::with_capacity(REGION_HEADER_LEN + keys.len() * ENTRY_HEADER_LEN + total_payload);

    let mut header = [0u8; REGION_HEADER_LEN];
    header[0..4].copy_from_slice(&REGION_MAGIC);
    header[4..6].copy_from_slice(&REGION_FORMAT_VERSION.to_le_bytes());
    header[6] = region_key.level;
    header[7] = 0;
    header[8..12].copy_from_slice(&region_key.x.to_le_bytes());
    header[12..16].copy_from_slice(&region_key.z.to_le_bytes());
    header[16..20].copy_from_slice(&(keys.len() as u32).to_le_bytes());
    let header_crc = xxh32(&header[0..20], 0);
    header[20..24].copy_from_slice(&header_crc.to_le_bytes());
    out.extend_from_slice(&header);

    for key in keys {
        let payload = &bricks[key];
        let payload_crc = xxh32(payload, 0);
        out.extend_from_slice(&key.x.to_le_bytes());
        out.extend_from_slice(&key.y.to_le_bytes());
        out.extend_from_slice(&key.z.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload_crc.to_le_bytes());
        out.extend_from_slice(payload);
    }

    out
}

fn decode_region(region_key: RegionKey, data: &[u8]) -> Option<HashMap<BrickKey, Vec<u8>>> {
    if data.len() < REGION_HEADER_LEN {
        return None;
    }

    let magic: [u8; 4] = data[0..4].try_into().ok()?;
    if magic != REGION_MAGIC {
        return None;
    }

    let version = u16::from_le_bytes([data[4], data[5]]);
    if version != REGION_FORMAT_VERSION {
        return None;
    }

    let level = data[6];
    let rx = i32::from_le_bytes(data[8..12].try_into().ok()?);
    let rz = i32::from_le_bytes(data[12..16].try_into().ok()?);
    if level != region_key.level || rx != region_key.x || rz != region_key.z {
        return None;
    }

    let entry_count = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
    let expected_header_crc = u32::from_le_bytes(data[20..24].try_into().ok()?);
    if xxh32(&data[0..20], 0) != expected_header_crc {
        return None;
    }

    let mut bricks = HashMap::with_capacity(entry_count.min(1024));
    let mut cursor = REGION_HEADER_LEN;
    for _ in 0..entry_count {
        if cursor + ENTRY_HEADER_LEN > data.len() {
            return None;
        }
        let bx = i32::from_le_bytes(data[cursor..cursor + 4].try_into().ok()?);
        let by = i32::from_le_bytes(data[cursor + 4..cursor + 8].try_into().ok()?);
        let bz = i32::from_le_bytes(data[cursor + 8..cursor + 12].try_into().ok()?);
        let payload_len =
            u32::from_le_bytes(data[cursor + 12..cursor + 16].try_into().ok()?) as usize;
        let expected_crc = u32::from_le_bytes(data[cursor + 16..cursor + 20].try_into().ok()?);
        cursor += ENTRY_HEADER_LEN;

        let end = cursor.checked_add(payload_len)?;
        if end > data.len() {
            return None;
        }
        let payload = &data[cursor..end];
        if xxh32(payload, 0) != expected_crc {
            return None;
        }
        let key = BrickKey::new(level, bx, by, bz);
        if key.region_key() != region_key {
            return None;
        }
        bricks.insert(key, payload.to_vec());
        cursor = end;
    }

    Some(bricks)
}

fn atomic_write(target: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = target
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "target missing parent"))?;
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("region");
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, target) {
        #[cfg(windows)]
        {
            if target.exists() && fs::remove_file(target).is_ok() {
                let retry = fs::rename(&tmp_path, target);
                if retry.is_ok() {
                    return Ok(());
                }
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::{OpacityClass, PackedVoxel, ShapeHint};

    fn make_temp_dir(name: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base =
            std::env::temp_dir().join(format!("hvxl-test-{name}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create temp test dir");
        base
    }

    #[test]
    fn store_atomic_put_get_overwrite_remove_flush() {
        let dir = make_temp_dir("roundtrip");
        let k1 = BrickKey::new(0, 1, 2, 3);
        let k_neg = BrickKey::new(2, -1, -3, -9);

        let mut b1 = Brick32::empty();
        b1.set(
            5,
            6,
            7,
            PackedVoxel::new(42, 4, 15, 3, OpacityClass::Opaque, ShapeHint::FullCube),
        );
        let b2 = Brick32::uniform(PackedVoxel::new(
            77,
            2,
            10,
            0,
            OpacityClass::Translucent,
            ShapeHint::FullCube,
        ));

        {
            let mut store = VoxelLodStore::open(&dir).expect("open store");
            assert!(store.get_brick(k1).expect("get missing").is_none());
            store.put_brick(k1, &b1).expect("put k1");
            store.put_brick(k_neg, &b2).expect("put k_neg");
            store.flush().expect("flush");
            assert_eq!(store.disk_stats().0, 2);
            assert!(store.disk_stats().1 > 0);
            assert!(store.region_path(k1.region_key()).exists());
            assert!(store.region_path(k_neg.region_key()).exists());
        }

        // Reopen from disk and verify contents.
        {
            let mut store = VoxelLodStore::open(&dir).expect("reopen store");
            let loaded1 = store.get_brick(k1).expect("get k1").expect("k1 exists");
            assert_eq!(loaded1.get(5, 6, 7).block_id(), 42);
            let loaded_neg = store
                .get_brick(k_neg)
                .expect("get k_neg")
                .expect("k_neg exists");
            assert_eq!(loaded_neg.get(0, 0, 0).block_id(), 77);

            // Overwrite k1 and flush again (atomic replace on Windows).
            store.put_brick(k1, &b2).expect("overwrite k1");
            store.flush().expect("flush overwrite");
        }

        {
            let mut store = VoxelLodStore::open(&dir).expect("reopen after overwrite");
            let loaded1 = store.get_brick(k1).expect("get k1").expect("k1 exists");
            assert_eq!(loaded1.get(0, 0, 0).block_id(), 77);

            assert!(store.remove_brick(k1).expect("remove k1"));
            store.flush().expect("flush removal");
            assert!(!store.region_path(k1.region_key()).exists());
            assert!(store.get_brick(k1).expect("get removed").is_none());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_recovers_from_corrupt_and_old_version_files() {
        let dir = make_temp_dir("corrupt");
        let k = BrickKey::new(1, -2, 0, 5);
        let region_key = k.region_key();

        let mut store = VoxelLodStore::open(&dir).expect("open store");
        let path = store.region_path(region_key);
        fs::create_dir_all(path.parent().unwrap()).expect("create level dir");

        // Case 1: garbage bytes.
        fs::write(&path, b"not a valid region file").expect("write garbage");
        assert!(store.get_brick(k).expect("recover from garbage").is_none());

        // Case 2: old version header.
        let mut old_store = VoxelLodStore::open(&dir).expect("reopen store");
        let mut header = [0u8; REGION_HEADER_LEN];
        header[0..4].copy_from_slice(&REGION_MAGIC);
        header[4..6].copy_from_slice(&0u16.to_le_bytes());
        header[6] = region_key.level;
        header[8..12].copy_from_slice(&region_key.x.to_le_bytes());
        header[12..16].copy_from_slice(&region_key.z.to_le_bytes());
        let crc = xxh32(&header[0..20], 0);
        header[20..24].copy_from_slice(&crc.to_le_bytes());
        fs::write(&path, header).expect("write old header");
        assert!(
            old_store
                .get_brick(k)
                .expect("recover from old version")
                .is_none()
        );

        // Store must still accept new writes cleanly over the corrupt file.
        let fresh = Brick32::uniform(PackedVoxel::new(
            12,
            1,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        ));
        old_store.put_brick(k, &fresh).expect("put fresh");
        old_store.flush().expect("flush fresh");
        let mut verify = VoxelLodStore::open(&dir).expect("verify store");
        assert_eq!(
            verify
                .get_brick(k)
                .expect("get fresh")
                .expect("fresh exists")
                .get(0, 0, 0)
                .block_id(),
            12
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
