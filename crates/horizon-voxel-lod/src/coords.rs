//! Coordinate types and index helpers for the `L0..=L4` 3D brick pyramid.

/// Side length of a single voxel brick in voxels.
pub const BRICK_SIZE: usize = 32;

/// Number of voxels in a single horizontal XZ slice of a brick.
pub const BRICK_AREA: usize = BRICK_SIZE * BRICK_SIZE;

/// Total number of voxels in a brick (`32 * 32 * 32`).
pub const BRICK_VOLUME: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE;

/// Maximum LOD level (`L0..=L4`).
pub const MAX_LEVEL: u8 = 4;

/// Total number of pyramid levels (`0..=MAX_LEVEL`).
pub const LEVEL_COUNT: usize = MAX_LEVEL as usize + 1;

/// Number of bricks per horizontal axis in a single region file (`8 x 8` columns).
pub const REGION_SIDE: i32 = 8;

/// Computes the linear Y-major voxel index inside a `32^3` brick.
///
/// Layout: `(y << 10) | (z << 5) | x`. This keeps horizontal XZ slices
/// contiguous for fast 2D greedy meshing.
#[inline]
pub const fn voxel_index(x: usize, y: usize, z: usize) -> usize {
    debug_assert!(x < BRICK_SIZE && y < BRICK_SIZE && z < BRICK_SIZE);
    (y << 10) | (z << 5) | x
}

/// Inverse of [`voxel_index`], returning `(x, y, z)`.
#[inline]
pub const fn voxel_coords(index: usize) -> (usize, usize, usize) {
    debug_assert!(index < BRICK_VOLUME);
    (index & 31, (index >> 10) & 31, (index >> 5) & 31)
}

/// Axis-aligned half-open world block bounding box `[min, max)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorldAabb {
    /// Inclusive lower bound in world block coordinates `[x, y, z]`.
    pub min: [i64; 3],
    /// Exclusive upper bound in world block coordinates `[x, y, z]`.
    pub max: [i64; 3],
}

impl WorldAabb {
    /// Returns the extent of the box along each axis in blocks.
    #[inline]
    pub const fn size(self) -> [i64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Returns `true` if the world block coordinate lies inside `[min, max)`.
    #[inline]
    pub const fn contains_block(self, x: i64, y: i64, z: i64) -> bool {
        x >= self.min[0]
            && x < self.max[0]
            && y >= self.min[1]
            && y < self.max[1]
            && z >= self.min[2]
            && z < self.max[2]
    }

    /// Returns `true` if two half-open AABBs intersect.
    #[inline]
    pub const fn overlaps(self, other: Self) -> bool {
        self.min[0] < other.max[0]
            && self.max[0] > other.min[0]
            && self.min[1] < other.max[1]
            && self.max[1] > other.min[1]
            && self.min[2] < other.max[2]
            && self.max[2] > other.min[2]
    }
}

/// Key identifying a region file bucket (`r.{x}.{z}.hvxl`) at a given LOD level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionKey {
    /// Pyramid level (`0..=MAX_LEVEL`).
    pub level: u8,
    /// Region X coordinate in brick-region units.
    pub x: i32,
    /// Region Z coordinate in brick-region units.
    pub z: i32,
}

impl RegionKey {
    /// Creates a new `RegionKey`.
    #[inline]
    pub const fn new(level: u8, x: i32, z: i32) -> Self {
        debug_assert!(level <= MAX_LEVEL);
        Self { level, x, z }
    }

    /// Returns the region key containing the given brick.
    #[inline]
    pub const fn from_brick(brick: BrickKey) -> Self {
        Self {
            level: brick.level,
            x: brick.x.div_euclid(REGION_SIDE),
            z: brick.z.div_euclid(REGION_SIDE),
        }
    }

    /// Returns the canonical filename `r.{x}.{z}.hvxl`.
    pub fn file_name(self) -> String {
        format!("r.{}.{}.hvxl", self.x, self.z)
    }
}

/// Key identifying a single `32^3` brick in the `L0..=L4` pyramid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BrickKey {
    /// Pyramid level (`0..=MAX_LEVEL`).
    pub level: u8,
    /// Brick X coordinate at `self.level`.
    pub x: i32,
    /// Brick Y coordinate at `self.level`.
    pub y: i32,
    /// Brick Z coordinate at `self.level`.
    pub z: i32,
}

impl BrickKey {
    /// Creates a new `BrickKey`, asserting `level <= MAX_LEVEL` in debug builds.
    #[inline]
    pub const fn new(level: u8, x: i32, y: i32, z: i32) -> Self {
        debug_assert!(level <= MAX_LEVEL);
        Self { level, x, y, z }
    }

    /// Creates a `BrickKey` if `level <= MAX_LEVEL`.
    #[inline]
    pub const fn checked_new(level: u8, x: i32, y: i32, z: i32) -> Option<Self> {
        if level <= MAX_LEVEL {
            Some(Self { level, x, y, z })
        } else {
            None
        }
    }

    /// Edge length of a single voxel in world blocks (`1 << level`).
    #[inline]
    pub const fn voxel_scale(self) -> i32 {
        1 << self.level
    }

    /// Edge length of the entire brick in world blocks (`32 << level`).
    #[inline]
    pub const fn brick_world_size(self) -> i32 {
        (BRICK_SIZE as i32) << self.level
    }

    /// Converts a world block coordinate to the containing brick key at `level`.
    ///
    /// Uses Euclidean division so negative coordinates map cleanly without
    /// clustering around zero.
    #[inline]
    pub const fn from_world_block(level: u8, wx: i32, wy: i32, wz: i32) -> Self {
        debug_assert!(level <= MAX_LEVEL);
        let size = (BRICK_SIZE as i32) << level;
        Self {
            level,
            x: wx.div_euclid(size),
            y: wy.div_euclid(size),
            z: wz.div_euclid(size),
        }
    }

    /// Returns the world-space voxel local offset inside the brick for a block coordinate.
    #[inline]
    pub const fn local_voxel_for_block(self, wx: i32, wy: i32, wz: i32) -> (usize, usize, usize) {
        let size = self.brick_world_size();
        let scale = self.voxel_scale();
        (
            (wx.rem_euclid(size) / scale) as usize,
            (wy.rem_euclid(size) / scale) as usize,
            (wz.rem_euclid(size) / scale) as usize,
        )
    }

    /// Returns the parent brick key at `level + 1`, or `None` at `MAX_LEVEL`.
    #[inline]
    pub const fn parent(self) -> Option<Self> {
        if self.level >= MAX_LEVEL {
            return None;
        }
        Some(Self {
            level: self.level + 1,
            x: self.x.div_euclid(2),
            y: self.y.div_euclid(2),
            z: self.z.div_euclid(2),
        })
    }

    /// Returns this brick's `(ox, oy, oz)` octant inside its parent (`0` or `1` each).
    #[inline]
    pub const fn child_offset_in_parent(self) -> (u8, u8, u8) {
        (
            self.x.rem_euclid(2) as u8,
            self.y.rem_euclid(2) as u8,
            self.z.rem_euclid(2) as u8,
        )
    }

    /// Returns this brick's octant index (`0..8`) inside its parent.
    ///
    /// Layout: `(oy << 2) | (oz << 1) | ox`.
    #[inline]
    pub const fn child_index_in_parent(self) -> usize {
        let (ox, oy, oz) = self.child_offset_in_parent();
        ((oy as usize) << 2) | ((oz as usize) << 1) | (ox as usize)
    }

    /// Returns the child brick key for octant `(ox, oy, oz)` in `0..=1`,
    /// or `None` if `level == 0`.
    #[inline]
    pub const fn child(self, ox: u8, oy: u8, oz: u8) -> Option<Self> {
        debug_assert!(ox < 2 && oy < 2 && oz < 2);
        if self.level == 0 {
            return None;
        }
        Some(Self {
            level: self.level - 1,
            x: self.x * 2 + ox as i32,
            y: self.y * 2 + oy as i32,
            z: self.z * 2 + oz as i32,
        })
    }

    /// Returns all 8 child brick keys ordered by `(oy << 2) | (oz << 1) | ox`,
    /// or `None` if `level == 0`.
    pub const fn children(self) -> Option<[Self; 8]> {
        if self.level == 0 {
            return None;
        }
        let lvl = self.level - 1;
        let bx = self.x * 2;
        let by = self.y * 2;
        let bz = self.z * 2;
        Some([
            Self::new(lvl, bx, by, bz),
            Self::new(lvl, bx + 1, by, bz),
            Self::new(lvl, bx, by, bz + 1),
            Self::new(lvl, bx + 1, by, bz + 1),
            Self::new(lvl, bx, by + 1, bz),
            Self::new(lvl, bx + 1, by + 1, bz),
            Self::new(lvl, bx, by + 1, bz + 1),
            Self::new(lvl, bx + 1, by + 1, bz + 1),
        ])
    }

    /// Returns the world block AABB `[min, max)` covered by this brick.
    #[inline]
    pub const fn world_aabb(self) -> WorldAabb {
        let size = self.brick_world_size() as i64;
        let min_x = self.x as i64 * size;
        let min_y = self.y as i64 * size;
        let min_z = self.z as i64 * size;
        WorldAabb {
            min: [min_x, min_y, min_z],
            max: [min_x + size, min_y + size, min_z + size],
        }
    }

    /// Returns the region bucket key containing this brick.
    #[inline]
    pub const fn region_key(self) -> RegionKey {
        RegionKey::from_brick(self)
    }

    /// Returns this brick's horizontal offset within its region (`0..REGION_SIDE`).
    #[inline]
    pub const fn local_in_region(self) -> (u8, u8) {
        (
            self.x.rem_euclid(REGION_SIDE) as u8,
            self.z.rem_euclid(REGION_SIDE) as u8,
        )
    }

    /// Encodes this brick key into the 64-bit positional `SectionKey` (spec §4.2):
    /// - `[63..60]` (4b): `level` (`0..=15`)
    /// - `[59..52]` (8b signed): `y` (`-128..=127`)
    /// - `[51..28]` (24b signed): `z` (`±8_388_608`)
    /// - `[27..4]`  (24b signed): `x` (`±8_388_608`)
    /// - `[3..0]`   (4b): reserved (`0`)
    #[inline]
    pub const fn to_section_key(self) -> u64 {
        let lvl = (self.level as u64 & 0x0F) << 60;
        let y = (self.y as u8 as u64) << 52;
        let z = ((self.z as u32 & 0x00FF_FFFF) as u64) << 28;
        let x = ((self.x as u32 & 0x00FF_FFFF) as u64) << 4;
        lvl | y | z | x
    }

    /// Decodes a 64-bit positional `SectionKey` (spec §4.2) back into a `BrickKey`.
    #[inline]
    pub const fn from_section_key(key: u64) -> Self {
        let level = ((key >> 60) & 0x0F) as u8;
        let y = ((key >> 52) as u8 as i8) as i32;
        let z_raw = ((key >> 28) & 0x00FF_FFFF) as i32;
        let z = (z_raw << 8) >> 8;
        let x_raw = ((key >> 4) & 0x00FF_FFFF) as i32;
        let x = (x_raw << 8) >> 8;
        Self { level, x, y, z }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxel_index_roundtrip() {
        for y in 0..BRICK_SIZE {
            for z in 0..BRICK_SIZE {
                for x in 0..BRICK_SIZE {
                    let idx = voxel_index(x, y, z);
                    assert!(idx < BRICK_VOLUME);
                    assert_eq!(voxel_coords(idx), (x, y, z));
                }
            }
        }
    }

    #[test]
    fn negative_world_coords_and_parent_child_roundtrip() {
        let coords = [
            (0, 0, 0),
            (-1, -1, -1),
            (-32, -32, -32),
            (-33, -64, 31),
            (32, 63, -129),
            (-512, -100, 1023),
        ];

        for level in 0..=MAX_LEVEL {
            for (wx, wy, wz) in coords {
                let key = BrickKey::from_world_block(level, wx, wy, wz);
                let aabb = key.world_aabb();
                assert!(
                    aabb.contains_block(wx as i64, wy as i64, wz as i64),
                    "level {level} block ({wx},{wy},{wz}) not in {aabb:?}"
                );
                let (lx, ly, lz) = key.local_voxel_for_block(wx, wy, wz);
                assert!(lx < BRICK_SIZE && ly < BRICK_SIZE && lz < BRICK_SIZE);
                assert_eq!(
                    aabb.size(),
                    [
                        key.brick_world_size() as i64,
                        key.brick_world_size() as i64,
                        key.brick_world_size() as i64
                    ]
                );
            }
        }

        // Parent / child round-trip across positive and negative coordinates.
        for level in 1..=MAX_LEVEL {
            for pz in -3..=3 {
                for py in -3..=3 {
                    for px in -3..=3 {
                        let parent = BrickKey::new(level, px, py, pz);
                        let children = parent.children().expect("level > 0 has children");
                        let paabb = parent.world_aabb();
                        for (i, child) in children.iter().enumerate() {
                            assert_eq!(child.parent(), Some(parent));
                            assert_eq!(child.child_index_in_parent(), i);
                            let caabb = child.world_aabb();
                            assert!(paabb.contains_block(caabb.min[0], caabb.min[1], caabb.min[2]));
                            assert!(paabb.contains_block(
                                caabb.max[0] - 1,
                                caabb.max[1] - 1,
                                caabb.max[2] - 1
                            ));
                        }
                    }
                }
            }
        }

        assert_eq!(BrickKey::new(MAX_LEVEL, 0, 0, 0).parent(), None);
        assert_eq!(BrickKey::new(0, 0, 0, 0).children(), None);
    }

    #[test]
    fn negative_region_key_mapping() {
        let b = BrickKey::new(0, -1, 2, -9);
        let r = b.region_key();
        assert_eq!(r, RegionKey::new(0, -1, -2));
        assert_eq!(b.local_in_region(), (7, 7));
        assert_eq!(r.file_name(), "r.-1.-2.hvxl");
    }

    #[test]
    fn section_key_64_roundtrip_signed() {
        let cases = [
            BrickKey::new(0, 0, 0, 0),
            BrickKey::new(4, -1, -128, -8_388_608),
            BrickKey::new(3, 8_388_607, 127, 8_388_607),
            BrickKey::new(1, -12345, 7, 54321),
        ];
        for k in cases {
            let encoded = k.to_section_key();
            assert_eq!(encoded & 0x0F, 0, "reserved low nibble must be zero");
            assert_eq!(BrickKey::from_section_key(encoded), k);
        }
    }
}
