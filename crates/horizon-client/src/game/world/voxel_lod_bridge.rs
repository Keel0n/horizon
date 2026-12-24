//! Live chunk ingestion bridge connecting `horizon-client` worlds to the
//! GPU-driven `horizon-voxel-lod` 3D brick pyramid renderer.

use super::*;
use horizon_client::gfx::voxel_lod::{
    MAT_FLAG_CUTOUT, MAT_FLAG_EMISSIVE, MAT_FLAG_TINT_FOLIAGE, MAT_FLAG_TINT_GRASS,
    MAT_FLAG_TINT_WATER, MAT_FLAG_TRANSLUCENT, MaterialEntry,
};
use horizon_voxel_lod::{
    BrickKey, OpacityClass, PackedVoxel, SECTION_SIZE, SectionInput, ShapeHint, VoxelLodStore,
    VoxelLodWorld,
};

/// Maximum resident bricks kept in CPU RAM for the live 3D voxel LOD pyramid.
const MAX_CACHED_BRICKS: usize = 4096;

/// Per-frame non-blocking ingestion & upload budgets.
const MAX_CHUNKS_PER_FRAME: usize = 4;
const MAX_PYRAMID_REBUILDS_PER_FRAME: usize = 8;
const MAX_MESH_UPLOADS_PER_FRAME: usize = 4;

/// Compact per-block-state classification cached once when the material LUT builds.
#[derive(Clone, Copy, Default)]
struct BlockLodClass {
    mat_id: u16,
    opacity: OpacityClass,
    shape: ShapeHint,
}

/// Zero-allocation `SectionInput` view over a live Horizon `16^3` chunk section.
struct LiveSectionAdapter<'a> {
    section: &'a horizon_client::chunk::Section,
    classes: &'a [BlockLodClass],
}

impl SectionInput for LiveSectionAdapter<'_> {
    #[inline]
    fn get_voxel(&self, x: usize, y: usize, z: usize) -> PackedVoxel {
        let idx = (y << 8) | (z << 4) | x;
        let state = self.section.blocks.get(idx) as usize;
        let class = self.classes.get(state).copied().unwrap_or_default();
        if class.mat_id == 0 || class.opacity == OpacityClass::Air {
            let light = self.section.light.get(idx);
            return PackedVoxel::air_with_light(light >> 4, light & 0x0F);
        }
        let light = self.section.light.get(idx);
        let biome = self.section.biome_at_block(idx).min(u16::MAX as u32) as u16;
        PackedVoxel::new(
            u32::from(class.mat_id),
            biome,
            light >> 4,
            light & 0x0F,
            class.opacity,
            class.shape,
        )
    }
}

/// Coordinates real-chunk ingestion, bottom-up pyramid rebuilds, greedy meshing,
/// disk persistence, and GPU uploads for the 3D voxel LOD renderer.
pub(super) struct VoxelLodBridge {
    world: VoxelLodWorld,
    ingested_chunks: horizon_client::fast_hash::FxHashSet<(i32, i32)>,
    classes: Vec<BlockLodClass>,
    materials_uploaded: bool,
    store_dir: Option<std::path::PathBuf>,
}

impl Default for VoxelLodBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelLodBridge {
    /// Creates an empty in-memory bridge.
    pub(super) fn new() -> Self {
        Self {
            world: VoxelLodWorld::new(MAX_CACHED_BRICKS),
            ingested_chunks: Default::default(),
            classes: Vec::new(),
            materials_uploaded: false,
            store_dir: None,
        }
    }

    /// Opens or switches the backing disk store at `<world_dir>/horizon_voxel_lod`.
    #[allow(dead_code)] // Hooked to the single-player world directory in Milestone 4.
    pub(super) fn ensure_store(&mut self, world_dir: &std::path::Path) {
        let dir = world_dir.join("horizon_voxel_lod");
        if self.store_dir.as_deref() == Some(dir.as_path()) {
            return;
        }
        let _ = self.world.flush_store();
        match VoxelLodStore::open(&dir) {
            Ok(store) => {
                self.world = VoxelLodWorld::with_store(MAX_CACHED_BRICKS, store);
                self.store_dir = Some(dir);
            }
            Err(err) => {
                log::warn!(
                    "voxel-lod: failed to open disk store at {}: {err}",
                    dir.display()
                );
            }
        }
    }

    /// Flushes dirty bricks to disk without discarding in-memory state.
    pub(super) fn flush(&mut self) {
        if let Err(err) = self.world.flush_store() {
            log::warn!("voxel-lod: failed to flush disk store: {err}");
        }
    }

    /// Flushes and clears all cached bricks, ingested tracking, and GPU state.
    pub(super) fn clear(&mut self, renderer: Option<&mut horizon_client::gfx::Renderer>) {
        self.flush();
        self.world = VoxelLodWorld::new(MAX_CACHED_BRICKS);
        self.ingested_chunks.clear();
        self.store_dir = None;
        if let Some(r) = renderer {
            r.clear_voxel_lod();
        }
    }

    /// Lazily constructs and uploads the GPU material LUT from Horizon's sprite lookup.
    pub(super) fn ensure_materials(
        &mut self,
        pack: &PackResources,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        if self.materials_uploaded {
            return;
        }
        let registry = pack.assets.registry;
        let lookup = horizon_client::block_sprites::Lookup::new(
            &pack.context,
            renderer.sprite_split(),
            &pack.layer_names,
        );
        let state_count = registry.len();
        let mut classes = vec![BlockLodClass::default(); state_count];
        // Material index 0 is reserved for air/empty.
        let mut materials = vec![MaterialEntry::default()];
        let mut key_to_mat: HashMap<([u32; 6], u32, [u32; 4]), u16> = HashMap::new();

        for raw_id in 0..state_count {
            let state_id = horizon_world::registry::BlockStateId(raw_id as u32);
            let Some(state) = registry.state(state_id) else {
                continue;
            };
            let name = state.name.as_str();
            if name == "minecraft:air"
                || name == "minecraft:cave_air"
                || name == "minecraft:void_air"
            {
                continue;
            }
            let sprites = lookup.state(state_id);
            let mut face_layers = [0u32; 6];
            let mut any_sprite = false;
            let mut any_cutout = false;
            for (i, side) in sprites.sides.iter().enumerate() {
                if let Some(first) = side.first() {
                    let global_layer =
                        first.sprite.array * renderer.sprite_split() + first.sprite.layer;
                    face_layers[i] = global_layer;
                    any_sprite = true;
                    any_cutout |= first.sprite.cutout;
                }
            }
            if !any_sprite {
                if let Some(particle) = sprites.particle {
                    let global_layer = particle.array * renderer.sprite_split() + particle.layer;
                    face_layers.fill(global_layer);
                } else {
                    continue;
                }
            }

            let is_water = name.contains("water");
            let is_glass = name.contains("glass") || name.contains("ice");
            let is_leaves = name.contains("leaves");
            let is_cross = name.contains("grass") && !name.contains("grass_block")
                || name.contains("flower")
                || name.contains("dandelion")
                || name.contains("poppy")
                || name.contains("sapling")
                || name.contains("fern")
                || name.contains("tulip")
                || name.contains("daisy")
                || name.contains("orchid")
                || name.contains("allium")
                || name.contains("mushroom");
            let is_emissive = name.contains("glowstone")
                || name.contains("lava")
                || name.contains("sea_lantern")
                || name.contains("shroomlight")
                || name.contains("torch")
                || name.contains("lantern")
                || name.contains("magma");

            let (opacity, shape) = if is_water || is_glass {
                (OpacityClass::Translucent, ShapeHint::FullCube)
            } else if is_cross {
                (OpacityClass::Transparent, ShapeHint::Cross)
            } else if is_leaves || any_cutout {
                (OpacityClass::Transparent, ShapeHint::FullCube)
            } else {
                (OpacityClass::Opaque, ShapeHint::FullCube)
            };

            let mut flags = 0u32;
            if is_cross || is_leaves || (any_cutout && !is_water && !is_glass) {
                flags |= MAT_FLAG_CUTOUT;
            }
            if is_water || is_glass {
                flags |= MAT_FLAG_TRANSLUCENT;
            }
            if is_emissive {
                flags |= MAT_FLAG_EMISSIVE;
            }

            // Representative base biome tint colors matching vanilla plains look.
            let tint = if name == "minecraft:grass_block"
                || name.contains("tall_grass")
                || name.contains("short_grass")
                || name.contains("fern")
            {
                flags |= MAT_FLAG_TINT_GRASS;
                [0.48, 0.74, 0.34, 1.0]
            } else if is_leaves {
                flags |= MAT_FLAG_TINT_FOLIAGE;
                [0.36, 0.62, 0.22, 1.0]
            } else if is_water {
                flags |= MAT_FLAG_TINT_WATER;
                [0.24, 0.48, 0.89, 0.72]
            } else if is_glass {
                [1.0, 1.0, 1.0, 0.55]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };

            let tint_bits = tint.map(f32::to_bits);
            let mat_id = if let Some(&existing) = key_to_mat.get(&(face_layers, flags, tint_bits)) {
                existing
            } else if materials.len() < u16::MAX as usize {
                let id = materials.len() as u16;
                materials.push(MaterialEntry::per_face(
                    face_layers[5], // +X (East)
                    face_layers[4], // -X (West)
                    face_layers[1], // +Y (Up)
                    face_layers[0], // -Y (Down)
                    face_layers[3], // +Z (South)
                    face_layers[2], // -Z (North)
                    flags,
                    tint,
                ));
                key_to_mat.insert((face_layers, flags, tint_bits), id);
                id
            } else {
                // Clamp gracefully if a modded instance exceeds 65535 unique LOD materials.
                (materials.len() - 1) as u16
            };

            classes[raw_id] = BlockLodClass {
                mat_id,
                opacity,
                shape,
            };
        }

        renderer.set_voxel_lod_materials(&materials);
        self.classes = classes;
        self.materials_uploaded = true;
        log::info!(
            "voxel-lod: built material LUT with {} unique entries across {} block states",
            materials.len(),
            state_count
        );
    }

    /// Feeds newly loaded live chunks into `L0`, rebuilds dirty pyramid levels,
    /// greedy-meshes dirty bricks, and uploads compact 8-byte quads to the GPU.
    pub(super) fn update(
        &mut self,
        world: &World,
        center: (i32, i32),
        radius: i32,
        pack: &PackResources,
        renderer: &mut horizon_client::gfx::Renderer,
    ) {
        self.ensure_materials(pack, renderer);

        // Update live-chunk cutout box so L0 voxel bricks don't z-fight with live chunks.
        let r_blocks = (radius.max(1) * SECTION_SIZE as i32) as f32;
        let cx = (center.0 * SECTION_SIZE as i32) as f32;
        let cz = (center.1 * SECTION_SIZE as i32) as f32;
        renderer.set_voxel_lod_live_bounds(Some([
            cx - r_blocks,
            cz - r_blocks,
            cx + r_blocks + SECTION_SIZE as f32,
            cz + r_blocks + SECTION_SIZE as f32,
        ]));

        // Ingest up to MAX_CHUNKS_PER_FRAME newly loaded chunks.
        let bottom_section_y = world.bottom_y().div_euclid(SECTION_SIZE as i32);
        let mut ingested = 0usize;
        for (&(chunk_x, chunk_z), chunk) in &world.chunks {
            if ingested >= MAX_CHUNKS_PER_FRAME {
                break;
            }
            if !self.ingested_chunks.insert((chunk_x, chunk_z)) {
                continue;
            }
            for (sy_idx, section) in chunk.sections.iter().enumerate() {
                let adapter = LiveSectionAdapter {
                    section,
                    classes: &self.classes,
                };
                self.world.ingest_section(
                    chunk_x,
                    bottom_section_y + sy_idx as i32,
                    chunk_z,
                    &adapter,
                );
            }
            ingested += 1;
        }

        // Rebuild dirty L1..=L4 pyramid bricks bottom-up.
        let _rebuilt = self.world.rebuild_dirty(MAX_PYRAMID_REBUILDS_PER_FRAME);

        // Mesh and upload dirty bricks.
        let dirty_keys = self.world.take_dirty_mesh(MAX_MESH_UPLOADS_PER_FRAME);
        for key in dirty_keys {
            if let Some(mesh) = self.world.mesh_brick(key) {
                let child_mask = self.children_mask(key);
                renderer.upsert_voxel_lod_brick(key, &mesh, child_mask);
            } else {
                renderer.remove_voxel_lod_brick(key);
            }
            // Refresh parent's child mask when a finer brick changes residency.
            if let Some(parent) = key.parent() {
                let mask = self.children_mask(parent);
                renderer.set_voxel_lod_children_mask(parent, mask);
            }
        }
    }

    fn children_mask(&self, key: BrickKey) -> u32 {
        let Some(children) = key.children() else {
            return 0;
        };
        let mut mask = 0u32;
        for (i, ck) in children.iter().enumerate() {
            if self.world.get_brick(*ck).is_some() {
                mask |= 1u32 << i;
            }
        }
        mask
    }
}
