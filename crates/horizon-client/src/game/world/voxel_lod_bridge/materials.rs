use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use horizon_voxel_lod::{OpacityClass, PackedVoxel, ShapeHint};

use crate::game::{Assets, RenderAssets, WorkerContext};

/// Glass-like translucent materials for the voxel LOD opacity/tint class.
///
/// Only regular ice and the cracking ice variants are `HalfTransparentBlock`s
/// that should render like glass. `packed_ice`, `blue_ice`, the
/// `packed_ice_bricks` family and `ice_crystal` merely contain the substring
/// `ice`; treating them as glass gave ordinary opaque builders (and the
/// `ice_crystal` cross plant) the translucent flag and a 0.55 alpha tint.
/// Keeping opaque ice variants out of this class also matters for settled LOD
/// surface shells: classifying them as translucent blurred their faces into
/// distant terrain ghosting instead of preserving solid sky-lit volumes.
#[inline]
pub(super) fn is_glass_lod_block(name: &str) -> bool {
    name.contains("glass")
        || matches!(
            name,
            "minecraft:ice" | "minecraft:frosted_ice" | "minecraft:brittle_ice"
        )
}

/// Voxel opacity/shape class for the material LUT.
///
/// Order matters: water/glass are translucent volumes, crosses are thin
/// double-sided cutouts, snow layers are non-solid slab overlays, leaves and
/// other cutout sprites (flat ground cover, petals, torches) are transparent
/// cutouts, everything else is an opaque cube.
/// A diagonal cross such as `lilac` must be classified through
/// [`is_cross_vegetation_block`] before the `any_cutout` fallback; its model has
/// no planar sides, so the particle-derived `any_cutout` is not enough to keep
/// it out of the opaque terrain class.
#[inline]
pub(super) fn lod_opacity_shape(
    is_cross: bool,
    is_leaves: bool,
    is_snow_layer: bool,
    any_cutout: bool,
    is_water: bool,
    is_glass: bool,
) -> (OpacityClass, ShapeHint) {
    if is_water || is_glass {
        (OpacityClass::Translucent, ShapeHint::FullCube)
    } else if is_cross {
        (OpacityClass::Transparent, ShapeHint::Cross)
    } else if is_snow_layer {
        // A snow layer is a thin walk-through overlay, not opaque terrain.
        // Keeping it `Transparent` stops surface-shell extraction from treating
        // it as ground and dropping/replacing the leaves underneath; `Slab`
        // also keeps it from outvoting real foliage during mip merging.
        (OpacityClass::Transparent, ShapeHint::Slab)
    } else if is_leaves || any_cutout {
        (OpacityClass::Transparent, ShapeHint::FullCube)
    } else {
        (OpacityClass::Opaque, ShapeHint::FullCube)
    }
}

/// Compact per-block-state classification cached once when the material LUT builds.
#[derive(Clone, Copy, Default)]
pub(in crate::game) struct BlockLodClass {
    pub(in crate::game) mat_id: u16,
    pub(in crate::game) opacity: OpacityClass,
    pub(in crate::game) shape: ShapeHint,
    pub(in crate::game) is_lava: bool,
}

/// Shared lookup tables sent to the background worker for live, Anvil, & pregen ingestion.
pub(in crate::game) struct MaterialLut {
    pub(super) name_to_class: HashMap<String, BlockLodClass>,
    pub(super) snowy_name_to_class: HashMap<String, BlockLodClass>,
    pub(super) state_to_class: Arc<Vec<BlockLodClass>>,
    pub(super) stone_class: BlockLodClass,
    pub(super) default_water_class: BlockLodClass,
    pub(super) biome_name_to_id: HashMap<String, u16>,
    pub(super) biome_id_to_name: Arc<Vec<String>>,
    pub(super) canopy: crate::game::voxel_lod_pregen::CanopyPalette,
    pub(super) trunks: crate::game::voxel_lod_pregen::TrunkPalette,
    pub(super) winter: crate::game::voxel_lod_pregen::WinterPalette,
    pub(super) default_biome_id: u16,
    pub(super) water_mat_ids: Arc<HashSet<u16>>,
    pub(super) lava_mat_ids: HashSet<u16>,
    pub(super) vegetation_mat_ids: HashSet<u16>,
    pub(super) grassy_surface_mat_ids: HashSet<u16>,
    pub(super) dirt_mat_id: Option<u16>,
    /// Block light emission (`1..=15`) by `mat_id` for cave/underground BFS lighting.
    pub(super) mat_emission: HashMap<u16, u8>,
}

impl MaterialLut {
    #[inline]
    pub(in crate::game) fn emission_for_mat(&self, mat_id: u16) -> u8 {
        self.mat_emission.get(&mat_id).copied().unwrap_or(0)
    }

    #[inline]
    pub(in crate::game) fn is_water_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.water_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    pub(in crate::game) fn is_lava_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.lava_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    pub(in crate::game) fn is_vegetation_mat(&self, mat_id: u32) -> bool {
        mat_id <= u16::MAX as u32 && self.vegetation_mat_ids.contains(&(mat_id as u16))
    }

    #[inline]
    pub(in crate::game) fn skirt_voxel(&self, v: PackedVoxel) -> PackedVoxel {
        if let Some(dirt_id) = self.dirt_mat_id
            && v.block_id() <= u16::MAX as u32
            && self.grassy_surface_mat_ids.contains(&(v.block_id() as u16))
        {
            PackedVoxel::new(
                u32::from(dirt_id),
                v.biome_id(),
                v.sky_light(),
                v.block_light(),
                OpacityClass::Opaque,
                ShapeHint::FullCube,
            )
        } else {
            v
        }
    }
}


/// Copies non-empty sections of a live chunk into owned `DenseSection` buffers
/// for handoff to the background worker.
///
/// Propagates sky light top-down so sections above the highest stored sky-light
/// layer (or sections with uninitialized `0` sky light) receive open-sky light
/// (`15`) instead of producing pitch-black brick faces.
/// Builds the complete `BlockLodClass` table and `MaterialLut` on a background
/// worker thread so first-frame world entry never stalls iterating ~26,000 block
/// states and collecting model geometry fingerprints on the render thread.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_material_lut_off_thread(
    assets: &Assets,
    render: &RenderAssets,
    context: &WorkerContext,
    layer_names: &HashMap<u32, String>,
    sprite_split: u32,
    biome_name_to_id: HashMap<String, u16>,
    biome_id_to_name: Vec<String>,
    default_biome_id: u16,
) -> (Vec<BlockLodClass>, Arc<MaterialLut>, u16, usize) {
    let registry = &assets.registry;
    let lookup = horizon_client::block_sprites::Lookup::new(context, sprite_split, layer_names);
    let state_count = registry.len();
    let mut classes = vec![BlockLodClass::default(); state_count];
    let mut name_to_class: HashMap<String, BlockLodClass> = HashMap::new();
    let mut snowy_name_to_class: HashMap<String, BlockLodClass> = HashMap::new();
    let mut water_mat_ids: HashSet<u16> = HashSet::new();
    let mut lava_mat_ids: HashSet<u16> = HashSet::new();
    let mut vegetation_mat_ids: HashSet<u16> = HashSet::new();
    let mut grassy_surface_mat_ids: HashSet<u16> = HashSet::new();
    let mut mat_emission: HashMap<u16, u8> = HashMap::new();
    // Material index 0 is reserved for air/empty.
    let mut next_mat_id: u16 = 1;
    let mut key_to_mat: HashMap<(String, [u32; 6], u8, bool, u64), u16> = HashMap::new();
    // Geometry fingerprint of the models a state bakes to. The material key
    // below captures textures, flags and tint only, so states that share those
    // but select different geometry (`leaf_litter[segment_amount]`,
    // `pink_petals`/`wildflowers[flower_amount]`, rotated variants with
    // identical sprites) used to collapse into one `mat_id`, and
    // `mat_to_model` kept only the first state's baked model. Folding the
    // fingerprint into the key gives each distinct geometry its own material
    // id (bounded by the block-state count) so every state resolves to its
    // own model in the 3D voxel LOD mesh.
    let geometry_variant = |state_id: horizon_world::registry::BlockStateId| -> u64 {
        let models = render
            .model_catalog
            .collect(state_id, horizon_core::position::BlockPos::new(0, 0, 0))
            .unwrap_or_default();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(models.len() as u64);
        for (_, model) in &models {
            mix(model.faces.len() as u64);
            for face in &model.faces {
                mix(u64::from(face.layer));
                mix(u64::from(face.quad.tint_index as u32));
                for position in face.quad.positions {
                    for coordinate in position {
                        mix(u64::from(coordinate.to_bits()));
                    }
                }
            }
        }
        hash
    };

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
                let global_layer = first.sprite.array * sprite_split + first.sprite.layer;
                face_layers[i] = global_layer;
                any_sprite = true;
                any_cutout |= first.sprite.cutout;
            }
        }
        if !any_sprite {
            if let Some(particle) = sprites.particle {
                // Diagonal/non-planar models (e.g. rotated crosses the name
                // rules do not know) expose only their particle sprite. A
                // cutout particle means the model is transparent, not an
                // opaque full cube.
                any_cutout |= particle.cutout;
                let global_layer = particle.array * sprite_split + particle.layer;
                face_layers.fill(global_layer);
            } else {
                continue;
            }
        }

        let is_water = (name.contains("water") && !name.contains("cauldron"))
            || name == "minecraft:bubble_column";
        let is_lava = name.contains("lava") && !name.contains("cauldron");
        let is_vegetation = name.ends_with("_log")
            || name.ends_with("_wood")
            || name.ends_with("_stem")
            || name.ends_with("_hyphae")
            || name == "minecraft:cactus"
            || name == "minecraft:bamboo"
            || name == "minecraft:bamboo_block"
            || name == "minecraft:stripped_bamboo_block"
            || name == "minecraft:chorus_plant"
            || name == "minecraft:chorus_flower"
            || name == "minecraft:brown_mushroom_block"
            || name == "minecraft:red_mushroom_block"
            || name == "minecraft:mushroom_stem"
            || name == "minecraft:mangrove_roots"
            || name == "minecraft:muddy_mangrove_roots";
        let is_glass = is_glass_lod_block(name);
        let is_leaves = name.contains("leaves");
        let is_snow_layer = name == "minecraft:snow"
            && state
                .properties
                .get("layers")
                .is_none_or(|layers| layers != "8");
        let is_waterlogged = state
            .properties
            .get("waterlogged")
            .is_some_and(|v| v == "true");
        // Single source of truth shared with the model bakery: the voxel's
        // opacity/shape class and `MODEL_FLAG_DOUBLE_SIDED` must agree, or a
        // cross model gets baked as cardinal walls instead of an X.
        let is_cross = horizon_client::gfx::voxel_lod_models::is_cross_vegetation_block(name);
        let is_emissive = name.contains("glowstone")
            || is_lava
            || name.contains("sea_lantern")
            || name.contains("shroomlight")
            || name.contains("torch")
            || name.contains("lantern")
            || name.contains("magma");

        let (opacity, shape) = lod_opacity_shape(
            is_cross,
            is_leaves,
            is_snow_layer,
            any_cutout,
            is_water,
            is_glass,
        );

        let class_flags =
            (u8::from(is_cross || is_leaves || (any_cutout && !is_water && !is_glass)))
                | (u8::from(is_water || is_glass) << 1)
                | (u8::from(is_emissive) << 2);

        // Keep waterlogged and dry states distinct so blocks like *_leaves, slabs,
        // and stairs never inherit `fluid_model_id = water` from a waterlogged sibling.
        let mat_key = (
            name.to_owned(),
            face_layers,
            class_flags,
            is_waterlogged,
            geometry_variant(state_id),
        );
        let mut mat_overflow = false;
        let mat_id = if let Some(&existing) = key_to_mat.get(&mat_key) {
            existing
        } else if next_mat_id < u16::MAX {
            let id = next_mat_id;
            next_mat_id += 1;
            key_to_mat.insert(mat_key, id);
            id
        } else {
            mat_overflow = true;
            u16::MAX - 1
        };

        if !mat_overflow {
            if is_water {
                water_mat_ids.insert(mat_id);
            }
            if is_lava {
                lava_mat_ids.insert(mat_id);
            }
            if is_vegetation {
                vegetation_mat_ids.insert(mat_id);
            }
            if name == "minecraft:grass_block"
                || name == "minecraft:podzol"
                || name == "minecraft:mycelium"
            {
                grassy_surface_mat_ids.insert(mat_id);
            }
        }

        let class = BlockLodClass {
            mat_id,
            opacity,
            shape,
            is_lava,
        };
        let emission: u8 = if is_lava
            || matches!(
                name,
                "minecraft:glowstone"
                    | "minecraft:sea_lantern"
                    | "minecraft:shroomlight"
                    | "minecraft:jack_o_lantern"
                    | "minecraft:lantern"
                    | "minecraft:campfire"
                    | "minecraft:ochre_froglight"
                    | "minecraft:pearlescent_froglight"
                    | "minecraft:verdant_froglight"
                    | "minecraft:beacon"
                    | "minecraft:conduit"
                    | "minecraft:end_gateway"
                    | "minecraft:fire"
            ) {
            15
        } else if matches!(
            name,
            "minecraft:torch" | "minecraft:wall_torch" | "minecraft:end_rod"
        ) || (matches!(name, "minecraft:cave_vines" | "minecraft:cave_vines_plant")
            && state
                .properties
                .get("berries")
                .is_some_and(|v| v == "true"))
        {
            14
        } else if matches!(
            name,
            "minecraft:soul_torch"
                | "minecraft:soul_wall_torch"
                | "minecraft:soul_lantern"
                | "minecraft:soul_campfire"
                | "minecraft:soul_fire"
                | "minecraft:crying_obsidian"
        ) {
            10
        } else if name == "minecraft:glow_lichen" {
            7
        } else if name == "minecraft:sculk_catalyst" {
            6
        } else if name == "minecraft:amethyst_cluster" {
            5
        } else if name == "minecraft:large_amethyst_bud" {
            4
        } else if name == "minecraft:magma_block" {
            3
        } else {
            0
        };
        if emission > 0 {
            mat_emission
                .entry(mat_id)
                .and_modify(|e| *e = (*e).max(emission))
                .or_insert(emission);
        }
        classes[raw_id] = class;
        if state.properties.get("snowy").is_some_and(|v| v == "true") {
            snowy_name_to_class.entry(name.to_owned()).or_insert(class);
        } else if registry
            .default_state(name)
            .is_some_and(|def| def == state_id)
        {
            // Prefer the registry's default block state (e.g. grass_block[snowy=false])
            // instead of the first enumerated state in registry order.
            name_to_class.insert(name.to_owned(), class);
        } else if !is_waterlogged {
            name_to_class.entry(name.to_owned()).or_insert(class);
        }
    }

    let lookup_leaf = |key: &str, fallback: BlockLodClass| {
        name_to_class.get(key).copied().unwrap_or(fallback)
    };
    let oak_leaf = lookup_leaf("minecraft:oak_leaves", BlockLodClass::default());
    let dark_oak_leaf = lookup_leaf("minecraft:dark_oak_leaves", oak_leaf);
    let canopy = crate::game::voxel_lod_pregen::CanopyPalette {
        oak: oak_leaf,
        dark_oak: dark_oak_leaf,
        birch: lookup_leaf("minecraft:birch_leaves", oak_leaf),
        spruce: lookup_leaf("minecraft:spruce_leaves", oak_leaf),
        jungle: lookup_leaf("minecraft:jungle_leaves", oak_leaf),
        cherry: lookup_leaf("minecraft:cherry_leaves", oak_leaf),
        acacia: lookup_leaf("minecraft:acacia_leaves", oak_leaf),
        mangrove: lookup_leaf("minecraft:mangrove_leaves", oak_leaf),
        azalea: lookup_leaf("minecraft:azalea_leaves", oak_leaf),
        pale_oak: lookup_leaf("minecraft:pale_oak_leaves", dark_oak_leaf),
    };
    let oak_log = lookup_leaf("minecraft:oak_log", BlockLodClass::default());
    let dark_oak_log = lookup_leaf("minecraft:dark_oak_log", oak_log);
    let trunks = crate::game::voxel_lod_pregen::TrunkPalette {
        oak: oak_log,
        dark_oak: dark_oak_log,
        birch: lookup_leaf("minecraft:birch_log", oak_log),
        spruce: lookup_leaf("minecraft:spruce_log", oak_log),
        jungle: lookup_leaf("minecraft:jungle_log", oak_log),
        cherry: lookup_leaf("minecraft:cherry_log", oak_log),
        acacia: lookup_leaf("minecraft:acacia_log", oak_log),
        mangrove: lookup_leaf("minecraft:mangrove_log", oak_log),
        pale_oak: lookup_leaf("minecraft:pale_oak_log", dark_oak_log),
    };
    let snow_block = lookup_leaf("minecraft:snow_block", BlockLodClass::default());
    let ice = lookup_leaf("minecraft:ice", BlockLodClass::default());
    let packed_ice = lookup_leaf("minecraft:packed_ice", ice);
    let winter = crate::game::voxel_lod_pregen::WinterPalette {
        snow_layer: lookup_leaf("minecraft:snow", snow_block),
        snow_block,
        ice,
        packed_ice,
        blue_ice: lookup_leaf("minecraft:blue_ice", packed_ice),
    };
    let stone_class = name_to_class
        .get("minecraft:stone")
        .copied()
        .or_else(|| {
            classes
                .iter()
                .copied()
                .find(|c| c.mat_id != 0 && c.opacity == OpacityClass::Opaque)
        })
        .unwrap_or_default();
    let default_water_class = name_to_class
        .get("minecraft:water")
        .copied()
        .or_else(|| {
            water_mat_ids.iter().next().map(|&mat_id| BlockLodClass {
                mat_id,
                opacity: OpacityClass::Translucent,
                shape: ShapeHint::FullCube,
                is_lava: false,
            })
        })
        .unwrap_or_default();
    // Always-submerged plants (seagrass/kelp) keep their real Transparent/Cross
    // class: classifying them as water erased them from every LOD brick. Their
    // baked models link to the water fluid model (is_always_submerged_aquatic_plant
    // in voxel_lod_models), so the mesher still fills water through the plant
    // cell and culls surrounding water faces instead of emitting cyan walls.
    let dirt_mat_id = name_to_class.get("minecraft:dirt").map(|c| c.mat_id);
    let lut = Arc::new(MaterialLut {
        name_to_class,
        snowy_name_to_class,
        state_to_class: Arc::new(classes.clone()),
        stone_class,
        default_water_class,
        biome_name_to_id,
        biome_id_to_name: Arc::new(biome_id_to_name),
        canopy,
        trunks,
        winter,
        default_biome_id,
        water_mat_ids: Arc::new(water_mat_ids),
        lava_mat_ids,
        vegetation_mat_ids,
        grassy_surface_mat_ids,
        dirt_mat_id,
        mat_emission,
    });
    (classes, lut, next_mat_id, state_count)
}

