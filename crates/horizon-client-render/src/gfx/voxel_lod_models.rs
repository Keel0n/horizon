//! GPU storage for baked 6-face voxel LOD block model impostors.
//!
//! Owns the packed `Texture2DArray` (`Rgba8Unorm`, 4 mip levels), the 64-byte
//! [`GpuBlockModel`] SSBO, and the flat `biome_color_buffer` SSBO.
//!
//! Supports both [`AtlasPacking::PerModel`] (`48×32` per layer, `layer = model_id`)
//! and [`AtlasPacking::Grid8x4`] (`384×128` per layer, `8×4 = 32` models per layer,
//! `layer = model_id >> 5`) so Metal/GLES array-layer limits never cap model count.
//!
//! Also provides [`bake_models_from_render_assets`], which reads CPU-resident
//! `RenderAssets` sprite pixels and `StateModels` geometry directly with zero GPU
//! readbacks.

use std::sync::Arc;

use horizon_assets::model::Direction;
use horizon_core::position::BlockPos;
use horizon_voxel_lod::{
    AIR_MODEL_ID, AtlasPacking, BiomeTintChannel, GpuBlockModel, MODEL_MIP_COUNT, ModelBakeInput,
    ModelBakery, ModelFace, ModelQuadInput, QuadLayer, QuadTint, SpriteSource,
};
use horizon_world::registry::{BlockRegistry, BlockStateId};

use crate::{
    assets::RenderAssets,
    biome::Biomes,
    block_sprites::fluid_faces,
    mesher::{MeshTables, TintSource},
};

/// Result of baking all block states from CPU-resident pack resources.
pub struct BakedModelCatalog {
    /// Deduplicated 6-face model bakery with finalized mip chains and biome LUT.
    pub bakery: ModelBakery,
    /// Mapping from Horizon `BlockStateId.0` to deduplicated `model_id: u16`.
    pub state_to_model: Vec<u16>,
}

/// GPU-side `ModelStore` holding the impostor `Texture2DArray`, 64-byte model SSBO,
/// and flat `biome_color_buffer`.
pub struct VoxelLodModelStore {
    atlas_texture: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    model_buffer: wgpu::Buffer,
    biome_color_buffer: wgpu::Buffer,
    packing: AtlasPacking,
    model_count: u32,
    layer_count: u32,
    max_array_layers: u32,
    generation: u64,
    invalidated: bool,
}

impl VoxelLodModelStore {
    /// Creates a store initialized with valid placeholder GPU resources (1 air model).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, max_array_layers: u32) -> Self {
        let max_array_layers = max_array_layers.max(1);
        let packing = AtlasPacking::PerModel;
        let layer_count = 1;
        let (atlas_texture, atlas_view) = create_atlas_texture(device, packing, layer_count);

        let air = [GpuBlockModel::default()];
        let model_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_block_models"),
            size: std::mem::size_of_val(&air) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&model_buffer, 0, bytemuck::cast_slice(&air));

        let init_biome = [0xFFFF_FFFFu32];
        let biome_color_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_lod_biome_colors"),
            size: std::mem::size_of_val(&init_biome) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&biome_color_buffer, 0, bytemuck::cast_slice(&init_biome));

        Self {
            atlas_texture,
            atlas_view,
            model_buffer,
            biome_color_buffer,
            packing,
            model_count: 1,
            layer_count,
            max_array_layers,
            generation: 0,
            invalidated: true,
        }
    }

    /// Uploads all deduplicated models, mipmaps (`0..=3`), and `biome_color_buffer`
    /// from `bakery`. Reallocates the `Texture2DArray` or SSBOs only when needed.
    pub fn upload_from_bakery(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bakery: &ModelBakery,
    ) {
        let model_count = bakery.model_count().max(1);
        let packing = AtlasPacking::choose(model_count, self.max_array_layers);
        let layer_count = packing.layer_count(model_count);

        if packing != self.packing || layer_count > self.layer_count {
            let (tex, view) = create_atlas_texture(device, packing, layer_count);
            self.atlas_texture = tex;
            self.atlas_view = view;
            self.packing = packing;
            self.layer_count = layer_count;
        }

        for layer in 0..layer_count {
            for mip in 0..MODEL_MIP_COUNT {
                let (w, h) = packing.layer_size(mip);
                let data = bakery.pack_layer_mip(packing, layer, mip);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.atlas_texture,
                        mip_level: mip as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }

        let gpu_models = bakery.gpu_models();
        let needed_models = std::mem::size_of_val(gpu_models.as_slice()) as u64;
        if needed_models > self.model_buffer.size() {
            let new_size = needed_models.next_power_of_two().max(64);
            self.model_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel_lod_block_models"),
                size: new_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.model_buffer, 0, bytemuck::cast_slice(&gpu_models));

        self.update_biome_colors(device, queue, bakery.biome_color_buffer());
        self.model_count = model_count as u32;
        self.generation = self.generation.wrapping_add(1);
        self.invalidated = false;
    }

    /// Replaces the flat `biome_color_buffer` (`RGBA8` packed `u32`).
    pub fn update_biome_colors(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        colors: &[u32],
    ) {
        let fallback = [0xFFFF_FFFFu32];
        let slice = if colors.is_empty() {
            &fallback[..]
        } else {
            colors
        };
        let needed = std::mem::size_of_val(slice) as u64;
        if needed > self.biome_color_buffer.size() {
            let new_size = needed.next_power_of_two().max(4);
            self.biome_color_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel_lod_biome_colors"),
                size: new_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.biome_color_buffer, 0, bytemuck::cast_slice(slice));
    }

    /// Marks the model store stale (e.g. on resource-pack reload) without clearing
    /// any voxel world storage or geometry buffers.
    pub fn invalidate(&mut self) {
        self.invalidated = true;
        self.generation = self.generation.wrapping_add(1);
    }

    /// `true` if models must be rebaked and re-uploaded (e.g. after pack reload).
    #[inline]
    pub fn is_invalidated(&self) -> bool {
        self.invalidated
    }

    /// Monotonic generation counter incremented on every upload or invalidation.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Active texture-array packing mode ([`AtlasPacking::PerModel`] or [`AtlasPacking::Grid8x4`]).
    #[inline]
    pub fn packing(&self) -> AtlasPacking {
        self.packing
    }

    /// Number of unique baked models currently uploaded (including air at index 0).
    #[inline]
    pub fn model_count(&self) -> u32 {
        self.model_count
    }

    /// Number of array layers allocated in the impostor `Texture2DArray`.
    #[inline]
    pub fn layer_count(&self) -> u32 {
        self.layer_count
    }

    /// Texture view (`D2Array`, `Rgba8Unorm`, 4 mips) for Stage 4 shaders.
    #[inline]
    pub fn atlas_view(&self) -> &wgpu::TextureView {
        &self.atlas_view
    }

    /// Storage buffer containing 64-byte [`GpuBlockModel`] records.
    #[inline]
    pub fn model_buffer(&self) -> &wgpu::Buffer {
        &self.model_buffer
    }

    /// Storage buffer containing flat packed `RGBA8` biome colors.
    #[inline]
    pub fn biome_color_buffer(&self) -> &wgpu::Buffer {
        &self.biome_color_buffer
    }

    /// Estimated GPU memory used by the model atlas (including 4 mips) and SSBOs.
    #[inline]
    pub fn estimated_vram_bytes(&self) -> u64 {
        let (w, h) = self.packing.layer_size(0);
        // RGBA8 base layer + ~1/3 mipmap chain overhead (4 mip levels).
        let base_atlas = u64::from(w) * u64::from(h) * u64::from(self.layer_count) * 4;
        let atlas_with_mips = (base_atlas * 4) / 3;
        atlas_with_mips + self.model_buffer.size() + self.biome_color_buffer.size()
    }
}

fn create_atlas_texture(
    device: &wgpu::Device,
    packing: AtlasPacking,
    layer_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let (w, h) = packing.layer_size(0);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel_lod_model_atlas"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: layer_count.max(1),
        },
        mip_level_count: MODEL_MIP_COUNT as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("voxel_lod_model_atlas_view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

/// CPU-backed sprite source reading directly from `RenderAssets::pixels` and
/// `RenderAssets::oversized_pixels` (zero GPU readbacks).
struct RenderAssetsSpriteSource<'a> {
    pixels: Arc<Vec<u8>>,
    oversized: &'a std::collections::BTreeMap<u32, Vec<u8>>,
    sprite_size: u32,
    layer_bytes: usize,
}

impl<'a> RenderAssetsSpriteSource<'a> {
    fn new(render: &'a RenderAssets) -> Self {
        let pixels = render.pixels.get();
        let layer_bytes = render.sprite_size as usize * render.sprite_size as usize * 4;
        Self {
            pixels,
            oversized: &render.oversized_pixels,
            sprite_size: render.sprite_size,
            layer_bytes,
        }
    }
}

impl SpriteSource for RenderAssetsSpriteSource<'_> {
    fn sprite_rgba(&self, sprite_id: u32) -> Option<(u32, u32, &[u8])> {
        if let Some(native) = self.oversized.get(&sprite_id) {
            let side = (native.len() / 4).isqrt() as u32;
            if side > 0 && side as usize * side as usize * 4 == native.len() {
                return Some((side, side, native.as_slice()));
            }
        }
        if self.layer_bytes == 0 {
            return None;
        }
        let start = (sprite_id as usize).checked_mul(self.layer_bytes)?;
        let end = start.checked_add(self.layer_bytes)?;
        let slice = self.pixels.get(start..end)?;
        Some((self.sprite_size, self.sprite_size, slice))
    }
}

#[inline]
fn direction_to_model_face(dir: Direction) -> ModelFace {
    match dir {
        Direction::Down => ModelFace::Down,
        Direction::Up => ModelFace::Up,
        Direction::North => ModelFace::North,
        Direction::South => ModelFace::South,
        Direction::West => ModelFace::West,
        Direction::East => ModelFace::East,
    }
}

#[inline]
fn tint_source_to_quad_tint(src: Option<TintSource>) -> QuadTint {
    match src {
        Some(TintSource::Grass) => QuadTint::Biome(BiomeTintChannel::Grass),
        Some(TintSource::Foliage) => QuadTint::Biome(BiomeTintChannel::Foliage),
        Some(TintSource::DryFoliage) => QuadTint::Biome(BiomeTintChannel::DryFoliage),
        Some(TintSource::Water) => QuadTint::Biome(BiomeTintChannel::Water),
        Some(TintSource::Fixed(rgb)) => QuadTint::Constant(rgb),
        _ => QuadTint::None,
    }
}

/// Extracts a 512-entry `[grass, foliage, dry_foliage, water]` RGB table (`0x00RRGGBB`)
/// from [`Biomes`] matching the 9-bit `biome_id` field (`0..=511`) in `PackedQuad`.
pub fn biome_rgb_table_from_biomes(biomes: &Biomes) -> Vec<[u32; 4]> {
    let mut table = Vec::with_capacity(512);
    for id in 0..512usize {
        let info = biomes.get(id as u16);
        table.push([
            // Grass uses the same lookup as the near-chunk mesher (`Biomes::grass`),
            // which applies the biome's `grass_color_modifier` (DarkForest darkens
            // the raw colormap sample). Swamp's noise is position-dependent; the
            // flat biome-ID LUT can only hold its tint at the origin.
            biomes.grass(id as u16, 0.0, 0.0) & 0x00FF_FFFF,
            info.foliage & 0x00FF_FFFF,
            info.dry_foliage & 0x00FF_FFFF,
            info.water & 0x00FF_FFFF,
        ]);
    }
    table
}

/// `true` for blocks whose baked model is a diagonal X cross and must therefore
/// render as the two double-sided `CrossA`/`CrossB` quads instead of cardinal faces.
///
/// Shared with `voxel_lod_bridge`, which derives the voxel opacity/shape class from
/// it; keeping one predicate guarantees the `PackedVoxel` hints and the baked
/// `MODEL_FLAG_DOUBLE_SIDED` bit agree.
#[inline]
pub fn is_cross_vegetation_block(name: &str) -> bool {
    // Flat ground cover (`block/flowerbed_*` and `block/template_leaf_litter_*`)
    // bakes to ordinary up/down quads. `wildflowers` would also match the
    // `flower` substring below, so exclude the family before the generic checks.
    if matches!(
        name,
        "minecraft:leaf_litter" | "minecraft:pink_petals" | "minecraft:wildflowers"
    ) {
        return false;
    }
    (name.contains("grass") && !name.contains("grass_block"))
        || name == "minecraft:bamboo"
        || name.contains("dead_bush")
        || name.contains("bush")
        || (name.contains("azalea") && !name.contains("leaves"))
        || name.contains("flower")
        || name.contains("dandelion")
        || name.contains("poppy")
        || name.contains("sapling")
        || name.contains("fern")
        || name.contains("tulip")
        || name.contains("daisy")
        || name.contains("orchid")
        || name.contains("allium")
        || name.contains("mushroom")
        || name.contains("seagrass")
        || name.contains("kelp")
        || name.contains("cobweb")
        || name == "minecraft:sea_pickle"
        || name.contains("sugar_cane")
        || name.contains("vine")
        || (name.contains("roots") && !name.contains("mangrove_roots"))
        || name.contains("sprouts")
        || name.contains("dripleaf")
        || name.contains("spore_blossom")
        // `block/cross`, `block/tinted_cross` and `block/cross_emissive` flowers
        // the substring checks above do not reach (two-block lilac/peony, small
        // vanilla blossoms, nether fungi, eyeblossoms, hanging moss, red shrub).
        || matches!(
            name,
            "minecraft:lilac"
                | "minecraft:peony"
                | "minecraft:azure_bluet"
                | "minecraft:lily_of_the_valley"
                | "minecraft:wither_rose"
                | "minecraft:crimson_fungus"
                | "minecraft:warped_fungus"
                | "minecraft:open_eyeblossom"
                | "minecraft:closed_eyeblossom"
                | "minecraft:pale_hanging_moss"
                | "minecraft:red_shrub"
        )
}

/// `true` for vanilla's always-submerged plants: states that have no
/// `waterlogged` property but occupy a water cell wherever they generate.
///
/// Their baked model must carry `fluid_model_id = water` just like a
/// waterlogged cross. The mesher then emits the enclosing water surface from
/// the plant cell through its fluid pass and culls the surrounding water faces
/// against it, while the cross itself still renders from the double-sided
/// pass. Without the fluid link, water next to every kelp/seagrass voxel emits
/// extra translucent walls (the old cyan-speckle workaround replaced the plant
/// with water instead, which erased underwater vegetation from LOD).
#[inline]
pub fn is_always_submerged_aquatic_plant(name: &str) -> bool {
    matches!(
        name,
        "minecraft:seagrass"
            | "minecraft:tall_seagrass"
            | "minecraft:kelp"
            | "minecraft:kelp_plant"
    )
}

/// One opaque solid face of a baked model, reduced to what the LOD impostor
/// check needs. Multi-depth opaque geometry of stairs, fences, and walls cannot
/// be represented by the single average-indent plane per face that the 6-face
/// bakery produces, so it is replaced by a full-cube proxy instead.
#[derive(Clone, Copy)]
struct ProxyFace {
    facing: Direction,
    positions: [[f32; 3]; 4],
    layer: u32,
    tint_index: i32,
    color: Option<i32>,
    is_solid_opaque: bool,
}

/// Explicit block-name whitelist for the full-cube proxy.
///
/// Stairs, fences, and walls are built from opaque boxes sharing one texture
/// family, so a textured cube is a faithful coarse stand-in. Other opaque
/// multi-plane models (fence gates, anvils, cauldrons, bells, pistons, shelves,
/// hoppers, composters, brewing stands, ...) are sparse or have several
/// unrelated sprites; filling their whole cell would invent geometry and pick
/// an arbitrary sprite, so they keep the existing handling.
#[inline]
fn is_full_cube_proxy_block(name: &str) -> bool {
    // Exact suffixes: `*_fence` excludes `*_fence_gate`; `*_wall` excludes
    // wall signs, torches, banners, and other wall-mounted blocks.
    name.ends_with("_stairs") || name.ends_with("_fence") || name.ends_with("_wall")
}

/// Returns the per-direction sprite (layer, tint index, constant colour) when
/// `name` is whitelisted and its model is fully opaque solid geometry spanning
/// more than one depth plane on at least one face direction. Returns `None` for
/// non-whitelisted blocks, ordinary full cubes, and single-plane boxes such as
/// slabs, which keep their exact baked impostor.
fn multi_plane_opaque_proxy(
    name: &str,
    faces: impl IntoIterator<Item = ProxyFace>,
) -> Option<[(u32, i32, Option<i32>); 6]> {
    if !is_full_cube_proxy_block(name) {
        return None;
    }
    const EPS: f32 = 1.0e-4;
    let mut plane = [None::<f32>; 6];
    let mut sprite: [Option<(u32, i32, Option<i32>)>; 6] = [None; 6];
    let mut any = false;
    let mut multi_plane = false;
    for face in faces {
        any = true;
        if !face.is_solid_opaque {
            // Cutout/translucent/mixed models keep their existing handling.
            return None;
        }
        let dir = face.facing as usize;
        let axis = match face.facing {
            Direction::Down | Direction::Up => 1,
            Direction::North | Direction::South => 2,
            Direction::West | Direction::East => 0,
        };
        let depth = face.positions[0][axis];
        if face.positions.iter().any(|p| (p[axis] - depth).abs() > EPS) {
            // Tilted or diagonal faces are not a plane perpendicular to `facing`.
            multi_plane = true;
        }
        match plane[dir] {
            None => {
                plane[dir] = Some(depth);
                sprite[dir] = Some((face.layer, face.tint_index, face.color));
            }
            Some(first) if (first - depth).abs() > EPS => multi_plane = true,
            Some(_) => {}
        }
    }
    if !any || !multi_plane {
        return None;
    }
    let mut out = [(0u32, 0i32, None); 6];
    for (slot, chosen) in out.iter_mut().zip(sprite) {
        *slot = chosen?;
    }
    Some(out)
}

/// Canonical full-cube quads, same outward winding as the fluid baker.
const PROXY_CUBE_POSITIONS: [[[f32; 3]; 4]; 6] = [
    [
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
    ],
    [
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
    ],
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ],
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    [
        [1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ],
];
const PROXY_CUBE_UVS: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

fn full_cube_proxy_quads(faces: [(u32, QuadTint); 6]) -> Vec<ModelQuadInput> {
    faces
        .into_iter()
        .enumerate()
        .map(|(i, (sprite_id, tint))| ModelQuadInput {
            positions: PROXY_CUBE_POSITIONS[i],
            uvs: PROXY_CUBE_UVS,
            sprite_id,
            layer: QuadLayer::Solid,
            tint,
            double_sided: false,
            cull_face: Some(ModelFace::ALL[i]),
        })
        .collect()
}

/// Bakes all block states into a deduplicated [`ModelBakery`] using CPU-resident
/// `RenderAssets` sprite pixels and `StateModels` geometry (zero GPU readbacks).
pub fn bake_models_from_render_assets(
    registry: &BlockRegistry,
    render: &RenderAssets,
    tables: &MeshTables,
    biome_rgb_table: &[[u32; 4]],
) -> BakedModelCatalog {
    let sprites = RenderAssetsSpriteSource::new(render);
    let mut bakery = ModelBakery::new();
    let state_count = registry.len();
    let mut state_to_model = vec![AIR_MODEL_ID; state_count];

    // Pre-bake standard fluid models so waterlogged blocks can link to them.
    let water_layer = render
        .sprite_layers
        .get("minecraft:block/water_still")
        .or_else(|| render.sprite_layers.get("block/water_still"))
        .copied();
    let water_model_id = water_layer.map_or(AIR_MODEL_ID, |layer| {
        bakery.bake_model(
            &ModelBakeInput {
                is_fluid: true,
                fluid_height: 14.0 / 16.0,
                fluid_sprite_id: layer,
                fluid_tint: QuadTint::Biome(BiomeTintChannel::Water),
                culls_same: true,
                ..Default::default()
            },
            &sprites,
        )
    });

    let origin = BlockPos::new(0, 0, 0);
    for raw_id in 0..state_count {
        let state_id = BlockStateId(raw_id as u32);
        let Some(state) = registry.state(state_id) else {
            continue;
        };
        let name = state.name.as_str();
        if name == "minecraft:air" || name == "minecraft:cave_air" || name == "minecraft:void_air" {
            continue;
        }

        // Pure fluids synthesize outward faces with accurate indentation (2/16 for still water).
        if let Some((tex, tint_src, is_translucent)) = fluid_faces(name) {
            let Some(&layer) = render
                .sprite_layers
                .get(tex)
                .or_else(|| render.sprite_layers.get(&format!("minecraft:{tex}")))
            else {
                continue;
            };
            let is_lava = name.contains("lava");
            let id = bakery.bake_model(
                &ModelBakeInput {
                    is_fluid: true,
                    fluid_height: if is_translucent {
                        14.0 / 16.0
                    } else {
                        15.0 / 16.0
                    },
                    fluid_sprite_id: layer,
                    fluid_tint: tint_source_to_quad_tint(tint_src),
                    light_emission: if is_lava { 15 } else { 0 },
                    culls_same: true,
                    ..Default::default()
                },
                &sprites,
            );
            state_to_model[raw_id] = id;
            continue;
        }

        let models = render
            .model_catalog
            .collect(state_id, origin)
            .unwrap_or_default();
        if models.is_empty() {
            continue;
        }

        let opaque_proxy = multi_plane_opaque_proxy(
            name,
            models.iter().flat_map(|(_, baked)| {
                baked.faces.iter().map(|face| ProxyFace {
                    facing: face.quad.facing,
                    positions: face.quad.positions,
                    layer: face.layer,
                    tint_index: face.quad.tint_index,
                    color: face.quad.color,
                    is_solid_opaque: face.opaque && !face.translucent,
                })
            }),
        );

        let mut quads = Vec::new();
        let mut light_emission = 0u8;
        let mut has_ao = true;
        for (_, baked) in models {
            has_ao &= baked.ambient_occlusion;
            for face in &baked.faces {
                let q = &face.quad;
                light_emission = light_emission.max(q.light_emission);
                let layer = if face.translucent {
                    QuadLayer::Translucent
                } else if !face.opaque
                    || render
                        .sprite_mips
                        .get(face.layer as usize)
                        .is_some_and(|m| m.has_transparent)
                {
                    QuadLayer::Cutout
                } else {
                    QuadLayer::Solid
                };
                let tint = if let Some(color) = q.color {
                    QuadTint::Constant((color as u32) & 0x00FF_FFFF)
                } else {
                    tint_source_to_quad_tint(tables.tint_source(state_id, q.tint_index))
                };
                let is_cross = is_cross_vegetation_block(name);
                let double_sided = is_cross;
                quads.push(ModelQuadInput {
                    positions: q.positions,
                    uvs: q.uv,
                    sprite_id: face.layer,
                    layer,
                    tint,
                    double_sided,
                    cull_face: q.cull.map(direction_to_model_face),
                });
            }
        }
        if let Some(proxy) = opaque_proxy {
            // Whitelisted stairs/fences/walls cannot be represented by one
            // average-depth rectangle per face: the average plane lands between
            // real surfaces and greedy-merged masks stretch over a whole run of
            // blocks. Draw them as solid full cubes textured with their own
            // per-face sprites.
            let proxy = proxy.map(|(sprite_id, tint_index, color)| {
                let tint = if let Some(color) = color {
                    QuadTint::Constant((color as u32) & 0x00FF_FFFF)
                } else {
                    tint_source_to_quad_tint(tables.tint_source(state_id, tint_index))
                };
                (sprite_id, tint)
            });
            quads = full_cube_proxy_quads(proxy);
        }
        if quads.is_empty() {
            continue;
        }

        let is_waterlogged = state
            .properties
            .get("waterlogged")
            .is_some_and(|v| v == "true");
        let fills_with_water = is_waterlogged || is_always_submerged_aquatic_plant(name);
        let culls_same = name.contains("glass")
            || name.contains("ice")
            || name == "minecraft:snow"
            || name.ends_with("_carpet")
            || name == "minecraft:moss_carpet"
            || name == "minecraft:pale_moss_carpet";
        let is_ice_family = name == "minecraft:ice"
            || name == "minecraft:packed_ice"
            || name == "minecraft:blue_ice"
            || name == "minecraft:frosted_ice"
            || name == "minecraft:brittle_ice";

        let id = bakery.bake_model(
            &ModelBakeInput {
                quads,
                fluid_model_id: if fills_with_water {
                    water_model_id
                } else {
                    AIR_MODEL_ID
                },
                light_emission,
                has_ao,
                culls_same,
                is_ice_family,
                ..Default::default()
            },
            &sprites,
        );
        state_to_model[raw_id] = id;
    }

    // Build flat biome_color_buffer for biome-dependent models.
    bakery.rebuild_biome_colors(biome_rgb_table);

    BakedModelCatalog {
        bakery,
        state_to_model,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AIR_MODEL_ID, Direction, ModelBakeInput, ModelBakery, ModelFace, ProxyFace, QuadTint,
        full_cube_proxy_quads, is_full_cube_proxy_block, multi_plane_opaque_proxy,
    };
    use super::{
        biome_rgb_table_from_biomes, is_always_submerged_aquatic_plant, is_cross_vegetation_block,
    };
    use horizon_voxel_lod::VecSpriteSource;

    #[test]
    fn biome_tint_table_applies_the_grass_color_modifier() {
        use crate::biome::Biomes;
        use serde_json::json;

        let biomes = Biomes::from_jsons(&[
            (
                "minecraft:plains",
                json!({"effects": {
                    "grass_color": 0x91BD59,
                    "foliage_color": 0x77AB2F,
                    "dry_foliage_color": 0x797554,
                    "water_color": 0x3F76E4
                }}),
            ),
            (
                "minecraft:dark_forest",
                json!({"effects": {
                    "grass_color": 0x79C05A,
                    "foliage_color": 0x59AE30,
                    "dry_foliage_color": 0x797554,
                    "water_color": 0x3F76E4,
                    "grass_color_modifier": "dark_forest"
                }}),
            ),
        ]);
        let table = biome_rgb_table_from_biomes(&biomes);
        let plains = usize::from(biomes.id("minecraft:plains"));
        let dark = usize::from(biomes.id("minecraft:dark_forest"));
        assert_eq!(table[plains][0], 0x91BD59);
        // Vanilla's dark_forest modifier: ((0x79C05A & 0xFEFEFE) + 0x28340A) >> 1.
        // The LUT must use the near mesher's grass tint, not the raw colormap
        // sample, or dark-forest LOD ground renders bright green.
        assert_eq!(table[dark][0], 0x507A32);
        assert_eq!(table[dark][0], biomes.grass(dark as u16, 0.0, 0.0));
        // Only grass is modified; dark oak foliage keeps its raw foliage colour.
        assert_eq!(table[dark][1], 0x59AE30);
    }

    #[test]
    fn flat_ground_cover_is_not_cross_vegetation() {
        // These bake to ordinary up/down quads; treating them as crosses routed
        // them through the empty North tile and discarded them entirely.
        for name in [
            "minecraft:leaf_litter",
            "minecraft:pink_petals",
            "minecraft:wildflowers",
        ] {
            assert!(
                !is_cross_vegetation_block(name),
                "{name} is flat ground cover, not a cross"
            );
        }
    }

    #[test]
    fn two_block_and_previously_missed_cross_plants_are_cross_vegetation() {
        for name in [
            "minecraft:lilac",
            "minecraft:peony",
            "minecraft:azure_bluet",
            "minecraft:lily_of_the_valley",
            "minecraft:wither_rose",
            "minecraft:crimson_fungus",
            "minecraft:warped_fungus",
            "minecraft:open_eyeblossom",
            "minecraft:closed_eyeblossom",
            "minecraft:pale_hanging_moss",
            "minecraft:red_shrub",
        ] {
            assert!(
                is_cross_vegetation_block(name),
                "{name} bakes from block/cross and needs double-sided quads"
            );
        }
    }

    #[test]
    fn classic_cross_plants_stay_cross_vegetation() {
        for name in [
            "minecraft:poppy",
            "minecraft:dandelion",
            "minecraft:allium",
            "minecraft:red_tulip",
            "minecraft:oxeye_daisy",
            "minecraft:blue_orchid",
            "minecraft:short_grass",
            "minecraft:tall_grass",
            "minecraft:fern",
            "minecraft:large_fern",
            "minecraft:dead_bush",
            "minecraft:brown_mushroom",
            "minecraft:red_mushroom",
            "minecraft:sweet_berry_bush",
            "minecraft:firefly_bush",
            "minecraft:sea_pickle",
            "minecraft:kelp",
            "minecraft:cobweb",
            "minecraft:sugar_cane",
            "minecraft:crimson_roots",
            "minecraft:nether_sprouts",
            "minecraft:small_dripleaf",
            "minecraft:spore_blossom",
        ] {
            assert!(is_cross_vegetation_block(name), "{name} must stay a cross");
        }
    }

    #[test]
    fn submerged_aquatic_plants_bake_as_water_filled_crosses() {
        // These states have no `waterlogged` property, yet they occupy a water
        // cell. They must be cross models AND link to the water fluid model so
        // the mesher draws their enclosing water without internal walls.
        for name in [
            "minecraft:seagrass",
            "minecraft:tall_seagrass",
            "minecraft:kelp",
            "minecraft:kelp_plant",
        ] {
            assert!(
                is_always_submerged_aquatic_plant(name),
                "{name} is always submerged and must carry the water fluid model"
            );
            assert!(
                is_cross_vegetation_block(name),
                "{name} must still bake as a double-sided cross"
            );
        }
        for name in [
            "minecraft:short_grass",
            "minecraft:sea_pickle",
            "minecraft:lily_pad",
            "minecraft:water",
            "minecraft:bubble_column",
        ] {
            assert!(
                !is_always_submerged_aquatic_plant(name),
                "{name} must keep its existing fluid/waterlogged handling"
            );
        }
    }

    #[test]
    fn solid_and_ice_family_blocks_are_not_cross_vegetation() {
        for name in [
            "minecraft:grass_block",
            "minecraft:oak_leaves",
            "minecraft:azalea_leaves",
            "minecraft:mangrove_roots",
            "minecraft:packed_ice",
            "minecraft:blue_ice",
            "minecraft:packed_ice_bricks",
            "minecraft:packed_ice_brick_slab",
            "minecraft:ice",
            "minecraft:ice_crystal",
            "minecraft:oak_log",
            "minecraft:bamboo_block",
        ] {
            assert!(
                !is_cross_vegetation_block(name),
                "{name} must not be treated as cross vegetation"
            );
        }
    }

    fn proxy_face(facing: Direction, depth: f32, layer: u32, is_solid_opaque: bool) -> ProxyFace {
        let axis = match facing {
            Direction::Down | Direction::Up => 1,
            Direction::North | Direction::South => 2,
            Direction::West | Direction::East => 0,
        };
        let mut positions = [[0.25f32; 3]; 4];
        for p in &mut positions {
            p[axis] = depth;
        }
        ProxyFace {
            facing,
            positions,
            layer,
            tint_index: -1,
            color: None,
            is_solid_opaque,
        }
    }

    #[test]
    fn multi_plane_stairs_fall_back_to_full_cube_proxy() {
        let mut faces = Vec::new();
        // Lower full slab [0,0,0]..[1,0.5,1].
        for (facing, depth) in [
            (Direction::Down, 0.0),
            (Direction::Up, 0.5),
            (Direction::North, 0.0),
            (Direction::South, 1.0),
            (Direction::West, 0.0),
            (Direction::East, 1.0),
        ] {
            faces.push(proxy_face(facing, depth, 7, true));
        }
        // Upper step [0.5,0.5,0]..[1,1,1] adds a second plane on Up and West.
        faces.push(proxy_face(Direction::Up, 1.0, 7, true));
        faces.push(proxy_face(Direction::West, 0.5, 7, true));
        let proxy = multi_plane_opaque_proxy("minecraft:oak_stairs", faces)
            .expect("stairs need the full-cube proxy");
        assert_eq!(proxy, [(7, -1, None); 6]);
    }

    #[test]
    fn single_plane_slab_keeps_its_exact_impostor() {
        let faces = [
            (Direction::Down, 0.0),
            (Direction::Up, 0.5),
            (Direction::North, 0.0),
            (Direction::South, 1.0),
            (Direction::West, 0.0),
            (Direction::East, 1.0),
        ]
        .into_iter()
        .map(|(facing, depth)| proxy_face(facing, depth, 3, true));
        assert_eq!(
            multi_plane_opaque_proxy("minecraft:stone_slab", faces.clone()),
            None
        );
        // Even a whitelisted family keeps its baked impostor when single-plane.
        assert_eq!(
            multi_plane_opaque_proxy("minecraft:oak_stairs", faces),
            None
        );
    }

    #[test]
    fn cutout_multi_plane_model_is_not_replaced_by_an_opaque_cube() {
        let mut faces = Vec::new();
        for facing in Direction::ALL {
            faces.push(proxy_face(facing, 0.0, 9, true));
        }
        faces.push(proxy_face(Direction::Up, 0.5, 9, false));
        assert_eq!(
            multi_plane_opaque_proxy("minecraft:oak_stairs", faces),
            None
        );
    }

    #[test]
    fn proxy_whitelist_allows_only_stairs_fences_and_walls() {
        for name in [
            "minecraft:oak_stairs",
            "minecraft:dark_oak_stairs",
            "minecraft:oak_fence",
            "minecraft:crimson_fence",
            "minecraft:cobblestone_wall",
            "minecraft:polished_tuff_wall",
        ] {
            assert!(is_full_cube_proxy_block(name), "{name} should be proxied");
        }
        for name in [
            "minecraft:oak_fence_gate",
            "minecraft:anvil",
            "minecraft:cauldron",
            "minecraft:piston",
            "minecraft:sticky_piston",
            "minecraft:bookshelf",
            "minecraft:chiseled_bookshelf",
            "minecraft:hopper",
            "minecraft:composter",
            "minecraft:brewing_stand",
            "minecraft:bell",
            "minecraft:powder_snow",
            "minecraft:wall_torch",
            "minecraft:oak_wall_sign",
            "minecraft:oak_wall_hanging_sign",
            "minecraft:stone_slab",
            "minecraft:oak_door",
            "minecraft:stonecutter",
        ] {
            assert!(
                !is_full_cube_proxy_block(name),
                "{name} must not be proxied"
            );
        }
    }

    #[test]
    fn non_whitelisted_multi_plane_models_never_get_proxy() {
        // Stair-like opaque multi-plane geometry would pass the geometry check;
        // the block-name whitelist must reject these before inspecting faces.
        let mut faces = Vec::new();
        for (facing, depth) in [
            (Direction::Down, 0.0),
            (Direction::Up, 0.5),
            (Direction::North, 0.0),
            (Direction::South, 1.0),
            (Direction::West, 0.0),
            (Direction::East, 1.0),
        ] {
            faces.push(proxy_face(facing, depth, 7, true));
        }
        faces.push(proxy_face(Direction::Up, 1.0, 7, true));
        faces.push(proxy_face(Direction::West, 0.5, 7, true));
        for name in [
            "minecraft:oak_fence_gate",
            "minecraft:anvil",
            "minecraft:cauldron",
            "minecraft:piston",
            "minecraft:bookshelf",
            "minecraft:powder_snow",
            "minecraft:hopper",
            "minecraft:composter",
            "minecraft:brewing_stand",
            "minecraft:bell",
        ] {
            assert_eq!(
                multi_plane_opaque_proxy(name, faces.clone()),
                None,
                "{name} must not receive the full-cube proxy"
            );
        }
        for name in [
            "minecraft:oak_stairs",
            "minecraft:oak_fence",
            "minecraft:cobblestone_wall",
        ] {
            assert_eq!(
                multi_plane_opaque_proxy(name, faces.clone()),
                Some([(7, -1, None); 6]),
                "{name} should receive the full-cube proxy"
            );
        }
    }

    #[test]
    fn proxy_quads_bake_to_a_full_occluding_cube() {
        let mut sprites = VecSpriteSource::new();
        let layer = sprites.add(16, 16, [190u8, 110, 70, 255].repeat(256));
        let mut bakery = ModelBakery::new();
        let id = bakery.bake_model(
            &ModelBakeInput {
                quads: full_cube_proxy_quads([(layer, QuadTint::None); 6]),
                ..Default::default()
            },
            &sprites,
        );
        assert_ne!(id, AIR_MODEL_ID);
        let model = bakery.model(id).expect("baked proxy model");
        assert!(model.gpu.is_full_occluding());
        for face in ModelFace::ALL {
            let meta = model.gpu.face(face);
            assert!(meta.exists);
            assert_eq!(meta.bounds, [0, 15, 0, 15]);
            assert_eq!(meta.indent_64, 0);
            assert!(!meta.alpha_cutout);
            assert!(meta.occludes_face);
        }
    }
}
