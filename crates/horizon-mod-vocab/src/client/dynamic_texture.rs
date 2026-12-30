//! A client mod's dynamic textures (`ClientRenderClientHost::create_dynamic_texture`,
//! `create_dynamic_texture_with`, `update_dynamic_texture`, `update_dynamic_texture_region`,
//! `free_dynamic_texture` and `dynamic_texture_budget`, vanilla's `DynamicTexture` registered in
//! the `TextureManager`): each dynamic texture owns a standalone GPU texture keyed by id,
//! supports full and sub-region updates, and survives resource reloads until released. One mod
//! holds at most [`DYNAMIC_TEXTURE_MOD_IMAGES`] live images and [`DYNAMIC_TEXTURE_MOD_BYTES`] live
//! pixel bytes, the same byte budget bounding the pixel copies queued for the next frame;
//! `dynamic_texture_budget` reports the remaining room.

/// Former atlas-page side limit. Standalone textures use the live device's maximum side.
pub const DYNAMIC_TEXTURE_MAX_SIDE: u32 = 1024;
/// The most live dynamic textures one mod holds at once ([`DynamicTextureError::OverBudget`]).
pub const DYNAMIC_TEXTURE_MOD_IMAGES: u32 = 4096;
/// The most bytes of live dynamic texture pixels one mod holds at once, four bytes a pixel
/// ([`DynamicTextureError::OverBudget`]). The same byte budget bounds the pixel copies queued
/// for the next frame.
pub const DYNAMIC_TEXTURE_MOD_BYTES: u64 = 512 << 20;

/// Remaining room under the calling mod's dynamic-texture budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub struct DynamicTextureBudget {
    /// Images the mod may still create, out of [`DYNAMIC_TEXTURE_MOD_IMAGES`].
    pub images: u32,
    /// Bytes of live pixels its images may still add, four a pixel, out of
    /// [`DYNAMIC_TEXTURE_MOD_BYTES`].
    pub bytes: u64,
}

/// Filtering between texels of a standalone dynamic texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, horizon_mod_api_macros::Wire)]
// exhaustive: mods pick every sampler mode
pub enum DynamicTextureFilter {
    /// Nearest-neighbour sampling: crisp pixels, the default.
    #[default]
    Nearest,
    /// Linear filtering between neighbouring texels, for smooth scaling.
    Linear,
}

/// How texture coordinates outside `0.0..=1.0` address a standalone dynamic texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, horizon_mod_api_macros::Wire)]
// exhaustive: mods pick every sampler mode
pub enum DynamicTextureAddress {
    /// Repeat the texture on every unit square, the default.
    #[default]
    Repeat,
    /// Clamp to the nearest edge texel, avoiding opposite-edge bleeding.
    ClampToEdge,
}

/// Sampling settings for a standalone dynamic texture created with
/// [`ClientRenderClientHost::create_dynamic_texture_with`](crate::prelude::ClientRenderClientHost::create_dynamic_texture_with).
///
/// Defaults to nearest filtering with repeat addressing, matching
/// [`create_dynamic_texture`](crate::prelude::ClientRenderClientHost::create_dynamic_texture).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, horizon_mod_api_macros::Wire)]
#[non_exhaustive]
pub struct DynamicTextureSampler {
    /// Filtering between texels.
    pub filter: DynamicTextureFilter,
    /// Addressing outside the texture's `0.0..=1.0` coordinates.
    pub address: DynamicTextureAddress,
}

impl DynamicTextureSampler {
    /// Sampler settings with `filter` and `address`.
    pub fn new(filter: DynamicTextureFilter, address: DynamicTextureAddress) -> Self {
        Self { filter, address }
    }
}

/// Why a dynamic texture call changed nothing. The mod's images, every other mod's and the
/// atlas are as they were before the call.
///
/// The cases are part of the calls' wire fingerprint and are fixed once published: adding,
/// renaming or reordering one refuses every wasm mod built before the change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum DynamicTextureError {
    /// The id is not in a namespace owned by the calling mod (`mymod:emoji/smile` for the mod
    /// `mymod`, or its manifest's other namespaces), the id is `minecraft:`, the image is another
    /// mod's, or no mod is calling: a mod creates, updates and frees only its own images.
    NotOwned,
    /// A side is 0, or the pixels are not `width * height * 4` bytes.
    BadSize,
    /// A side is longer than the device's maximum 2D texture dimension.
    TooLarge,
    /// Kept for wire compatibility; standalone GPU textures have no atlas slot budget.
    NoSlot,
    /// The call would take the mod past its live image/byte budget
    /// ([`DYNAMIC_TEXTURE_MOD_IMAGES`], [`DYNAMIC_TEXTURE_MOD_BYTES`]) or its queued-copy byte
    /// budget; nothing changed. Free or shrink textures, or wait for the queued copies to apply.
    OverBudget,
    /// `create_dynamic_texture` of an id that already names a live dynamic texture or a sprite of
    /// the GUI atlas, in either of its forms (`mymod:emoji/smile` and
    /// `mymod:gui/sprites/emoji/smile`): update it, or choose another id.
    NameTaken,
    /// `update_dynamic_texture`, `update_dynamic_texture_region` or `free_dynamic_texture` of an
    /// id that names no live dynamic texture.
    Unknown,
    /// Dynamic textures are unavailable here (a server's thread, a dedicated server, or no client
    /// renderer).
    Unavailable,
    /// `update_dynamic_texture_region` whose `origin + size` extends past the texture's bounds.
    #[wire(since = 3)]
    OutOfBounds,
}

impl std::fmt::Display for DynamicTextureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotOwned => "the id is not in the calling mod's namespace",
            Self::BadSize => "a side is 0 or the pixels are not width * height * 4 bytes",
            Self::TooLarge => "a side is longer than the device's maximum 2D texture dimension",
            Self::NoSlot => "no atlas slot available",
            Self::OverBudget => "the calling mod's dynamic textures would pass its budget",
            Self::NameTaken => "the id already names an image or a GUI sprite",
            Self::Unknown => "no dynamic texture has this id",
            Self::Unavailable => "dynamic textures are unavailable here",
            Self::OutOfBounds => "the update region extends outside the texture's bounds",
        })
    }
}

impl std::error::Error for DynamicTextureError {}

impl crate::NoBackend for DynamicTextureError {
    fn no_backend() -> Self {
        Self::Unavailable
    }
}
