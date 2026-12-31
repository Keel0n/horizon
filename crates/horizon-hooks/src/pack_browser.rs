//! Source-agnostic extension point for the in-game resource pack browser.
//! With no provider registered, the engine shows no Add button and makes no requests.
use crate::{TooLate, input::Slot};
use std::collections::BTreeSet;

/// One sidebar filter offered by the provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Filter {
    /// Translation key shown beside the checkbox.
    pub label_key: &'static str,
    /// Group name: checked filters in one group widen (OR); different groups narrow (AND).
    pub group: &'static str,
    /// Provider-defined value within `group`.
    pub value: &'static str,
}

/// One search hit, as much of it as the list draws.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub id: String,
    pub title: String,
    pub author: String,
    pub description: String,
    pub downloads: u64,
    /// Address passed back to [`Provider::fetch_icon`], empty when none.
    pub icon_url: String,
}

/// A downloaded pack file ready to be written safely into the packs folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadedPack {
    /// File name reported by the provider (sanitized by the engine before writing).
    pub filename: String,
    /// Downloaded file bytes (verified against the provider's checksum when supplied).
    pub bytes: Vec<u8>,
}

/// A pack browser backend registered before the game starts.
pub trait Provider: Sync {
    /// Maximum hits one search asks for.
    fn limit(&self) -> usize {
        20
    }
    /// Sidebar filters offered by this provider.
    fn filters(&self) -> &'static [Filter];
    /// Searches for `query` with the chosen indices into [`Self::filters`].
    fn search(&self, query: &str, chosen: &BTreeSet<usize>) -> Result<Vec<Hit>, String>;
    /// Fetches raw image bytes (PNG, WebP or JPEG) for an icon URL, capped at `max_bytes`.
    fn fetch_icon(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>, String>;
    /// Resolves and downloads the pack for `id` and `game_version`, verifying its checksum when
    /// supplied, capped at `max_bytes`.
    fn download(
        &self,
        id: &str,
        game_version: &str,
        max_bytes: usize,
    ) -> Result<DownloadedPack, String>;
}

static PROVIDER: Slot<dyn Provider> = Slot::new();

/// Registers the pack browser provider before the game starts.
pub fn register(provider: &'static dyn Provider) -> Result<(), TooLate> {
    PROVIDER.register(provider)
}

/// The engine's side. Only the engine calls it.
pub mod engine {
    /// The registered provider, sealing the slot on the first call.
    pub fn provider() -> Option<&'static dyn super::Provider> {
        super::PROVIDER.get()
    }
}
