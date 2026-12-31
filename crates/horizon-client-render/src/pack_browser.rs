//! In-game resource pack browser: thin UI/worker wrapper over the provider registered through
//! `horizon_hooks::pack_browser`.
//!
//! With no provider registered, [`available`] returns `false`, the pack screen draws no Add button,
//! and no network requests are made. Search, icon fetches, and downloads run on worker threads and
//! report back over a channel; the screen only ever polls.
pub use horizon_hooks::pack_browser::{DownloadedPack, Filter, Hit, Provider};
use std::{
    path::{Path, PathBuf},
    sync::mpsc::{Receiver, Sender, channel},
};

/// A downloaded pack is capped: a reply past this is refused rather than read into memory.
pub const MAX_PACK_BYTES: usize = 512 * 1024 * 1024;
/// A project icon is a small image; one past this is not read.
pub const MAX_ICON_BYTES: usize = 2 * 1024 * 1024;

/// Whether a pack browser provider has been registered by the host executable.
pub fn available() -> bool {
    horizon_hooks::pack_browser::engine::provider().is_some()
}

/// The sidebar filters offered by the registered provider, or empty when none is registered.
pub fn filters() -> &'static [Filter] {
    horizon_hooks::pack_browser::engine::provider().map_or(&[], Provider::filters)
}

/// What the worker sends back.
#[derive(Debug)]
pub enum Message {
    Results(Vec<Hit>),
    /// A project's icon, as the raw image bytes the provider served.
    Icon(String, Vec<u8>),
    /// A pack landed in the packs folder under this file name.
    Downloaded(String),
    /// A technical reason in English: the screen shows it inside `horizon.pack.addFailed`.
    Failed(String),
}

/// A file name safe to write into the packs folder: the provider's name with every separator and
/// parent reference taken out, and a `.zip` ending. Without this a reply could name a path outside
/// the folder.
pub fn safe_file_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let mut cleaned: String = base
        .chars()
        .map(|c| match c {
            'A'..='Z' | 'a'..='z' | '0'..='9' | '-' | '_' | '.' | ' ' | '(' | ')' | '[' | ']' => c,
            _ => '_',
        })
        .collect();
    cleaned = cleaned.trim_matches(['.', ' ']).to_owned();
    if cleaned.is_empty() {
        cleaned = "pack".into();
    }
    // Windows' device names cannot be files, whatever their extension.
    let stem = cleaned.split('.').next().unwrap_or_default().trim_end();
    let device = matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
    ) || (stem.len() == 4
        && ["COM", "LPT"]
            .iter()
            .any(|p| stem[..3].eq_ignore_ascii_case(p))
        && stem.as_bytes()[3].is_ascii_digit());
    if device {
        cleaned.insert(0, '_');
    }
    if !cleaned.to_ascii_lowercase().ends_with(".zip") {
        cleaned.push_str(".zip");
    }
    cleaned
}

/// `name` in `dir`, numbered when something of that name is already there, so a download never
/// replaces a pack the player already has. `None` once every number up to 999 is taken.
pub fn free_path(dir: &Path, name: &str) -> Option<PathBuf> {
    let path = dir.join(name);
    if !path.exists() {
        return Some(path);
    }
    let (stem, extension) = name.rsplit_once('.').unwrap_or((name, "zip"));
    (2..1000)
        .map(|n| dir.join(format!("{stem} ({n}).{extension}")))
        .find(|candidate| !candidate.exists())
}

/// The browser's state, owned by the pack screen.
pub struct Browser {
    pub query: String,
    pub hits: Vec<Hit>,
    pub selected: Option<usize>,
    pub scroll: f64,
    /// Set while a search or a download is in flight.
    pub busy: bool,
    /// Already-translated text, shown in place of the list.
    pub status: Option<String>,
    /// The hit an install is running for.
    pub installing: Option<usize>,
    /// Hits already installed this visit, by index.
    pub installed: std::collections::BTreeSet<usize>,
    /// The sidebar filters that are on, as indices into [`Self::filters`].
    pub filters: std::collections::BTreeSet<usize>,
    provider: &'static dyn Provider,
    sender: Sender<Message>,
    receiver: Receiver<Message>,
}

impl std::fmt::Debug for Browser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Browser")
            .field("query", &self.query)
            .field("hits", &self.hits.len())
            .field("busy", &self.busy)
            .finish()
    }
}

impl Clone for Browser {
    /// The screen is cloned for drawing; a clone carries the state, not the worker's channel, and
    /// starts its own.
    fn clone(&self) -> Self {
        let (sender, receiver) = channel();
        Self {
            query: self.query.clone(),
            hits: self.hits.clone(),
            selected: self.selected,
            scroll: self.scroll,
            busy: self.busy,
            status: self.status.clone(),
            installing: self.installing,
            installed: self.installed.clone(),
            filters: self.filters.clone(),
            provider: self.provider,
            sender,
            receiver,
        }
    }
}

impl Browser {
    /// Opens a browser backed by the registered provider, or `None` when none is registered.
    pub fn open() -> Option<Self> {
        Some(Self::with_provider(
            horizon_hooks::pack_browser::engine::provider()?,
        ))
    }

    /// Creates a browser backed by an explicit provider.
    pub fn with_provider(provider: &'static dyn Provider) -> Self {
        let (sender, receiver) = channel();
        Self {
            query: String::new(),
            hits: Vec::new(),
            selected: None,
            scroll: 0.0,
            busy: false,
            status: None,
            installing: None,
            installed: Default::default(),
            filters: Default::default(),
            provider,
            sender,
            receiver,
        }
    }

    /// Sidebar filters offered by this browser's provider.
    pub fn filters(&self) -> &'static [Filter] {
        self.provider.filters()
    }

    /// Anything the worker has finished since the last call. The caller refreshes its pack list
    /// when a [`Message::Downloaded`] comes back.
    pub fn poll(&mut self) -> Option<Message> {
        let message = self.receiver.try_recv().ok()?;
        let was_busy = self.busy;
        self.busy = false;
        match &message {
            Message::Results(hits) => {
                self.hits = hits.clone();
                self.selected = None;
                self.scroll = 0.0;
                self.status = None;
            }
            Message::Downloaded(_) => {
                self.status = None;
                if let Some(i) = self.installing.take() {
                    self.installed.insert(i);
                }
            }
            // An icon is the screen's to keep; it does not end a search.
            Message::Icon(..) => self.busy = was_busy,
            Message::Failed(reason) => {
                self.status = Some(reason.clone());
                self.installing = None;
            }
        }
        Some(message)
    }

    /// Searches for the current query on a worker thread.
    pub fn search(&mut self) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.status = None;
        let (query, filters) = (self.query.clone(), self.filters.clone());
        let provider = self.provider;
        let sender = self.sender.clone();
        spawn("pack-browser-search", move || {
            let message = match provider.search(&query, &filters) {
                Ok(hits) => Message::Results(hits),
                Err(reason) => Message::Failed(reason),
            };
            let _ = sender.send(message);
        });
    }

    /// Fetches each hit's icon on one worker, so the list fills in as they arrive. Icons are
    /// small; a hit without one is skipped.
    pub fn fetch_icons(&self) {
        let wanted: Vec<(String, String)> = self
            .hits
            .iter()
            .filter(|h| !h.icon_url.is_empty())
            .map(|h| (h.id.clone(), h.icon_url.clone()))
            .collect();
        if wanted.is_empty() {
            return;
        }
        let provider = self.provider;
        let sender = self.sender.clone();
        spawn("pack-browser-icons", move || {
            for (id, url) in wanted {
                match provider.fetch_icon(&url, MAX_ICON_BYTES) {
                    Ok(bytes) => {
                        if sender.send(Message::Icon(id, bytes)).is_err() {
                            return;
                        }
                    }
                    // A missing icon only leaves that row without one.
                    Err(e) => log::debug!("Horizon: pack icon {id} did not load: {e}"),
                }
            }
        });
    }

    /// Downloads the selected pack into `dir` on a worker thread.
    pub fn download(&mut self, index: usize, dir: &Path, game_version: &str) {
        if self.busy {
            return;
        }
        let Some(hit) = self.hits.get(index) else {
            return;
        };
        self.installing = Some(index);
        self.busy = true;
        self.status = None;
        let project = hit.id.clone();
        let game_version = game_version.to_owned();
        let dir = dir.to_path_buf();
        let provider = self.provider;
        let sender = self.sender.clone();
        spawn("pack-browser-download", move || {
            let message = match provider.download(&project, &game_version, MAX_PACK_BYTES) {
                Ok(pack) => save_pack(&dir, pack),
                Err(reason) => Message::Failed(reason),
            };
            let _ = sender.send(message);
        });
    }
}

fn save_pack(dir: &Path, pack: DownloadedPack) -> Message {
    let name = safe_file_name(&pack.filename);
    if let Err(e) = std::fs::create_dir_all(dir) {
        return Message::Failed(e.to_string());
    }
    let Some(path) = free_path(dir, &name) else {
        return Message::Failed(format!("{name}: every numbered name is taken"));
    };
    // Written beside the pack and renamed, so a pack list never sees a half-written zip.
    let partial = path.with_extension("partial");
    match std::fs::write(&partial, &pack.bytes).and_then(|()| std::fs::rename(&partial, &path)) {
        Ok(()) => Message::Downloaded(
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or(name),
        ),
        Err(e) => {
            let _ = std::fs::remove_file(&partial);
            Message::Failed(e.to_string())
        }
    }
}

fn spawn(name: &str, work: impl FnOnce() + Send + 'static) {
    if let Err(e) = std::thread::Builder::new().name(name.into()).spawn(work) {
        log::warn!("Horizon: {name} did not start: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_served_name_cannot_leave_the_packs_folder() {
        assert_eq!(safe_file_name("../../evil.zip"), "evil.zip");
        assert_eq!(safe_file_name("a/b/c.zip"), "c.zip");
        assert_eq!(safe_file_name(r"a\b\c.zip"), "c.zip");
        assert_eq!(safe_file_name("pack"), "pack.zip");
        assert_eq!(safe_file_name(""), "pack.zip");
        assert_eq!(safe_file_name("..."), "pack.zip");
        assert_eq!(safe_file_name("Nice Pack (v2).zip"), "Nice Pack (v2).zip");
        // Keeps its ending whatever its case, rather than gaining a second one.
        assert_eq!(safe_file_name("Pack.ZIP"), "Pack.ZIP");
        // Windows' device names get a prefix; a longer stem keeps its name.
        assert_eq!(safe_file_name("CON"), "_CON.zip");
        assert_eq!(safe_file_name("aux.zip"), "_aux.zip");
        assert_eq!(safe_file_name("com1.tar.zip"), "_com1.tar.zip");
        assert_eq!(safe_file_name("console.zip"), "console.zip");
        assert_eq!(safe_file_name("COM10.zip"), "COM10.zip");
    }

    #[test]
    fn a_download_never_replaces_a_pack_already_there() {
        let dir = std::env::temp_dir().join(format!("horizon-browser-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let _ = std::fs::remove_file(dir.join("p.zip"));
        let _ = std::fs::remove_file(dir.join("p (2).zip"));
        assert_eq!(free_path(&dir, "p.zip"), Some(dir.join("p.zip")));
        std::fs::write(dir.join("p.zip"), b"x").unwrap();
        assert_eq!(free_path(&dir, "p.zip"), Some(dir.join("p (2).zip")));
        std::fs::write(dir.join("p (2).zip"), b"x").unwrap();
        assert_eq!(free_path(&dir, "p.zip"), Some(dir.join("p (3).zip")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_pack_sanitizes_name_and_keeps_existing_file() {
        let dir = std::env::temp_dir().join(format!("horizon-browser-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("pack.zip"), b"old").unwrap();
        let msg = save_pack(
            &dir,
            DownloadedPack {
                filename: "../pack.zip".into(),
                bytes: b"new".to_vec(),
            },
        );
        assert!(matches!(msg, Message::Downloaded(ref n) if n == "pack (2).zip"));
        assert_eq!(std::fs::read(dir.join("pack.zip")).unwrap(), b"old");
        assert_eq!(std::fs::read(dir.join("pack (2).zip")).unwrap(), b"new");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
