//! `--safeMode` (`Main.main`): the world loads with only the vanilla data pack, and the selection
//! that loaded is saved (`access.saveDataTag`), as `MinecraftServer.configurePackRepository`'s
//! safe-mode branch makes it. Singleplayer's datapack failure screen loads the same way.
use super::{Game, Result, log_from};
use crate::game::pack_finders;
use std::path::{Path, PathBuf};

/// The world's pack selection while a safe-mode load runs. Dropped before `keep`, the load
/// failed and vanilla saves nothing, so the file goes back to what it was; so it does when
/// `keep` cannot save.
pub(in crate::game) struct SafeMode {
    world: PathBuf,
    before: Option<Option<PathBuf>>,
    /// The world's saved selection before the safe one, put back in the level
    /// data when `keep` cannot save (the file goes back in `Drop`).
    before_selection: Option<horizon_client::datapack::Selection>,
}

impl Game<'_> {
    /// `Main.main`'s warning, then `configurePackRepository(.., safeMode = true)`'s selection for
    /// every reader of the world's packs (levels, worldgen, functions, tables).
    pub(super) fn begin_safe_mode(&self, world: &Path) -> Result<SafeMode> {
        SafeMode::begin(
            world,
            &self.options.resources,
            &pack_finders::data_packs(&self.mods),
            false,
        )
    }
}

impl SafeMode {
    pub(in crate::game) fn singleplayer(world: &Path, resources: &Path) -> Result<Self> {
        Self::begin(world, resources, &[], true)
    }

    /// `additional` are the mods' packs to leave out with the world's.
    fn begin(
        world: &Path,
        resources: &Path,
        additional: &[std::sync::Arc<horizon_client::datapack::DataPack>],
        keep_mods: bool,
    ) -> Result<SafeMode> {
        log_from(
            "main",
            "WARN",
            "Safe mode active, only vanilla datapack will be loaded",
        );
        let packs = pack_finders::data_repository(world, resources, additional);
        let before_selection = horizon_client::save::data_pack_selection(world);
        let before = if keep_mods {
            horizon_client::datapack::select_safe_mode_with_mods(
                world,
                &packs,
                before_selection.as_ref(),
            )?
        } else {
            horizon_client::datapack::select_safe_mode(world, &packs)?
        };
        Ok(SafeMode {
            world: world.to_owned(),
            before: Some(before),
            before_selection,
        })
    }

    /// The load succeeded: save the selection it used (`vanilla` left out of the legacy
    /// file, as that file always leaves it; the level data gets the whole
    /// `getSelectedPacks(.., false)`, nothing disabled) the way vanilla's level.dat
    /// holds it, so the next save writes it there instead of the safe load's
    /// "everything else disabled".
    pub(in crate::game) fn keep(mut self, game: &mut Game<'_>) {
        match horizon_client::datapack::save_safe_mode_selection(&self.world, game.fns.enabled()) {
            Ok(()) => {
                if let Some(Some(saved)) = self.before.take()
                    && let Err(e) = std::fs::remove_file(&saved)
                {
                    log_from(
                        "main",
                        "WARN",
                        &format!("Horizon: couldn't remove {}: {e}", saved.display()),
                    );
                }
                game.record_safe_mode_selection();
            }
            // `Drop` puts the world's own selection file back rather than leave the safe
            // one; the level data goes back with it.
            Err(e) => {
                game.level.data_packs = self.before_selection.clone();
                log_from(
                    "main",
                    "WARN",
                    &format!("Horizon: couldn't save the safe-mode data pack selection: {e}"),
                );
            }
        }
    }
}

impl Drop for SafeMode {
    fn drop(&mut self) {
        let Some(before) = self.before.take() else {
            return;
        };
        if let Err(e) =
            horizon_client::datapack::restore_safe_mode_selection(&self.world, before.as_deref())
        {
            log_from(
                "main",
                "ERROR",
                &format!("Horizon: couldn't restore datapacks.json after safe mode: {e}"),
            );
        }
    }
}

#[test]
fn failed_safe_mode_rollback_reports_the_recoverable_selection() {
    let dir = tempfile::tempdir().unwrap();
    let world = dir.path();
    let _lock = horizon_client::save::SessionLock::acquire(world).unwrap();
    let before = br#"{"enabled":["file/original"]}"#;
    let file = world.join("datapacks.json");
    std::fs::write(&file, before).unwrap();
    let saved = horizon_client::datapack::select_safe_mode(world, &[])
        .unwrap()
        .unwrap();
    // A directory blocks replacement on every platform, like a Windows sharing violation.
    std::fs::remove_file(&file).unwrap();
    std::fs::create_dir(&file).unwrap();
    let lines = super::capture_log(|| {
        drop(SafeMode {
            world: world.to_owned(),
            before: Some(Some(saved.clone())),
            before_selection: None,
        });
    });
    assert_eq!(std::fs::read(&saved).unwrap(), before);
    assert!(
        lines
            .iter()
            .any(|line| line.contains(&saved.display().to_string()))
    );
}
