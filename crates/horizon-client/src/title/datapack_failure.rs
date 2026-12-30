//! `DatapackLoadFailureScreen`: a world whose data packs did not load opens in safe mode, with
//! only the vanilla data pack, or stays closed.
use super::*;

fn title_text(safe_failed: bool) -> String {
    lang::get(if safe_failed {
        "datapackFailure.safeMode.failed.title"
    } else {
        "datapackFailure.title"
    })
}

pub(super) fn screen_info(safe_failed: bool) -> crate::widgets::ScreenInfo {
    let mut text = title_text(safe_failed);
    if safe_failed {
        text.push('\n');
        text.push_str(&lang::get("datapackFailure.safeMode.failed.description"));
    }
    crate::widgets::ScreenInfo::new("datapack_load_failure", &text)
}

impl Title {
    /// Shows the screen for the world in `folder`; `safe_failed` after safe mode failed too.
    pub fn show_datapack_failure(&mut self, folder: &str, safe_failed: bool) {
        self.set_mode(Mode::DatapackFailure {
            folder: folder.to_owned(),
            safe_failed,
        });
        self.focused_button = None;
    }

    /// Whether the open of `folder` now starting is the screen's Safe Mode. Taken once.
    pub fn take_safe_mode(&mut self, folder: &str) -> bool {
        self.safe_mode_world
            .take()
            .is_some_and(|world| world == folder)
    }

    /// Safe Mode (`safe`) opens the world; Back leaves it closed.
    pub fn answer_datapack_failure(&mut self, folder: String, safe: bool) -> Action {
        if safe {
            self.safe_mode_world = Some(folder.clone());
            Action::Play { folder }
        } else {
            self.safe_mode_world = None;
            self.back_from_world(&folder);
            Action::None
        }
    }

    pub(super) fn draw_datapack_failure(
        &self,
        atlas: &HudAtlas,
        batch: &mut HudBatch,
        w: f32,
        safe_failed: bool,
    ) {
        let mut lines = wrapped(atlas, &title_text(safe_failed), w - 50.0);
        if safe_failed {
            lines.push(String::new());
            let description = lang::get("datapackFailure.safeMode.failed.description");
            lines.extend(wrapped(atlas, &description, w - 50.0));
        }
        for (i, line) in lines.iter().enumerate() {
            centered(atlas, batch, line, 70.0 + i as f32 * 9.0, u32::MAX);
        }
    }
}
