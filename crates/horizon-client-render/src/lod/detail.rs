//! Reduced far detail.
use super::*;

impl Lod {
    /// Reduced far detail (`graphics::FarDetail::Reduced`): the next update
    /// replans when it changes, and tiles sampled from then on approximate
    /// wide cells (`GeneratorWorker::lod_grid`).
    pub fn set_reduced_detail(&mut self, reduced: bool) {
        if self.reduced_detail != reduced {
            let keys: Vec<_> = self
                .ready
                .keys()
                .chain(self.pending.iter())
                .copied()
                .collect();
            for key in keys {
                self.mark_stale(key);
            }
        }
        self.reduced_detail = reduced;
        self.shared.approximate.store(reduced, Ordering::Relaxed);
    }

    /// Effective screen-space cell span target in pixels, honoring
    /// [`Self::set_target_px`] when set and falling back to the `far_detail`
    /// default otherwise.
    pub(super) fn effective_target_px(&self) -> f32 {
        self.target_px_override.unwrap_or(if self.reduced_detail {
            DEFAULT_TARGET_PX_REDUCED
        } else {
            DEFAULT_TARGET_PX_FULL
        })
    }

    /// Overrides the screen-space cell span target (in pixels) used by the
    /// distant-terrain planner. `None` restores the `far_detail` default.
    /// Invalidates the cached plan only when the effective target changes.
    pub fn set_target_px(&mut self, target_px: Option<f64>) {
        let next = target_px
            .filter(|px| px.is_finite() && *px > 0.0)
            .map(|px| px.clamp(0.5, 64.0) as f32);
        let before = self.effective_target_px();
        self.target_px_override = next;
        let after = self.effective_target_px();
        if (before - after).abs() > f32::EPSILON {
            self.area = None;
        }
    }
}
