//! The draws of a shader pack's shadow pass, listed after the camera's.

use super::*;

/// Where the shadow pass's draws lie in the frame's list.
pub(super) struct ShadowRanges {
    pub(super) shadow_first: u32,
    /// Where the opaque ones of the solid draws end, for a pack that splits off cutouts.
    pub(super) shadow_opaque_end: u32,
    /// How many solid draws, and translucent ones after them.
    pub(super) shadow_solid: u32,
    pub(super) shadow_translucent: u32,
}

impl Renderer {
    /// The shadow camera's sections after the camera's: quads that can face the light (all of
    /// them for `every_face`), then translucent ones (in their last sorted order; depth
    /// decides there).
    pub(super) fn list_shadow_draws(
        &mut self,
        shadow_view: Option<&external::ShadowView>,
        shadow_visible: &[resident::Visible],
        shadow_lods: &[lod::Visible],
        shadow_base: usize,
        shadow_lod_base: usize,
        pack_shadow_split: bool,
    ) -> ShadowRanges {
        let shadow_first = self.draws.len() as u32;
        let mut shadow_opaque_draws = 0usize;
        let mut shadow_translucent = std::mem::take(&mut self.shadow_translucent_scratch);
        shadow_translucent.clear();
        self.shadow_runs.clear();
        if let Some(view) = shadow_view {
            let base = shadow_base;
            // How far below the nearest section to the light (squared, as bits, as `PageRuns`
            // takes distances): each band's draws go by page, a call per page and band.
            let height = |v: &resident::Visible| glam::Vec3::from(v.origin).dot(view.light);
            let top = shadow_visible.first().map_or(0.0, height);
            let near_parts: &[(u8, Quads)] = if pack_shadow_split {
                &[(0, Quads::Opaque), (1, Quads::Cutout)]
            } else {
                &[(0, Quads::All)]
            };
            let lod_parts: &[(u8, Quads)] = if pack_shadow_split {
                &[(0, Quads::All), (1, Quads::All)]
            } else {
                &[(0, Quads::All)]
            };
            for (k, v) in shadow_visible.iter().enumerate() {
                let s = self.sections.get(v.slot);
                let instance = (base + k) as u32;
                let depth = f64::from(top - height(v)).max(0.0);
                let distance = (depth * depth).to_bits();
                for &(group, part) in near_parts {
                    let before = self.draws.len();
                    shadow_runs(&s.sides, view, v.origin, part, |first, quads| {
                        let start = s.solid_base() + first * 4;
                        self.draws.push([quads * 6, 1, 0, start, instance]);
                        self.draw_pages.push((s.page, None));
                    });
                    let len = self.draws.len() - before;
                    if group == 0 {
                        shadow_opaque_draws += len;
                    }
                    self.shadow_runs
                        .push_in(group, distance, s.page, before, len, [0; 3]);
                }
                if s.translucent > 0 {
                    let (page, start) = (s.translucent_at.0, s.translucent_base());
                    let (index_page, index_start) = match s.sorted_indices {
                        Some((p, off)) => (p, off as u32),
                        None if s.translucent <= self.index_quads => {
                            (UNSORTED_TRANSLUCENT_INDEX, 0)
                        }
                        None => continue,
                    };
                    shadow_translucent.push((
                        distance,
                        [s.translucent * 6, 1, index_start, start, instance],
                        (page, Some(index_page)),
                    ));
                }
            }
            for (j, v) in shadow_lods.iter().enumerate() {
                let s = self.lods.listed(v).drawn();
                let instance = (shadow_lod_base + j) as u32;
                let height = glam::Vec3::from(v.origin).dot(view.light);
                let depth = f64::from(top - height).max(0.0);
                let distance = (depth * depth).to_bits();
                for &(group, part) in lod_parts {
                    let before = self.draws.len();
                    shadow_runs(&s.sides, view, v.origin, part, |first, quads| {
                        let start = s.solid_base() + first * 4;
                        self.draws.push([quads * 6, 1, 0, start, instance]);
                        self.draw_pages.push((s.page, None));
                    });
                    let len = self.draws.len() - before;
                    if group == 0 {
                        shadow_opaque_draws += len;
                    }
                    self.shadow_runs
                        .push_in(group, distance, s.page, before, len, [0; 3]);
                }
            }
        }
        let shadow_solid = self.draws.len() as u32 - shadow_first;
        let shadow_opaque_end = shadow_first + shadow_opaque_draws as u32;
        self.shadow_runs
            .regroup(&mut self.draws, &mut self.draw_pages, shadow_first as usize);
        self.shadow_runs.clear();
        for (distance, draw, pages) in shadow_translucent.drain(..) {
            self.shadow_runs
                .push(distance, pages.0, self.draws.len(), 1, [0; 3]);
            self.draws.push(draw);
            self.draw_pages.push(pages);
        }
        self.shadow_translucent_scratch = shadow_translucent;
        self.shadow_runs.regroup(
            &mut self.draws,
            &mut self.draw_pages,
            (shadow_first + shadow_solid) as usize,
        );
        let shadow_translucent = self.draws.len() as u32 - shadow_first - shadow_solid;
        ShadowRanges {
            shadow_first,
            shadow_opaque_end,
            shadow_solid,
            shadow_translucent,
        }
    }
}
