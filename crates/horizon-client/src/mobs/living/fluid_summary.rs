//! A per-section fluid summary, so a dry section skips the cell reads of a mob fluid scan.
use crate::blocks::Fluid;
use horizon_core::paletted::PalettedContainer;
use horizon_world::registry::BlockStateId;
use std::cell::RefCell;

const FLUID_SECTIONS: usize = 1024;

/// One section's fluid presence, kept by its block container's stamp and the
/// id of the block table its fluid answers were read from.
#[derive(Clone, Copy, Default)]
struct SectionFluid {
    uid: u64,
    edits: u32,
    table: u64,
    wet: bool,
}

thread_local! {
    /// The fluid presence of the sections this thread asked about lately, by
    /// container uid. Uids start at 1, so an empty slot matches none.
    static SECTION_FLUIDS: RefCell<Box<[SectionFluid; FLUID_SECTIONS]>> =
        RefCell::new(Box::new([SectionFluid::default(); FLUID_SECTIONS]));
}

/// Whether any palette entry of `blocks` holds a fluid, kept until the container is
/// written or `table` names another block table: a section's palette is read once,
/// not once per entity a tick.
fn section_fluid(
    blocks: &PalettedContainer,
    table: u64,
    wet: impl Fn(BlockStateId) -> bool,
) -> bool {
    if blocks.is_global() {
        return true;
    }
    let (uid, edits) = blocks.stamp();
    let read = || SectionFluid {
        uid,
        edits,
        table,
        wet: blocks.maybe_has(|v| wet(BlockStateId(v))),
    };
    SECTION_FLUIDS.with(|cache| {
        let Ok(mut cache) = cache.try_borrow_mut() else {
            return read().wet;
        };
        let slot = &mut cache[uid as usize % FLUID_SECTIONS];
        if slot.uid != uid || slot.edits != edits || slot.table != table {
            *slot = read();
        }
        slot.wet
    })
}

/// The part of `lo..=hi` inside the column's block layers, if any.
fn column_span(lo: i32, hi: i32, bottom: i32, top: i32) -> Option<(i32, i32)> {
    let (lo, hi) = (lo.max(bottom), hi.min(top));
    (lo <= hi).then_some((lo, hi))
}

/// Whether the cells `lo..=hi` (block coordinates, inclusive) may hold a fluid,
/// from the palettes of the sections they reach and the state of cells outside
/// every section: a false answer skips the per-cell reads of a fluid scan.
pub(super) fn may_hold_fluid(
    world: &crate::world::World,
    facts: &crate::blocks::BlockFacts,
    lo: [i32; 3],
    hi: [i32; 3],
) -> bool {
    let layout = world.layout();
    let (bottom, top) = (layout.min_y(), layout.max_y() - 1);
    let is_fluid = |state| facts.get(state).fluid != Fluid::None;
    // Heights outside the sections read as state 0.
    if (lo[1] < bottom || hi[1] > top) && is_fluid(BlockStateId(0)) {
        return true;
    }
    let Some((bottom_y, top_y)) = column_span(lo[1], hi[1], bottom, top) else {
        return false;
    };
    let table = facts.contact_table().id;
    let flag = |wet| if wet { u16::MAX } else { 0 };
    world.palette_bits(
        [lo[0], bottom_y, lo[2]],
        [hi[0], top_y, hi[2]],
        |blocks| {
            flag(section_fluid(blocks, table, |state| {
                facts.get(state).fluid != Fluid::None
            }))
        },
        |state| flag(is_fluid(state)),
    ) != 0
}

#[cfg(test)]
mod tests {
    use super::{column_span, section_fluid};
    use horizon_core::paletted::{PalettedContainer, Strategy};
    use horizon_world::registry::BlockStateId;
    use std::cell::Cell;

    #[test]
    fn extreme_scan_heights_stay_outside_the_column() {
        assert_eq!(column_span(i32::MAX, i32::MAX, -64, 319), None);
        assert_eq!(column_span(i32::MIN, i32::MIN, -64, 319), None);
        assert_eq!(column_span(-100, 400, -64, 319), Some((-64, 319)));
    }

    #[test]
    fn a_section_fluid_summary_is_kept_until_a_write_or_another_table() {
        let mut blocks = PalettedContainer::new(Strategy::blocks(15), 0);
        let scans = Cell::new(0);
        let wet = |state: BlockStateId| {
            scans.set(scans.get() + 1);
            state.0 == 1
        };
        let before = scans.get();
        assert!(!section_fluid(&blocks, 1, wet));
        assert_eq!(scans.get(), before + 1);
        assert!(!section_fluid(&blocks, 1, wet));
        assert_eq!(scans.get(), before + 1);
        blocks.set(5, 1);
        let before = scans.get();
        assert!(section_fluid(&blocks, 1, wet));
        assert!(scans.get() > before);
        let after = scans.get();
        assert!(section_fluid(&blocks, 1, wet));
        assert_eq!(scans.get(), after);
        let before = scans.get();
        assert!(section_fluid(&blocks, 2, wet));
        assert!(scans.get() > before);
    }
}
