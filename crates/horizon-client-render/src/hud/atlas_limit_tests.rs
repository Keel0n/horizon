//! The HUD atlas limit follows the device's `max_texture_dimension_2d` up to
//! [`MAX_ATLAS_SIDE`] (issue #25629): every GPU used to be clamped to
//! [`MAX_ATLAS_SIZE`] (16384), so a high-resolution server pack whose
//! HUD/font sprites need more than a 16384 side failed the whole reload
//! instead of laying out up to the device's 32768, within 1 GiB of RGBA.
use super::*;

/// `count` 8192-wide HUD/font sheets: three to a 32768-wide shelf row, one to a
/// 16384-wide one (8192 + 1 + 8192 = 16385). The pixels are empty because the
/// layout reads only the sizes, and this many real texels would be hundreds of MiB.
fn sheets(count: u32) -> Vec<PackedImage> {
    (0..count)
        .map(|i| (format!("gui/container/big{i}"), 8192, 1024, Vec::new()))
        .collect()
}

#[test]
fn a_32768_device_lays_out_a_pack_past_the_16384_clamp_up_to_one_gib() {
    // A device reporting 32768 is no longer clamped to 16384: 21 sheets take seven
    // rows of a 32768x8192 atlas, exactly 1 GiB.
    note_atlas_limit(32768);
    assert_eq!(atlas_limit(), 32768);
    let (width, _, glyph_region) =
        HudAtlas::layout(&sheets(21), &HashSet::new(), atlas_limit()).unwrap();
    assert_eq!(width, 32768);
    assert!((glyph_region + GLYPH_ROWS).next_multiple_of(1024) == 8192);

    // One sheet more needs an eighth row, so 9216 rows: within the device's side but
    // past 1 GiB, so it takes the reducing fallbacks.
    assert!(HudAtlas::layout(&sheets(22), &HashSet::new(), atlas_limit()).is_err());

    // The first set still needs them on a 16384 device.
    note_atlas_limit(16384);
    assert_eq!(atlas_limit(), 16384);
    assert!(HudAtlas::layout(&sheets(21), &HashSet::new(), atlas_limit()).is_err());

    // Leave the fallback in place for whatever runs next.
    note_atlas_limit(MAX_ATLAS_SIZE);
}

/// A 32768² atlas is 4 GiB, which wrapped to 0 bytes in `u32`.
#[test]
fn atlas_bytes_stop_at_one_gib() {
    assert_eq!(atlas_bytes(16384, 16384), Some(1 << 30));
    assert_eq!(atlas_bytes(16384, 16385), None);
    assert_eq!(atlas_bytes(32768, 32768), None);
}
