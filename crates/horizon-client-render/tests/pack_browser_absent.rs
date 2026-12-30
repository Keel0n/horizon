//! Runs in its own process so reading the pack browser slot does not seal it for other tests.
use horizon_client_render::{extras, pack_browser};

#[test]
fn without_a_provider_the_pack_browser_and_its_extras_row_stay_hidden() {
    assert!(!pack_browser::available());
    assert!(pack_browser::Browser::open().is_none());
    assert!(pack_browser::filters().is_empty());
    assert!(!extras::rows().contains(&Ok(extras::Item::PackBrowser)));
}
