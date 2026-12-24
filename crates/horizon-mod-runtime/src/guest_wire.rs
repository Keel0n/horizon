//! The wire revision of the wasm mod whose host call this thread is serving, so that the game can
//! skip building what a mod built before it would never be sent.
use std::cell::Cell;

thread_local! {
    /// The calling mod's id and its revision.
    static SERVING: Cell<Option<(Option<&'static str>, u32)>> = const { Cell::new(None) };
}

/// Restores the enclosing call's revision when dropped, also while a panic unwinds.
#[doc(hidden)]
pub struct Serving(Option<(Option<&'static str>, u32)>);

impl Drop for Serving {
    fn drop(&mut self) {
        SERVING.set(self.0);
    }
}

/// Marks this thread as serving a host call of the mod `caller`, built with `revision`.
#[doc(hidden)]
#[must_use]
pub fn serve(caller: Option<&'static str>, revision: u32) -> Serving {
    Serving(SERVING.replace(Some((caller, revision))))
}

/// The revision `caller` was built with, while a host call of it is served; None for a native mod,
/// also one the game calls while it serves a wasm mod.
#[doc(hidden)]
pub fn revision_of(caller: Option<&'static str>) -> Option<u32> {
    SERVING
        .get()
        .and_then(|(serving, revision)| (serving == caller).then_some(revision))
}
