//! The one guard on evaluators that follow data-pack resources: loot tables, predicates and item
//! modifiers may name each other, and every evaluator of them recurses.
use std::cell::{Cell, RefCell};

/// The most nested steps on one thread: tables, entries, item modifiers and conditions, inline
/// or referred to. An endless chain of different resources would otherwise overflow the server
/// thread's stack and end the server.
pub const MAX_DEPTH: u32 = 512;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static ACTIVE: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// One step further in, until dropped.
pub struct Level(());

impl Drop for Level {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
    }
}

/// `None` past [`MAX_DEPTH`]: the caller skips what it was about to walk.
pub fn enter() -> Option<Level> {
    if DEPTH.get() == MAX_DEPTH {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| log::warn!("Loot resources nest too deeply; the rest is skipped"));
        return None;
    }
    DEPTH.set(DEPTH.get() + 1);
    Some(Level(()))
}

/// A named predicate or item modifier being followed, until dropped.
pub struct Active(());

impl Drop for Active {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(Vec::pop);
    }
}

/// `None` when `id` of `registry` is already being followed: vanilla refuses a data pack whose
/// resources refer back to themselves.
pub fn follow(registry: &str, id: &str) -> Option<Active> {
    let key = format!("{registry} {id}");
    let fresh = ACTIVE.with_borrow_mut(|active| {
        let fresh = !active.contains(&key);
        if fresh {
            active.push(key);
        }
        fresh
    });
    if !fresh {
        log::warn!("Detected infinite loop in loot tables");
    }
    // Not `then_some`: the value would be built, and dropped, when stale.
    fresh.then(|| Active(()))
}
