//! The room a list or table keeps from its fullest moment, given back once that moment has passed
//! (a crowd that left, players who spread out and left). A container far above its need shrinks to
//! twice that need, so ordinary comings and goings never free and regrow it.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash};

/// A container holding room for this many bytes or fewer keeps it.
pub const KEPT_BYTES: usize = 256 << 10;

/// Whether room for `capacity` entries of `size` bytes is far more than `need` entries call for.
pub fn spare(capacity: usize, need: usize, size: usize) -> bool {
    capacity.saturating_mul(size) > KEPT_BYTES && need < capacity / 4
}

/// Gives back a list's room once it is far above `need` entries.
pub fn vec<T>(list: &mut Vec<T>, need: usize) {
    if spare(list.capacity(), need, size_of::<T>()) {
        list.shrink_to(need * 2);
    }
}

pub fn deque<T>(queue: &mut VecDeque<T>, need: usize) {
    if spare(queue.capacity(), need, size_of::<T>()) {
        queue.shrink_to(need * 2);
    }
}

pub fn map<K: Eq + Hash, V, S: BuildHasher>(table: &mut HashMap<K, V, S>) {
    if spare(table.capacity(), table.len(), size_of::<(K, V)>()) {
        table.shrink_to(table.len() * 2);
    }
}

pub fn set<K: Eq + Hash, S: BuildHasher>(table: &mut HashSet<K, S>, need: usize) {
    if spare(table.capacity(), need, size_of::<K>()) {
        table.shrink_to(need * 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_goes_after_a_peak_and_stays_in_ordinary_use() {
        let mut table: HashMap<u64, [u64; 7]> = (0..100_000).map(|k| (k, [k; 7])).collect();
        table.retain(|&k, _| k < 60_000);
        let full = table.capacity();
        map(&mut table);
        assert_eq!(
            table.capacity(),
            full,
            "more than a quarter in use keeps its room"
        );
        table.retain(|&k, _| k < 10);
        map(&mut table);
        assert!(table.capacity() < 100, "{}", table.capacity());
        assert_eq!(table.len(), 10);
        assert_eq!(table[&9], [9; 7]);
        let mut small: Vec<u64> = Vec::with_capacity(1000);
        vec(&mut small, 0);
        assert_eq!(
            small.capacity(),
            1000,
            "little room is not worth giving back"
        );
    }
}
