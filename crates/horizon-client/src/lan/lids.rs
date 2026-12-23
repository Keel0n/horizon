//! Where the shulker boxes' lids have been in the last ticks.
//!
//! A client moves a lid itself once it hears that the box opens or closes: it stands on its own
//! copy and is pushed by it, ticks after the server's. The replay of its moves meets the lid as
//! the client had it, one server tick after the other ([`super::prediction`]), and judges the tick
//! by that.
use crate::block_entity_anim::{Shulker, ShulkerStatus};
use crate::world::World;
use horizon_core::fast_hash::FxHashMap;
use horizon_core::geometry::{Aabb, Vec3};

/// The most server ticks a lid is remembered, however late the client answers.
const KEPT: u64 = 40;

/// How far from a player a box is looked at: its lid's reach, and a burst of moves.
const NEAR: f64 = 6.0;

/// How far an open lid reaches out of its cell.
const REACH: f64 = 0.5;

/// How many server ticks before the last one it answered for a client's lids may still be: its
/// ticks and the server's don't beat together.
pub const EARLY: u64 = 3;

/// `ShulkerBoxBlockEntity.moveCollidedEntities`: the space the lid runs through in a tick, and how
/// far, and which way, it moves who is there.
#[derive(Clone, Copy, Debug)]
pub struct Push {
    pub area: Aabb,
    pub step: Vec3,
}

/// A lid that moved lately.
#[derive(Clone, Debug)]
struct Lid {
    at: [i32; 3],
    /// Which way it opens.
    way: [i32; 3],
    before: Shulker,
    /// The lid after each server tick it moved in, the oldest first, with its push.
    states: Vec<(u64, Shulker, Option<Push>)>,
}

/// Of each level the hub ticks, the lids that moved lately.
#[derive(Default)]
pub struct Lids {
    levels: FxHashMap<String, Vec<Lid>>,
}

/// The lids near a player.
#[derive(Clone, Debug, Default)]
pub struct Near(Vec<Lid>);

impl Lids {
    /// The box at `at` in the level `dimension`, which opens `way`, had its lid at `before`, and
    /// has it at `after` since server tick `now`, which gave `push`.
    pub fn moved(
        &mut self,
        dimension: &str,
        (at, way): ([i32; 3], [i32; 3]),
        (before, after): (Shulker, &Shulker),
        push: Option<Push>,
        now: u64,
    ) {
        if !self.levels.contains_key(dimension) {
            self.levels.insert(dimension.to_owned(), Vec::new());
        }
        let Some(lids) = self.levels.get_mut(dimension) else {
            return;
        };
        let state = (now, after.clone(), push);
        if let Some(lid) = lids.iter_mut().find(|lid| lid.at == at) {
            lid.states.push(state);
        } else {
            lids.push(Lid {
                at,
                way,
                before,
                states: vec![state],
            });
        }
    }

    /// Forgets what no client can still have in server tick `now`.
    pub(super) fn forget(&mut self, now: u64) {
        self.levels.retain(|_, lids| {
            lids.retain_mut(|lid| {
                let old = lid.states.partition_point(|s| s.0 + KEPT < now);
                if let Some(last) = lid.states.drain(..old).next_back() {
                    lid.before = last.1;
                }
                !lid.states.is_empty()
            });
            !lids.is_empty()
        });
    }

    pub(super) fn clear(&mut self) {
        self.levels.clear();
    }

    /// The lids of `dimension` that moved lately near `at`.
    pub fn near(&self, dimension: &str, at: [f64; 3]) -> Near {
        let close = |lid: &&Lid| (0..3).all(|k| (f64::from(lid.at[k]) + 0.5 - at[k]).abs() <= NEAR);
        let lids = self.levels.get(dimension).into_iter().flatten();
        Near(lids.filter(close).cloned().collect())
    }
}

impl Near {
    /// The server ticks the lids were seen moving in: before the first and after the last one
    /// they are at rest.
    pub fn span(&self) -> Option<(u64, u64)> {
        let first = self.0.iter().filter_map(|lid| lid.states.first());
        let last = self.0.iter().filter_map(|lid| lid.states.last());
        Some((
            first.map(|s| s.0).min()?.saturating_sub(1),
            last.map(|s| s.0).max()?,
        ))
    }

    /// Puts the lids into `world` as they were after server tick `tick`; what was there before.
    pub fn show(&self, world: &mut World, tick: u64) -> Vec<([i32; 3], Option<Shulker>)> {
        self.0
            .iter()
            .map(|lid| {
                let past = lid.states.iter().rev().find(|s| s.0 <= tick);
                let state = past.map_or(&lid.before, |s| &s.1);
                (lid.at, world.shulkers.insert(lid.at, state.clone()))
            })
            .collect()
    }

    /// Puts back what [`Near::show`] took away.
    pub fn restore(world: &mut World, before: Vec<([i32; 3], Option<Shulker>)>) {
        for (at, state) in before {
            match state {
                Some(state) => world.shulkers.insert(at, state),
                None => world.shulkers.remove(&at),
            };
        }
    }

    /// The cells the lids open into, each with the part of it the server's lid may fill and the
    /// one of a client that heard server tick `since` last may not.
    pub fn unsure(&self, since: u64) -> impl Iterator<Item = ([i32; 3], Aabb)> {
        self.0.iter().map(move |lid| {
            let heard = lid.states.partition_point(|s| s.0 <= since);
            let first = heard
                .checked_sub(1)
                .map_or(&lid.before, |k| &lid.states[k].1);
            let after = lid.states[heard..].iter().map(|s| &s.1);
            let least = std::iter::once(first)
                .chain(after)
                .map(|s| s.progress.min(s.progress_old))
                .fold(1.0, f32::min);
            let (from, to) = (f64::from(least) * REACH, REACH + 0.01);
            let cell: [i32; 3] = std::array::from_fn(|k| lid.at[k] + lid.way[k]);
            let mut b = cell.map(|v| [f64::from(v), f64::from(v) + 1.0]);
            for (k, side) in b.iter_mut().enumerate() {
                match lid.way[k] {
                    1 => *side = [side[0] + from, side[0] + to],
                    -1 => *side = [side[1] - to, side[1] - from],
                    _ => {}
                }
            }
            let [x, y, z] = b;
            let part = Aabb::new(Vec3::new(x[0], y[0], z[0]), Vec3::new(x[1], y[1], z[1]));
            (cell, part)
        })
    }

    /// The pushes of server tick `tick`.
    pub fn pushes(&self, tick: u64) -> impl Iterator<Item = Push> {
        let states = self.0.iter().flat_map(|lid| &lid.states);
        states.filter(move |s| s.0 == tick).filter_map(|s| s.2)
    }
}

/// `lid` before a tick that moves it, as it was at rest: a box is told to open or to close between
/// two ticks.
pub fn at_rest(mut lid: Shulker) -> Shulker {
    match lid.status {
        ShulkerStatus::Opening if lid.progress == 0.0 => lid.status = ShulkerStatus::Closed,
        ShulkerStatus::Closing if lid.progress == 1.0 => lid.status = ShulkerStatus::Opened,
        _ => {}
    }
    lid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lid_is_remembered_until_no_client_can_have_it() {
        let mut lids = Lids::default();
        let mut lid = Shulker::default();
        lid.trigger_event(1, 1);
        for tick in 1..=10 {
            let before = at_rest(lid.clone());
            lid.tick([0, 64, 0], 1);
            lids.moved("a", ([0, 64, 0], [0, 1, 0]), (before, &lid), None, tick);
        }
        let near = lids.near("a", [0.5, 65.0, 0.5]);
        assert_eq!(near.span(), Some((0, 10)));
        assert!(lids.near("b", [0.5, 65.0, 0.5]).span().is_none());
        assert!(lids.near("a", [9.5, 65.0, 0.5]).span().is_none());
        // A client that heard tick 4 has the lid at 0.3 or more of its way, less the tick it moves in.
        let part = near.unsure(4).next().unwrap();
        assert_eq!(part.0, [0, 65, 0]);
        assert!((part.1.min_position().y - 65.15).abs() < 1e-6);
        assert!(part.1.max_position().y > 65.5 && part.1.max_position().y < 65.52);
        lids.forget(45);
        assert_eq!(lids.near("a", [0.5, 65.0, 0.5]).span(), Some((4, 10)));
        lids.forget(51);
        assert!(lids.levels.is_empty());
    }
}
