//! Where geysers have been blowing in the last ticks (`PotentSulfurBlockEntity`).
//!
//! A geyser throws a player up on the player's own client, and the server only hears where it went.
//! The replay of its moves gives it the same push ([`super::prediction`]): of the geysers the
//! server's own blocks have, as they were when the client had them.
use crate::block_entities::Pos;
use crate::motion::PlayerMotion;
use horizon_core::fast_hash::FxHashMap;
use horizon_core::geometry::Aabb;

/// The most server ticks a geyser is remembered after its last push, however late the client answers.
const KEPT: u64 = 40;

/// How far across from a player a geyser is looked at: a burst of moves.
const NEAR: f64 = 32.0;

/// The column a geyser blows in, and the upward speed from which it no longer adds to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    pub area: Aabb,
    pub limit: f64,
}

/// A geyser that blew the same way in every server tick from `first` to `last`.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    first: u64,
    last: u64,
    blow: Blow,
}

/// Of each level the hub ticks, the geysers that blew lately.
#[derive(Default)]
pub struct Geysers {
    levels: FxHashMap<String, FxHashMap<Pos, Vec<Run>>>,
}

impl Geysers {
    /// The geyser at `at` in the level `dimension` pushed what is in its column in server tick `now`.
    pub fn blew(&mut self, dimension: &str, at: Pos, blow: Blow, now: u64) {
        if !self.levels.contains_key(dimension) {
            self.levels
                .insert(dimension.to_owned(), FxHashMap::default());
        }
        let Some(level) = self.levels.get_mut(dimension) else {
            return;
        };
        let runs = level.entry(at).or_default();
        // One push a tick: told again in the same tick, the later state stands.
        if let Some(run) = runs.last_mut()
            && run.blow != blow
            && run.last >= now
        {
            run.last = now.saturating_sub(1);
            if run.first > run.last {
                runs.pop();
            }
        }
        match runs.last_mut() {
            Some(run) if run.blow == blow && run.last + 1 >= now => run.last = now,
            _ => runs.push(Run {
                first: now,
                last: now,
                blow,
            }),
        }
    }

    /// Forgets what no client can still have in server tick `now`.
    pub(super) fn forget(&mut self, now: u64) {
        self.levels.retain(|_, level| {
            level.retain(|_, runs| {
                runs.retain(|run| run.last + KEPT >= now);
                !runs.is_empty()
            });
            !level.is_empty()
        });
    }

    pub(super) fn clear(&mut self) {
        self.levels.clear();
    }

    /// The geysers of `dimension` that blew lately near `at`, in server tick `now`: one that blew
    /// in the last tick goes on.
    pub fn near(&self, dimension: &str, at: [f64; 3], now: u64) -> Vec<Run> {
        let close = |pos: &Pos| {
            (f64::from(pos.0) + 0.5 - at[0]).abs() <= NEAR
                && (f64::from(pos.2) + 0.5 - at[2]).abs() <= NEAR
        };
        let level = self.levels.get(dimension).into_iter().flatten();
        // Only the state a geyser is in can go on: the ones before it ended where the next began.
        let mut found: Vec<(Pos, Run)> = level
            .filter(|(pos, _)| close(pos))
            .flat_map(|(pos, runs)| {
                runs.iter().enumerate().map(|(i, run)| {
                    let goes_on = i + 1 == runs.len() && run.last + 1 >= now;
                    let last = if goes_on { u64::MAX } else { run.last };
                    (*pos, Run { last, ..*run })
                })
            })
            .collect();
        found.sort_by_key(|(pos, run)| (*pos, run.first));
        found.into_iter().map(|(_, run)| run).collect()
    }
}

/// `PotentSulfurBlockEntity.LAUNCH_ENTITY_TICKER` of the geysers `runs` as they were after server
/// tick `tick`, on `body` with the upward speed `up`: whether it was in a column, and its speed
/// then. `turned`: the geysers tick the other way round, which only counts where two of them of
/// different depths reach the body.
pub fn push(runs: &[Run], tick: u64, body: &PlayerMotion, up: f64, turned: bool) -> (bool, f64) {
    let bounds = body.bounds();
    let (mut met, mut up) = (false, up);
    let mut blow = |run: &Run| {
        if (run.first..=run.last).contains(&tick) && bounds.intersects(run.blow.area) {
            met = true;
            if !body.flying && up < run.blow.limit {
                up += f64::from(0.2_f32);
            }
        }
    };
    if turned {
        runs.iter().rev().for_each(&mut blow);
    } else {
        runs.iter().for_each(&mut blow);
    }
    (met, up)
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::geometry::Vec3;

    fn blow(limit: f64) -> Blow {
        Blow {
            area: Aabb::new(Vec3::new(0.0, 64.0, 0.0), Vec3::new(1.0, 70.0, 1.0)),
            limit,
        }
    }

    fn spans(geysers: &Geysers, dimension: &str, at: [f64; 3], now: u64) -> Vec<(u64, u64)> {
        let runs = geysers.near(dimension, at, now);
        runs.iter().map(|r| (r.first, r.last)).collect()
    }

    #[test]
    fn a_geyser_is_remembered_as_long_as_a_client_can_have_it() {
        let mut geysers = Geysers::default();
        let here = [0.5, 80.0, 0.5];
        for tick in 1..=10 {
            geysers.blew("a", (0, 63, 0), blow(0.4), tick);
        }
        // Another block of water on it, then a rest.
        for tick in 11..=12 {
            geysers.blew("a", (0, 63, 0), blow(0.5), tick);
        }
        for tick in 20..=21 {
            geysers.blew("a", (0, 63, 0), blow(0.5), tick);
        }
        let all = vec![(1, 10), (11, 12), (20, u64::MAX)];
        assert_eq!(spans(&geysers, "a", here, 22), all);
        assert_eq!(spans(&geysers, "a", here, 23).last(), Some(&(20, 21)));
        assert!(spans(&geysers, "b", here, 22).is_empty());
        assert!(spans(&geysers, "a", [40.0, 64.0, 0.5], 22).is_empty());
        geysers.forget(51);
        assert_eq!(spans(&geysers, "a", here, 51), [(11, 12), (20, 21)]);
        geysers.forget(62);
        assert!(geysers.levels.is_empty());
    }

    #[test]
    fn a_geyser_changing_on_the_next_tick_is_in_one_state_at_a_time() {
        let mut geysers = Geysers::default();
        let here = [0.5, 80.0, 0.5];
        for tick in 1..=5 {
            geysers.blew("a", (0, 63, 0), blow(0.4), tick);
        }
        geysers.blew("a", (0, 63, 0), blow(0.5), 6);
        assert_eq!(spans(&geysers, "a", here, 6), [(1, 5), (6, u64::MAX)]);
        geysers.blew("a", (0, 63, 0), blow(0.6), 6);
        assert_eq!(spans(&geysers, "a", here, 6), [(1, 5), (6, u64::MAX)]);
    }
}
