//! The next deadline of a resident region, computed from its previous scheduled tick.
use super::OVERLOADED;
use std::time::{Duration, Instant};

pub(super) fn next(
    previous: Option<Instant>,
    now: Instant,
    interval: Duration,
    region_id: u64,
) -> Instant {
    let due = previous.unwrap_or(now) + interval;
    // Behind by more than vanilla's threshold: the ticks it missed are skipped, not caught up.
    if now.saturating_duration_since(due) > OVERLOADED {
        // Spread consecutive region ids across 256 phases of the current tick interval. The
        // high bits of the golden-ratio multiplier scatter even the first few region ids; this
        // is stable and requires no shared scheduler state or gameplay RNG. Dividing first
        // keeps the delay strictly below a positive interval and zero during a sprint.
        let phase = (region_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u32;
        now.checked_add(interval / 256 * phase).unwrap_or(now)
    } else {
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overload_recovery_spreads_deadlines_within_one_tick() {
        let previous = Instant::now();
        for interval in [
            Duration::from_millis(10),
            Duration::from_millis(50),
            Duration::from_secs(1),
        ] {
            let now = previous + interval + OVERLOADED + Duration::from_nanos(1);
            let deadlines: Vec<_> = (1..=8)
                .map(|id| next(Some(previous), now, interval, id))
                .collect();
            assert!(deadlines.iter().all(|&at| at >= now && at < now + interval));
            assert_eq!(deadlines[0], next(Some(previous), now, interval, 1));
            let first = *deadlines.iter().min().unwrap();
            let last = *deadlines.iter().max().unwrap();
            assert!(
                last - first > interval / 2,
                "recovery deadlines clustered at the stall"
            );
        }
    }

    #[test]
    fn ordinary_deadlines_and_catch_up_do_not_stagger() {
        let previous = Instant::now();
        let interval = Duration::from_millis(50);
        let due = previous + interval;
        for id in [1, 2, u64::MAX] {
            assert_eq!(next(None, previous, interval, id), due);
            assert_eq!(next(Some(previous), previous, interval, id), due);
            assert_eq!(
                next(Some(previous), due + Duration::from_millis(1), interval, id),
                due
            );
            assert_eq!(next(Some(previous), due + OVERLOADED, interval, id), due);
        }
    }

    #[test]
    fn tick_sprint_keeps_its_zero_interval() {
        let previous = Instant::now();
        let late = previous + OVERLOADED + Duration::from_nanos(1);
        for id in [1, 2, u64::MAX] {
            assert_eq!(next(Some(previous), previous, Duration::ZERO, id), previous);
            assert_eq!(next(Some(previous), late, Duration::ZERO, id), late);
        }
    }
}
