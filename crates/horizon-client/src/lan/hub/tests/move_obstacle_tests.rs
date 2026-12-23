//! horizon-rust/horizon#20683: a guest's move collides with what vanilla's server replays it
//! against in `handlePlayerPositionChange`, beyond the blocks: the entities that
//! `canBeCollidedWith` a player and the world border's walls.
use super::*;
use crate::lan::pullback::Cause;
use horizon_core::geometry::{Aabb, Vec3};

/// A stone floor with its top at y 5, over x and z 10 to 30.
fn floor(fixture: &crate::test_fixtures::Vanilla) -> World {
    let assets = &fixture.assets;
    let mut scene = World::test_scene(assets, &fixture.render, 2).unwrap();
    let stone = assets.registry.default_state("minecraft:stone").unwrap();
    for x in 10..=30 {
        for z in 10..=30 {
            scene.set(x, 4, z, stone).unwrap();
        }
    }
    scene
}

/// [`Hub::collide`] for the guest standing at (20.5, 5, 20.5) and moving to `to`.
fn collide(
    fixture: &crate::test_fixtures::Vanilla,
    colliders: &[Aabb],
    border: &crate::worldborder::WorldBorder,
    to: [f64; 3],
) -> (bool, Option<Cause>) {
    let mut world = floor(fixture);
    let (mut hub, _rx) = hub_with_a_guest();
    hub.entity_colliders = colliders.to_vec();
    hub.guests.update(0, |g| {
        (g.position, g.on_ground) = ([20.5, 5.0, 20.5], true);
    });
    let mut next_entity = 2;
    let ctx = TickCtx {
        sea_level: 63,
        world: &mut world,
        entities: &[],
        next_entity: &mut next_entity,
        spawn: [20.5, 5.0, 20.5],
        spawn_angle: [0.0; 2],
        spawn_dimension: "minecraft:overworld",
        difficulty: 2,
        difficulty_locked: false,
        clock_rate: 1.0,
        tick_rate: 20.0,
        tick_frozen: false,
        tick_steps: Default::default(),
        collision: Some(&fixture.collision),
        border,
        streaming: None,
    };
    let (wrongly, refusal, _) = hub.collide(0, to, &ctx);
    (wrongly, refusal)
}

#[test]
#[ignore = "daily"]
fn a_guest_walking_into_a_shulker_is_sent_back() {
    let Some(fixture) = crate::test_fixtures::vanilla() else {
        return;
    };
    let border = crate::worldborder::WorldBorder::default();
    // A shulker on the floor east of the guest, its west face at x 21.5.
    let shulker = Aabb::new(Vec3::new(21.5, 5.0, 20.0), Vec3::new(22.5, 6.0, 21.0));
    // The body (0.6 wide) stops 0.1 short of x 21.3: within moved wrongly's 0.25, but the
    // target's box enters the shulker the old box was clear of.
    let into = [21.3, 5.0, 20.5];
    assert_eq!(collide(fixture, &[], &border, into), (false, None));
    assert_eq!(
        collide(fixture, &[shulker], &border, into),
        (false, Some(Cause::Entity))
    );
    // Through it: the replayed move stops at the shulker, far from the target.
    let through = [22.9, 5.0, 20.5];
    assert_eq!(
        collide(fixture, &[shulker], &border, through),
        (true, Some(Cause::MovedWrongly))
    );
}

#[test]
#[ignore = "daily"]
fn a_guest_walking_through_the_world_border_is_sent_back() {
    let Some(fixture) = crate::test_fixtures::vanilla() else {
        return;
    };
    let open = crate::worldborder::WorldBorder::default();
    // x from 1 to 21: the guest's body ends 0.2 short of the border's east wall.
    let mut border = crate::worldborder::WorldBorder::default();
    border.set_center([11.0, 20.0]);
    border.set_size(20.0);
    let out = [21.5, 5.0, 20.5];
    assert_eq!(collide(fixture, &[], &open, out), (false, None));
    // The replayed move stops at the wall, 0.8 from the target.
    assert_eq!(
        collide(fixture, &[], &border, out),
        (true, Some(Cause::MovedWrongly))
    );
}

/// A client inside the part of a lid it may not have yet presses on towards the box, in steps
/// from a slow walk's to one past the whole box, while the box opens, stays open past every
/// lid's memory and closes: it may stand in that part, and never gets into the box or past it.
/// The same starting a hair inside the box's face.
#[test]
#[ignore = "daily"]
fn a_guest_in_a_late_lid_never_enters_the_box() {
    use crate::block_entity_anim::Shulker;
    use horizon_core::geometry::Direction;
    let Some(fixture) = crate::test_fixtures::vanilla() else {
        return;
    };
    let open = crate::worldborder::WorldBorder::default();
    let (mut inside, mut sunk) = (0, 0);
    for facing in 0..6_u8 {
        for (step, sinks) in [0.05_f64, 0.2, 0.7, 2.7, 4.1]
            .into_iter()
            .flat_map(|s| [(s, false), (s, true)])
        {
            let mut world = floor(fixture);
            // High enough over the floor for a body under it.
            let at = [20, 9, 20];
            let name = "minecraft:shulker_box";
            let up = fixture.assets.registry.default_state(name).unwrap();
            // North, east, south, west, up, down: the order of the states.
            let order = [5, 4, 0, 2, 3, 1];
            let state = up.0 - 4 + order[usize::from(facing)];
            world
                .set(20, 9, 20, horizon_world::registry::BlockStateId(state))
                .unwrap();
            let way = Direction::ALL[usize::from(facing)].normal();
            let (mut hub, _rx) = hub_with_a_guest();
            let body = Vec3::new(0.6, 1.8, 0.6);
            // Just clear of the open lid, facing the box.
            let far = |k: usize| f64::from(way[k]);
            let middle = [20.5, 9.5, 20.5];
            let mut p: [f64; 3] = std::array::from_fn(|k| {
                let half = [body.x, body.y, body.z][k] / 2.0;
                middle[k] + far(k) * (1.0 + half + 0.001)
            });
            p[1] -= 0.9;
            let mut lid = Shulker::default();
            for tick in 1..=120_u64 {
                hub.ticks = tick;
                match tick {
                    2 => drop(lid.trigger_event(1, 1)),
                    80 => drop(lid.trigger_event(1, 0)),
                    _ => {}
                }
                let before = lid.clone();
                lid.tick(at, facing);
                if lid != before {
                    let lids = (crate::lan::lids::at_rest(before), &lid);
                    let dimension = hub.guests[0].dimension;
                    hub.lids.moved(&dimension, (at, way), lids, None, tick);
                }
                hub.lids.forget(tick);
                world.shulkers.insert(at, lid.clone());
                // How far the body is out of the box's own side.
                let k = (0..3).find(|&k| way[k] != 0).unwrap();
                let gap = |p: [f64; 3]| {
                    let half = [body.x, body.y, body.z][k] / 2.0;
                    let center = p[k] + if k == 1 { 0.9 } else { 0.0 };
                    (center - middle[k]) * far(k) - half - 0.5
                };
                let by = if gap(p) > 0.5 * f64::from(lid.progress) {
                    // Not in the lid yet.
                    step.min(0.2)
                } else if sinks && gap(p) > 0.0 {
                    gap(p) + 5.0e-6
                } else {
                    step
                };
                let to: [f64; 3] = std::array::from_fn(|k| p[k] - far(k) * by);
                hub.guests
                    .update(0, |g| (g.position, g.on_ground) = (p, false));
                let mut next_entity = 2;
                let ctx = TickCtx {
                    sea_level: 63,
                    world: &mut world,
                    entities: &[],
                    next_entity: &mut next_entity,
                    spawn: [20.5, 5.0, 20.5],
                    spawn_angle: [0.0; 2],
                    spawn_dimension: "minecraft:overworld",
                    difficulty: 2,
                    difficulty_locked: false,
                    clock_rate: 1.0,
                    tick_rate: 20.0,
                    tick_frozen: false,
                    tick_steps: Default::default(),
                    collision: Some(&fixture.collision),
                    border: &open,
                    streaming: None,
                };
                if hub.collide(0, to, &ctx).1.is_none() {
                    p = to;
                }
                let gap = gap(p);
                sunk += u32::from(gap < 0.0);
                assert!(
                    gap > -1.0e-4,
                    "facing {facing}, step {step}, tick {tick}: {gap}"
                );
                inside += u32::from(gap < 0.5 * f64::from(lid.progress) - 0.01);
            }
        }
    }
    assert!(inside > 100, "the lid's late part was entered: {inside}");
    assert!(sunk > 100, "the box's face was passed by a hair: {sunk}");
}
