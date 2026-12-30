use super::launch;

/// What vanilla 26.4's `SulfurCube.knockback` adds to the movement, computed by running its
/// three private helpers' bodies on the real `Vec2`, `Vec3` and `Mth` classes (26.4's
/// nearest-entry `Mth` table moves cases 1, 2, 4 and 5): four blows
/// with the attacker at the blow's position (a melee hit), one with no aim (an attacker that
/// gives none) and two from an arrow, whose position is where the knock comes from while
/// the owner's feet give the rotation by height.
#[test]
fn the_launch_follows_the_vanilla_helpers() {
    struct Case {
        powers: (f32, f32),
        resistance: f32,
        damage: f32,
        /// The direct entity's position.
        from: [f64; 3],
        /// Its horizontal motion, if it is a projectile.
        motion: Option<[f64; 2]>,
        attacker_feet: [f64; 3],
        position: [f64; 3],
        aim: Option<([f64; 3], [f64; 3])>,
        expected: [f64; 3],
    }
    let height = 0.5;
    let cases = [
        Case {
            powers: (1.0, 0.6),
            resistance: 0.0,
            damage: 5.0,
            from: [0.5, 64.0, 0.5],
            motion: None,
            attacker_feet: [0.5, 64.0, 0.5],
            position: [3.5, 64.0, 0.5],
            aim: Some(([0.5, 65.62, 0.5], [1.0, -0.1, 0.0])),
            expected: [0.8944272398948669, 0.536656379699707, -0.0],
        },
        Case {
            powers: (1.0, 0.6),
            resistance: 0.25,
            damage: 8.0,
            from: [0.5, 64.0, 0.5],
            motion: None,
            attacker_feet: [0.5, 64.0, 0.5],
            position: [3.5, 64.0, 1.5],
            aim: Some(([0.5, 65.62, 0.5], [0.95, -0.3, 0.2])),
            expected: [0.7427817078874951, 0.5091168880462646, 0.41021366273166254],
        },
        Case {
            powers: (2.0, 1.0),
            resistance: 0.0,
            damage: 6.0,
            from: [10.5, 70.0, -3.5],
            motion: None,
            attacker_feet: [10.5, 70.0, -3.5],
            position: [7.5, 64.0, -2.0],
            aim: Some(([10.5, 71.62, -3.5], [-0.5, -0.7, 0.4])),
            expected: [-1.1929407727201526, -2.939387798309326, 0.15097074302876648],
        },
        Case {
            powers: (1.5, 0.8),
            resistance: 0.5,
            damage: 4.0,
            from: [0.5, 64.0, 0.5],
            motion: None,
            attacker_feet: [0.5, 64.0, 0.5],
            position: [2.5, 64.0, 0.5],
            aim: None,
            expected: [0.6000000238418579, 0.9600000143051147, -0.0],
        },
        Case {
            powers: (1.0, 0.6),
            resistance: 0.0,
            damage: 6.0,
            from: [1.5, 64.9, 0.5],
            motion: Some([0.9, 0.1]),
            attacker_feet: [-6.5, 64.0, 0.5],
            position: [3.5, 64.0, 0.5],
            aim: Some(([-6.5, 65.62, 0.5], [1.0, -0.05, 0.1])),
            expected: [0.9786304145400577, 0.5878775954246521, -0.04777637082647719],
        },
        Case {
            powers: (2.0, 1.0),
            resistance: 0.25,
            damage: 5.0,
            from: [-2.5, 66.0, 3.5],
            motion: Some([-0.7, 0.4]),
            attacker_feet: [-9.5, 64.0, 6.5],
            position: [1.5, 64.0, -0.5],
            aim: Some(([-9.5, 65.62, 6.5], [0.8, -0.2, -0.5])),
            expected: [-0.38536417208735313, 2.012461280822754, 0.22692394483155873],
        },
    ];
    for (i, c) in cases.into_iter().enumerate() {
        // The box centre: the feet position plus half the height.
        let center = [
            c.position[0],
            c.position[1] + f64::from(height) / 2.0,
            c.position[2],
        ];
        // dealDefaultKnockback: a projectile knocks the way it travelled, else away from the
        // source's position.
        let direction = match c.motion {
            Some([x, z]) => (-x, -z),
            None => (c.from[0] - c.position[0], c.from[2] - c.position[2]),
        };
        let got = launch(
            c.powers,
            c.resistance,
            c.damage,
            direction,
            c.attacker_feet,
            c.position,
            center,
            height,
            c.aim,
            1.0,
        );
        for axis in 0..3 {
            assert!(
                (got[axis] - c.expected[axis]).abs() < 1.0e-9,
                "case {i} axis {axis}: {got:?} against {:?}",
                c.expected
            );
        }
    }
}
