use super::{launch, push_factor, resistance};

#[test]
fn negative_resistance_adds_knockback() {
    assert_eq!(resistance(-1.0), -1.0);
    assert_eq!(resistance(-2.0), -2.0);
    assert_eq!(resistance(-5.0), -2.0);
    assert_eq!(resistance(3.0), 1.0);
    assert_eq!(push_factor(-1.0), 2.0);
    assert_eq!(push_factor(-2.0), 3.0);
    assert_eq!(push_factor(1.0), 0.0);
    assert_eq!(push_factor(0.3), 1.0 - 0.3);
    let push = |r: f64, damage: f32| {
        launch(
            (1.0, 0.6),
            resistance(r),
            damage,
            (1.0, 0.0),
            [0.0, 64.0, 0.0],
            [1.0, 64.0, 0.0],
            [1.0, 64.5, 0.0],
            1.0,
            None,
            1.0,
        )
    };
    let base = push(0.0, 4.0);
    let explosive = push(-1.0, 4.0);
    let bouncy = push(-2.0, 4.0);
    assert!((explosive[0] / base[0] - 2.0).abs() < 1.0e-6);
    assert!((bouncy[0] / base[0] - 3.0).abs() < 1.0e-6);
}
