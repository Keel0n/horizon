use super::ranged_attack_uncertainty;

/// `RangedAttackMob.rangedAttackUncertainty` is 14 minus four per
/// difficulty step, so a drowned's trident spread shrinks from 14 on
/// peaceful to 2 on hard. Horizon used to hard-code the normal value.
#[test]
fn the_trident_spread_follows_the_difficulty() {
    assert_eq!(ranged_attack_uncertainty(0), 14.0, "peaceful");
    assert_eq!(ranged_attack_uncertainty(1), 10.0, "easy");
    assert_eq!(ranged_attack_uncertainty(2), 6.0, "normal");
    assert_eq!(ranged_attack_uncertainty(3), 2.0, "hard");
}
