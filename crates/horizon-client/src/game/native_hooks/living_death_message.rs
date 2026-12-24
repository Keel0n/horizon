use super::*;

impl Game<'_> {
    /// A tamed mob's owner message, after eligibility and message construction.
    pub(in crate::game) fn native_living_death_message(
        &mut self,
        entity: u32,
        kind: &str,
        message: &mut Option<Text>,
    ) {
        self.fire_living_death_message(entity, kind, message);
    }
    /// A server player's death message, built and not yet sent (`ServerPlayer.die`).
    pub(in crate::game) fn native_player_death_message(
        &mut self,
        player: PlayerRef,
        source: &HurtSource<'_>,
        weapon: Option<&mod_api::ItemStack>,
        message: &mut Option<Text>,
    ) {
        self.fire_player_death_message(player, source, weapon, message);
    }
}
