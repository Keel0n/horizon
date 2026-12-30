use super::StoredEffect;
use crate::effects::EffectInstance;

impl StoredEffect {
    /// Restore the current instance, if any, and apply MobEffectInstance.update.
    pub(crate) fn merge(
        current: Option<&Self>,
        incoming: EffectInstance,
        ambient: &mut Vec<&'static str>,
        hidden: &mut Vec<&'static str>,
        chains: &mut Vec<EffectInstance>,
    ) -> (Self, bool) {
        let id = incoming.id;
        let (active, changed) = if let Some(stored) = current {
            let mut active = EffectInstance {
                id,
                registry_index: stored.registry_index,
                duration: stored.duration,
                amplifier: stored.amplifier,
                ambient: ambient.contains(&id),
                visible: !hidden.contains(&id),
                show_icon: stored.show_icon,
                client_blend: (false, false),
                hidden: chains
                    .iter()
                    .position(|e| e.id == id)
                    .map(|i| Box::new(chains.remove(i))),
            };
            let changed = active.update(&incoming);
            (active, changed)
        } else {
            (incoming, true)
        };
        let stored = Self::from_instance(id, &active);
        store_effect_details(id, active, ambient, hidden, chains);
        (stored, changed)
    }
}

pub(super) fn set_effect_flag(flags: &mut Vec<&'static str>, effect: &'static str, enabled: bool) {
    flags.retain(|id| *id != effect);
    if enabled {
        flags.push(effect);
    }
}

/// Particle and ambient flags and the hidden chain live alongside the active effect.
pub(crate) fn store_effect_details(
    effect: &'static str,
    active: EffectInstance,
    ambient: &mut Vec<&'static str>,
    hidden: &mut Vec<&'static str>,
    chains: &mut Vec<EffectInstance>,
) {
    set_effect_flag(ambient, effect, active.ambient);
    set_effect_flag(hidden, effect, !active.visible);
    if let Some(next) = active.hidden {
        chains.push(*next);
    }
}
