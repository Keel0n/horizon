use super::*;

impl Game<'_> {
    /// Markers a mod puts on the minimap each frame it is shown. Push
    /// `mod_api::MinimapMarker`s (a world `[x, z]`, an optional dimension, an
    /// atlas sprite or a dot, a colour, a short label, and whether to clamp
    /// to the rim). The engine projects, clips and draws them over the map
    /// image and under the player arrow and the north letter. A marker for
    /// another dimension is never drawn; `None` follows the player. A sprite
    /// the atlas lacks is left out. Non-finite positions draw nothing. The
    /// engine keeps earlier contributions, inspects the first 1024 entries
    /// after each listener, and passes at most 256 markers to the next.
    /// Dimension and sprite IDs over 256 bytes are skipped. Labels use up to
    /// 24 characters and hide when they cannot fit. Up to 64 markers are
    /// drawn in dispatch order each frame. The map-owning mod needs
    /// no change: any listening mod may contribute markers.
    pub(in crate::game) fn native_minimap_markers(
        &self,
        markers: &mut Vec<mod_api::MinimapMarker>,
    ) {
        self.fire_minimap_markers(markers);
    }
}
