//! The `menu_slot_take` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// `Slot.onTake`: a click took `taken` out of slot `slot` of the menu `player` has open
    /// (`menu` its type, `pos` the block it is of, none for an ender chest, a trade or a mod's
    /// own menu). `left` is what stayed in the slot. Only the menu's own slots, not the player's
    /// inventory; a shift-click that empties a slot is told once with the whole stack.
    /// For a hub container click, heard after the click, once for each slot it took from: the
    /// slot's stack before the click against after it, so takes the same click refilled to an
    /// identical stack are told as one take of what the slot lost overall, or not at all when it
    /// ends as it began. A stack whose components change in place (a bundle filled or emptied in
    /// its slot) is no take.
    /// Also told for the default take handling of a mod block menu's declared result slots,
    /// including the local integrated owner: the actual stack removed, with what remains after
    /// the click. Resolve `player` through `Host::player`, and filter by menu and slot to hear
    /// a particular machine. Its block and player inventories have been written back before
    /// dispatch, so a listener can refill the result. A mod's own handled quick move owns its
    /// routing and is not included. No player state is swapped in. Server-side.
    #[hook(
        side = "server",
        contract = "listen",
        neoforge = "Slot.onTake (no event)",
        cancellable = false
    )]
    fn menu_slot_take();
}
