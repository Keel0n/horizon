//! The `client_menu_contents_synced` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// The server's `ContainerSetContent` or `ContainerSetSlot` for the client's current menu
    /// has been applied to it, with its state id (`state_id`, as `menu_state_id` now returns
    /// it). `ContainerSetContent` sets every slot and the carried stack; `ContainerSetSlot`
    /// sets one slot, so the others and the carried stack can still hold what the client
    /// predicted from its own clicks. Listen only: it has no output to change what the client
    /// does, and a read of the menu in this hook sees the new contents.
    /// `screen_init_post_v2` fires when a screen opens, before the items are there; this is the
    /// moment to read them.
    ///
    /// Fires once per packet, so a menu the server fills slot by slot fires once per
    /// `ContainerSetSlot`, and a full resend fires once. Only for the menu the client has
    /// open (the player's own inventory menu when no other is open), and only for one a
    /// client mod can read through `MenuRef`; a sync addressed to the inventory menu while
    /// another menu is open, or to a window the client no longer has, fires nothing. The
    /// `menu` handle is the one `ClientHost::screen_menu` and `MenusClientHost` reads accept
    /// while it stays open. Does not fire for slot changes the client predicts itself from a
    /// click (`container_click_sent`), nor for other packets that change a slot
    /// (`SetPlayerInventory`, `SetCursorItem`).
    #[hook(side = "client", contract = "listen")]
    fn client_menu_contents_synced();
}
