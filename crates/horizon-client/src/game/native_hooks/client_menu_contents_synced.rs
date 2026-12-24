use super::Game;
use mod_api::MenuRef;

impl Game<'_> {
    /// After a `ContainerSetContent` or `ContainerSetSlot` for `container` has been applied:
    /// tells mods when `container` is the menu the client has open (window 0 while no other
    /// is). A sync for another window changes nothing the client shows, so it is not reported.
    pub(in crate::game) fn observe_menu_contents_synced(&mut self, container: i32, state: i32) {
        if !mod_api::__private::enabled_listened(mod_api::HookId::ClientMenuContentsSynced) {
            return;
        }
        if container != self.remote_menu().0 {
            return;
        }
        let Some(menu) = self.local_client_menu() else {
            return;
        };
        self.native_client_menu_contents_synced(menu, state);
    }

    pub(in crate::game) fn native_client_menu_contents_synced(
        &mut self,
        menu: MenuRef,
        state_id: i32,
    ) {
        self.fire_client_menu_contents_synced(menu, state_id);
    }
}
