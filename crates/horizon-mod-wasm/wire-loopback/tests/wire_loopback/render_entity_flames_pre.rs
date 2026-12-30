use super::*;

pub(super) struct RenderEntityFlamesHooks;
impl RenderEntityFlamesHooks {
    pub(super) fn render_entity_flames_pre(
        &self,
        _: &dyn mod_api::ClientHost,
        event: &mut mod_api::RenderEntityFlamesPreEvent<'_>,
    ) -> mod_api::Flow {
        if event.id == 7 && event.kind == "minecraft:zombie" {
            mod_api::Flow::Cancel
        } else {
            mod_api::Flow::Continue
        }
    }
}

/// A wasm mod reads the entity's id and type and cancels, across the wire.
#[test]
fn a_wasm_mod_hides_one_types_flames() {
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    struct Client;
    impl mod_api::Host for Client {}
    mod_api::impl_host_areas!(Client);
    impl mod_api::ClientHost for Client {}
    mod_api::impl_client_host_areas!(Client);
    install_counter();
    let module = WasmMod::default();
    for (kind, hidden) in [("minecraft:zombie", true), ("minecraft:cow", false)] {
        let flow = module.render_entity_flames_pre(
            &Client,
            &mut mod_api::RenderEntityFlamesPreEvent {
                id: 7,
                kind,
                cancelled: false,
            },
        );
        assert_eq!(flow == mod_api::Flow::Cancel, hidden, "{kind}");
    }
}
