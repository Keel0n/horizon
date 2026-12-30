//! A capability whose handler trait a mod defines (`#[mod_api::extension]`), answered on one
//! target and looked up from the other (horizon-rust/horizon#27537): a native library's provider
//! reached by a wasm add-on, and a wasm mod's provider reached by the game and native mods.
use super::*;
use mod_api::{
    BlockCapabilityProvider, BlockProviderOf, BlockSide, CapabilityKey, EntityCapabilityKey,
    EntityCapabilityProvider, EntityProviderOf, ItemCapabilityKey, ItemCapabilityProvider,
    ItemPlace, ItemProviderOf, ServerHost,
};
use std::sync::Mutex;

/// A chemical stack, as Mekanism's: the library's own Wire type.
#[derive(Clone, Debug, Default, PartialEq, mod_api::Wire)]
pub struct ChemicalStack {
    pub chemical: String,
    pub amount: u64,
}

/// The library's handler trait, as Mekanism's chemical handler.
#[mod_api::extension]
pub trait ChemicalHandler: Send + Sync {
    fn tanks(&self, host: &mut dyn ServerHost) -> usize;
    fn contents(&self, host: &mut dyn ServerHost, tank: usize) -> Option<ChemicalStack>;
    fn insert(
        &self,
        host: &mut dyn ServerHost,
        tx: &mod_api::Transaction,
        stack: &ChemicalStack,
        simulate: bool,
    ) -> u64;
    fn accepts(
        &self,
        host: &mut dyn ServerHost,
        chemical: &str,
        tanks: &[u32],
        tag: Option<&str>,
    ) -> Vec<String>;
    fn clear(&self, host: &mut dyn ServerHost);
}

const CHEMICAL: CapabilityKey<dyn ChemicalHandler> = CapabilityKey::extension("test:chemical");
const ITEM_CHEMICAL: ItemCapabilityKey<dyn ChemicalHandler> =
    ItemCapabilityKey::extension("test:item_chemical");
const ENTITY_CHEMICAL: EntityCapabilityKey<dyn ChemicalHandler, Option<mod_api::Direction>> =
    EntityCapabilityKey::extension("test:entity_chemical");

/// One tank of 1000, shared by every handler a test's provider makes.
#[derive(Default)]
struct Tank(Arc<Mutex<ChemicalStack>>);
impl ChemicalHandler for Tank {
    fn tanks(&self, _: &mut dyn ServerHost) -> usize {
        1
    }
    fn contents(&self, _: &mut dyn ServerHost, tank: usize) -> Option<ChemicalStack> {
        let held = self.0.lock().unwrap();
        (tank == 0 && held.amount > 0).then(|| held.clone())
    }
    fn insert(
        &self,
        _: &mut dyn ServerHost,
        _: &mod_api::Transaction,
        stack: &ChemicalStack,
        simulate: bool,
    ) -> u64 {
        let mut held = self.0.lock().unwrap();
        if held.amount > 0 && held.chemical != stack.chemical {
            return 0;
        }
        let went = stack.amount.min(1000 - held.amount);
        if !simulate {
            held.chemical = stack.chemical.clone();
            held.amount += went;
        }
        went
    }
    fn accepts(
        &self,
        _: &mut dyn ServerHost,
        chemical: &str,
        tanks: &[u32],
        tag: Option<&str>,
    ) -> Vec<String> {
        vec![format!("{chemical}:{tanks:?}:{tag:?}")]
    }
    fn clear(&self, _: &mut dyn ServerHost) {
        *self.0.lock().unwrap() = ChemicalStack::default();
    }
}

struct World;
impl mod_api::Host for World {}
mod_api::impl_host_areas!(World);
impl ServerHost for World {}
mod_api::impl_server_host_areas!(World);

/// A transaction token, as the game lends one (the test's game checks none).
fn tx() -> mod_api::Transaction {
    let mut token = Writer::new();
    token.put(&7u64);
    Reader::decode(token.bytes()).unwrap()
}

fn at() -> BlockSide {
    BlockSide {
        level: mod_api::LevelRef::new(
            mod_api::WorldEpoch::new(1),
            mod_api::DimensionKey::OVERWORLD,
        ),
        pos: [1, 64, 2],
        side: Some(mod_api::Direction::North),
    }
}

/// Every method of `handler`, as an add-on uses it: the answers cross both ways.
fn exercise(handler: &dyn ChemicalHandler, host: &mut dyn ServerHost) {
    assert_eq!(handler.tanks(host), 1);
    assert_eq!(handler.contents(host, 0), None);
    let tx = tx();
    let hydrogen = ChemicalStack {
        chemical: "mekanism:hydrogen".into(),
        amount: 600,
    };
    assert_eq!(handler.insert(host, &tx, &hydrogen, true), 600);
    assert_eq!(
        handler.contents(host, 0),
        None,
        "a simulation keeps nothing"
    );
    assert_eq!(handler.insert(host, &tx, &hydrogen, false), 600);
    assert_eq!(handler.insert(host, &tx, &hydrogen, false), 400);
    assert_eq!(
        handler.contents(host, 0),
        Some(ChemicalStack {
            chemical: "mekanism:hydrogen".into(),
            amount: 1000,
        })
    );
    assert_eq!(
        handler.accepts(host, "mekanism:oxygen", &[0, 7], Some("gases")),
        vec!["mekanism:oxygen:[0, 7]:Some(\"gases\")".to_owned()]
    );
    assert_eq!(
        handler.accepts(host, "x", &[], None),
        vec!["x:[]:None".to_owned()]
    );
    handler.clear(host);
    assert_eq!(handler.contents(host, 0), None);
}

/// A native mod's provider, registered as the extension key keeps it.
fn native_provider(tank: &Tank) -> BlockProviderOf {
    struct Provider(Arc<Mutex<ChemicalStack>>);
    impl BlockCapabilityProvider<dyn ChemicalHandler> for Provider {
        fn provide(
            &self,
            _: &mut dyn ServerHost,
            at: BlockSide,
        ) -> Option<Box<dyn ChemicalHandler>> {
            (at.pos == [1, 64, 2])
                .then(|| Box::new(Tank(self.0.clone())) as Box<dyn ChemicalHandler>)
        }
    }
    let provider: Arc<dyn BlockCapabilityProvider<dyn ChemicalHandler>> =
        Arc::new(Provider(tank.0.clone()));
    mod_api::__private::parts_installation::block_provider(provider).registered(&CHEMICAL)
}

/// Runs `body` as a wasm mod's code runs, with the game answering its calls for `host`.
fn as_guest<R>(host: &mut World, body: impl FnOnce(&mut boundary::Cx) -> R) -> R {
    let mut frame = boundary::Frame::default();
    frame.set_server_host_mut(host);
    let mut cx = Box::new(boundary::Cx::default());
    cx.frames.push(frame);
    let module = WasmMod::default();
    cx.module = &module;
    let pointer = &mut *cx as *mut boundary::Cx;
    // SAFETY: the context, its module and the borrowed host outlive these synchronous calls.
    let transport = unsafe { host_dispatch::transport(pointer) };
    let previous = LOOPBACK_TRANSPORT.with(|active| active.borrow_mut().replace(transport.clone()));
    let _restore = TransportScope(previous);
    guest::set_transport(Some(transport));
    body(unsafe { &mut *pointer })
}

/// A native library's provider of its own handler trait, sent to a wasm add-on: the add-on's
/// lookup takes it, and each call on the handler is made on the library's own handler in the
/// game, with the answers coming back.
#[test]
fn a_wasm_add_on_calls_a_native_librarys_extension_handler() {
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    let tank = Tank::default();
    let native = native_provider(&tank);
    // On its own side, a lookup takes the provider as itself: no encoding.
    assert!(native.lookup(&CHEMICAL).is_some());
    let mut world = World;
    as_guest(&mut world, |cx| {
        let mut sent = Writer::new();
        {
            // SAFETY: cx is live for this synchronous encode.
            let _scope = unsafe { boundary::resource_scope(cx, true) };
            sent.put(&native);
        }
        assert!(sent.error().is_none(), "{:?}", sent.error());
        let received: BlockProviderOf = {
            let _scope = guest::resource_scope();
            Reader::decode(sent.bytes()).unwrap()
        };
        let _scope = guest::resource_scope();
        let provider = received
            .lookup(&CHEMICAL)
            .expect("the add-on's lookup takes the library's provider")
            .clone();
        let mut host = guest::Guest;
        assert!(
            provider
                .provide(
                    &mut host,
                    BlockSide {
                        pos: [0, 0, 0],
                        ..at()
                    }
                )
                .is_none(),
            "the provider's own answer: none there"
        );
        let handler = provider
            .provide(&mut host, at())
            .expect("the tank's handler");
        exercise(&*handler, &mut host);
    });
    assert_eq!(*tank.0.lock().unwrap(), ChemicalStack::default());
}

/// A wasm mod's provider of a handler trait it defines, sent to the game: a native mod's lookup
/// takes it, and each call is made on the wasm mod's handler.
#[test]
fn a_native_mod_calls_a_wasm_mods_extension_handler() {
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    let tank = Tank::default();
    let guest_side = native_provider(&tank);
    let mut sent = Writer::new();
    {
        let _scope = guest::resource_scope();
        sent.put(&guest_side);
    }
    assert!(sent.error().is_none(), "{:?}", sent.error());
    let mut cx = boundary::Cx::default();
    let module = WasmMod::default();
    cx.module = &module;
    let received: BlockProviderOf = {
        // SAFETY: cx and its module are live for this synchronous decode.
        let _scope = unsafe { boundary::resource_scope(&mut cx, true) };
        Reader::decode(sent.bytes()).unwrap()
    };
    let provider = received
        .lookup(&CHEMICAL)
        .expect("the native lookup takes the wasm mod's provider")
        .clone();
    let mut world = World;
    let handler = provider
        .provide(&mut world, at())
        .expect("the tank's handler");
    exercise(&*handler, &mut world);
    assert_eq!(*tank.0.lock().unwrap(), ChemicalStack::default());
}

/// Every published SDK is of revision 4 or before (ee172b7b26 and earlier) and has no `Extension`
/// case: its mod gets such a provider as one of an unknown type, which its lookups pass over, so
/// it keeps loading and nothing it asks for changes.
#[test]
fn a_mod_of_a_published_sdk_gets_an_extension_provider_as_an_unknown_one() {
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    let tank = Tank::default();
    for revision in [3, 4] {
        let mut out = Writer::for_revision(revision);
        {
            let _scope = guest::resource_scope();
            out.put(&native_provider(&tank));
        }
        assert!(
            out.error().is_none(),
            "revision {revision}: {:?}",
            out.error()
        );
        let mut cx = boundary::Cx::default();
        let module = WasmMod::default();
        cx.module = &module;
        let received: BlockProviderOf = {
            // SAFETY: cx and its module are live for this synchronous decode.
            let _scope = unsafe { boundary::resource_scope(&mut cx, true) };
            Reader::for_revision(out.bytes(), revision).take().unwrap()
        };
        assert!(
            matches!(received, BlockProviderOf::Own(_)),
            "revision {revision}"
        );
        assert!(received.lookup(&CHEMICAL).is_none(), "revision {revision}");
    }
}

/// Item and entity capabilities cross the same way, the entity lookup's context encoded.
#[test]
fn item_and_entity_extension_providers_cross_both_ways() {
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    let tank = Tank::default();
    let shared = tank.0.clone();
    let item: Arc<dyn ItemCapabilityProvider<dyn ChemicalHandler>> =
        Arc::new(move |_: &mut dyn ServerHost, place: &ItemPlace| {
            matches!(place, ItemPlace::PlayerSlot { slot: 3, .. })
                .then(|| Box::new(Tank(shared.clone())) as Box<dyn ChemicalHandler>)
        });
    let item =
        mod_api::__private::parts_installation::item_provider(item).registered(&ITEM_CHEMICAL);
    let shared = tank.0.clone();
    let entity: Arc<dyn EntityCapabilityProvider<dyn ChemicalHandler, Option<mod_api::Direction>>> =
        Arc::new(
            move |_: &mut dyn ServerHost,
                  _: mod_api::EntityRef,
                  side: Option<mod_api::Direction>| {
                (side == Some(mod_api::Direction::Up))
                    .then(|| Box::new(Tank(shared.clone())) as Box<dyn ChemicalHandler>)
            },
        );
    let entity = mod_api::__private::parts_installation::entity_provider(entity)
        .registered(&ENTITY_CHEMICAL);
    // Guest to game.
    let mut sent = Writer::new();
    {
        let _scope = guest::resource_scope();
        sent.put(&item);
        sent.put(&entity);
    }
    let mut cx = boundary::Cx::default();
    let module = WasmMod::default();
    cx.module = &module;
    let (item, entity): (ItemProviderOf, EntityProviderOf) = {
        // SAFETY: cx and its module are live for this synchronous decode.
        let _scope = unsafe { boundary::resource_scope(&mut cx, true) };
        let mut reader = Reader::new(sent.bytes());
        (reader.take().unwrap(), reader.take().unwrap())
    };
    let mut world = World;
    let place = ItemPlace::PlayerSlot { player: 1, slot: 3 };
    let handler = item
        .lookup(&ITEM_CHEMICAL)
        .unwrap()
        .provide(&mut world, &place)
        .unwrap();
    exercise(&*handler, &mut world);
    let robot = mod_api::EntityRef::new(mod_api::WorldEpoch::new(1), 9);
    // A key of another context type is another capability, though the trait is the same.
    const BY_INDEX: EntityCapabilityKey<dyn ChemicalHandler, u32> =
        EntityCapabilityKey::extension("test:entity_chemical");
    assert!(entity.lookup(&BY_INDEX).is_none());
    let entity = entity.lookup(&ENTITY_CHEMICAL).unwrap().clone();
    assert!(entity.provide(&mut world, robot, None).is_none());
    let handler = entity
        .provide(&mut world, robot, Some(mod_api::Direction::Up))
        .unwrap();
    exercise(&*handler, &mut world);
}

/// Another copy of the trait, as an add-on that writes its own rather than depending on the
/// library's types crate: the same name, methods and types make it the same capability.
mod copy {
    use super::ChemicalStack;
    use mod_api::ServerHost;
    #[mod_api::extension]
    pub trait ChemicalHandler: Send + Sync {
        fn tanks(&self, host: &mut dyn ServerHost) -> usize;
        fn contents(&self, host: &mut dyn ServerHost, tank: usize) -> Option<ChemicalStack>;
        fn insert(
            &self,
            host: &mut dyn ServerHost,
            tx: &mod_api::Transaction,
            stack: &ChemicalStack,
            simulate: bool,
        ) -> u64;
        fn accepts(
            &self,
            host: &mut dyn ServerHost,
            chemical: &str,
            tanks: &[u32],
            tag: Option<&str>,
        ) -> Vec<String>;
        fn clear(&self, host: &mut dyn ServerHost);
    }
    pub const CHEMICAL: mod_api::CapabilityKey<dyn ChemicalHandler> =
        mod_api::CapabilityKey::extension("test:chemical");

    /// An older version of the trait: `insert` without `simulate`.
    pub mod older {
        use super::ChemicalStack;
        use mod_api::ServerHost;
        #[mod_api::extension]
        pub trait ChemicalHandler: Send + Sync {
            fn tanks(&self, host: &mut dyn ServerHost) -> usize;
            fn contents(&self, host: &mut dyn ServerHost, tank: usize) -> Option<ChemicalStack>;
            fn insert(
                &self,
                host: &mut dyn ServerHost,
                tx: &mod_api::Transaction,
                stack: &ChemicalStack,
            ) -> u64;
        }
        pub const CHEMICAL: mod_api::CapabilityKey<dyn ChemicalHandler> =
            mod_api::CapabilityKey::extension("test:chemical");
    }
}

/// A third mod's copy of the trait: another Rust type of the same identity.
mod copy2 {
    use super::ChemicalStack;
    use mod_api::ServerHost;
    #[mod_api::extension]
    pub trait ChemicalHandler: Send + Sync {
        fn tanks(&self, host: &mut dyn ServerHost) -> usize;
        fn contents(&self, host: &mut dyn ServerHost, tank: usize) -> Option<ChemicalStack>;
        fn insert(
            &self,
            host: &mut dyn ServerHost,
            tx: &mod_api::Transaction,
            stack: &ChemicalStack,
            simulate: bool,
        ) -> u64;
        fn accepts(
            &self,
            host: &mut dyn ServerHost,
            chemical: &str,
            tanks: &[u32],
            tag: Option<&str>,
        ) -> Vec<String>;
        fn clear(&self, host: &mut dyn ServerHost);
    }
    pub const CHEMICAL: mod_api::CapabilityKey<dyn ChemicalHandler> =
        mod_api::CapabilityKey::extension("test:chemical");
}

/// An add-on with its own copy of the trait takes the library's provider; one built with an
/// older version of the trait passes it over rather than misreading its calls.
#[test]
fn a_copy_of_the_trait_is_the_same_capability_and_an_older_version_is_passed_over() {
    use mod_api::Extension;
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    assert_eq!(
        <dyn ChemicalHandler>::identity(),
        <dyn copy::ChemicalHandler>::identity()
    );
    assert_ne!(
        <dyn ChemicalHandler>::identity(),
        <dyn copy::older::ChemicalHandler>::identity()
    );
    let tank = Tank::default();
    let native = native_provider(&tank);
    let mut world = World;
    let copied = native
        .lookup(&copy::CHEMICAL)
        .expect("the copy's lookup takes the provider")
        .clone();
    let handler = copied.provide(&mut world, at()).unwrap();
    let tx = tx();
    let stack = ChemicalStack {
        chemical: "mekanism:oxygen".into(),
        amount: 5,
    };
    assert_eq!(handler.insert(&mut world, &tx, &stack, false), 5);
    assert_eq!(handler.contents(&mut world, 0), Some(stack.clone()));
    // A third copy asking the same provider gets its own adapter, and the first keeps its own.
    let third = native
        .lookup(&copy2::CHEMICAL)
        .expect("another copy's lookup takes the provider too")
        .provide(&mut world, at())
        .unwrap();
    assert_eq!(third.contents(&mut world, 0), Some(copy_stack(&stack)));
    assert!(native.lookup(&copy::CHEMICAL).is_some());
    assert!(native.lookup(&copy::older::CHEMICAL).is_none());
}

fn copy_stack(stack: &ChemicalStack) -> ChemicalStack {
    stack.clone()
}

/// A handler whose wasm mod stopped answers each call with its answer's default outside a
/// transaction; in one it panics, so `host.transaction` aborts rather than commit what the
/// provider wrote before it stopped.
#[test]
fn a_call_the_other_side_cant_complete_answers_the_default() {
    use mod_api::{Extension, HostTransaction, TransactionLifecycle};
    struct Stopped;
    impl mod_api::ExtensionHandler for Stopped {
        fn call(&self, _: &mut dyn ServerHost, _: u32, _: &[u8]) -> Option<Vec<u8>> {
            None
        }
    }
    let handler = <dyn ChemicalHandler>::proxy(Box::new(Stopped));
    let mut host = mod_api::testing::FakeHost::new();
    let world: &mut dyn ServerHost = &mut host;
    assert_eq!(handler.tanks(world), 0);
    assert_eq!(handler.contents(world, 0), None);
    assert!(handler.accepts(world, "x", &[1], None).is_empty());
    handler.clear(world);
    let stack = ChemicalStack {
        chemical: "mekanism:oxygen".into(),
        amount: 5,
    };
    let aborted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        world.transaction(|world, tx| Ok::<_, ()>(handler.insert(world, tx, &stack, false)))
    }));
    let why = aborted.expect_err("an unanswered call in a transaction doesn't pass for a no-op");
    let why = why.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        why.starts_with("ChemicalHandler::insert wasn't answered"),
        "{why}"
    );
    assert_eq!(world.transaction_lifecycle(), TransactionLifecycle::None);
    // A call it can't decode, or a method it doesn't have, is served as nothing.
    let tank = Tank::default();
    let mut world = World;
    assert!(<dyn ChemicalHandler>::serve(&tank, &mut world, 99, &[]).is_none());
    assert!(<dyn ChemicalHandler>::serve(&tank, &mut world, 1, &[0xff]).is_none());
}
