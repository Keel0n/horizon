# A mod's own capability

You define your own capability, as Mekanism defines chemicals: a resource type and a key, published from
its root crate ([Dependencies between mods](../dependencies.md)) for other mods to use.

```rust,ignore
// The chemistry mod's root crate
#[derive(Clone, PartialEq)]
pub struct Chemical(pub String);
pub const CHEMICALS: CapabilityKey<dyn ResourceHandler<Chemical>> = CapabilityKey::new("chem_api:chemical");
```

Declare the defining mod under `[dependencies]` to build against the same `Chemical` and `CHEMICALS`. Your providers,
`r.block_entity_capability(&chem_api::CHEMICALS, &vat, …)` (where `vat` is a declared type key or
`r.block_entity_type_key("chem_pipe:vat")`), answer the same capability, and
`level.capability(host, &chem_api::CHEMICALS, pos, side)` finds either mod's handler. `move_resources` moves a
chemical as it moves items, in the caller's transaction. The game has no answer of its own for a mod's key, so only
the mods' providers do, and a lookup with none registered costs one table check. A handler that keeps its amount in
its block entity's saved data (`BlockEntityRef::merge_data`) is covered by the game's journal, so an aborted
transaction puts it back. `ItemCapabilityKey::new` and `EntityCapabilityKey::new` define item and entity
capabilities the same way.

## Across native and wasm mods

A key made with `new` is answered for mods on the provider's own target: a native mod's providers for native mods,
a wasm mod's for the wasm mods of its group. A wasm add-on of a native library (or the reverse) needs the library's
handler trait to cross. Mark the trait `#[mod_api::extension]` and make the key with `extension`:

```rust,ignore
#[derive(Clone, Default, PartialEq, mod_api::Wire)]
pub struct ChemicalStack { pub chemical: String, pub amount: u64 }

#[mod_api::extension]
pub trait ChemicalHandler: Send + Sync {
    fn tanks(&self, host: &mut dyn ServerHost) -> usize;
    fn contents(&self, host: &mut dyn ServerHost, tank: usize) -> Option<ChemicalStack>;
    fn insert(&self, host: &mut dyn ServerHost, tx: &Transaction, stack: &ChemicalStack, simulate: bool) -> u64;
}
pub const CHEMICAL: CapabilityKey<dyn ChemicalHandler> = CapabilityKey::extension("chem_api:chemical");
```

Registering and looking up don't change. A mod on the provider's own side, and in its own wasm group, calls the
handler directly. A mod on the other side gets a handler that encodes each call; the game forwards it to the
provider's side, makes it with the host of the call, and sends the answer back. Each method takes `&self`, then
`host: &mut dyn ServerHost`, then [Wire values](../wire-types.md) (by value, `&T`, `&str`, `&[T]`, or an `Option` of
one of those), and answers a Wire value that is also `Default`. A call the other side can't complete, because its
mod stopped, answers that default outside a transaction. Inside one it panics, as a handler's own panic would, so
`host.transaction` aborts and nothing the provider wrote before it stopped is committed. Anything else (`&mut` arguments, generic methods, returned trait objects) doesn't
compile, naming the method.

The add-on compiles against the trait without linking the library's code. Put the trait, its Wire types and the key
in a crate with no state that both mods depend on, or write the same trait in the add-on: the trait's name, its
methods and their argument and answer types make two copies one capability. A lookup passes over a provider built
with another version of the trait, warning once, rather than misreading its calls. `ItemCapabilityKey::extension`
and `EntityCapabilityKey::extension` work the same way; an entity key's context must be a Wire value, and its layout
is part of the identity, so keys whose contexts encode differently are two capabilities.

## One name, one handler type

A key is known by its name, which must be namespaced (`chem_api:chemical`), and a name has one handler type. Two
mods that each declare their own `Chemical` under one name, rather than sharing the defining mod's, would never see
each other's handlers. So the game refuses that at startup, naming both mods and both types, and it refuses a key whose name has no
namespace. Both checks run once, when the mods register.

Storage for a holder without a block entity (an entity, a player, a chunk, the level) comes stock, kept in an
attachment the mod declares, as NeoForge mods keep a `ItemStacksResourceHandler` or `SimpleEnergyHandler` in one:
`AttachedItems::new(&SLOTS, holder, size, capacity, valid)` (returns `None` for more than 4096
indices) and `AttachedFluids` (`AttachedStacks<R>`, a
`ResourceHandler<R>` over an `AttachmentType<StackList<R>>`, `single` for one index) and
`AttachedEnergy::new(&ENERGY, holder, capacity, max_insert, max_extract)` over an `AttachmentType<u32>` (a holder
that keeps more implements `LongEnergyHandler` and answers a 64-bit energy key, which 32-bit readers reach saturated:
[64-bit energy](block-energy.md#64-bit-energy)). Give the
item or fluid attachment the codec `ITEM_STACKS` or `FLUID_STACKS` to save it. Every write is an attachment write, so
the transaction journal, which keeps each holder's attachment map, undoes it on an abort; sync follows the attachment
type's `sync` flag. A mod's own resource type implements `StackedResource` to be held. `capacity` stays the physical
limit of an in-range index while `valid` refuses only inserts (extraction never asks it), indices past the handler's
`size` that the attachment keeps are never deleted by a smaller view, and the codecs refuse a saved `Slot` past 4096
indices or an amount past what a signed `Int` saves, rather than honoring or wrapping it.
