# Global loot modifiers

A NeoForge global loot modifier changes loot from tables your pack does not own. Horizon reads the
files in NeoForge's current format and supports its built-in type `neoforge:add_table`.

## Files

Every `data/<namespace>/loot_modifiers/<path>.json` is a modifier; there is no list to register it
in. When several packs have the same file, the top pack's wins, as for loot tables. `/reload` reads
them again. [Load conditions](conditional-data.md) work as in other data files.

```json
{
  "type": "neoforge:add_table",
  "condition": {
    "type": "neoforge:loot_table_id",
    "loot_table_id": "minecraft:entities/pig"
  },
  "table": "examplemod:gameplay/pig_ham"
}
```

- `table`: the loot table to roll. Its items join the loot being modified.
- `condition` (optional): a loot condition, tested with the parameters of the roll being modified.
  Without one the modifier applies to **every** loot roll. Use `minecraft:all_of` or
  `minecraft:any_of` for several conditions.
- `priority` (optional, default 1000): higher runs first. Modifiers of equal priority run in id
  order; NeoForge leaves that order open, so don't rely on it.

One load keeps at most 4096 modifiers.

## When modifiers run

Modifiers run once per **root** loot roll, after its table and before `native_loot_drops` sees
entity or block drops: entity deaths, broken blocks, containers, fishing, vaults, bartering, gifts,
archaeology, trial spawners and `/loot`. They don't run on a table nested in another table, nor on
the table an `add_table` rolls. With no modifiers loaded, a roll draws the same random numbers as in
vanilla.

## Load errors

A file that doesn't load is logged with its path and left out; the other modifiers still apply. That
covers malformed JSON, an unknown type, a missing table and an invalid condition. Files of NeoForge's
older format are refused too: `data/neoforge/loot_modifiers/global_loot_modifiers.json`, and a
modifier with a `conditions` list.

## Not supported

Modifier types of your own, and NeoForge's Java codecs for them.
