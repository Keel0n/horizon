#![forbid(unsafe_code)]
use horizon_client::{Result, input, item_sync::from_network, items::ItemInfo};
use horizon_core::nbt::parse_snbt;
use horizon_items::item_nbt::item_from_nbt;
use horizon_protocol::{
    buf::{Codec, Reader},
    item::{Slot, component},
    registry::{Builtin, Dynamic, Ids},
};
use serde_json::Value;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};
fn number(v: &Value) -> f32 {
    f32::from_bits(u32::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}
fn bits(v: f32) -> u32 {
    if v.is_nan() { 0x7fc00000 } else { v.to_bits() }
}
/// How the stack in use slows its player: a stack as a save has it, or as a server sends it.
fn slowdown(stack: &Value) -> Result<(f32, bool)> {
    let item = ItemInfo {
        use_speed: number(&stack["default"][0]),
        can_sprint: stack["default"][1].as_bool().unwrap(),
        ..Default::default()
    };
    let stack = if let Some(saved) = stack["saved"].as_str() {
        item_from_nbt(&parse_snbt(saved)?.0).ok_or("no stack")?
    } else {
        let ids = |names: &[&str]| Ids::from_names(names.iter().map(|n| n.to_string()).collect());
        let mut builtin = Builtin::default();
        for (registry, names) in [
            (
                "item",
                &["minecraft:air", stack["item"].as_str().unwrap()][..],
            ),
            ("data_component_type", component::NAMES),
        ] {
            let registry = format!("minecraft:{registry}");
            builtin.registries.insert(registry, ids(names));
        }
        // One of the item with one component added and none removed.
        let mut sent = vec![1, 1, 1, 0, component::USE_EFFECTS as u8];
        let effects = stack["sent"].as_str().unwrap();
        for at in (0..effects.len()).step_by(2) {
            sent.push(u8::from_str_radix(&effects[at..at + 2], 16)?);
        }
        let sent = Slot::read(&mut Reader::new(&sent))?.ok_or("no stack")?;
        from_network(&sent, &builtin, &Dynamic::default())
    };
    Ok(stack.use_slowdown(Some(&item)))
}
pub fn main() -> Result<()> {
    let args: Vec<_> = crate::args().skip(1).collect();
    let mut out = BufWriter::new(File::create(&args[1])?);
    for line in BufReader::new(File::open(&args[0])?).lines() {
        let f: Value = serde_json::from_str(&line?)?;
        let keys = f["keys"].as_u64().unwrap();
        let direction =
            input::keyboard_direction(keys & 1 != 0, keys & 2 != 0, keys & 4 != 0, keys & 8 != 0);
        let vector = if f["vector"].is_null() {
            direction
        } else {
            [number(&f["vector"][0]), number(&f["vector"][1])]
        };
        let own = f.get("stack").map(slowdown).transpose()?;
        let speed = own.map_or_else(|| number(&f["item"]), |(speed, _)| speed);
        let result = input::modify_input(
            vector,
            (f["using"].as_bool().unwrap() && !f["riding"].as_bool().unwrap()).then_some(speed),
            f["slow"].as_bool().unwrap().then(|| number(&f["sneak"])),
        );
        write!(
            out,
            "{:08x} {:08x} {:08x} {:08x}",
            bits(direction[0]),
            bits(direction[1]),
            bits(result[0]),
            bits(result[1])
        )?;
        if let Some((speed, no_sprint)) = own {
            write!(out, " {:08x} {no_sprint}", bits(speed))?;
        }
        writeln!(out)?;
    }
    Ok(())
}
