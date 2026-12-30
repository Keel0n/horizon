"""`item display slots`: /item, /loot replace and execute if items reach the item an item display shows."""

GROUP = 'item display slots'


def cases(cmd, setup):
    """`Display.ItemDisplay.getSlot(0)` reads and sets the item; `SlotRanges` gives `contents`, `container.0` and
    `hotbar.0` that id. Every other slot, and every slot of a block display, does not exist."""
    shown = '@e[type=minecraft:item_display,tag=slots,limit=1]'
    block = '@e[type=minecraft:block_display,tag=slots,limit=1]'
    ops = [cmd(f'/summon minecraft:{kind} 4.5 210 4.5 {{Tags:["slots"]}}', expect_result=1)
           for kind in ('item_display', 'block_display')]
    ops.append(cmd(f'/execute unless items entity {shown} contents *', expect_result=1))
    for slot, item, count in (('contents', 'diamond', 3), ('container.0', 'stone', 1),
                              ('container.*', 'diamond_sword[damage=5]', 1), ('hotbar.0', 'apple', 2)):
        ops += [cmd(f'/item replace entity {shown} {slot} with minecraft:{item} {count}', expect_result=1),
                cmd(f'/data get entity {shown} item'),
                cmd(f'/execute if items entity {shown} contents *', expect_result=count)]
    # The slots it doesn't have, and a display that has none.
    for target, slot in ((shown, 'container.1'), (shown, 'weapon.mainhand'), (shown, 'inventory.0'),
                         (block, 'contents')):
        ops.append(cmd(f'/item replace entity {target} {slot} with minecraft:stone'))
    ops += [cmd(f'/item modify entity {shown} contents {{type:"minecraft:set_count",count:7}}', expect_result=1),
            cmd(f'/data get entity {shown} item'),
            cmd(f'/loot replace entity {shown} contents loot {{pools:[{{rolls:1,entries:'
                '[{type:"minecraft:item",name:"minecraft:emerald"}]}]}', expect_result=1),
            cmd(f'/data get entity {shown} item'),
            cmd(f'/item replace entity @s weapon.mainhand from entity {shown} contents', expect_result=1),
            cmd('/clear @s minecraft:emerald', expect_result=1),
            cmd(f'/item replace entity {shown} contents with minecraft:air', expect_result=1),
            cmd(f'/execute unless data entity {shown} item', expect_result=1)]
    return ops + setup('/kill @e[tag=slots]')
