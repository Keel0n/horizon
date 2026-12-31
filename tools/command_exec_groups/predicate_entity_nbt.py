"""An `entity_properties` condition with `nbt` reads the entity's data in a command."""

GROUP = 'predicate entity nbt'


def cases(cmd, setup):
    """`NbtPredicate.matches(Entity)` compares the pattern with the entity as `/data get entity` shows it."""
    ops = [cmd('/tick freeze')]

    def condition(pattern):
        escaped = pattern.replace('"', '\\"')
        return f'{{type:"minecraft:entity_properties",entity:"this",predicate:{{nbt:"{escaped}"}}}}'

    entities = {
        'pig': ('NoAI:1b,Health:7f', '{Health:7f}', '{Health:8f}'),
        'villager': ('NoAI:1b,VillagerData:{type:"desert",profession:"farmer",level:2}',
                     '{VillagerData:{profession:"minecraft:farmer"}}', '{VillagerData:{level:3}}'),
        'item': ('NoGravity:1b,Item:{id:"diamond",count:3}', '{Item:{count:3}}', '{Item:{count:2}}'),
        'armor_stand': ('NoGravity:1b,Small:1b', '{Small:1b}', '{Small:0b}'),
        'item_frame': ('Fixed:1b,Facing:1b,Item:{id:"stone"}', '{Item:{id:"minecraft:stone"}}', '{ItemRotation:3b}'),
        'marker': ('data:{a:1}', '{data:{a:1}}', '{data:{a:2}}'),
        'text_display': ('text:"q"', '{text:"q"}', '{text:"r"}'),
        'arrow': ('NoGravity:1b,crit:1b', '{crit:1b}', '{crit:0b}'),
        'minecart': ('NoGravity:1b,Passengers:[{id:"pig",NoAI:1b}]', '{Passengers:[{id:"minecraft:pig"}]}',
                     '{Passengers:[{id:"minecraft:cow"}]}'),
    }
    for kind, (data, same, other) in entities.items():
        target = f'@e[type=minecraft:{kind},tag=probe,limit=1]'
        ops += [cmd(f'/summon minecraft:{kind} 6.5 205 6.5 {{Tags:["probe","two"],{data}}}', expect_result=1)]
        for pattern in (same, '{Tags:["two"]}'):
            ops += [cmd(f'/execute as {target} if predicate {condition(pattern)}', expect_result=1)]
        ops += [cmd(f'/execute as {target} if predicate {condition(other)}'),
                cmd(f'/execute as {target} unless predicate {condition(other)}', expect_result=1),
                cmd(f'/execute as {target} if predicate {{type:"minecraft:inverted",term:{condition(other)}}}',
                    expect_result=1)]
        ops += setup(f'/kill {target}', '/kill @e[type=minecraft:pig]')
    # The player, whose held item is `SelectedItem`, and the condition of an item modifier.
    hand = 'entity @s weapon.mainhand'
    ops += [cmd(f'/item replace {hand} with minecraft:stick 2'),
            cmd(f'/execute if predicate {condition("{foodLevel:20}")}', expect_result=1),
            cmd('/execute if predicate ' + condition('{SelectedItem:{id:"minecraft:stick"}}'), expect_result=1),
            cmd('/execute if predicate ' + condition('{SelectedItem:{id:"minecraft:stone"}}'))]
    for pattern, count in (('{foodLevel:20}', 5), ('{foodLevel:19}', 2)):
        ops += [cmd(f'/item replace {hand} with minecraft:stick 2'),
                cmd(f'/item modify {hand} {{type:"minecraft:set_count",count:5,condition:{condition(pattern)}}}'),
                cmd('/data get entity @s SelectedItem.count', expect_result=count)]
    return ops + [cmd('/tick unfreeze')] + setup('/clear @s')
