"""`ComponentArgument.getResolvedComponent` in the names that commands store: `nbt`, `score` and
`selector` parts of boss bar, team, objective and score names, and an `nbt` part's `block` as a
position of the command source (`BlockDataSource`)."""

GROUP = 'stored name components'


def cases(cmd, setup):
    x, y, z = 7000, 200, 7000
    ops = [*setup(f'/forceload add {x} {z}'),
           {'op': 'wait_chunks', 'chunks': [[x >> 4, z >> 4]]},
           *setup('/scoreboard objectives add name_points dummy',
                  '/scoreboard players set #five name_points 5',
                  '/scoreboard players set @s name_points 7',
                  '/data merge storage horizon:stored_names {word:"Boss",list:[1,2]}',
                  f'/setblock {x} {y} {z} chest{{Items:[{{Slot:0b,id:"minecraft:stone",count:1}}]}}',
                  *(f'/summon pig {x} {y + 2} {z} {{Tags:["stored_names"],NoAI:1b,NoGravity:1b}}' for _ in range(2)))]
    parts = ['{"text":"Plain"}',
             '{"nbt":"word","storage":"horizon:stored_names"}',
             '{"nbt":"list[]","storage":"horizon:stored_names","separator":"-"}',
             '{"score":{"name":"#five","objective":"name_points"}}',
             '{"score":{"name":"@s","objective":"name_points"}}',
             '{"score":{"name":"*","objective":"name_points"}}',
             '{"text":"a ","extra":[{"nbt":"word","storage":"horizon:stored_names"}]}',
             # A score name that matches two entities fails the command.
             '{"score":{"name":"@e[tag=stored_names]","objective":"name_points"}}']
    for part in parts:
        ops += [cmd(f'/bossbar add horizon:stored_name {part}'), cmd('/bossbar list'),
                cmd(f'/team add stored_name {part}'), cmd('/team list'),
                cmd(f'/scoreboard objectives add stored_name dummy {part}'),
                cmd('/scoreboard objectives list'),
                cmd(f'/scoreboard players display name #five name_points {part}'),
                *setup('/bossbar remove horizon:stored_name', '/team remove stored_name',
                       '/scoreboard objectives remove stored_name')]
    for block in (f'{x} {y} {z}', '~ ~-1 ~', '^ ^-1 ^', '~ ~ ~'):
        ops += [cmd(f'/execute positioned {x} {y + 1} {z} rotated 0 0 run tellraw @s '
                    f'{{"nbt":"Items[0].id","block":"{block}"}}')]
    return [*ops, *setup('/kill @e[tag=stored_names]', '/scoreboard objectives remove name_points',
                         '/data remove storage horizon:stored_names word',
                         '/data remove storage horizon:stored_names list',
                         f'/setblock {x} {y} {z} air', f'/forceload remove {x} {z}')]
