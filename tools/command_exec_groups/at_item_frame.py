"""`commands at an item frame`: what `at`, `rotated as` and the rotation selectors read from a frame (#28902)."""

GROUP = 'commands at an item frame'


def cases(cmd, setup):
    """`ItemFrame.setDirection` turns a wall frame away from its wall, and a floor or ceiling frame up or down."""
    frame, near = '@e[tag=fr_f,limit=1]', '@e[tag=fr_m,limit=1]'
    ops = setup('/fill 4 219 4 12 228 12 minecraft:air', '/setblock 8 223 8 minecraft:stone')
    places = ('8 222 8', '8 224 8', '8 223 7', '8 223 9', '7 223 8', '9 223 8')
    for kind in ('item_frame', 'glow_item_frame'):
        for facing, place in enumerate(places):
            ops += setup(f'/summon {kind} {place} {{Facing:{facing}b,Tags:["fr_f"]}}',
                         f'/execute as {frame} at @s run summon marker ^ ^ ^2 {{Tags:["fr_m"]}}',
                         f'/execute rotated as {frame} run rotate {near} ~ ~')
            ops += [cmd(f'/data get entity {near} Pos'), cmd(f'/data get entity {near} Rotation'),
                    cmd('/execute if entity @e[tag=fr_f,x_rotation=90]'),
                    cmd('/execute if entity @e[tag=fr_f,y_rotation=170..190]')]
            ops += [*setup('/kill @e[tag=fr_f]', '/kill @e[tag=fr_m]'), {'op': 'tick', 'n': 1}]
    return ops + setup('/setblock 8 223 8 minecraft:air')
