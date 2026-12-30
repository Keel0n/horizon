"""`armor stand riding`: the seat, motion and fall of an armor stand on a vehicle (#28274)."""

GROUP = 'armor stand riding'


def cases(cmd, setup):
    """`Entity.rideTick` clears a passenger's motion before its tick, so its travel leaves one tick of gravity;
    `AbstractMinecart` seats a rider with no vehicle attachment at 0.1875."""
    stand, vehicle = '@e[tag=sr_s,limit=1]', '@e[tag=sr_v,limit=1]'
    ops = setup('/fill 0 219 12 16 226 28 minecraft:air', '/fill 0 219 12 16 219 28 minecraft:stone')
    still = 'NoAI:1b,Silent:1b,PersistenceRequired:1b,'
    rides = [(kind, nbt, '') for kind, nbt in (('minecart', ''), ('oak_boat', ''), ('pig', still), ('armor_stand', ''))]
    rides += [('minecart', '', size) for size in ('Small:1b,', 'Marker:1b,', 'NoGravity:1b,')]
    for kind, nbt, own in rides:
        ops += setup(f'/summon {kind} 8.5 220 20.5 {{{nbt}Tags:["sr_v"]}}',
                     f'/summon armor_stand 4.5 220 20.5 {{{own}Tags:["sr_s"]}}')
        ops += [{'op': 'tick', 'n': 5}, cmd(f'/ride {stand} mount {vehicle}')]
        for n in (3, 10):
            ops += [{'op': 'tick', 'n': n}] + [cmd(f'/data get entity {stand} {key}')
                                               for key in ('Pos', 'Motion', 'fall_distance')]
        ops += [*setup('/kill @e[tag=sr_s]', '/kill @e[tag=sr_v]', '/kill @e[type=item]'), {'op': 'tick', 'n': 25}]
    return ops + setup('/fill 0 219 12 16 219 28 minecraft:air')
