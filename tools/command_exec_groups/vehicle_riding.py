"""`boat and minecart riding`: the motion and fall of a boat or a minecart on a vehicle (#28904)."""

GROUP = 'boat and minecart riding'


def cases(cmd, setup):
    """`Entity.rideTick` clears a passenger's motion before its tick, which leaves one tick of gravity."""
    rider, vehicle = '@e[tag=vr_r,limit=1]', '@e[tag=vr_v,limit=1]'
    ops = setup('/fill 0 219 12 16 226 28 minecraft:air', '/fill 0 219 12 16 219 28 minecraft:stone')
    still = 'NoAI:1b,Silent:1b,PersistenceRequired:1b,'
    rides = [(kind, 'armor_stand', '')
             for kind in ('oak_boat', 'oak_chest_boat', 'minecart', 'chest_minecart', 'tnt_minecart')]
    rides += [(kind, 'pig', still) for kind in ('oak_boat', 'minecart')]
    for kind, ridden, nbt in rides:
        ops += setup(f'/summon {ridden} 8.5 220 20.5 {{{nbt}Tags:["vr_v"]}}',
                     f'/summon {kind} 4.5 220 20.5 {{Tags:["vr_r"]}}')
        ops += [{'op': 'tick', 'n': 5}, cmd(f'/ride {rider} mount {vehicle}')]
        for n in (3, 10):
            ops += [{'op': 'tick', 'n': n}] + [cmd(f'/data get entity {rider} {key}')
                                               for key in ('Pos', 'Motion', 'fall_distance')]
        ops += [*setup('/kill @e[tag=vr_r]', '/kill @e[tag=vr_v]', '/kill @e[type=item]'), {'op': 'tick', 'n': 25}]
    return ops + setup('/fill 0 219 12 16 219 28 minecraft:air')
