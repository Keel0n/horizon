"""`boat on a mob`: a vehicle does not pick up what carries it (#28900)."""

GROUP = 'boat on a mob'


def cases(cmd, setup):
    """`AbstractBoat.tick` leaves out an entity with `hasPassenger(this)`; `Entity.startRiding` refuses a ring."""
    vehicle, under, bystander = ('@e[tag=bm_v,limit=1]', '@e[tag=bm_u,limit=1]', '@e[tag=bm_b,limit=1]')
    ops = setup('/fill 0 219 12 16 226 28 minecraft:air', '/fill 0 219 12 16 219 28 minecraft:stone')
    still = 'NoAI:1b,Silent:1b,PersistenceRequired:1b,'
    for kind in ('oak_boat', 'oak_chest_boat', 'bamboo_raft', 'minecart'):
        ops += setup(f'/summon pig 8.5 220 20.5 {{{still}Tags:["bm_u"]}}',
                     f'/summon {kind} 8.5 222 20.5 {{Tags:["bm_v"]}}')
        ops += [cmd(f'/ride {vehicle} mount {under}'), {'op': 'tick', 'n': 5},
                cmd(f'/data get entity {vehicle} Pos'), cmd(f'/data get entity {under} Pos'),
                cmd(f'/ride {under} dismount'),
                cmd(f'/execute as {under} on passengers run data get entity @s Pos')]
        # Another mob beside it still boards a boat that something carries.
        ops += setup(f'/summon chicken 8.5 220.9 21.2 {{{still}NoGravity:1b,Tags:["bm_b"]}}')
        ops += [{'op': 'tick', 'n': 3}, cmd(f'/execute as {bystander} on vehicle if entity @s[tag=bm_v]')]
        ops += [*setup('/kill @e[tag=bm_b]', '/kill @e[tag=bm_v]', '/kill @e[tag=bm_u]', '/kill @e[type=item]'),
                {'op': 'tick', 'n': 25}]
    return ops + setup('/fill 0 219 12 16 219 28 minecraft:air')
