"""`ender pearl portals`: a pearl through a Nether portal, an End portal and out of the End (#11318)."""

GROUP = 'ender pearl portals'

# The offline UUID of the harness's player `Player`, in both games.
PLAYER = '[I;-1608632253,-450807400,-1786055591,-2146546415]'


def cases(cmd, setup):
    """`ThrownEnderpearl` goes through portals as any projectile does, with the projectiles' 2 ticks of cooldown, and
    takes its thrower to the level it lands in. `canTeleport` keeps it in the End until its owner, a player on the
    server, saw the credits; one with no owner leaves."""
    back = setup('/kill @e[type=!player]', '/execute in overworld run tp @s 4100.0 101 4094.5 0 0',
                 '/effect give @s instant_health 1 10 true')

    def ticks(n):
        return {'op': 'tick', 'n': n, 'pace_ms': 10}

    def reads(position=False):
        keys = ('Dimension', 'SelectedItem', 'Health') + (('Pos',) if position else ())
        return ([cmd(f'/data get entity @s {key}') for key in keys]
                + [cmd(f'/execute in {level} if entity @e[type=ender_pearl,x=0,y=0,z=0,distance=..30000]')
                   for level in ('overworld', 'the_nether', 'the_end')])

    ops = setup('/gamerule fall_damage false', '/gamerule natural_health_regeneration false',
                '/forceload add 4080 4080 4112 4112', '/forceload add -32 -32 32 32',
                '/execute in minecraft:the_nether run forceload add 496 496 528 528',
                '/execute in minecraft:the_end run forceload add 80 -20 120 20')
    # `wait_chunks` waits in the player's level, so they go to each one.
    for level, at, xs, zs in (('the_nether', '512 200 512', range(31, 34), range(31, 34)),
                              ('the_end', '100 200 0', range(5, 8), range(-2, 2)),
                              ('overworld', '8 200 8', range(-2, 3), range(-2, 3)),
                              ('overworld', '4100 200 4094', range(255, 258), range(255, 258))):
        ops += setup(f'/execute in {level} run tp @s {at}') + [
            ticks(2), {'op': 'wait_chunks', 'chunks': [[x, z] for x in xs for z in zs]}]
    ops += [ticks(20)]
    ops += setup('/gamemode survival @s', '/fill 4088 100 4088 4110 120 4110 air', '/fill 4092 100 4090 4108 100 4108 stone',
                 '/fill 4098 100 4100 4101 104 4100 obsidian',
                 '/fill 4099 101 4100 4100 103 4100 nether_portal[axis=x]')
    # Two nobody threw. The first stays in the Nether's portal, whose blocks renew its cooldown on each tick: without
    # the cooldown it would go back. The second flies out of it, and its cooldown ends (Horizon's one tick late,
    # #28316, so not read on that tick).
    for last, motion, waits in ((86, '0.0', (1, 1, 1, 1, 56)), (87, '0.3', (1, 1, 4))):
        pearl = f'00000001-0000-0002-0000-0003000000{last:02x}'
        ops += setup('/kill @e[type=!player]') + [
            cmd(f'/summon ender_pearl 4100.0 101.2 4100.5 {{NoGravity:1b,UUID:[I;1,2,3,{last}],Motion:[0.0,0.0,{motion}]}}')]
        for wait in waits:
            ops += [ticks(wait), cmd(f'/execute in the_nether run data get entity {pearl} PortalCooldown'),
                    cmd('/execute in overworld if entity @e[type=ender_pearl,x=4096,y=100,z=4096,distance=..400]'),
                    cmd('/execute in the_nether if entity @e[type=ender_pearl,x=512,y=100,z=512,distance=..400]')]
    # One the player throws takes them to the Nether.
    ops += back + [ticks(40)] + setup('/item replace entity @s weapon.mainhand with ender_pearl 4') + [ticks(2)]
    ops += reads(True) + [{'op': 'use_item', 'sequence': 1, 'yaw': 0.0, 'pitch': 0.0}, ticks(80)] + reads()
    ops += [cmd('/execute at @s if entity @s[x=512,y=100,z=512,distance=..200]')]
    # Theirs through an End portal takes them to the End.
    ops += back + [ticks(40)] + setup('/setblock 4104 104 4104 end_portal')
    ops += [cmd(f'/summon ender_pearl 4104.5 105.5 4104.5 {{Owner:{PLAYER}}}'), ticks(80)] + reads(True)
    # Out of the End: theirs stays, as they never saw the credits, and one with no owner goes.
    ops += back + [ticks(40)] + setup('/execute in the_end run fill 98 160 -2 102 160 2 stone',
                                      '/execute in the_end run setblock 100 163 0 end_portal')
    ops += [cmd(f'/execute in the_end run summon ender_pearl 100.5 163.4 0.5 {{NoGravity:1b,Owner:{PLAYER}}}'),
            ticks(10)] + reads(True)
    ops += back + [cmd('/execute in the_end run summon ender_pearl 100.5 163.4 0.5 {NoGravity:1b,Tags:["lone"]}'),
                   ticks(10)]
    # A selector with no position looks in every level.
    ops += [cmd(f'/execute in {level} if entity @e[tag=lone,x=0,y=0,z=0,distance=..30000]')
            for level in ('the_end', 'overworld')]
    return ops + back + setup(
        '/clear @s', '/fill 4088 100 4088 4110 120 4110 air', '/execute in the_end run setblock 100 163 0 air',
        '/execute in the_end run fill 98 160 -2 102 160 2 air',
        '/forceload remove 4080 4080 4112 4112', '/forceload remove -32 -32 32 32',
        '/execute in minecraft:the_nether run forceload remove 496 496 528 528',
        '/execute in minecraft:the_end run forceload remove 80 -20 120 20', '/gamemode creative @s',
        '/gamerule fall_damage true', '/gamerule natural_health_regeneration true', '/tp @s 8.5 230 8.5 0 0')
