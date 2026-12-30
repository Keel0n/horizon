"""Portal arrivals into earlier/later-ticked dimensions (Java #28316)."""

GROUP = 'pearl portal arrival timing'


def cases(cmd, setup):
    overworld = 'minecraft:overworld'
    nether = 'minecraft:the_nether'

    def in_level(level, command):
        return f'/execute in {level} run {command}'

    def ticks(n):
        return {'op': 'tick', 'n': n, 'pace_ms': 10}

    ops = setup('/tick unfreeze',
                in_level(overworld, 'forceload add 4080 4080 4112 4112'),
                in_level(nether, 'forceload add 496 496 528 528'),
                in_level(nether, 'tp @s 512 200 512'))
    ops += [ticks(2), {'op': 'wait_chunks', 'chunks': [[x, z] for x in range(31, 34) for z in range(31, 34)]}]
    ops += setup(in_level(overworld, 'tp @s 4100 200 4094'))
    ops += [ticks(2), {'op': 'wait_chunks', 'chunks': [[x, z] for x in range(255, 258) for z in range(255, 258)]}, ticks(20)]
    # Above the Nether roof: the shared corpus's cleanup ignores generated terrain.
    ops += setup(
        in_level(overworld, 'fill 4088 149 4088 4110 169 4110 air'),
        in_level(overworld, 'fill 4092 149 4090 4108 149 4108 stone'),
        in_level(overworld, 'fill 4098 149 4100 4101 153 4100 obsidian'),
        in_level(overworld, 'fill 4099 150 4100 4100 152 4100 nether_portal[axis=x]'),
        in_level(nether, 'fill 500 149 500 524 169 524 air'),
        in_level(nether, 'fill 504 149 504 520 149 520 stone'),
        in_level(nether, 'fill 510 149 512 513 153 512 obsidian'),
        in_level(nether, 'fill 511 150 512 512 152 512 nether_portal[axis=x]'))
    # Observe the actual dimension, position and cooldown for four consecutive ticks.
    for source, destination, x, z, serial in (
        (overworld, nether, 4100, 4100, 87),
        (nether, overworld, 512, 512, 88),
    ):
        tag = f'h28316_{serial}'
        uuid = f'00000001-0000-0002-0000-0003000000{serial:02x}'
        ops.append(cmd(in_level(source, f'summon ender_pearl {x}.0 150.2 {z}.5 '
                             f'{{NoGravity:1b,UUID:[I;1,2,3,{serial}],Tags:["{tag}"],Motion:[0.0,0.0,0.3]}}'),
                       expect_result=1))
        for _ in range(4):
            ops.append(ticks(1))
            ops += [cmd(in_level(destination, f'execute if entity @e[type=ender_pearl,tag={tag},distance=..100000]'),
                        expect_result=1),
                    cmd(in_level(destination, f'data get entity {uuid} Pos')),
                    cmd(in_level(destination, f'data get entity {uuid} PortalCooldown'))]
        ops += setup(in_level(destination, f'kill @e[tag={tag}]'))
    return ops + setup(
        in_level(overworld, 'fill 4088 149 4088 4110 169 4110 air'),
        in_level(nether, 'fill 500 149 500 524 169 524 air'),
        in_level(overworld, 'forceload remove 4080 4080 4112 4112'),
        in_level(nether, 'forceload remove 496 496 528 528'),
        in_level(overworld, 'tp @s 8.5 230 8.5 0 0')) + [{'op': 'settle'}]
