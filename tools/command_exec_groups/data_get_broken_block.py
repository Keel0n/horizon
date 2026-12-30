"""`/data get block` in the tick its block is broken."""

GROUP = 'data get on a block broken this tick'


def cases(cmd, setup):
    out = []
    for block in ('sculk_catalyst', 'creaking_heart', 'sculk_sensor',
                  'calibrated_sculk_sensor', 'sculk_shrieker', 'chest'):
        for how in ('replace', 'destroy', 'strict'):
            out += [cmd(f'/setblock 7 220 9 {block} strict'),
                    cmd('/data get block 7 220 9'),
                    cmd(f'/setblock 7 220 9 air {how}'),
                    cmd('/data get block 7 220 9'),
                    cmd('/execute if data block 7 220 9 id'),
                    *setup('/kill @e[type=item]')]
    return out
