"""ItemCommands' own set_enchantments branch (#28813), not the /loot engine."""

GROUP = 'item modify set enchantments'


def cases(cmd, setup):
    hand = 'weapon.mainhand'
    ench = 'SelectedItem.components."minecraft:enchantments"'
    stored = 'SelectedItem.components."minecraft:stored_enchantments"'
    sharp = '"minecraft:sharpness"'
    mending = '"minecraft:mending"'
    ops = setup('/clear @s')

    def modify(level, add=False):
        extra = ',add:true' if add else ''
        return cmd(f'/item modify entity @s {hand} '
                   f'{{type:"minecraft:set_enchantments",enchantments:{{{sharp}:{level}}}{extra}}}',
                   expect_result=1)

    def read(path, value):
        return cmd(f'/data get entity @s {path}', expect_result=value)

    def sword(level):
        entries = f'{sharp}:{level},{mending}:1' if level else f'{mending}:1'
        return [cmd(f'/item replace entity @s {hand} with '
                    f'minecraft:diamond_sword[enchantments={{{entries}}}]',
                    expect_result=1)]

    for start, provider, add, expected in (
        (3, -1, True, 2), (3, -3, True, 0), (250, 10, True, 255),
        (3, 300, False, 255), (3, 1, True, 4), (3, 0, False, 0),
        (3, 2147483647, True, 0), (0, 2147483647, True, 255),
        (3, -2147483648, True, 0),
    ):
        ops += sword(start) + [modify(provider, add)]
        if expected:
            ops.append(read(f'{ench}.{sharp}', expected))
        else:
            ops.append(cmd(f'/execute unless data entity @s {ench}.{sharp}', expect_result=1))
        ops.append(read(f'{ench}.{mending}', 1))

    for maximum, count in (('', 1), (',max_stack_size=16', 2)):
        ops += [cmd(f'/item replace entity @s {hand} with '
                    f'minecraft:book[custom_name="Probe book"{maximum}] 2', expect_result=1),
                modify(3),
                cmd(f'/execute if items entity @s {hand} minecraft:enchanted_book', expect_result=count),
                read('SelectedItem.count', count),
                read(f'{stored}.{sharp}', 3),
                cmd('/data get entity @s SelectedItem.components."minecraft:custom_name"')]
    ops += [cmd(f'/item replace entity @s {hand} with minecraft:enchanted_book', expect_result=1),
            modify(3), read(f'{stored}.{sharp}', 3),
            cmd(f'/item replace entity @s {hand} with minecraft:diamond_sword[!enchantments]', expect_result=1),
            modify(3), cmd(f'/execute unless data entity @s {ench}.{sharp}', expect_result=1)]
    return ops + setup('/clear @s')
