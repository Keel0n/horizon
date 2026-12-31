"""`/item modify` reads the number providers of `limit_count` and `set_damage`."""

GROUP = 'item modify limit and damage providers'


def cases(cmd, setup):
    """`IntLimit.clamp` and `SetItemDamageFunction.run` evaluate a provider written as an object or nested in another;
    one that divides by zero reads as 0 (`ContextIntProvider.getInt`, `ContextFloatProvider.getFloat`)."""
    target = 'entity @s weapon.mainhand'
    selected = '/data get entity @s SelectedItem'

    def modified(item, function, path, expected):
        return [cmd(f'/item replace {target} with minecraft:{item}'),
                cmd(f'/item modify {target} {function}', expect_result=1),
                cmd(f'{selected}{path}', expect_result=expected)]

    def constant(value):
        return f'{{type:"minecraft:constant",value:{value}}}'

    ops = setup('/clear @s')
    for limit, count in [('{max:3}', 3), ('{min:20}', 20), (f'{{max:{constant(3)}}}', 3),
                         (f'{{min:{constant(20)}}}', 20), ('{min:20,max:5}', 20),
                         ('{max:{type:"minecraft:add",inputs:[{type:"minecraft:conditional",'
                          'condition:{type:"minecraft:any_of",terms:[]},on_true:5,on_false:3}]}}', 3)]:
        ops += modified('stone 10', f'{{type:"minecraft:limit_count",limit:{limit}}}', '.count', count)
    ops += [cmd(f'/item replace {target} with minecraft:stone 10'),
            cmd(f'/item modify {target} {{type:"minecraft:limit_count",limit:'
                '{max:{type:"minecraft:div",left:1,right:0}}}'),
            cmd(f'/execute if items {target} *')]
    for provider, damage in [('0.5', 125), (constant(0.5), 125),
                             (f'{{type:"minecraft:uniform",min:{constant(0.5)},max:{constant(0.5)}}}', 125),
                             ('{type:"minecraft:mul",inputs:[0.5,1.0]}', 125),
                             ('{type:"minecraft:div",left:1.0,right:0.0}', 250)]:
        ops += modified('iron_sword', f'{{type:"minecraft:set_damage",damage:{provider}}}',
                        '.components."minecraft:damage"', damage)
    return ops + setup('/clear @s')
