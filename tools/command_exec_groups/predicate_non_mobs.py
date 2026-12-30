"""Entity predicates on entities that are no mobs, and on what an entity rides, in a command."""

GROUP = 'predicate non mobs'


def cases(cmd, setup):
    """`EntityPredicate.matches` reads any entity: name, fire, motion, team, equipment, slots and riders."""
    ops = [cmd('/tick freeze'), cmd('/team add probe')]

    def check(target, *predicates, holds=True):
        word = 'if' if holds else 'unless'
        return [cmd(f'/execute as {target} {word} predicate {{type:"minecraft:entity_properties",'
                    f'entity:"this",predicate:{{{p}}}}}', expect_result=1) for p in predicates]

    def summon(kind, data):
        summoned = cmd(f'/summon minecraft:{kind} 6.5 205 6.5 {{Tags:["probe"],{data}}}', expect_result=1)
        return [summoned], f'@e[type=minecraft:{kind},tag=probe,limit=1]'

    def clear():
        return setup('/kill @e[tag=rider]', '/kill @e[tag=probe]', '/kill @e[type=item]')

    # What every entity has. A minecart's known movement is cut to 0.4 blocks a tick.
    kinds = {
        'armor_stand': '', 'oak_boat': '', 'minecart': '', 'item': 'Item:{id:"stone"},',
        'item_frame': 'Fixed:1b,Facing:1b,', 'marker': '', 'text_display': '', 'interaction': '',
        'falling_block': 'BlockState:{Name:"minecraft:sand"},', 'tnt': 'fuse:2000,', 'cushion': '',
    }
    for kind, data in kinds.items():
        made, target = summon(kind, data + 'CustomName:"Bob",Motion:[0.5d,0.0d,0.0d],NoGravity:1b,Fire:200s')
        ops += made + [cmd(f'/team join probe {target}')]
        speed = 8 if kind == 'minecart' else 10
        ops += check(target, 'components:{"minecraft:custom_name":"Bob"}', 'predicates:{"minecraft:custom_name":{}}',
                     'team:"probe"', f'movement:{{x:{{min:{speed - 0.1},max:{speed + 0.1}}}}}')
        # Primed TNT is fire immune.
        ops += check(target, f'flags:{{is_on_fire:{"false" if kind == "tnt" else "true"}}}')
        ops += check(target, 'components:{"minecraft:custom_name":"Rob"}', 'team:"other"',
                     'movement:{speed:{max:0.1}}', holds=False)
        ops += clear()
    made, target = summon('armor_stand', 'NoGravity:1b')
    ops += made + check(target, 'predicates:{"minecraft:custom_name":{}}', 'flags:{is_on_fire:true}',
                        'flags:{is_baby:true}', 'team:"probe"', 'effects:{speed:{}}', holds=False)
    ops += check(target, 'movement:{speed:0}', 'equipment:{feet:{count:0}}', 'slots:{"armor.feet":{count:0}}')
    ops += [cmd(f'/effect give {target} speed 100 1')] + check(target, 'effects:{speed:{amplifier:1}}') + clear()

    made, target = summon('armor_stand', 'Small:1b,NoGravity:1b,equipment:{head:{id:"diamond_helmet"},'
                                         'mainhand:{id:"stick",count:3}}')
    ops += made + check(target, 'equipment:{head:{items:"diamond_helmet"}}', 'equipment:{mainhand:{count:3}}',
                        'slots:{"armor.head":{items:"diamond_helmet"}}', 'slots:{"weapon":{count:3}}',
                        'flags:{is_baby:true}')
    ops += check(target, 'equipment:{head:{items:"stone"}}', 'slots:{"container.0":{}}', holds=False) + clear()

    chest = 'Items:[{Slot:2b,id:"stone",count:4}]'
    for kind, data, slot in [
        ('item', 'Item:{id:"stone",count:4}', 'contents'), ('item_display', 'item:{id:"stone",count:4}', 'contents'),
        ('item_frame', 'Fixed:1b,Facing:1b,Item:{id:"stone"}', 'contents'),
        ('chest_minecart', chest, 'container.2'), ('oak_chest_boat', chest, 'container.2'),
    ]:
        made, target = summon(kind, data)
        ops += made + check(target, f'slots:{{"{slot}":{{items:"stone",count:{1 if kind == "item_frame" else 4}}}}}')
        ops += check(target, f'slots:{{"{slot}":{{items:"stick"}}}}', 'slots:{"container.30":{}}', holds=False)
        ops += clear()

    for kind in ('minecart', 'oak_boat', 'armor_stand', 'pig', 'block_display'):
        for rider in ('pig', 'armor_stand'):
            made, target = summon(kind, 'NoAI:1b,NoGravity:1b,'
                                        f'Passengers:[{{id:"{rider}",NoAI:1b,Tags:["rider"]}}]')
            ops += made + check(target, f'passenger:{{entity_type:"{rider}"}}',
                                f'passenger:{{vehicle:{{entity_type:"{kind}"}}}}')
            ops += check(target, 'passenger:{entity_type:"cow"}', 'passenger:{vehicle:{entity_type:"cow"}}',
                         'vehicle:{}', holds=False)
            on = '@e[tag=rider,limit=1]'
            ops += check(on, f'vehicle:{{entity_type:"{kind}"}}', 'vehicle:{entity_tags:{any_of:["probe"]}}',
                         f'vehicle:{{passenger:{{entity_type:"{rider}"}}}}')
            ops += check(on, 'vehicle:{entity_type:"cow"}', holds=False) + clear()
    made, target = summon('minecart', 'NoGravity:1b,Passengers:[{id:"pig",NoAI:1b,Tags:["rider"],'
                                      'Passengers:[{id:"chicken",NoAI:1b,Tags:["rider","top"]}]}]')
    ops += made + check('@e[tag=top,limit=1]', 'vehicle:{vehicle:{entity_type:"minecart"}}')
    ops += check(target, 'passenger:{passenger:{entity_type:"chicken"}}',
                 'passenger:{passenger:{vehicle:{vehicle:{entity_type:"minecart"}}}}') + clear()
    # The player on a vehicle with a name, a team and items.
    ops += setup('/clear @s', '/item replace entity @s weapon.mainhand with minecraft:stick')
    for kind in ('chest_minecart', 'oak_chest_boat'):
        made, target = summon(kind, f'NoGravity:1b,CustomName:"Bob",{chest}')
        ops += made + [cmd(f'/team join probe {target}'), cmd(f'/ride @s mount {target}', expect_result=1)]
        ops += check('@s', 'vehicle:{components:{"minecraft:custom_name":"Bob"}}', 'vehicle:{team:"probe"}',
                     'vehicle:{slots:{"container.2":{items:"stone",count:4}}}')
        ops += check('@s', 'vehicle:{slots:{"container.2":{items:"stick"}}}', holds=False)
        ops += check(target, 'passenger:{equipment:{mainhand:{items:"stick"}}}', 'passenger:{flags:{is_on_fire:false}}',
                     f'passenger:{{vehicle:{{entity_type:"{kind}"}}}}')
        ops += [cmd('/ride @s dismount')] + clear()
    return ops + [cmd('/tick unfreeze')] + setup('/team remove probe', '/clear @s')
