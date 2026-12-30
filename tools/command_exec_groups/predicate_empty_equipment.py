"""An `equipment` predicate that asks for an empty slot, of a player, a mob and an entity without slots."""

GROUP = 'predicate empty equipment'


def cases(cmd, setup):
    """`EntityEquipmentPredicate.matches` tests `ItemStack.EMPTY` for an empty slot of a `LivingEntity`."""
    ops = [cmd('/tick freeze')] + setup('/clear @s')

    def check(word, target, predicate, result=1):
        condition = f'{{type:"minecraft:entity_properties",entity:"this",predicate:{{{predicate}}}}}'
        return cmd(f'/execute as {target} {word} predicate {condition}', expect_result=result)

    zombie = '@e[type=minecraft:zombie,tag=bare,limit=1]'
    ops += [cmd('/summon minecraft:zombie 6.5 205 6.5 {Tags:["bare"],NoAI:1b,NoGravity:1b,'
                'equipment:{feet:{id:"stone"}}}', expect_result=1)]
    for target in ('@s', zombie):
        for slot in ('mainhand', 'offhand', 'head', 'chest', 'legs', 'body'):
            ops += [check('if', target, f'equipment:{{{slot}:{item}}}')
                    for item in ('{}', '{count:0}', '{items:"air"}')]
            ops += [check('unless', target, f'equipment:{{{slot}:{item}}}')
                    for item in ('{count:1}', '{items:"stone"}', '{predicates:{custom_data:"{a:1}"}}',
                                 '{components:{damage:0}}')]
    ops += [check('if', zombie, 'equipment:{feet:{items:"stone"}}'),
            check('unless', zombie, 'equipment:{feet:{count:0}}'),
            # A numbered slot holds no custom data either while it is empty.
            check('if', '@s', 'slots:{"hotbar.8":{count:0}}'),
            check('unless', '@s', 'slots:{"hotbar.8":{predicates:{custom_data:"{a:1}"}}}')]
    ops += [cmd('/item replace entity @s weapon.mainhand with minecraft:stick'),
            check('unless', '@s', 'equipment:{mainhand:{count:0}}'),
            check('if', '@s', 'equipment:{mainhand:{items:"stick"},offhand:{count:0}}'),
            check('unless', '@s', 'equipment:{mainhand:{components:{damage:0}}}'),
            cmd('/item replace entity @s weapon.mainhand with minecraft:iron_sword'),
            check('if', '@s', 'equipment:{mainhand:{components:{damage:0}}}'),
            check('unless', '@s', 'equipment:{mainhand:{components:{damage:1}}}')]
    # A marker is no `LivingEntity` and has no slots to be empty.
    marker = '@e[type=minecraft:marker,tag=bare,limit=1]'
    ops += [cmd('/summon minecraft:marker 6.5 205 6.5 {Tags:["bare"]}', expect_result=1),
            check('unless', marker, 'equipment:{mainhand:{count:0}}')]
    return ops + [cmd('/tick unfreeze')] + setup('/clear @s', '/kill @e[tag=bare]')
